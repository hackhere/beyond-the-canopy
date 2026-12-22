"""Paired audio + video models on MammAlps (Swiss mammals), both from random weights, to *measure* fusion.

Uses the official benchmark-1 train/val/test splits. Each clip gives one audio window and three video frames.
Reports audio-only, video-only and fused test accuracy, plus fusion with the audio or video missing.

    python -m canopy.train.mammalps
"""
import argparse, collections, json, math, subprocess, time
import numpy as np
import torch
import torch.nn.functional as F

from canopy.common import DATA, MODELS, OUTPUTS, readcsv, write_csv, save_json, complete, logmel, decode, crop
from canopy.nets import DEVICE, ConvNet, seed_all, augment_audio, augment_image, infer, train_loop
from canopy.analysis.fusion import fuse
from canopy.analysis.openset import KNOWN

BASE = DATA / 'mammalps/media'
SIZE = 96


def frames(path, seconds, n=3):
    out = []
    for f in np.linspace(.2, .8, n):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{f * seconds:.3f}', '-i', str(path), '-frames:v', '1',
                              '-vf', f'scale={SIZE}:{SIZE}', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                             check=True, stdout=subprocess.PIPE).stdout
        if len(raw) == SIZE * SIZE * 3:
            out.append(np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE, 3))
    return out


def fit(model, X, Y, epochs, aug, batch=32):
    w = (len(Y) / (Y.max() + 1) / torch.bincount(Y).clamp(min=1).float()).to(DEVICE)

    def step(_):
        idx = torch.randint(len(X), (batch,))
        x = aug(X[idx].to(DEVICE))
        return F.cross_entropy(model(x)[0], Y[idx].to(DEVICE), weight=w, label_smoothing=.1)
    return train_loop(model, len(X), step, epochs, max(6, math.ceil(len(X) / batch)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    seed_all(a.seed)
    t0 = time.time()
    rows = [r for r in readcsv(DATA / 'mammalps/available.csv') if complete(BASE / r['video']) and complete(BASE / r['audio'])]
    counts = collections.Counter(r['species'] for r in rows if r['split'] == 'train')
    classes = sorted(c for c, n in counts.items() if n >= 3)
    rows = [r for r in rows if r['species'] in classes]
    for r in rows:
        r['spec'] = crop(logmel(decode(BASE / r['audio'])), 0)
        r['frames'] = frames(BASE / r['video'], float(r['seconds']))
    print(f'{len(rows)} clips, classes {classes}', flush=True)
    tr = [r for r in rows if r['split'] == 'train']
    y = lambda rs: torch.as_tensor([classes.index(r['species']) for r in rs])

    audio = ConvNet(1, len(classes), width=16).to(DEVICE)
    fit(audio, torch.as_tensor(np.stack([r['spec'] for r in tr])[:, None]), y(tr), a.epochs, lambda x: augment_audio(x)[0])
    fr = [(f, r) for r in tr for f in r['frames']]
    video = ConvNet(3, len(classes), width=16).to(DEVICE)
    fit(video, torch.as_tensor(np.stack([f for f, _ in fr])).permute(0, 3, 1, 2).float() / 255, y([r for _, r in fr]),
        a.epochs, augment_image)

    def scores(rs):
        pa = torch.softmax(torch.as_tensor(infer(audio, np.stack([r['spec'] for r in rs])[:, None])[0]), 1).numpy()
        pv = []
        for r in rs:
            x = np.stack(r['frames']).transpose(0, 3, 1, 2).astype('float32') / 255
            pv.append(torch.softmax(torch.as_tensor(infer(video, x)[0]), 1).numpy().mean(0))
        return pa, np.array(pv)

    acc = lambda p, rs: float((np.array(classes)[p.argmax(1)] == np.array([r['species'] for r in rs])).mean())
    va = [r for r in rows if r['split'] == 'val']
    te = [r for r in rows if r['split'] == 'test']
    pa_v, pv_v = scores(va)
    w_audio, w_video = max(.05, acc(pa_v, va)), max(.05, acc(pv_v, va))   # reliability = validation accuracy
    pa, pv = scores(te)
    events, fused_hits, conflicts = [], collections.Counter(), 0
    for i, r in enumerate(te):
        ea = dict(modality='audio', probs=dict(zip(classes, pa[i].tolist())), weight=w_audio, decision=KNOWN)
        ev = dict(modality='image', probs=dict(zip(classes, pv[i].tolist())), weight=w_video, decision=KNOWN)
        both, no_audio, no_video = fuse([ea, ev]), fuse([ev]), fuse([ea])
        conflicts += both['conflict']
        for k, f in [('both', both), ('audio_missing', no_audio), ('video_missing', no_video)]:
            fused_hits[k] += f['label'] == r['species']
        events.append(dict(clip=r['video'].split('/')[-1], truth=r['species'], activity=r['activity'],
                           audio_top=classes[pa[i].argmax()], audio_p=float(pa[i].max()),
                           video_top=classes[pv[i].argmax()], video_p=float(pv[i].max()),
                           fused=both['label'], fused_score=both['score'], decision=both['decision'],
                           conflict=both['conflict'], reasons=' | '.join(both['reasons'])))
    n = len(te)
    metrics = dict(test_clips=n, chance_majority=max(collections.Counter(r['species'] for r in te).values()) / n,
                   audio_only=acc(pa, te), video_only=acc(pv, te), fused=fused_hits['both'] / n,
                   fused_audio_missing=fused_hits['audio_missing'] / n, fused_video_missing=fused_hits['video_missing'] / n,
                   conflicts=conflicts, weights=dict(audio=w_audio, video=w_video),
                   fused_ambiguous=sum(e['decision'] != KNOWN for e in events))
    torch.save(dict(state=audio.state_dict(), cfg=dict(classes=classes)), MODELS / 'mammalps_audio.pt')
    torch.save(dict(state=video.state_dict(), cfg=dict(classes=classes, size=SIZE)), MODELS / 'mammalps_video.pt')
    write_csv(OUTPUTS / 'mammalps_events.csv', events)
    save_json(MODELS / 'mammalps.json', dict(
        model='mammalps audio + video', initialization='random (no pretrained weights)', seed=a.seed,
        seconds=round(time.time() - t0), classes=classes,
        counts={f'{s}/{c}': n for (s, c), n in collections.Counter((r['split'], r['species']) for r in rows).items()},
        test=metrics, warning='Official MammAlps splits; tiny subset (126 pairs). Swiss mammals, kept separate from the Indian demo.'))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
