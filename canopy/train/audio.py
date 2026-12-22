"""Audio CNN from random weights.

Stage 1: contrastive self-supervision (two augmented views, NT-Xent) on training-split windows only.
Stage 2: multi-label heads = known species + 'noise' + 'biophony'.
Held-out species never enter either stage; they are the open-set test.

    python -m canopy.train.audio [--epochs 30 --ssl-epochs 15]
    python -m canopy.train.audio --name audio_cnn_v2 --split-from audio_cnn   # candidate on the pinned old split
"""
import argparse, collections, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from canopy.common import (DATA, MODELS, FPS, WIN, ANIMAL_CATS, readcsv, write_csv, save_json, complete,
                           split_of, wgh_meta, cached_logmel, windows, crop, audio_quality)
from canopy.nets import DEVICE, ConvNet, seed_all, nt_xent, augment_audio, infer, train_loop
from canopy.analysis import openset as osr

HOLDOUT = ['barfly1', 'grejun2', 'lblwar1']   # whole species reserved for unknown-species testing


def annotations():
    """file -> sorted unique (start, end, code). Drops '????' and exact duplicates; 761 rows are zero-length
    point marks, widened to a 0.5 s call so they still count (see datasets/QUALITY.md)."""
    out = collections.defaultdict(set)
    for a in readcsv(DATA / 'wgh/annotation.csv'):
        s, e, c = float(a['Start Time (s)']), float(a['End Time (s)']), a['Species eBird Code']
        if c == '????':
            continue
        if e <= s:
            s, e = max(0., s - .25), s + .25
        out[a['Filename']].add((s, e, c))
    return collections.defaultdict(list, {k: sorted(v) for k, v in out.items()})


def local_wgh(folder='wgh'):
    members = json.loads((DATA / folder / 'members.json').read_text())
    return sorted(p for p in (DATA / folder / 'media').glob('*.flac')
                  if complete(p) and p.name in members and p.stat().st_size == members[p.name][3])


def group_key(mode):
    return (lambda f: '{site}_{date}'.format(**wgh_meta(f))) if mode == 'site-day' else (lambda f: Path(f).name)


def split_fn(info):
    """filename -> split, reproducing the training split for any WGH file (local or not)."""
    key = group_key(info['mode'])
    return lambda f: split_of(key(f), info['salt'])


def choose_split(files):
    """Site-day grouping once enough independent days exist, else per recording (disclosed)."""
    days = {(wgh_meta(f)['site'], wgh_meta(f)['date']) for f in files}
    mode = 'site-day' if len(days) >= 6 else 'recording'
    key = group_key(mode)
    for salt in range(100):
        got = {split_of(key(f), salt) for f in files}
        if {'train', 'val', 'test'} <= got:
            return mode, salt, key
    return mode, 0, key


def freeze_inputs(name, manifest=None):
    """Fix the WGH recordings for one run so later downloads cannot change it. Re-uses an existing manifest;
    otherwise decodes every complete local file once and rejects any that fail or are shorter than one window."""
    out = MODELS / f'{name}-inputs.csv'
    src = Path(manifest) if manifest else out
    if src.exists():
        rows = readcsv(src)
        return [DATA / 'wgh/media' / r['file'] for r in rows if r['status'] == 'ok'], rows
    rows = []
    for p in local_wgh():
        try:
            n, status = cached_logmel(p).shape[1], 'ok'
            if n < WIN:
                status = f'rejected: {n} frames, shorter than one window'
        except Exception as e:  # undecodable / truncated FLAC
            n, status = 0, f'rejected: {type(e).__name__}'
        rows.append(dict(file=p.name, bytes=p.stat().st_size, frames=n, status=status))
    MODELS.mkdir(exist_ok=True)
    write_csv(out, rows)
    return [DATA / 'wgh/media' / r['file'] for r in rows if r['status'] == 'ok'], rows


def pinned_split(ref):
    """Split info of an earlier model plus its file -> split map, for assignment checks."""
    info = json.loads((MODELS / f'{ref}.json').read_text())['split']
    # A source checkout carries one assignment per recording instead of every window.
    path = MODELS / f'{ref}-split.csv'
    if not path.exists():
        path = MODELS / f'{ref}-recordings.csv'
    old = {r['file']: r['split'] for r in readcsv(path) if r['src'] == 'wgh'}
    return info, old


def collect(use_unlabelled=False, files=None, split_info=None):
    ann = annotations()
    files = local_wgh() if files is None else files
    if split_info:
        mode, salt, key = split_info['mode'], split_info['salt'], group_key(split_info['mode'])
    else:
        mode, salt, key = choose_split([f.name for f in files])
    recs = []
    for p in files:
        spec = cached_logmel(p)
        split = split_of(key(p.name), salt)
        for s in windows(spec.shape[1]):
            t0 = s / FPS
            active = sorted({c for a, b, c in ann[p.name] if min(t0 + 2, b) - max(t0, a) >= .1})
            touch = sorted({c for a, b, c in ann[p.name] if min(t0 + 2, b) > max(t0, a)})  # any overlap at all
            recs.append(dict(src='wgh', path=str(p), file=p.name, start=s, split=split, group=key(p.name),
                             species=active, touch=touch, annotated=bool(active), category=''))
    esc = readcsv(DATA / 'esc50/esc50.csv')
    esc_split = lambda r: {'5': 'test', '4': 'val'}.get(r['fold'], 'train')
    owner = {}  # a few Freesound sources occur in two folds: keep the test copy, then val
    for r in esc:
        owner[r['src_file']] = min(owner.get(r['src_file'], 'train'), esc_split(r), key=['test', 'val', 'train'].index)
    for r in esc:
        p = DATA / 'esc50/audio' / r['filename']
        split = esc_split(r)
        if not complete(p) or split != owner[r['src_file']]:
            continue
        spec = cached_logmel(p)
        for s in windows(spec.shape[1]):
            if 'near-silent' in audio_quality(crop(spec, s))['flags']:
                continue  # ESC clips are zero-padded; silence is not a noise example
            recs.append(dict(src='esc', path=str(p), file=p.name, start=s, split=split, group='esc' + r['src_file'],
                             species=[], annotated=False, category=r['category']))
    if use_unlabelled:
        for p in local_wgh('wgh-unlabelled'):
            spec = cached_logmel(p)
            for s in windows(spec.shape[1]):
                recs.append(dict(src='unlabelled', path=str(p), file=p.name, start=s, split='train', group=p.name,
                                 species=[], annotated=False, category=''))
    return recs, dict(mode=mode, salt=salt)


class Windows:
    """Window view over memory-mapped log-mels: indexing returns float32 (n, 1, 64, WIN) batches.
    Overlapping windows are never materialised, so RAM stays at one batch instead of the whole set."""
    def __init__(self, recs):
        self.recs, self.specs = recs, {}

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        idx = range(*idx.indices(len(self))) if isinstance(idx, slice) else np.asarray(idx).reshape(-1)
        out = np.empty((len(idx), 1, 64, WIN), 'float32')
        for j, i in enumerate(idx):
            r = self.recs[int(i)]
            if r['path'] not in self.specs:
                self.specs[r['path']] = cached_logmel(r['path'])
            out[j, 0] = crop(self.specs[r['path']], r['start'])
        return out


def stack(recs):
    return Windows(recs)[:].astype('float16')


def targets(recs, classes):
    y = np.zeros((len(recs), len(classes) + 2), 'float32')
    for i, r in enumerate(recs):
        for c in r['species']:
            if c in classes:
                y[i, classes.index(c)] = 1
        if r['src'] == 'wgh':
            y[i, -1] = 1           # biophony
        elif r['category'] not in ANIMAL_CATS:
            y[i, -2] = 1           # environmental / anthropogenic noise
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--ssl-epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--min-windows', type=int, default=30)
    ap.add_argument('--holdout', default=','.join(HOLDOUT))
    ap.add_argument('--unlabelled', action='store_true', help='add wgh-unlabelled to SSL (may contain held-out species)')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--steps', type=int, default=0, help='cap steps per epoch (quick checks)')
    ap.add_argument('--width', type=int, default=32, help='CNN base channels (16 for quick CPU runs)')
    ap.add_argument('--name', default='audio_cnn')
    ap.add_argument('--split-from', help='pin split mode/salt to this earlier model (e.g. audio_cnn) and check '
                                         'that every one of its WGH files keeps its split')
    ap.add_argument('--inputs', help='frozen recording manifest to reuse (default models/<name>-inputs.csv, '
                                     'created on first run)')
    a = ap.parse_args()
    seed_all(a.seed)
    t_start = time.time()
    holdout = set(filter(None, a.holdout.split(',')))
    files = inputs = old_split = None
    if a.split_from:
        if a.name == a.split_from or (MODELS / f'{a.name}.pt').exists():
            raise SystemExit(f'{a.name} already exists or is the reference; choose a new --name.')
        pinned, old_split = pinned_split(a.split_from)
        files, inputs = freeze_inputs(a.name, a.inputs)
        rejected = [r for r in inputs if r['status'] != 'ok']
        print(f'frozen {len(files)} recordings, rejected {len(rejected)}: {rejected}', flush=True)
        recs, split_info = collect(a.unlabelled, files, pinned)
    else:
        recs, split_info = collect(a.unlabelled)
    has_hold = lambda r: bool(holdout & set(r['species']))
    near_hold = lambda r: bool(holdout & set(r.get('touch', r['species'])))  # stricter: any overlap excludes from training
    is_noise = lambda r: r['src'] == 'esc' and r['category'] not in ANIMAL_CATS

    counts = collections.Counter(c for r in recs if r['split'] == 'train' and not near_hold(r) for c in r['species'])
    classes = [c for c, n in counts.most_common() if n >= a.min_windows and c not in holdout]
    sup = [r for r in recs if r['split'] == 'train' and ((r['annotated'] and not near_hold(r)) or is_noise(r))]
    ssl = [r for r in recs if r['split'] == 'train' and not near_hold(r) and (r['src'] != 'esc' or is_noise(r))]

    # Leakage guards (cheap, always on).
    split_of_file = {}
    for r in recs:
        assert split_of_file.setdefault((r['src'], r['file']), r['split']) == r['split'], r['file']
    groups = collections.defaultdict(set)
    for r in recs:
        groups[r['split']].add((r['src'], r['group']))
    assert not (groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test'])
    assert all(r['split'] == 'train' and not near_hold(r) for r in sup + ssl)
    checks = dict(groups_disjoint=True, holdout_out_of_training=True,
                  esc_folds='fold 5 = test, fold 4 = val, folds 1-3 = train (fixed); a clip whose Freesound source '
                            'also sits in a later-priority split is dropped (test > val > train)')
    if old_split:
        moved = {f: (s, split_of_file[('wgh', f)]) for f, s in old_split.items()
                 if ('wgh', f) in split_of_file and split_of_file[('wgh', f)] != s}
        missing = sorted(f for f in old_split if ('wgh', f) not in split_of_file)
        assert not moved, f'old files changed split: {moved}'
        checks |= dict(reference=a.split_from, reference_files=len(old_split), reference_files_moved=0,
                       reference_files_missing=missing)
    print(f'{len(recs)} windows; classes {classes}; supervised {len(sup)}; ssl {len(ssl)}; split {split_info}; '
          f'checks {checks}', flush=True)
    if len(classes) < 2:
        raise SystemExit('Need at least two species with enough training windows.')

    X_ssl = Windows(ssl)
    noise_bank = torch.as_tensor(stack([r for r in sup if is_noise(r)])).to(DEVICE).float()
    model = ConvNet(1, len(classes) + 2, width=a.width).to(DEVICE)
    log = lambda stage: (lambda ep, loss: print(f'{stage} epoch {ep + 1} loss {loss:.4f}', flush=True))

    def ssl_batch(_):
        idx = torch.randint(len(X_ssl), (a.batch,))
        x = torch.as_tensor(X_ssl[idx.numpy()]).to(DEVICE)
        v1, _ = augment_audio(x, noise_bank, .3)
        v2, _ = augment_audio(x, noise_bank, .3)
        return nt_xent(model.proj(model(v1)[1]), model.proj(model(v2)[1]))

    ssl_curve = train_loop(model, len(ssl), ssl_batch, a.ssl_epochs, a.steps or max(8, math.ceil(len(ssl) / a.batch)),
                           lr=2e-3, log=log('ssl')) if a.ssl_epochs else []
    del X_ssl

    X = Windows(sup)
    Y = torch.as_tensor(targets(sup, classes))
    pos = Y.sum(0)
    pos_weight = ((len(Y) - pos) / pos.clamp(min=1)).clamp(1, 20).to(DEVICE)
    bio_rows = torch.nonzero(Y[:, -1] > 0).flatten()
    noise_rows = torch.nonzero(Y[:, -2] > 0).flatten()

    def sup_batch(_):
        # Balanced draw: 3/4 biological windows, 1/4 noise windows.
        nb = a.batch * 3 // 4
        idx = torch.cat([bio_rows[torch.randint(len(bio_rows), (nb,))],
                         noise_rows[torch.randint(len(noise_rows), (a.batch - nb,))]])
        x, y = torch.as_tensor(X[idx.numpy()]).to(DEVICE), Y[idx].to(DEVICE).clone()
        x, mixed = augment_audio(x, noise_bank, .5)
        y[mixed, -2] = 1   # noise was added on top of the call
        return F.binary_cross_entropy_with_logits(model(x)[0], y, pos_weight=pos_weight)

    sup_curve = train_loop(model, len(sup), sup_batch, a.epochs, a.steps or max(10, math.ceil(len(sup) / a.batch)),
                           lr=2e-3, log=log('supervised'))

    # ------------------------------------------------ reference bank, calibration, test
    logits, emb = infer(model, X)
    known_rows = np.flatnonzero(Y[:, :len(classes)].sum(1).numpy() > 0)
    bank = emb[known_rows]
    bank_meta = [sup[i] for i in known_rows]

    ev = [r for r in recs if r['split'] in ('val', 'test') and r['src'] != 'unlabelled']
    X_ev = Windows(ev)
    z_ev, e_ev = infer(model, X_ev)
    p_ev = 1 / (1 + np.exp(-z_ev))
    bank_labels = ['+'.join(r['species']) for r in bank_meta]
    nov, _ = osr.novelty(e_ev, p_ev[:, :len(classes)], bank, bank_labels, classes)
    y_ev = targets(ev, classes)
    split = np.array([r['split'] for r in ev])
    hold = np.array([has_hold(r) for r in ev])
    knownish = np.array([r['annotated'] for r in ev]) & ~hold & (y_ev[:, :len(classes)].sum(1) > 0)
    esc_noise = np.array([is_noise(r) for r in ev])
    esc_animal = np.array([r['src'] == 'esc' and r['category'] in ANIMAL_CATS for r in ev])
    bio_ok = np.array([r['annotated'] for r in ev]) & ~hold
    v, t = split == 'val', split == 'test'

    th = dict(
        **{'class': [osr.best_threshold(p_ev[v & bio_ok, i], y_ev[v & bio_ok, i]) for i in range(len(classes))]},
        novelty=float(np.quantile(nov[v & knownish], .95)) if (v & knownish).any() else float(np.quantile(nov, .9)),
        bio=osr.best_threshold(p_ev[v & (bio_ok | esc_noise), -1], y_ev[v & (bio_ok | esc_noise), -1], metric='balanced'),
        noise=osr.best_threshold(p_ev[v & (bio_ok | esc_noise), -2], y_ev[v & (bio_ok | esc_noise), -2], metric='balanced'))
    th['bio_low'] = float(min(th['bio'], np.quantile(p_ev[v & bio_ok, -1], .05))) if (v & bio_ok).any() else th['bio'] / 2

    flags = [audio_quality(w[0])['flags'] for i in range(0, len(X_ev), 1024) for w in X_ev[i:i + 1024]]
    dec = [osr.decide_audio(p_ev[i], classes, nov[i], flags[i], th)[0] for i in range(len(ev))]
    dec = np.array(dec)

    def rate(mask, d):
        return None if not mask.any() else float((dec[mask] == d).mean())

    per_class = {}
    for i, c in enumerate(classes):
        m = t & bio_ok
        per_class[c] = dict(test_pos=int(y_ev[m, i].sum()),
                            f1=osr.f1(p_ev[m, i] >= th['class'][i], y_ev[m, i] > 0) if y_ev[m, i].sum() else None,
                            ap=osr.average_precision(p_ev[m, i], y_ev[m, i]))
    f1s = [v_['f1'] for v_ in per_class.values() if v_['f1'] is not None]
    test_groups = {'known species': t & knownish, 'held-out species': t & hold & ~knownish,
                   'ESC noise': t & esc_noise, 'ESC animals (unseen source)': t & esc_animal}
    confusion = {g: {d: rate(m, d) for d in osr.DECISIONS} | {'n': int(m.sum())} for g, m in test_groups.items()}
    metrics = dict(
        known_macro_f1=float(np.mean(f1s)) if f1s else None,
        per_class=per_class,
        unknown_auroc=osr.auroc(nov[t & hold & ~knownish], nov[t & knownish]),
        unknown_recall_at_5pct_fpr=osr.recall_at_fpr(nov[t & hold & ~knownish], nov[t & knownish]),
        unknown_flag_rate=rate(t & hold & ~knownish, osr.UNFAMILIAR),
        unknown_not_forced_into_known=None if not (t & hold & ~knownish).any() else 1 - rate(t & hold & ~knownish, osr.KNOWN),
        noise_rejection=rate(t & esc_noise, osr.NOISE),
        known_wrongly_noise=rate(t & knownish, osr.NOISE),
        decision_rates_by_truth=confusion)

    MODELS.mkdir(exist_ok=True)
    cfg = dict(classes=classes, heads=classes + ['noise', 'biophony'], thresholds=th, holdout=sorted(holdout),
               seed=a.seed, width=a.width, split=split_info, split_from=a.split_from, input='log-mel 64 x 200 (2 s @ 16 kHz, hop 10 ms)')
    torch.save(dict(state=model.state_dict(), cfg=cfg), MODELS / f'{a.name}.pt')
    np.savez_compressed(MODELS / f'{a.name}-bank.npz', emb=bank.astype('float16'),
                        files=[r['file'] for r in bank_meta], start=[r['start'] for r in bank_meta],
                        labels=['+'.join(r['species']) for r in bank_meta])
    roles = {id(r): 'eval' for r in ev} | {id(r): 'ssl' for r in ssl} | {id(r): 'supervised' for r in sup}
    write_csv(MODELS / f'{a.name}-split.csv', [dict(split=r['split'], src=r['src'], group=r['group'], file=r['file'],
              start_sec=r['start'] / FPS, species='+'.join(r['species']), category=r['category'],
              role=roles.get(id(r), 'unused')) for r in recs])
    report = dict(model=a.name, initialization='random (no pretrained weights)', device=str(DEVICE),
                  self_supervision='SimCLR-style NT-Xent on training-split windows', seed=a.seed,
                  seconds=round(time.time() - t_start), split=split_info, split_from=a.split_from, checks=checks,
                  inputs=None if inputs is None else dict(manifest=f'models/{a.name}-inputs.csv',
                                                          ok=len(files), rejected=[r for r in inputs if r['status'] != 'ok']),
                  counts=dict(windows=len(recs), supervised=len(sup), ssl=len(ssl),
                              wgh_recordings=len({r['file'] for r in recs if r['src'] == 'wgh'}),
                              by_split={s: collections.Counter(r['src'] for r in recs if r['split'] == s) for s in ('train', 'val', 'test')},
                              train_positives=dict(zip(classes, pos[:len(classes)].int().tolist()))),
                  curves=dict(ssl=ssl_curve, supervised=sup_curve), thresholds=th, test=metrics,
                  warning=('Recording-level split: all local recordings may share a site and day, so test scores are optimistic.'
                           if split_info['mode'] == 'recording' else 'Site-day split.'))
    save_json(MODELS / f'{a.name}.json', report)
    print(json.dumps(metrics, indent=1, default=float))


if __name__ == '__main__':
    main()
