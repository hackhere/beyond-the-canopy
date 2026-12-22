"""Image CNN from random weights for one collection (camera traps or field photos).

Collections keep separate vocabularies: US camera traps, Annamite camera traps and Indian bird photos
are never mixed. 'empty' frames are the camera's noise / false-trigger class.

    python -m canopy.train.image caltech|swg|inaturalist [--epochs 60 --ssl-epochs 30]
"""
import argparse, functools, collections, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from canopy.common import DATA, MODELS, readcsv, write_csv, save_json, complete, split_of, load_image
from canopy.nets import DEVICE, ConvNet, seed_all, nt_xent, augment_image, infer, train_loop
from canopy.analysis import openset as osr

SIZE = 128
HOLDOUT = {'caltech': ['deer'], 'swg': ['silver_pheasant'], 'inaturalist': []}
COLLECTIONS = ['caltech', 'swg', 'inaturalist']


@functools.lru_cache(1)
def caltech_boxes():
    """image id -> [x, y, w, h] pixel boxes from the CCT bounding-box file, and id -> (width, height)."""
    if not (DATA / 'caltech/boxes.json').exists():
        return {}, {}
    d = json.loads((DATA / 'caltech/boxes.json').read_text())
    size = {i['id']: (i['width'], i['height']) for i in d['images']}
    out = collections.defaultdict(list)
    for a in d['annotations']:
        if 'bbox' in a:
            out[a['image_id']].append(a['bbox'])
    return out, size


def items(source):
    rows = [r for r in readcsv(DATA / source / 'manifest.csv') if complete(DATA / source / r['file'])]
    out = [dict(path=str(DATA / source / r['file']), label=r['label'], group=r.get('camera') or r.get('observer'),
                boxes=json.loads(r.get('boxes_xywh') or '[]'), size=(float(r.get('width') or 0), float(r.get('height') or 0)))
           for r in rows]
    if source == 'caltech':
        cb, _ = caltech_boxes()
        for r in out:
            r['boxes'] = cb.get(Path(r['path']).stem, [])
        seen = {Path(r['path']).name for r in out}
        starter = DATA / 'starter/labels/camera-traps.csv'
        for r in readcsv(starter) if starter.is_file() else []:
            p = DATA / 'starter/images' / r['file_name']
            if r['included'] == 'yes' and r['file_name'] not in seen and complete(p):
                out.append(dict(path=str(p), label=r['category'], group=r['location'], boxes=[], size=(0, 0)))
    return out


def box_crop(path, box, size):
    with Image.open(path) as im:
        x, y, w, h = box
        pad = .1 * max(w, h)
        im = im.convert('RGB').crop((max(0, x - pad), max(0, y - pad), x + w + pad, y + h + pad))
        return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def to_tensor(arr):
    return torch.as_tensor(arr).permute(0, 3, 1, 2).float() / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source', choices=COLLECTIONS)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--ssl-epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--holdout', default=None)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--steps', type=int, default=0, help='cap steps per epoch (quick checks)')
    ap.add_argument('--width', type=int, default=32, help='CNN base channels (16 for quick CPU runs)')
    a = ap.parse_args()
    seed_all(a.seed)
    t_start = time.time()
    holdout = set(filter(None, a.holdout.split(','))) if a.holdout is not None else set(HOLDOUT[a.source])
    recs = items(a.source)
    groups = sorted({r['group'] for r in recs})
    salt = next((s for s in range(200) if {'train', 'val', 'test'} <= {split_of(g, s, .2, .2) for g in groups}), 0)
    for r in recs:
        r['split'] = split_of(r['group'], salt, .2, .2)
    counts = collections.Counter(r['label'] for r in recs if r['split'] == 'train')
    classes = sorted(c for c, n in counts.items() if n >= 3 and c not in holdout)
    if len(classes) < 2:
        raise SystemExit(f'{a.source}: need two classes with >=3 training images, have {dict(counts)}')
    print(f'{a.source}: {len(recs)} images, classes {classes}, holdout {sorted(holdout)}', flush=True)

    imgs = np.stack([load_image(r['path'], SIZE) for r in recs])
    train = [i for i, r in enumerate(recs) if r['split'] == 'train' and r['label'] in classes]
    Xtr = [imgs[i] for i in train]
    ytr = [classes.index(recs[i]['label']) for i in train]
    for i in train:   # annotated boxes give extra animal-centred training crops
        for box in recs[i]['boxes'][:3]:
            Xtr.append(box_crop(recs[i]['path'], box, SIZE))
            ytr.append(classes.index(recs[i]['label']))
    X = to_tensor(np.stack(Xtr))
    Y = torch.as_tensor(ytr)
    model = ConvNet(3, len(classes), width=a.width).to(DEVICE)
    log = lambda stage: (lambda ep, loss: print(f'{stage} epoch {ep + 1} loss {loss:.4f}', flush=True) if (ep + 1) % 5 == 0 else None)
    steps = a.steps or max(8, math.ceil(len(X) / a.batch))

    def ssl_batch(_):
        x = X[torch.randint(len(X), (a.batch,))].to(DEVICE)
        return nt_xent(model.proj(model(augment_image(x))[1]), model.proj(model(augment_image(x))[1]))

    ssl_curve = train_loop(model, len(X), ssl_batch, a.ssl_epochs, steps, log=log('ssl')) if a.ssl_epochs else []
    weight = (len(Y) / (len(classes) * torch.bincount(Y, minlength=len(classes)).clamp(min=1).float())).to(DEVICE)

    def sup_batch(_):
        idx = torch.randint(len(X), (a.batch,))
        x, y = augment_image(X[idx].to(DEVICE)), Y[idx].to(DEVICE)
        return F.cross_entropy(model(x)[0], y, weight=weight, label_smoothing=.1)

    sup_curve = train_loop(model, len(X), sup_batch, a.epochs, steps, log=log('supervised'))

    # ------------------------------------------------ bank, calibration, test
    _, bank = infer(model, X.numpy())
    bank_meta = [recs[i] for i in train] + [recs[i] for i in train for _ in recs[i]['boxes'][:3]]
    allx = to_tensor(imgs).numpy()
    z, e = infer(model, allx)
    p = torch.softmax(torch.as_tensor(z), 1).numpy()
    bank_labels = [r['label'] for r in bank_meta]
    nov, _ = osr.novelty(e, p, bank, bank_labels, classes)
    others = [r for s in COLLECTIONS if s != a.source and (DATA / s / 'manifest.csv').exists() for r in items(s)][::3][:80]
    ood_nov = np.zeros(0)
    if others:
        zo, eo = infer(model, to_tensor(np.stack([load_image(r['path'], SIZE) for r in others])).numpy())
        ood_nov = osr.novelty(eo, torch.softmax(torch.as_tensor(zo), 1).numpy(), bank, bank_labels, classes)[0]
    split = np.array([r['split'] for r in recs])
    lab = np.array([r['label'] for r in recs])
    known = np.isin(lab, classes)
    v, t = split == 'val', split == 'test'
    pred = np.array(classes)[p.argmax(1)]
    vk = v & known
    # confidence cut that best separates right from wrong validation predictions
    th = dict(novelty=float(np.quantile(nov[vk], .95)) if vk.any() else float(np.quantile(nov[known], .9)),
              confidence=osr.best_threshold(p.max(1)[vk], pred[vk] == lab[vk], np.linspace(.2, .8, 13), 'balanced') if vk.any() else .5)
    dec = np.array([osr.decide_image(p[i], classes, nov[i], [], th)[0] for i in range(len(recs))])
    tk = t & known
    f1s = [osr.f1(pred[tk] == c, lab[tk] == c) for c in classes if (lab[tk] == c).any()]
    unknown = np.r_[nov[t & ~known], ood_nov]
    metrics = dict(
        test_images=int(t.sum()), test_accuracy=float((pred[tk] == lab[tk]).mean()) if tk.any() else None,
        test_macro_f1=float(np.mean(f1s)) if f1s else None,
        unknown_auroc=osr.auroc(unknown, nov[tk]), unknown_recall_at_5pct_fpr=osr.recall_at_fpr(unknown, nov[tk]),
        unknown_sources=dict(held_out_class=int((t & ~known).sum()), other_collections=len(ood_nov)),
        empty_rejection=float((dec[t & (lab == 'empty')] == osr.NOISE).mean()) if (t & (lab == 'empty')).any() else None,
        decision_rates_test={d: float((dec[t] == d).mean()) for d in osr.DECISIONS} if t.any() else None,
        val_accuracy=float((pred[v & known] == lab[v & known]).mean()) if (v & known).any() else None)

    name = f'image_{a.source}'
    cfg = dict(source=a.source, classes=classes, thresholds=th, holdout=sorted(holdout), size=SIZE, seed=a.seed, width=a.width, salt=salt)
    torch.save(dict(state=model.state_dict(), cfg=cfg), MODELS / f'{name}.pt')
    np.savez_compressed(MODELS / f'{name}-bank.npz', emb=bank.astype('float16'), files=[r['path'] for r in bank_meta],
                        labels=[r['label'] for r in bank_meta])
    write_csv(MODELS / f'{name}-split.csv', [dict(split=r['split'], group=r['group'], file=Path(r['path']).name, label=r['label'],
              boxes=len(r['boxes'])) for r in recs])
    save_json(MODELS / f'{name}.json', dict(
        model=name, initialization='random (no pretrained weights)', device=str(DEVICE), seed=a.seed,
        self_supervision='SimCLR-style NT-Xent on training images', seconds=round(time.time() - t_start),
        counts=dict(images=len(recs), train_examples=len(X), box_crops=len(X) - len(train),
                    by_split=dict(collections.Counter(split.tolist())), by_label=dict(collections.Counter(lab.tolist()))),
        grouping='observer' if a.source == 'inaturalist' else 'camera location', curves=dict(ssl=ssl_curve, supervised=sup_curve),
        thresholds=th, test=metrics, warning='Small image counts: treat as a pipeline check, not validated accuracy.'))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
