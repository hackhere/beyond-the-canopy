"""Class-agnostic animal detector from random weights (CenterNet-style centre heatmap + box size).

Finds every animal in a camera frame so multiple animals can be counted and each crop classified by the
per-collection image model. Uses the same camera splits as models/image_<src>-split.csv. Images of the held-out
species never enter training, so recall on them measures detection of unfamiliar animals. Caltech animal frames
with no box annotation are skipped (their box count is unknown); empty frames are kept as true negatives.

    python -m canopy.train.detector [--epochs 150]
"""
import argparse, collections, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from canopy.common import DATA, MODELS, readcsv, write_csv, save_json, complete, load_image
from canopy.nets import DEVICE, seed_all, normalise, train_loop, _block
from canopy.train.image import HOLDOUT, caltech_boxes

SIZE, STRIDE = 256, 4
G = SIZE // STRIDE


def records():
    """file rows with normalised [cx, cy, w, h] boxes, split and collection."""
    recs = []
    cb, csize = caltech_boxes()
    for src in ('caltech', 'swg'):
        split = {r['file']: r['split'] for r in readcsv(MODELS / f'image_{src}-split.csv')}
        for r in readcsv(DATA / src / 'manifest.csv'):
            p = DATA / src / r['file']
            name = Path(r['file']).name
            if not complete(p) or name not in split:
                continue
            if src == 'caltech':
                raw, (W, H) = cb.get(Path(name).stem, []), csize.get(Path(name).stem, (0, 0))
            else:
                raw, W, H = json.loads(r.get('boxes_xywh') or '[]'), float(r['width'] or 0), float(r['height'] or 0)
            if r['label'] != 'empty' and not raw:
                continue  # animal frame without boxes: count unknown, unusable for detection
            boxes = [[(x + w / 2) / W, (y + h / 2) / H, w / W, h / H] for x, y, w, h in raw] if W and H else []
            recs.append(dict(src=src, path=str(p), file=name, label=r['label'], split=split[name], boxes=boxes,
                             holdout=r['label'] in HOLDOUT[src]))
    return recs


class Detector(nn.Module):
    """4 down blocks (stride 16) and a 2-step upsampling path with skips back to stride 4."""

    def __init__(self, width=32):
        super().__init__()
        c = [width, width * 2, width * 4, width * 4]
        self.down = nn.ModuleList(_block(i, o) for i, o in zip([3] + c[:-1], c))
        conv = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.up3, self.up2 = conv(c[3] + c[2], c[2]), conv(c[2] + c[1], c[1])
        self.out = nn.Conv2d(c[1], 5, 1)   # heat, w, h, dx, dy
        nn.init.constant_(self.out.bias[:1], -2.19)  # prior p=0.1 for the heatmap (standard CenterNet start)

    def forward(self, x):
        f, x = [], normalise(x)
        for b in self.down:
            x = b(x)
            f.append(x)
        y = self.up3(torch.cat([F.interpolate(f[3], size=f[2].shape[2:]), f[2]], 1))
        y = self.up2(torch.cat([F.interpolate(y, size=f[1].shape[2:]), f[1]], 1))
        return self.out(y)


def augment(x, boxes):
    """Random crop/zoom + flip applied to images and boxes alike, then colour/grey/blur. boxes: list of (n,4) arrays."""
    b = len(x)
    s = np.random.uniform(.6, 1, b)
    c = np.stack([(np.random.rand(b) * 2 - 1) * (1 - s), (np.random.rand(b) * 2 - 1) * (1 - s)], 1)
    flip = np.where(np.random.rand(b) < .5, -1., 1.)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1] = torch.tensor(s * flip), torch.tensor(s)
    theta[:, :, 2] = torch.tensor(c)
    theta = theta.float().to(x.device)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False, padding_mode='zeros')
    out = []
    for i, bx in enumerate(boxes):
        if not len(bx):
            out.append(bx)
            continue
        bx = np.array(bx, dtype='float64')
        x0, x1 = (2 * (bx[:, 0] - bx[:, 2] / 2) - 1 - c[i, 0]) / (s[i] * flip[i]), (2 * (bx[:, 0] + bx[:, 2] / 2) - 1 - c[i, 0]) / (s[i] * flip[i])
        y0, y1 = (2 * (bx[:, 1] - bx[:, 3] / 2) - 1 - c[i, 1]) / s[i], (2 * (bx[:, 1] + bx[:, 3] / 2) - 1 - c[i, 1]) / s[i]
        x0, x1 = np.minimum(x0, x1), np.maximum(x0, x1)
        full = (x1 - x0) * (y1 - y0)
        x0, x1, y0, y1 = [(np.clip(v, -1, 1) + 1) / 2 for v in (x0, x1, y0, y1)]
        keep = (x1 - x0) * (y1 - y0) * 4 >= .3 * full   # keep a box if 30% of it stays in frame
        out.append(np.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], 1)[keep])
    x = x * torch.empty(b, 1, 1, 1, device=x.device).uniform_(.6, 1.4) + torch.empty(b, 1, 1, 1, device=x.device).uniform_(-.15, .15)
    grey = torch.rand(b, device=x.device) < .3   # camera traps switch to infrared at night
    x[grey] = x[grey].mean(1, keepdim=True).expand(-1, 3, -1, -1)
    blur = torch.rand(b, device=x.device) < .2
    if blur.any():
        x[blur] = F.avg_pool2d(x[blur], 5, 1, 2, count_include_pad=False)
    return x.clamp(0, 1), out


def targets(boxes):
    heat, reg, mask = np.zeros((len(boxes), G, G), 'float32'), np.zeros((len(boxes), 4, G, G), 'float32'), np.zeros((len(boxes), G, G), 'float32')
    yy, xx = np.mgrid[:G, :G]
    for i, bx in enumerate(boxes):
        for cx, cy, w, h in bx:
            gx, gy = min(cx * G, G - 1e-3), min(cy * G, G - 1e-3)
            ix, iy = int(gx), int(gy)
            sig = max(.8, min(w, h) * G / 6)
            heat[i] = np.maximum(heat[i], np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sig ** 2)))
            reg[i, :, iy, ix] = [w, h, gx - ix, gy - iy]
            mask[i, iy, ix] = 1
    return [torch.as_tensor(a).to(DEVICE) for a in (heat, reg, mask)]


def loss_fn(out, heat, reg, mask):
    p = torch.sigmoid(out[:, 0].float()).clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1).float()
    focal = -(pos * (1 - p) ** 2 * torch.log(p) + (1 - pos) * (1 - heat) ** 4 * p ** 2 * torch.log(1 - p)).sum()
    n = pos.sum().clamp(min=1)
    r = (F.l1_loss(out[:, 1:].float(), reg, reduction='none') * mask[:, None]).sum((0, 2, 3)) / n
    return focal / n + 5 * (r[0] + r[1]) + r[2] + r[3]


@torch.no_grad()
def detect(model, x, k=20):
    """-> per image list of (score, cx, cy, w, h), normalised."""
    model.eval()
    res = []
    for i in range(0, len(x), 32):
        o = model(x[i:i + 32].to(DEVICE)).float()
        h = torch.sigmoid(o[:, 0])
        peaks = h * (F.max_pool2d(h[:, None], 3, 1, 1)[:, 0] == h)
        sc, idx = peaks.flatten(1).topk(k)
        for j in range(len(o)):
            iy, ix = idx[j] // G, idx[j] % G
            w, hh, dx, dy = (o[j, c, iy, ix] for c in range(1, 5))
            w, hh = w.clamp(1 / G, 1), hh.clamp(1 / G, 1)  # size regression is unbounded; keep boxes valid
            res.append(list(zip(sc[j].tolist(), ((ix + dx) / G).tolist(), ((iy + dy) / G).tolist(), w.tolist(), hh.tolist())))
    return res


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)


def match(dets, gts, th):
    """Greedy IoU>=0.5 matching of detections scoring >= th. -> (tp flags in score order, scores, matched gts)."""
    flags, scores, used = [], [], set()
    for s, *bx in sorted(dets, reverse=True):
        if s < th:
            break
        best = max(((iou(bx, g), j) for j, g in enumerate(gts) if j not in used), default=(0, -1))
        hit = best[0] >= .5
        if hit:
            used.add(best[1])
        flags.append(hit)
        scores.append(s)
    return flags, scores, len(used)


def evaluate(dets, recs, th):
    allf, alls, n_gt = [], [], 0
    for d, r in zip(dets, recs):
        f, s, _ = match(d, r['boxes'], 0.)
        allf += f
        alls += s
        n_gt += len(r['boxes'])
    order = np.argsort(alls)[::-1]
    tp = np.cumsum(np.array(allf)[order]) if allf else np.zeros(0)
    prec, rec = tp / np.arange(1, len(tp) + 1), tp / max(1, n_gt)
    ap = float(sum((rec[i] - (rec[i - 1] if i else 0)) * prec[i:].max() for i in range(len(rec)))) if n_gt else None
    tp = fp = hit = 0
    counts_ok, empty_fp, n_empty = 0, 0, 0
    for d, r in zip(dets, recs):
        f, s, m = match(d, r['boxes'], th)
        tp, fp, hit = tp + sum(f), fp + len(f) - sum(f), hit + m
        counts_ok += len(f) == len(r['boxes'])
        if not r['boxes']:
            n_empty += 1
            empty_fp += len(f) > 0
    multi = [(d, r) for d, r in zip(dets, recs) if len(r['boxes']) > 1]
    return dict(images=len(recs), boxes=n_gt, ap50=ap, precision=tp / max(1, tp + fp) if tp + fp else None,
                recall=hit / n_gt if n_gt else None, count_exact=counts_ok / len(recs) if recs else None,
                empty_frames=n_empty, empty_with_false_box=empty_fp / n_empty if n_empty else None,
                multi_animal_images=len(multi),
                multi_animal_count_exact=(sum(len(match(d, r['boxes'], th)[0]) == len(r['boxes']) for d, r in multi) / len(multi)) if multi else None)


def best_threshold(dets, recs):
    best = (-1, .3)
    for th in np.arange(.05, .95, .025):
        tp = fp = n = 0
        for d, r in zip(dets, recs):
            f, _, _ = match(d, r['boxes'], th)
            tp, fp, n = tp + sum(f), fp + len(f) - sum(f), n + len(r['boxes'])
        f1 = 2 * tp / max(1, 2 * tp + fp + (n - tp))
        best = max(best, (f1, float(th)))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--name', default='detector')
    a = ap.parse_args()
    seed_all(a.seed)
    t0 = time.time()
    recs = records()
    tr = [r for r in recs if r['split'] == 'train' and not r['holdout']]
    va = [r for r in recs if r['split'] == 'val' and not r['holdout']]
    load = lambda rs: torch.as_tensor(np.stack([load_image(r['path'], SIZE) for r in rs])).permute(0, 3, 1, 2).float() / 255
    X = load(recs)
    pos = {id(r): i for i, r in enumerate(recs)}
    idx_tr = torch.tensor([pos[id(r)] for r in tr])
    print(f'{len(recs)} frames; train {len(tr)} ({sum(len(r["boxes"]) for r in tr)} boxes), val {len(va)}', flush=True)
    model = Detector(a.width).to(DEVICE)

    def batch(_):
        sel = idx_tr[torch.randint(len(idx_tr), (a.batch,))]
        x, bx = augment(X[sel].to(DEVICE), [recs[i]['boxes'] for i in sel.tolist()])
        return loss_fn(model(x), *targets(bx))

    curve = train_loop(model, len(tr), batch, a.epochs, a.steps or max(10, len(tr) // a.batch), lr=2e-3,
                       log=lambda ep, l: print(f'epoch {ep + 1} loss {l:.4f}', flush=True) if (ep + 1) % 10 == 0 else None)
    dets = detect(model, X)
    by = lambda f: ([dets[pos[id(r)]] for r in recs if f(r)], [r for r in recs if f(r)])
    th = best_threshold(*by(lambda r: r['split'] == 'val' and not r['holdout']))
    test = {}
    for src in ('caltech', 'swg', 'all'):
        ok = lambda r: src in ('all', r['src'])
        test[src] = dict(known=evaluate(*by(lambda r: ok(r) and r['split'] == 'test' and not r['holdout']), th),
                         heldout_species=evaluate(*by(lambda r: ok(r) and r['split'] == 'test' and r['holdout']), th))
    test['heldout_species_all_splits'] = evaluate(*by(lambda r: r['holdout']), th)
    val = evaluate(*by(lambda r: r['split'] == 'val' and not r['holdout']), th)  # for model selection only

    MODELS.mkdir(exist_ok=True)
    cfg = dict(size=SIZE, stride=STRIDE, width=a.width, threshold=th, seed=a.seed, holdout=HOLDOUT)
    torch.save(dict(state=model.state_dict(), cfg=cfg), MODELS / f'{a.name}.pt')
    write_csv(MODELS / f'{a.name}-split.csv', [dict(split=r['split'], src=r['src'], file=r['file'], label=r['label'],
              boxes=len(r['boxes']), role='train' if r in tr else 'val' if r in va else 'eval') for r in recs])
    report = dict(model=a.name, initialization='random (no pretrained weights)', device=str(DEVICE), seed=a.seed,
                  seconds=round(time.time() - t0), threshold_from='validation F1 at IoU 0.5', threshold=th,
                  counts=dict(frames=len(recs), train=len(tr), val=len(va), by_split=dict(collections.Counter(r['split'] for r in recs))),
                  curve=curve, val=val, test=test)
    save_json(MODELS / f'{a.name}.json', report)
    print(json.dumps(test, indent=1))


if __name__ == '__main__':
    main()
