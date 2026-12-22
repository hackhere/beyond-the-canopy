"""Open-set decisions: known / potentially unfamiliar / noise / ambiguous, with reasons.

Novelty is the mean cosine distance to the k nearest *training* embeddings of known classes.
All thresholds are calibrated on the validation split only, never on test."""
import numpy as np
import torch

from canopy.nets import DEVICE

KNOWN, UNFAMILIAR, NOISE, AMBIGUOUS = 'known', 'potentially unfamiliar', 'noise / false detection', 'ambiguous'
DECISIONS = [KNOWN, UNFAMILIAR, NOISE, AMBIGUOUS]


@torch.no_grad()
def knn(emb, bank, k=10, chunk=4096):
    """Returns novelty (1 - mean top-k cosine similarity) and the k nearest bank indices."""
    if len(emb) == 0:
        return np.zeros(0, 'float32'), np.zeros((0, k), int)
    b = torch.as_tensor(bank, device=DEVICE)
    k = min(k, len(bank))
    nov, idx = [], []
    for i in range(0, len(emb), chunk):
        s = torch.as_tensor(emb[i:i + chunk], device=DEVICE) @ b.T
        v, j = s.topk(k, dim=1)
        nov.append((1 - v.mean(1)).cpu())
        idx.append(j.cpu())
    return torch.cat(nov).numpy(), torch.cat(idx).numpy()


def novelty(emb, probs, bank, bank_labels, classes, k=10):
    """Distance to the k nearest training references *of the predicted class*, scaled by classifier
    uncertainty (1.5 - max p). Chosen on validation AUROC (canopy/analysis/novelty_val.py).
    Returns novelty and the global nearest-reference indices used in explanations."""
    top = probs.argmax(1)
    out = np.ones(len(emb), 'float32')
    member = np.array([[c in str(l).split('+') for c in classes] for l in bank_labels])
    for j in range(len(classes)):
        m = top == j
        if m.any() and member[:, j].any():
            out[m] = knn(emb[m], bank[member[:, j]], k)[0]
    _, idx = knn(emb, bank, k)
    return out * (1.5 - probs.max(1)), idx


def best_threshold(scores, labels, grid=np.linspace(.05, .95, 19), metric='f1'):
    labels = labels.astype(bool)
    if labels.sum() == 0 or (~labels).sum() == 0 and metric == 'balanced':
        return .5
    best, best_t = -1, .5
    for t in grid:
        pred = scores >= t
        if metric == 'f1':
            v = f1(pred, labels)
        else:
            v = (pred[labels].mean() + (~pred[~labels]).mean()) / 2
        if v > best:
            best, best_t = v, float(t)
    return best_t


def f1(pred, y):
    tp = (pred & y).sum()
    return float(2 * tp / max(1, pred.sum() + y.sum()))


def auroc(score_pos, score_neg):
    """Probability that a positive scores above a negative (ties count half)."""
    if len(score_pos) == 0 or len(score_neg) == 0:
        return None
    s = np.r_[score_pos, score_neg]
    r = s.argsort().argsort().astype(float)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r)
    r = (sums / cnt)[inv] + 1
    n1, n0 = len(score_pos), len(score_neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(score, y):
    y = y.astype(bool)
    if y.sum() == 0:
        return None
    order = np.argsort(-score)
    hits = y[order]
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].mean())


def recall_at_fpr(score_pos, score_neg, fpr=.05):
    if len(score_pos) == 0 or len(score_neg) == 0:
        return None
    t = np.quantile(score_neg, 1 - fpr)
    return float((score_pos > t).mean())


# ---------------------------------------------------------------- decisions
def decide_audio(p, classes, nov, flags, th):
    """p: sigmoid scores for classes + ['noise', 'biophony']. Returns decision, labels, plain-language reason."""
    k = len(classes)
    sp, p_noise, p_bio = p[:k], p[k], p[k + 1]
    present = [classes[i] for i in np.flatnonzero(sp >= np.array(th['class']))]
    top = int(sp.argmax())
    nov_txt = f'unfamiliarity {nov:.2f} (limit {th["novelty"]:.2f})'
    if 'near-silent' in flags:
        return NOISE, [], 'almost silent: nothing to hear'
    if present:
        names = ' + '.join(present)
        if nov <= th['novelty']:
            extra = ' (more than one bird calling at once)' if len(present) > 1 else ''
            return KNOWN, present, f'sounds like {names}{extra} and is close to known examples; {nov_txt}'
        return AMBIGUOUS, present, f'the model suggests {names}, but the sound is unlike its known examples; {nov_txt}'
    if p_bio >= th['bio']:
        if nov > th['novelty']:
            return UNFAMILIAR, [], (f'an animal sound (animal-sound score {p_bio:.2f}) unlike every species the model knows; '
                                    f'closest known: {classes[top]} {sp[top]:.2f}; {nov_txt}')
        return AMBIGUOUS, [], f'an animal sound close to known examples, but no species is a clear match (closest {classes[top]} {sp[top]:.2f})'
    if p_noise >= th['noise']:
        return NOISE, [], f'background noise such as rain, wind or traffic (noise score {p_noise:.2f}, animal-sound score {p_bio:.2f})'
    if p_bio < th['bio_low']:
        return NOISE, [], f'no animal sound found (animal-sound score {p_bio:.2f}, needs {th["bio_low"]:.2f})'
    return AMBIGUOUS, [], f'weak evidence: animal-sound score {p_bio:.2f}, noise {p_noise:.2f}, closest species {classes[top]} {sp[top]:.2f}'


def decide_image(p, classes, nov, flags, th):
    top = int(p.argmax())
    name, conf = classes[top], float(p[top])
    nov_txt = f'unfamiliarity {nov:.2f} (limit {th["novelty"]:.2f})'
    p_empty = float(p[classes.index('empty')]) if 'empty' in classes else 0.
    if name == 'empty' and conf >= th['confidence']:
        return NOISE, [], f'empty frame or false trigger ({conf:.0%} sure)'
    severe = {'blurred', 'dark'} <= set(flags)
    if conf >= th['confidence'] and nov <= th['novelty'] and not severe:
        return KNOWN, [name], f'looks like {name} ({conf:.0%} sure) and is close to known photos; {nov_txt}'
    if nov > th['novelty'] and p_empty < .5 and not severe:
        return UNFAMILIAR, [], f'an animal that looks unlike the known photos; closest known: {name} ({conf:.0%}); {nov_txt}'
    why = 'poor photo: ' + ', '.join(flags) if severe else f'not sure: best guess {name} ({conf:.0%})'
    return AMBIGUOUS, [], f'{why}; {nov_txt}'
