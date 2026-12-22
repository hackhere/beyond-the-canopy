"""Compare novelty scores on the VALIDATION split only (model selection; the test split stays untouched).

    python -m canopy.analysis.novelty_val
"""
import json
import numpy as np

from canopy.common import MODELS
from canopy.nets import infer
from canopy.train.audio import collect, stack
from canopy.analysis.predict import AudioModel
from canopy.analysis import openset as osr


def class_knn(emb, top, bank, bank_labels, classes, k=10):
    """Distance to the k nearest references *of the predicted class*."""
    out = np.empty(len(emb), 'float32')
    for j, c in enumerate(classes):
        m = top == j
        refs = bank[np.array([c in l.split('+') for l in bank_labels])]
        if m.any():
            out[m] = osr.knn(emb[m], refs, k)[0] if len(refs) else 1.
    return out


def main():
    am = AudioModel()
    hold = set(am.cfg['holdout'])
    recs, _ = collect()
    val = [r for r in recs if r['split'] == 'val' and r['src'] == 'wgh' and r['annotated']]
    is_hold = np.array([bool(hold & set(r['species'])) and not (set(r['species']) & set(am.classes)) for r in val])
    is_known = np.array([bool(set(r['species']) & set(am.classes)) and not (hold & set(r['species'])) for r in val])
    z, e = infer(am.model, stack(val).astype('float32'))
    p = 1 / (1 + np.exp(-z))[:, :len(am.classes)]
    top = p.argmax(1)
    labels = np.load(MODELS / 'audio_cnn-bank.npz')['labels'].tolist()
    scores = dict(global_knn=osr.knn(e, am.bank)[0], class_knn=class_knn(e, top, am.bank, labels, am.classes),
                  one_minus_max_p=1 - p.max(1))
    scores['class_knn_x_uncertainty'] = scores['class_knn'] * (1.5 - p.max(1))
    res = {k: osr.auroc(v[is_hold], v[is_known]) for k, v in scores.items()}
    res['n_val_heldout'], res['n_val_known'] = int(is_hold.sum()), int(is_known.sum())
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
