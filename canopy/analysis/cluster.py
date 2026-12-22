"""Group unfamiliar / ambiguous observations into recurring patterns (HDBSCAN on our own embeddings)."""
import collections
import numpy as np
from sklearn.cluster import HDBSCAN


def cluster(emb, min_size=5, min_samples=5):
    if len(emb) < min_size * 2:
        return np.full(len(emb), -1)
    # Density estimates degrade in 128-d: project to 16 PCs first. 'leaf' keeps fine recurring groups
    # instead of one blob; min size grows with the candidate count.
    x = emb - emb.mean(0)
    x = x @ np.linalg.svd(x[::max(1, len(x) // 5000)], full_matrices=False)[2][:16].T
    return HDBSCAN(min_cluster_size=max(min_size, len(x) // 400), min_samples=min_samples,
                   cluster_selection_method='leaf').fit_predict(x)


def summarise(labels, rows):
    """rows: dicts with file, time, novelty, p_noise, p_bio, snr_db and optional truth. One summary per cluster."""
    out = []
    for c in sorted(set(labels) - {-1}):
        m = [r for r, l in zip(rows, labels) if l == c]
        files = {r['file'] for r in m}
        span = max(r['time'] for r in m) - min(r['time'] for r in m)
        noise = float(np.mean([r['p_noise'] for r in m]))
        bio = float(np.mean([r['p_bio'] for r in m]))
        snr = float(np.mean([r['snr_db'] for r in m]))
        artefact = []
        # 'noise' means noise is present (calls are trained over noise), so only weak biophony makes it an artefact.
        if bio < .5 and noise > bio:
            artefact.append('mostly noise')
        if snr < 4:
            artefact.append('barely louder than the background')
        if len(files) == 1 and span < 10:
            artefact.append('one short burst in a single recording')
        truth = collections.Counter(r['truth'] for r in m if r.get('truth'))
        top, n = truth.most_common(1)[0] if truth else ('', 0)
        out.append(dict(cluster=int(c), size=len(m), recordings=len(files), mean_novelty=float(np.mean([r['novelty'] for r in m])),
                        mean_noise=noise, mean_biophony=bio, mean_snr_db=snr,
                        likely_artefact=bool(artefact), artefact_reasons='; '.join(artefact),
                        truth_majority=top, truth_purity=n / sum(truth.values()) if truth else None,
                        truth_labelled=sum(truth.values())))
    return out


def summarise_images(labels, rows, collection):
    """rows: image event dicts (file, camera, novelty, top, truth, quality_flags, p_empty). One summary per visual group."""
    out = []
    for c in sorted(set(labels) - {-1}):
        m = [r for r, l in zip(rows, labels) if l == c]
        cams = {r.get('camera') for r in m if r.get('camera')}
        guess = collections.Counter(r['top'] for r in m).most_common(1)[0]
        poor = np.mean([bool(r['quality_flags']) for r in m])
        empty = float(np.mean([r.get('p_empty') or 0 for r in m]))
        notes = []
        if poor > .5:
            notes.append('mostly poor-quality photos')
        if empty > .4:
            notes.append('may be empty frames')
        truth = collections.Counter(r['truth'] for r in m if r.get('truth'))
        top, n = truth.most_common(1)[0] if truth else ('', 0)
        out.append(dict(collection=collection, cluster=int(c), size=len(m), cameras=len(cams),
                        mean_novelty=float(np.mean([r['novelty'] for r in m])), closest_known=guess[0],
                        closest_share=guess[1] / len(m), likely_artefact=bool(notes), artefact_reasons='; '.join(notes),
                        files='|'.join(r['file'] for r in sorted(m, key=lambda r: -r['novelty'])[:12]),
                        truth_majority=top, truth_purity=n / sum(truth.values()) if truth else None))
    return out
