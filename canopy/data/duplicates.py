"""Find WGH recordings published twice under different site numbers (same audio, different file).

    python -m canopy.data.duplicates          # writes datasets/wgh-duplicates.csv

Candidates share the date and start time in their file name; a pair counts as a duplicate when the
log-mel spectrograms of their first 60 s correlate above 0.99 (re-encoding leaves tiny differences).
"""
import collections
import numpy as np

from canopy.common import DATA, FPS, cached_logmel, write_csv
from canopy.train.audio import local_wgh, split_fn


def stamp(name):
    p = name.split('_')
    return p[3], p[4].split('.')[0]


def find(files):
    by = collections.defaultdict(list)
    for f in files:
        by[stamp(f.name)].append(f)
    pairs = []
    for group in by.values():
        if len(group) < 2:
            continue
        specs = {f: cached_logmel(f)[:, :int(60 * FPS)] for f in group}
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                n = min(specs[a].shape[1], specs[b].shape[1])
                if n < int(FPS):
                    continue
                r = float(np.corrcoef(specs[a][:, :n].ravel(), specs[b][:, :n].ravel())[0, 1])
                if r > .99:
                    pairs.append((a.name, b.name, r))
    return pairs


def main():
    import torch
    from canopy.common import MODELS
    files = list(local_wgh()) + list(local_wgh('wgh-unlabelled'))
    sof = split_fn(torch.load(MODELS / 'audio_cnn.pt', map_location='cpu', weights_only=True)['cfg']['split'])
    pairs = find(files)
    rows = [dict(keep=a, duplicate=b, correlation=round(r, 6), split_keep=sof(a), split_duplicate=sof(b)) for a, b, r in pairs]
    write_csv(DATA / 'wgh-duplicates.csv', rows)
    cross = [r for r in rows if r['split_keep'] != r['split_duplicate']]
    print(f'{len(files)} recordings, {len(rows)} duplicate pairs, {len(cross)} pairs split across train/val/test:',
          collections.Counter((r['split_keep'], r['split_duplicate']) for r in cross).most_common())


if __name__ == '__main__':
    main()
