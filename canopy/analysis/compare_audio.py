"""Compare two audio checkpoints on identical held-out windows.

    python -m canopy.analysis.compare_audio --old audio_cnn --new audio_cnn_v2

Set A = exactly the old model's test windows (27 WGH recordings + the ESC fold-5 windows it saw).
Set B = every WGH test recording of the pinned split in the new model's frozen manifest + all of ESC fold 5.
Window truth uses the old model's class list, so 'known' means the same thing for both models:
  known      annotated, no held-out species, >= 1 old-model class
  held-out   a held-out species and no old-model class (pure unfamiliar)
  mixed      a held-out species together with an old-model class (reported apart)
  noise      ESC fold 5, non-animal categories
Macro-F1 is over the classes both models share. Writes models/<new>-compare.json and .md only.
"""
import argparse, collections, json
import numpy as np

from canopy.common import DATA, MODELS, FPS, ANIMAL_CATS, readcsv, save_json, cached_logmel, windows, crop, audio_quality
from canopy.analysis import openset as osr
from canopy.analysis.predict import AudioModel
from canopy.train.audio import annotations


def window_truth(files, ann, hold, known):
    rows = []
    for f in files:
        n = cached_logmel(DATA / 'wgh/media' / f).shape[1]
        for s in windows(n):
            t0 = s / FPS
            sp = {c for a, b, c in ann[f] if min(t0 + 2, b) - max(t0, a) >= .1}
            h, k = bool(sp & hold), bool(sp & known)
            group = 'mixed' if h and k else 'held-out' if h else 'known' if k else 'other annotated' if sp else 'unannotated'
            rows.append(dict(file=f, start=s, species=sp, group=group))
    return rows


def score(model, rows, src):
    """Decisions and per-class scores for each window, in row order."""
    out, by_file = [], collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_file[r['file']].append(i)
    res = [None] * len(rows)
    for f, idx in by_file.items():
        got, _ = model.analyse_spec(cached_logmel(src(f)))
        by_start = {round(g['time'] * FPS): g for g in got}
        for i in idx:
            res[i] = by_start[rows[i]['start']]
    return res


def metrics(rows, res, model, shared):
    g = np.array([r['group'] for r in rows])
    dec = np.array([x['decision'] for x in res])
    rate = lambda m, d: None if not m.any() else float((dec[m] == d).mean())
    ann_ok = np.isin(g, ['known', 'other annotated'])
    f1 = {}
    for c in shared:
        y = np.array([c in r['species'] for r in rows])[ann_ok]
        p = np.array([x[f'p_{c}'] for x in res])[ann_ok]
        f1[c] = osr.f1(p >= model.th['class'][model.classes.index(c)], y) if y.any() else None
    nov = np.array([x['novelty'] for x in res])
    return dict(
        windows={str(k): int(v) for k, v in collections.Counter(g).items()},
        recordings=len({r['file'] for r in rows if not r['file'].endswith('.wav')}),
        known_macro_f1=float(np.mean([v for v in f1.values() if v is not None])) if any(v is not None for v in f1.values()) else None,
        per_class_f1=f1,
        noise_rejection=rate(g == 'noise', osr.NOISE),
        heldout_flagged_unfamiliar=rate(g == 'held-out', osr.UNFAMILIAR),
        heldout_flagged_unfamiliar_old_definition=rate(np.isin(g, ['held-out', 'mixed']), osr.UNFAMILIAR),
        heldout_not_forced_known=None if not (g == 'held-out').any() else 1 - rate(g == 'held-out', osr.KNOWN),
        mixed_decisions={d: rate(g == 'mixed', d) for d in osr.DECISIONS},
        known_false_alarm_unfamiliar=rate(g == 'known', osr.UNFAMILIAR),
        known_wrongly_noise=rate(g == 'known', osr.NOISE),
        unknown_auroc=osr.auroc(nov[g == 'held-out'], nov[g == 'known']) if (g == 'held-out').any() else None,
        decisions_by_group={k: {d: rate(g == k, d) for d in osr.DECISIONS} for k in sorted(set(g))})


def boot_delta(rows, res_a, res_b, ma, mb, shared, n=200, seed=0):
    """Recording-level paired bootstrap of the macro-F1 difference (new - old) on WGH windows."""
    files = sorted({r['file'] for r in rows if not r['file'].endswith('.wav')})
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r['file']].append(i)
    rng, d = np.random.default_rng(seed), []
    for _ in range(n):
        idx = [i for f in rng.choice(files, len(files)) for i in by[f]]
        sub = [rows[i] for i in idx]
        a = metrics(sub, [res_a[i] for i in idx], ma, shared)['known_macro_f1']
        b = metrics(sub, [res_b[i] for i in idx], mb, shared)['known_macro_f1']
        if a is not None and b is not None:
            d.append(b - a)
    return dict(mean=float(np.mean(d)), ci95=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                p_new_worse=float(np.mean(np.array(d) < 0)), resamples=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', default='audio_cnn')
    ap.add_argument('--new', default='audio_cnn_v2')
    a = ap.parse_args()
    mo, mn = AudioModel(a.old), AudioModel(a.new)
    assert mo.cfg['split'] == mn.cfg['split'], 'checkpoints use different splits; comparison would not be paired'
    hold, known = set(mo.cfg['holdout']), set(mo.classes)
    shared = [c for c in mo.classes if c in mn.classes]
    old_rows = readcsv(MODELS / f'{a.old}-split.csv')
    old_test = sorted({r['file'] for r in old_rows if r['src'] == 'wgh' and r['split'] == 'test'})
    old_esc = {(r['file'], round(float(r['start_sec']) * FPS)) for r in old_rows if r['src'] == 'esc' and r['split'] == 'test'}
    new_test = sorted({r['file'] for r in readcsv(MODELS / f'{a.new}-split.csv') if r['src'] == 'wgh' and r['split'] == 'test'})
    assert set(old_test) <= set(new_test), 'old test recordings changed split'
    for name, m in (('old', mo), ('new', mn)):  # no test file may sit in the reference bank
        assert not {f for f, _, _ in m.ref} & set(new_test), f'{name} model bank contains test recordings'

    ann = annotations()
    rows = window_truth(new_test, ann, hold, known)
    esc = []
    for r in readcsv(DATA / 'esc50/esc50.csv'):
        if r['fold'] != '5':
            continue
        spec = cached_logmel(DATA / 'esc50/audio' / r['filename'])
        for s in windows(spec.shape[1]):
            if 'near-silent' not in audio_quality(crop(spec, s))['flags']:
                esc.append(dict(file=r['filename'], start=s, species=set(),
                                group='noise' if r['category'] not in ANIMAL_CATS else 'ESC animal'))
    src = lambda f: DATA / ('esc50/audio' if f.endswith('.wav') else 'wgh/media') / f
    allrows = rows + esc
    res = {k: score(m, allrows, src) for k, m in (('old', mo), ('new', mn))}

    in_a = [i for i, r in enumerate(allrows) if r['file'] in set(old_test) or (r['file'], r['start']) in old_esc]
    sets = {'A: original 27 test recordings': in_a, f'B: expanded {len(new_test)} test recordings': list(range(len(allrows)))}
    report = dict(old=a.old, new=a.new, split=mo.cfg['split'], shared_classes=shared, old_classes=mo.classes,
                  new_classes=mn.classes, holdout=sorted(hold), versions=dict(old=mo.version, new=mn.version), sets={})
    for label, idx in sets.items():
        sub = [allrows[i] for i in idx]
        report['sets'][label] = {k: metrics(sub, [res[k][i] for i in idx], m, shared) for k, m in (('old', mo), ('new', mn))}
        report['sets'][label]['macro_f1_delta_bootstrap'] = boot_delta(sub, [res['old'][i] for i in idx],
                                                                       [res['new'][i] for i in idx], mo, mn, shared)
    if a.new == a.old:  # self-check run: print only
        return print(markdown(report))
    save_json(MODELS / f'{a.new}-compare.json', report)
    (MODELS / f'{a.new}-compare.md').write_text(markdown(report))
    print(markdown(report))


def markdown(rep):
    keys = [('known macro-F1 (shared classes)', 'known_macro_f1'), ('noise rejection', 'noise_rejection'),
            ('held-out flagged potentially unfamiliar', 'heldout_flagged_unfamiliar'),
            ('  same, old definition (held-out + mixed)', 'heldout_flagged_unfamiliar_old_definition'),
            ('held-out not forced into known', 'heldout_not_forced_known'),
            ('known calls flagged unfamiliar (false alarm)', 'known_false_alarm_unfamiliar'),
            ('known calls rejected as noise', 'known_wrongly_noise'), ('unknown AUROC (held-out vs known)', 'unknown_auroc')]
    fmt = lambda v: '-' if v is None else f'{v:.3f}'
    out = [f"# {rep['new']} vs {rep['old']}", '', f"Split {rep['split']} (pinned). Shared classes: {', '.join(rep['shared_classes'])}. "
           f"Held-out species: {', '.join(rep['holdout'])}.", '']
    for label, s in rep['sets'].items():
        o, n = s['old'], s['new']
        out += [f'## {label}', '', f"Recordings {o['recordings']}; windows by truth group: {o['windows']}", '',
                '| metric | old | new |', '|---|---|---|']
        out += [f'| {k} | {fmt(o[m])} | {fmt(n[m])} |' for k, m in keys]
        b = s['macro_f1_delta_bootstrap']
        out += ['', f"Macro-F1 change new - old: {b['mean']:+.3f} (95% recording bootstrap {b['ci95'][0]:+.3f} to {b['ci95'][1]:+.3f}; "
                f"new worse in {b['p_new_worse']:.0%} of resamples).", '',
                '| class | old F1 | new F1 |', '|---|---|---|']
        out += [f"| {c} | {fmt(o['per_class_f1'][c])} | {fmt(n['per_class_f1'][c])} |" for c in rep['shared_classes']]
        out += ['', 'Mixed known + held-out windows: ' + '; '.join(
            f"{d} old {fmt(o['mixed_decisions'][d])} / new {fmt(n['mixed_decisions'][d])}" for d in o['mixed_decisions']), '']
    return '\n'.join(out)


if __name__ == '__main__':
    main()
