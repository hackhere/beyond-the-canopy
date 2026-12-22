"""Re-tune the audio 'is this an animal?' cut-off on the VALIDATION split, then score the test split once.

    python -m canopy.analysis.recalibrate            # writes models/audio_cnn-openset.json and .md
    python -m canopy.analysis.recalibrate --name audio_cnn_v3 --test-split audio_cnn_v3

Why: on validation, real background noise (ESC-50) scores below 0.006 on the animal-sound head, but the
original cut-off was 0.2, so about half of the calls from species the model never learned were thrown away
as noise before the unfamiliar check could see them. No weights change; only this cut-off moves.

Rule (fixed before looking at test): the lowest cut-off from the grid that keeps validation noise rejection
>= 95% and validation known-call false alarms (known call -> 'potentially unfamiliar') < 10%.
"""
import argparse, collections, json
import numpy as np

from canopy.common import DATA, MODELS, ANIMAL_CATS, readcsv, save_json, cached_logmel, windows, crop, audio_quality
from canopy.nets import infer
from canopy.train.audio import collect, stack, annotations
from canopy.analysis import openset as osr
from canopy.analysis.predict import AudioModel
from canopy.analysis.compare_audio import window_truth, score, metrics

GRID = [.2, .1, .05, .03, .02, .01]
MIN_NOISE_REJECTION, MAX_KNOWN_FALSE_ALARM = .95, .10


def val_table(am):
    hold, known = set(am.cfg['holdout']), set(am.classes)
    recs, _ = collect(split_info=am.cfg['split'])
    val = [r for r in recs if r['split'] == 'val']
    X = stack(val).astype('float32')
    z, e = infer(am.model, X)
    p = 1 / (1 + np.exp(-z))
    nov, _ = osr.novelty(e, p[:, :len(am.classes)], am.bank, am.labels, am.classes)
    silent = ['near-silent' in audio_quality(x[0])['flags'] for x in X]
    group = []
    for r in val:
        sp = set(r['species'])
        group.append('noise' if r['src'] == 'esc' and r['category'] not in ANIMAL_CATS else 'esc animal' if r['src'] == 'esc'
                     else 'mixed' if sp & hold and sp & known else 'held-out' if sp & hold else 'known' if sp & known
                     else 'other species' if sp else 'unannotated')
    g = np.array(group)
    rows = []
    for bio in GRID:
        th = dict(am.th, bio=bio, bio_low=min(bio, am.th['bio_low']))
        dec = np.array([osr.decide_audio(p[i], am.classes, nov[i], ['near-silent'] if silent[i] else [], th)[0] for i in range(len(p))])
        r = lambda m, d: float((dec[m] == d).mean()) if m.any() else None
        rows.append(dict(bio=bio, heldout_flagged=r(g == 'held-out', osr.UNFAMILIAR), heldout_called_noise=r(g == 'held-out', osr.NOISE),
                         known_correct=r(g == 'known', osr.KNOWN), known_false_alarm=r(g == 'known', osr.UNFAMILIAR),
                         noise_rejection=r(g == 'noise', osr.NOISE), other_species_flagged=r(g == 'other species', osr.UNFAMILIAR),
                         unannotated_flagged=r(g == 'unannotated', osr.UNFAMILIAR)))
    return rows, dict(collections.Counter(group)), len({r['file'] for r in val})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='audio_cnn')
    ap.add_argument('--test-split', default='audio_cnn_v2', help='models/<this>-split.csv lists the test recordings')
    a = ap.parse_args()
    base = AudioModel(a.name, recalibrated=False)
    table, counts, n_files = val_table(base)
    ok = [r for r in table if r['noise_rejection'] >= MIN_NOISE_REJECTION and r['known_false_alarm'] < MAX_KNOWN_FALSE_ALARM]
    # no grid value meets the rule -> keep the model's own cut-off (never loosen it on a failed rule)
    th = dict(bio=min(ok, key=lambda r: r['bio'])['bio'], bio_low=min(min(ok, key=lambda r: r['bio'])['bio'], base.th['bio_low'])) if ok \
        else dict(bio=base.th['bio'], bio_low=base.th['bio_low'])
    out = MODELS / f'{base.name}-openset.json'
    report = dict(model=base.version, rule=f'lowest cut-off with validation noise rejection >= {MIN_NOISE_REJECTION:.0%} '
                  f'and known false alarms < {MAX_KNOWN_FALSE_ALARM:.0%}' + ('' if ok else ' (no cut-off met it; kept the current one)'), thresholds=th, previous=dict(bio=base.th['bio'], bio_low=base.th['bio_low']),
                  validation=dict(recordings=n_files, windows=counts, sweep=table))
    save_json(out, report)  # thresholds first, so the test scoring below uses them

    # ---- test split, scored once with both settings (same windows as the expanded compare_audio set B)
    new = AudioModel(a.name)
    hold, known = set(base.cfg['holdout']), set(base.classes)
    test = sorted({r['file'] for r in readcsv(MODELS / f'{a.test_split}-split.csv') if r['src'] == 'wgh' and r['split'] == 'test'})
    dup = DATA / 'wgh-duplicates.csv'
    copies = {r['duplicate'] for r in readcsv(dup)} if dup.exists() else set()   # second copies of the same audio
    test = [f for f in test if (DATA / 'wgh/media' / f).exists() and f not in copies]
    assert not {f for f, _, _ in base.ref} & set(test), 'reference bank contains test recordings'
    rows = window_truth(test, annotations(), hold, known)
    for r in readcsv(DATA / 'esc50/esc50.csv'):
        if r['fold'] == '5':
            spec = cached_logmel(DATA / 'esc50/audio' / r['filename'])
            rows += [dict(file=r['filename'], start=s, species=set(), group='noise' if r['category'] not in ANIMAL_CATS else 'ESC animal')
                     for s in windows(spec.shape[1]) if 'near-silent' not in audio_quality(crop(spec, s))['flags']]
    src = lambda f: DATA / ('esc50/audio' if f.endswith('.wav') else 'wgh/media') / f
    report['test'] = {k: metrics(rows, score(m, rows, src), m, base.classes) for k, m in (('before', base), ('after', new))}
    report['test']['recordings'] = len(test)
    save_json(out, report)
    out.with_suffix('.md').write_text(markdown(report), encoding='utf8')
    print(markdown(report))


def markdown(rep):
    f = lambda v: '-' if v is None else f'{v:.3f}'
    lines = ['# Audio open-set recalibration', '', f"Model {rep['model']}. Rule: {rep['rule']}.",
             f"Animal-sound cut-off {rep['previous']['bio']} -> {rep['thresholds']['bio']}.", '',
             f"## Validation sweep ({rep['validation']['recordings']} recordings)", '',
             '| cut-off | held-out flagged | held-out called noise | known correct | known false alarm | noise rejected | other species flagged | unannotated flagged |',
             '|---|---|---|---|---|---|---|---|']
    lines += [f"| {r['bio']} | {f(r['heldout_flagged'])} | {f(r['heldout_called_noise'])} | {f(r['known_correct'])} | {f(r['known_false_alarm'])} | "
              f"{f(r['noise_rejection'])} | {f(r['other_species_flagged'])} | {f(r['unannotated_flagged'])} |" for r in rep['validation']['sweep']]
    if 'test' in rep:
        b, a = rep['test']['before'], rep['test']['after']
        keys = [('known species F1 (average)', 'known_macro_f1'), ('noise rejected', 'noise_rejection'),
                ('held-out species flagged unfamiliar', 'heldout_flagged_unfamiliar'), ('held-out not forced into a known name', 'heldout_not_forced_known'),
                ('known calls wrongly flagged unfamiliar', 'known_false_alarm_unfamiliar'), ('known calls wrongly called noise', 'known_wrongly_noise')]
        lines += ['', f"## Test ({rep['test']['recordings']} recordings + ESC-50 fold 5), scored once", '', '| measure | before | after |', '|---|---|---|']
        lines += [f'| {k} | {f(b[m])} | {f(a[m])} |' for k, m in keys]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
