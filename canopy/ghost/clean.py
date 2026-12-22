"""Clean the Ghost Population tables (datasets/ghost/*.csv) and log every fix.

    python -m canopy.ghost.clean        # prints the log and writes outputs/ghost/cleaning.json (cleaning runs in memory)

Fixes, all counted in the log:
  ids and labels    stray spaces and case (' site-004 ' -> 'SITE-004', 'w3' -> 'W3', 'true' -> 1)
  duplicates        exact duplicate rows after normalising (surveys, detector outputs, habitat)
  placeholders      -0.25 and 1.27 in 0-1 indices, scores outside 0-1, negative minutes or counts -> missing
  impossible        active minutes above the scheduled minutes -> missing (cannot be trusted either way)
  formats           scores written as percentages ('7.16%' -> 0.0716)
  derived           a missing detection flag is filled from the event count when that is known
  dead surveys      0 active minutes: kept, but carries no evidence (not an absence)
  habitat gaps      missing site-wave rows or values: nearest wave of the same site, else the region-wave median
"""
import json
import numpy as np
import pandas as pd

from canopy.common import DATA, OUTPUTS, save_json

SRC = DATA / 'ghost'
OUT = OUTPUTS / 'ghost'
WAVES = ['W0', 'W1', 'W2', 'W3']
SENTINELS = (-0.25, 1.27)


def _strip(df):
    return df.apply(lambda c: c.str.strip() if c.dtype == object or str(c.dtype).startswith('str') else c)


def _unit(v, log, name):
    """0-1 index: placeholders and out-of-range values become missing."""
    x = pd.to_numeric(v, errors='coerce')
    bad = x.isin(SENTINELS) | (x < 0) | (x > 1)
    log[f'{name}: invalid values set missing'] = int(bad.sum())
    return x.mask(bad)


def load():
    log = {}
    sites = _strip(pd.read_csv(SRC / 'sites.csv', dtype=str))
    sites['site_id'] = sites.site_id.str.upper()
    sites['region'] = sites.region.str.upper()
    for c in ['elevation_m', 'initial_canopy', 'initial_isolation', 'audit_cost']:
        sites[c] = pd.to_numeric(sites[c])
    species = _strip(pd.read_csv(SRC / 'species.csv', dtype=str))
    species['species_id'] = species.species_id.str.upper()
    for c in ['audio_suitability', 'camera_suitability', 'conservation_weight']:
        species[c] = pd.to_numeric(species[c])

    # ---- surveys
    sv = _strip(pd.read_csv(SRC / 'surveys.csv', dtype=str))
    n = len(sv)
    for c, f in [('survey_id', str.upper), ('site_id', str.upper), ('wave', str.upper), ('modality', str.lower),
                 ('firmware', str.upper), ('time_of_day', str.lower)]:
        before = sv[c].copy()
        sv[c] = sv[c].map(f)
        log[f'surveys.{c}: spacing/case fixed'] = int((before != sv[c]).sum() + 0)
    sv = sv.drop_duplicates()
    log['surveys: exact duplicates removed'] = n - len(sv)
    assert not sv.survey_id.duplicated().any(), 'conflicting duplicate survey ids'
    sv['replicate'] = pd.to_numeric(sv.replicate).astype(int)
    sv['scheduled_minutes'] = pd.to_numeric(sv.scheduled_minutes)
    am = pd.to_numeric(sv.active_minutes, errors='coerce')
    log['surveys.active_minutes: missing'] = int(am.isna().sum())
    neg, over = am < 0, am > sv.scheduled_minutes
    log['surveys.active_minutes: negative set missing'] = int(neg.sum())
    log['surveys.active_minutes: above scheduled set missing'] = int(over.sum())
    sv['active_minutes'] = am.mask(neg | over)
    for c in ['noise_index', 'obstruction_index', 'rain_index']:
        sv[c] = _unit(sv[c], log, f'surveys.{c}')
    unknown = ~sv.site_id.isin(sites.site_id)
    assert not unknown.any(), f'surveys at unknown sites: {sorted(sv.site_id[unknown].unique())[:5]}'
    assert sv.wave.isin(WAVES).all() and sv.modality.isin(['audio', 'camera']).all()
    log['surveys: dead (0 active minutes), no evidence'] = int((sv.active_minutes == 0).sum())

    # ---- detector outputs
    d = _strip(pd.read_csv(SRC / 'detector_outputs.csv', dtype=str))
    n = len(d)
    d['survey_id'] = d.survey_id.str.upper()
    d['species_id'] = d.species_id.str.upper()
    d = d.drop_duplicates()
    log['detector: exact duplicates removed'] = n - len(d)
    assert not d.duplicated(['survey_id', 'species_id']).any(), 'conflicting duplicate detector rows'
    raw = d.model_score.fillna('')
    pct = raw.str.endswith('%')
    log['detector.model_score: percentages converted'] = int(pct.sum())
    score = pd.to_numeric(raw.str.rstrip('%'), errors='coerce').where(~pct, pd.to_numeric(raw.str.rstrip('%'), errors='coerce') / 100)
    bad = (score < 0) | (score > 1)
    log['detector.model_score: outside 0-1 set missing'] = int(bad.sum())
    d['model_score'] = score.mask(bad)
    ev = pd.to_numeric(d.event_count, errors='coerce')
    log['detector.event_count: negative set missing'] = int((ev < 0).sum())
    d['event_count'] = ev.mask(ev < 0)
    rep = d.reported_detection.str.lower().map({'0': 0, '1': 1, 'false': 0, 'true': 1, '0.0': 0, '1.0': 1})
    log['detector.reported_detection: true/false text converted'] = int(d.reported_detection.str.lower().isin(['true', 'false']).sum())
    fill = rep.isna() & d.event_count.notna()
    rep = rep.where(~fill, (d.event_count > 0).astype(float))
    log['detector.reported_detection: filled from event count'] = int(fill.sum())
    log['detector.reported_detection: still missing'] = int(rep.isna().sum())
    d['reported_detection'] = rep
    assert d.survey_id.isin(sv.survey_id).all() and d.species_id.isin(species.species_id).all()
    log['detector: flag and event count disagree'] = int(((d.reported_detection == 1) & (d.event_count == 0)).sum()
                                                         + ((d.reported_detection == 0) & (d.event_count > 0)).sum())

    # ---- habitat per site and wave
    h = _strip(pd.read_csv(SRC / 'habitat_by_wave.csv', dtype=str))
    n = len(h)
    h['site_id'] = h.site_id.str.upper()
    h['wave'] = h.wave.str.upper()
    h = h.drop_duplicates()
    log['habitat: exact duplicates removed'] = n - len(h)
    assert not h.duplicated(['site_id', 'wave']).any(), 'conflicting habitat rows'
    cols = ['canopy_fraction', 'fragmentation', 'disturbance_index', 'water_availability']
    for c in cols:
        h[c] = _unit(h[c], log, f'habitat.{c}')
    full = pd.MultiIndex.from_product([sites.site_id, WAVES], names=['site_id', 'wave']).to_frame(index=False)
    h = full.merge(h, on=['site_id', 'wave'], how='left')
    log['habitat: missing site-wave rows added'] = int(h[cols].isna().all(axis=1).sum())
    h['imputed'] = h[cols].isna().any(axis=1)
    h = h.merge(sites[['site_id', 'region']], on='site_id')
    h = h.sort_values(['site_id', 'wave'])
    for c in cols:
        h[c] = h.groupby('site_id')[c].transform(lambda s: s.ffill().bfill())       # nearest earlier, else later wave
        h[c] = h[c].fillna(h.groupby(['region', 'wave'])[c].transform('median'))
    log['habitat: site-waves with any value filled in'] = int(h.imputed.sum())
    h = h.drop(columns='region')

    ref = _strip(pd.read_csv(SRC / 'reference_occupancy.csv', dtype=str))
    for c in ['site_id', 'species_id', 'wave']:
        ref[c] = ref[c].str.upper()
    ref['occupied'] = pd.to_numeric(ref.occupied).astype(int)
    ref = ref.drop_duplicates()
    sites['split'] = np.where(sites.site_id.isin(ref.site_id), 'CAL', 'BLIND')
    return dict(sites=sites, species=species, surveys=sv, detections=d, habitat=h, reference=ref), log


def main():
    t, log = load()
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / 'cleaning.json', log)
    print(json.dumps(log, indent=1))
    print({k: len(v) for k, v in t.items()}, t['sites'].split.value_counts().to_dict())


if __name__ == '__main__':
    main()
