"""Occupancy with imperfect, changing detection: what is truly present, not just what was detected.

Three parts, each fitted only on CAL sites (true occupancy known), all from scratch on this data:
  evidence    per survey and species: how much the detector output (flag, score, event count) supports presence,
              given that survey's conditions (modality, firmware, active minutes, noise, obstruction, rain, time of
              day, how well the species suits audio or camera). Two gradient-boosted classifiers, P(present | output,
              conditions) and P(present | conditions alone); the difference of their log-odds is a likelihood ratio,
              so surveys combine by addition. (Dividing by the overall base rate instead was tried: conditions such as
              noise differ between occupied and empty sites, so it double-counted them; CV AUROC .82 vs .97.)
  start       P(present at W0 | habitat, site, species).
  change      P(present at wave w | present at w-1 or not, habitat at w and its change, site, species).
Combining: each site-species has 2^4 = 16 possible presence histories; their exact posterior gives presence per
wave, the chance of a real local loss (present at W0, absent at W3) and the uncertainty. Dead surveys (0 active
minutes) and missing outputs carry no evidence: absence of a detection is never read as absence of the species.
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from canopy.ghost.clean import WAVES

PATHS = np.array(list(itertools.product([0, 1], repeat=len(WAVES))))   # (16, 4)
HAB = ['canopy_fraction', 'fragmentation', 'disturbance_index', 'water_availability']
SEED = 2026


def survey_table(t):
    """One row per survey x species with evidence and conditions (dead surveys and missing outputs dropped)."""
    sv, d, sp, s = t['surveys'], t['detections'], t['species'], t['sites']
    x = d.merge(sv, on='survey_id').merge(sp, on='species_id').merge(s[['site_id', 'region']], on='site_id')
    x = x[(x.active_minutes != 0) & (x.reported_detection.notna() | x.model_score.notna())].copy()
    x['effort'] = x.active_minutes / x.scheduled_minutes
    x['suit'] = np.where(x.modality == 'audio', x.audio_suitability, x.camera_suitability)
    x['f2'] = (x.firmware == 'F2').astype(float)
    x['audio'] = (x.modality == 'audio').astype(float)
    for tod in ['dawn', 'day', 'night']:
        x[f'tod_{tod}'] = (x.time_of_day == tod).astype(float)
    for g in sorted(sp.guild.unique()):
        x[f'g_{g}'] = (x.guild == g).astype(float)
    return x


EVIDENCE = ['reported_detection', 'model_score', 'event_count']
CONDITIONS = ['audio', 'f2', 'effort', 'active_minutes', 'noise_index', 'obstruction_index', 'rain_index', 'suit',
              'tod_dawn', 'tod_day', 'tod_night', 'g_amphibian', 'g_canopy_bird', 'g_ground_mammal', 'g_nocturnal_mammal', 'g_understory_bird']


def site_table(t):
    """One row per site x species x wave with habitat and site features."""
    s, sp, h = t['sites'], t['species'], t['habitat']
    x = h.merge(s, on='site_id').merge(sp, how='cross')
    x['w'] = x.wave.map({w: i for i, w in enumerate(WAVES)})
    x = x.sort_values(['site_id', 'species_id', 'w'])
    for c in HAB:
        x[f'd_{c}'] = x.groupby(['site_id', 'species_id'])[c].diff().fillna(0)
    for r in ['CENTRAL', 'NORTH', 'SOUTH']:
        x[f'r_{r}'] = (x.region == r).astype(float)
    x['sp'] = x.species_id.str[2:].astype(int)
    return x


SITE = HAB + [f'd_{c}' for c in HAB] + ['elevation_m', 'initial_canopy', 'initial_isolation', 'r_CENTRAL', 'r_NORTH', 'r_SOUTH',
                                       'sp', 'audio_suitability', 'camera_suitability']


def _clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.,
                                          min_samples_leaf=30, random_state=SEED)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Occupancy:
    def __init__(self, alpha=1.):
        self.alpha = alpha   # evidence weight, chosen by site-grouped CV on CAL (surveys at one site are not fully independent)

    def fit(self, t, sites):
        """sites: CAL site ids to learn from (their true occupancy is used)."""
        ref = t['reference']
        sv = survey_table(t)
        sv = sv[sv.site_id.isin(sites)].merge(ref, on=['site_id', 'species_id', 'wave'])
        self.ev = _clf().fit(sv[EVIDENCE + CONDITIONS], sv.occupied)
        self.cond = _clf().fit(sv[CONDITIONS], sv.occupied)
        st = site_table(t)
        st = st[st.site_id.isin(sites)].merge(ref, on=['site_id', 'species_id', 'wave'])
        first = st[st.w == 0]
        self.start = _clf().fit(first[SITE], first.occupied)
        prev = st[['site_id', 'species_id', 'w', 'occupied']].assign(w=lambda d: d.w + 1).rename(columns={'occupied': 'prev'})
        nxt = st.merge(prev, on=['site_id', 'species_id', 'w'])
        self.change = _clf().fit(nxt[SITE + ['prev']], nxt.occupied)
        return self

    def evidence(self, t, sites):
        """Summed log likelihood ratio of presence per site x species x wave (0 = no evidence either way)."""
        sv = survey_table(t)
        sv = sv[sv.site_id.isin(sites)]
        sv['llr'] = _logit(self.ev.predict_proba(sv[EVIDENCE + CONDITIONS])[:, 1]) - _logit(self.cond.predict_proba(sv[CONDITIONS])[:, 1])
        return sv.groupby(['site_id', 'species_id', 'wave']).agg(llr=('llr', 'sum'), surveys=('llr', 'size'),
                                                                 detections=('reported_detection', 'sum'))

    def predict(self, t, sites):
        """Posterior per site x species: presence per wave, loss and gain chances, naive detection summary."""
        st = site_table(t)
        st = st[st.site_id.isin(sites)].set_index(['site_id', 'species_id', 'wave'])
        ev = self.evidence(t, sites).reindex(st.index)
        st = st.join(ev)
        st[['llr', 'surveys', 'detections']] = st[['llr', 'surveys', 'detections']].fillna(0)
        st = st.reset_index().sort_values(['site_id', 'species_id', 'w'])
        X = st[SITE].to_numpy()
        p0 = self.start.predict_proba(st[SITE])[:, 1]
        p_stay = self.change.predict_proba(np.c_[X, np.ones(len(X))])[:, 1]     # P(present | present before)
        p_come = self.change.predict_proba(np.c_[X, np.zeros(len(X))])[:, 1]    # P(present | absent before)
        n = len(WAVES)
        k = len(st) // n
        p0, p_stay, p_come = p0.reshape(k, n), p_stay.reshape(k, n), p_come.reshape(k, n)
        llr = st.llr.to_numpy().reshape(k, n) * self.alpha
        # log P(path) + log evidence, for all 16 paths at once
        lp = np.where(PATHS[None, :, 0] == 1, np.log(p0[:, :1]), np.log(1 - p0[:, :1]))
        for w in range(1, n):
            stay, come = p_stay[:, w:w + 1], p_come[:, w:w + 1]
            prev, cur = PATHS[None, :, w - 1], PATHS[None, :, w]
            q = np.where(prev == 1, stay, come)
            lp = lp + np.where(cur == 1, np.log(q), np.log(1 - q))
        lp = lp + (PATHS[None] * llr[:, None, :]).sum(2)
        post = np.exp(lp - lp.max(1, keepdims=True))
        post /= post.sum(1, keepdims=True)
        pres = post @ PATHS                                                      # (k, 4)
        out = st[st.w == 0][['site_id', 'species_id', 'region', 'guild', 'conservation_weight', 'audit_cost']].reset_index(drop=True)
        for i, w in enumerate(WAVES):
            out[f'p_{w}'] = pres[:, i]
        out['p_loss'] = post[:, (PATHS[:, 0] == 1) & (PATHS[:, -1] == 0)].sum(1)
        out['p_gain'] = post[:, (PATHS[:, 0] == 0) & (PATHS[:, -1] == 1)].sum(1)
        surveys = st.surveys.to_numpy().reshape(k, n)
        dets = st.detections.to_numpy().reshape(k, n)
        for i, w in enumerate(WAVES):
            out[f'surveys_{w}'] = surveys[:, i]
            out[f'naive_{w}'] = (dets[:, i] > 0).astype(float)               # 'detected at least once'
            out[f'detrate_{w}'] = np.where(surveys[:, i] > 0, dets[:, i] / np.maximum(surveys[:, i], 1), np.nan)
        ent = lambda p: -(p * np.log2(np.clip(p, 1e-9, 1)) + (1 - p) * np.log2(np.clip(1 - p, 1e-9, 1)))
        out['uncertainty'] = ent(pres).mean(1)                                   # 0 = sure, 1 = coin toss (bits)
        out['uncertainty_last'] = ent(pres[:, -1])
        return out
