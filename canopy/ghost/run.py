"""The Ghost Population: what is truly disappearing, not merely what is no longer being detected.

    python -m canopy.ghost.run          # writes outputs/ghost/

1. clean the six tables (canopy.ghost.clean) and log every fix
2. choose the evidence weight and measure the model by 5-fold CV on CAL sites, grouped by site
   (each fold holds out whole sites, 4 per region); the folds' predictions are the CAL presence results
3. fit on all CAL sites, predict BLIND sites (their truth is never read: the reference table has no BLIND rows)
4. region x species trends: raw "detected at least once" against the corrected presence, with a verdict
5. priority regions and the field-verification plan (budget 30, at least 2 sites per region, exact search)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from canopy.common import OUTPUTS, save_json
from canopy.ghost.clean import WAVES, load
from canopy.ghost.model import SEED, Occupancy

OUT = OUTPUTS / 'ghost'
FOLDS = 5
ALPHAS = [.5, .7, 1., 1.3]
BUDGET = 30
PER_REGION = 2
CHANGE = .10        # a 10-point change in the share of sites occupied counts as a trend
SURE = .90          # chance needed to call a trend real
DRAWS = 4000


def folds(sites):
    cal = sites[sites.split == 'CAL'].sort_values('site_id').copy()
    cal['fold'] = cal.groupby('region').cumcount() % FOLDS
    return cal


def scores(P, truth):
    """Presence and loss metrics for predictions P against true occupancy (CAL only)."""
    P = P.merge(truth, on=['site_id', 'species_id'])
    y = np.concatenate([P[w] for w in WAVES])
    p = np.concatenate([P[f'p_{w}'] for w in WAVES])
    naive = np.concatenate([P[f'naive_{w}'] for w in WAVES])
    loss = ((P.W0 == 1) & (P.W3 == 0)).to_numpy()
    bins = np.minimum((p * 5).astype(int), 4)
    naive_loss = ((P.naive_W0 == 1) & (P.naive_W3 == 0)).to_numpy()
    by_wave = {w: dict(model_correct=float(((P[f'p_{w}'] > .5) == P[w]).mean()),
                       naive_correct=float((P[f'naive_{w}'] == P[w]).mean())) for w in WAVES}
    return dict(
        presence=dict(auroc=roc_auc_score(y, p), log_loss=log_loss(y, p), brier=brier_score_loss(y, p),
                      correct=float(((p > .5) == y).mean()), naive_correct=float((naive == y).mean()),
                      naive_missed_present=float(((naive == 0) & (y == 1)).sum() / max(1, (y == 1).sum())),
                      naive_false_present=float(((naive == 1) & (y == 0)).sum() / max(1, (y == 0).sum())),
                      calibration=[dict(bin=f'{b / 5:.1f}-{(b + 1) / 5:.1f}', mean_chance=float(p[bins == b].mean()),
                                        share_present=float(y[bins == b].mean()), n=int((bins == b).sum())) for b in range(5) if (bins == b).any()]),
        loss=dict(auroc=roc_auc_score(loss, P.p_loss), true_losses=int(loss.sum()), expected_losses=float(P.p_loss.sum()),
                  naive_losses=int(naive_loss.sum()), naive_loss_correct=float((naive_loss & loss).sum() / max(1, naive_loss.sum())),
                  found_in_top=int(loss[np.argsort(-P.p_loss.to_numpy())[:loss.sum()]].sum())),
        by_wave=by_wave)


def cross_validate(t, cal, truth):
    """Per-fold models, one prediction per evidence weight; returns the chosen weight, its predictions and metrics."""
    per_alpha = {a: [] for a in ALPHAS}
    for f in range(FOLDS):
        m = Occupancy().fit(t, cal.site_id[cal.fold != f])
        for a in ALPHAS:
            m.alpha = a
            per_alpha[a].append(m.predict(t, cal.site_id[cal.fold == f]).assign(fold=f))
    per_alpha = {a: pd.concat(v) for a, v in per_alpha.items()}
    sweep = {a: scores(P, truth) for a, P in per_alpha.items()}
    best = min(ALPHAS, key=lambda a: sweep[a]['presence']['log_loss'])
    return best, per_alpha[best], {str(a): dict(log_loss=v['presence']['log_loss'], auroc=v['presence']['auroc']) for a, v in sweep.items()}, sweep[best]


def change_draws(g, rng):
    """Draws of the change in the share of sites occupied (W3 minus W0), sites independent.
    Each site-species is lost (p_loss), gained (p_gain) or unchanged; that is all the W0->W3 change needs."""
    u = rng.random((DRAWS, len(g)))
    lost, gained = g.p_loss.to_numpy(), g.p_gain.to_numpy()
    return ((u < gained).astype(int) - ((u >= gained) & (u < gained + lost))).mean(1)


def verdict(raw, fixed, p_down, p_up):
    """raw: change in 'detected at least once'; fixed: corrected change; p_down/p_up: chance the true change passes CHANGE."""
    if fixed <= -CHANGE:
        return ('real decline' if raw <= -CHANGE else 'hidden decline') if p_down >= SURE else 'possible decline'
    if fixed >= CHANGE:
        return ('real increase' if raw >= CHANGE else 'hidden increase') if p_up >= SURE else 'possible increase'
    if raw <= -CHANGE:
        return 'false decline'
    if raw >= CHANGE:
        return 'false increase'
    return 'stable'


def conditions(t):
    """Per region x wave: how the observation system changed (the usual reasons a raw trend misleads)."""
    sv = t['surveys'].merge(t['sites'][['site_id', 'region', 'split']], on='site_id')
    sv['dead'] = sv.active_minutes == 0
    sv['effort'] = sv.active_minutes / sv.scheduled_minutes
    sv['f2'] = sv.firmware == 'F2'
    return sv.groupby(['split', 'region', 'wave']).agg(surveys=('survey_id', 'size'), dead_share=('dead', 'mean'), effort=('effort', 'mean'),
                                                       new_firmware_share=('f2', 'mean'), noise=('noise_index', 'mean'),
                                                       rain=('rain_index', 'mean'), obstruction=('obstruction_index', 'mean')).reset_index()


def why(c, region, split):
    """Plain reasons from the change in observation conditions between W0 and W3."""
    a = c[(c.region == region) & (c.split == split) & (c.wave == 'W0')].iloc[0]
    b = c[(c.region == region) & (c.split == split) & (c.wave == 'W3')].iloc[0]
    out = []
    if b.new_firmware_share - a.new_firmware_share >= .2:
        out.append(f'new detector firmware on {b.new_firmware_share:.0%} of surveys (it reports more, including more false alarms)')
    if b.effort - a.effort <= -.05:
        out.append(f'recorders ran less ({a.effort:.0%} to {b.effort:.0%} of scheduled time)')
    if b.dead_share - a.dead_share >= .03:
        out.append(f'more dead surveys ({a.dead_share:.0%} to {b.dead_share:.0%})')
    if b.noise - a.noise >= .05:
        out.append(f'noisier ({a.noise:.2f} to {b.noise:.2f})')
    if b.obstruction - a.obstruction >= .05:
        out.append(f'more blocked views ({a.obstruction:.2f} to {b.obstruction:.2f})')
    if b.rain - a.rain >= .05:
        out.append(f'more rain ({a.rain:.2f} to {b.rain:.2f})')
    return '; '.join(out)


def trends(P, t, cond, rng, truth=None):
    """Region x species (and region overall) trends for one split's predictions."""
    split = P.split.iloc[0]
    rows = []
    if truth is not None:
        P = P.merge(truth, on=['site_id', 'species_id'])
    names = t['species'].set_index('species_id')
    for (region, sp), g in list(P.groupby(['region', 'species_id'])) + [((r, 'ALL'), g) for r, g in P.groupby('region')]:
        d = change_draws(g, rng)
        raw = g.naive_W3.mean() - g.naive_W0.mean()
        fixed = g.p_W3.mean() - g.p_W0.mean()
        row = dict(split=split, region=region, species_id=sp, guild='all' if sp == 'ALL' else names.guild[sp], sites=g.site_id.nunique(),
                   **{f'raw_{w}': g[f'naive_{w}'].mean() for w in WAVES}, raw_change=raw,
                   **{f'present_{w}': g[f'p_{w}'].mean() for w in WAVES}, change=fixed,
                   change_low=np.quantile(d, .05), change_high=np.quantile(d, .95),
                   chance_decline=float((d <= -CHANGE).mean()), chance_increase=float((d >= CHANGE).mean()),
                   expected_losses=g.p_loss.sum(), expected_gains=g.p_gain.sum(), uncertainty=g.uncertainty.mean())
        row['verdict'] = verdict(raw, fixed, row['chance_decline'], row['chance_increase'])
        row['why_raw_misleads'] = why(cond, region, split) if row['verdict'].startswith(('false', 'hidden')) else ''
        if truth is not None:
            true = g.W3.mean() - g.W0.mean()
            row['true_change'] = true
            row['true_verdict'] = 'decline' if true <= -CHANGE else 'increase' if true >= CHANGE else 'stable'
        rows.append(row)
    return pd.DataFrame(rows)


def regions(P, tr):
    """Priority for investigation: conservation-weighted expected losses and uncertainty, per region (BLIND)."""
    P = P.assign(stake=P.conservation_weight * P.p_loss, doubt=P.conservation_weight * P.uncertainty_last)
    r = P.groupby('region').agg(sites=('site_id', 'nunique'), expected_losses=('p_loss', 'sum'), weighted_losses=('stake', 'sum'),
                                uncertainty=('uncertainty_last', 'mean'), weighted_uncertainty=('doubt', 'sum')).reset_index()
    sp = tr[tr.species_id != 'ALL']
    r['real_declines'] = r.region.map(sp[sp.verdict.isin(['real decline', 'hidden decline'])].groupby('region').size()).fillna(0).astype(int)
    r['misleading_trends'] = r.region.map(sp[sp.verdict.str.startswith('false')].groupby('region').size()).fillna(0).astype(int)
    r['priority_score'] = r.weighted_losses / r.weighted_losses.max() + r.weighted_uncertainty / r.weighted_uncertainty.max()
    r = r.sort_values('priority_score', ascending=False).reset_index(drop=True)
    r['priority'] = np.arange(1, len(r) + 1)
    return r


def site_value(P):
    """What a field visit to a site is worth: per species, conservation weight x (doubt about presence now + chance of a real loss)."""
    v = P.assign(v=P.conservation_weight * (P.uncertainty_last + P.p_loss))
    s = v.groupby(['site_id', 'region', 'audit_cost']).agg(value=('v', 'sum'), expected_losses=('p_loss', 'sum'),
                                                           uncertainty=('uncertainty_last', 'mean')).reset_index()
    top = v.sort_values('v', ascending=False).groupby('site_id').head(3).groupby('site_id').species_id.agg(', '.join)
    return s.assign(top_species=s.site_id.map(top))


def plan(sites, budget=BUDGET, per_region=PER_REGION):
    """Exact best set of sites: total cost <= budget, at least per_region sites in every region, most total value.
    Per region, a knapsack over (cost, sites picked capped at per_region); regions are then combined by budget."""
    NEG = -np.inf
    combined = np.full(budget + 1, NEG); combined[0] = 0.
    choice = {0: []}
    best_sets = {}
    for region, g in sites.groupby('region'):
        cost, value, ids = g.audit_cost.to_numpy(int), g.value.to_numpy(), g.site_id.tolist()
        dp = np.full((budget + 1, per_region + 1), NEG); dp[0, 0] = 0.
        keep = {(0, 0): []}
        for c, v, i in zip(cost, value, ids):
            new, nk = dp.copy(), dict(keep)
            for b in range(budget - c, -1, -1):
                for k in range(per_region + 1):
                    if dp[b, k] > NEG and dp[b, k] + v > new[b + c, min(k + 1, per_region)]:
                        new[b + c, min(k + 1, per_region)] = dp[b, k] + v
                        nk[(b + c, min(k + 1, per_region))] = keep[(b, k)] + [i]
            dp, keep = new, nk
        reg = dp[:, per_region]       # best value with exactly b spent and at least per_region sites
        nxt = np.full(budget + 1, NEG); nchoice = {}
        for b0 in range(budget + 1):
            if combined[b0] == NEG:
                continue
            for b1 in range(budget + 1 - b0):
                if reg[b1] > NEG and combined[b0] + reg[b1] > nxt[b0 + b1]:
                    nxt[b0 + b1] = combined[b0] + reg[b1]
                    nchoice[b0 + b1] = choice[b0] + keep[(b1, per_region)]
        combined, choice = nxt, nchoice
    b = int(np.argmax(combined))
    if combined[b] == NEG:
        raise ValueError('no plan meets the budget and the per-region minimum')
    return choice[b]


def greedy(sites, budget=BUDGET, per_region=PER_REGION):
    """Baseline for comparison: cheapest-first per-region minimum, then best value per cost unit."""
    pick, spent = [], 0
    s = sites.assign(r=sites.value / sites.audit_cost).sort_values('r', ascending=False)
    for _, g in s.groupby('region'):
        for _, x in g.head(per_region).iterrows():
            pick.append(x.site_id); spent += x.audit_cost
    for _, x in s.iterrows():
        if x.site_id not in pick and spent + x.audit_cost <= budget:
            pick.append(x.site_id); spent += x.audit_cost
    return pick if spent <= budget else []


def main():
    rng = np.random.default_rng(SEED)
    t, log = load()
    save_json(OUT / 'cleaning.json', log)
    sites, ref = t['sites'], t['reference']
    truth = ref.pivot_table(index=['site_id', 'species_id'], columns='wave', values='occupied').reset_index()
    cal = folds(sites)
    blind = sites.site_id[sites.split == 'BLIND']
    assert not ref.site_id.isin(blind).any(), 'BLIND truth must not be present'

    alpha, P_cal, sweep, val = cross_validate(t, cal, truth)
    print(f'evidence weight {alpha}: presence AUROC {val["presence"]["auroc"]:.3f}, correct {val["presence"]["correct"]:.3f} '
          f'(raw detections {val["presence"]["naive_correct"]:.3f}), loss AUROC {val["loss"]["auroc"]:.3f}')
    model = Occupancy(alpha).fit(t, cal.site_id)
    P_blind = model.predict(t, blind)
    P = pd.concat([P_cal.assign(split='CAL'), P_blind.assign(split='BLIND', fold=np.nan)], ignore_index=True)
    P.to_csv(OUT / 'presence.csv', index=False, float_format='%.4f')

    cond = conditions(t)
    cond.to_csv(OUT / 'conditions.csv', index=False, float_format='%.4f')
    tr_cal = trends(P[P.split == 'CAL'], t, cond, rng, truth)
    tr_blind = trends(P[P.split == 'BLIND'], t, cond, rng)
    tr = pd.concat([tr_blind, tr_cal], ignore_index=True)
    tr.to_csv(OUT / 'trends.csv', index=False, float_format='%.4f')
    # how well the verdicts match the truth on CAL (species rows only)
    sp = tr_cal[tr_cal.species_id != 'ALL']
    called = sp.verdict.map(lambda v: 'decline' if v in ('real decline', 'hidden decline') else 'increase' if v in ('real increase', 'hidden increase') else 'other')
    raw_called = np.where(sp.raw_change <= -CHANGE, 'decline', np.where(sp.raw_change >= CHANGE, 'increase', 'other'))
    truth_called = sp.true_verdict.replace('stable', 'other')
    trend_check = dict(rows=len(sp), true_declines=int((truth_called == 'decline').sum()), true_increases=int((truth_called == 'increase').sum()),
                       model_declines=int((called == 'decline').sum()), model_declines_right=int(((called == 'decline') & (truth_called == 'decline')).sum()),
                       model_increases=int((called == 'increase').sum()), model_increases_right=int(((called == 'increase') & (truth_called == 'increase')).sum()),
                       raw_declines=int((raw_called == 'decline').sum()), raw_declines_right=int(((raw_called == 'decline') & (truth_called == 'decline')).sum()),
                       raw_increases=int((raw_called == 'increase').sum()), raw_increases_right=int(((raw_called == 'increase') & (truth_called == 'increase')).sum()),
                       change_error_model=float((sp.change - sp.true_change).abs().mean()), change_error_raw=float((sp.raw_change - sp.true_change).abs().mean()),
                       inside_90_range=float(((sp.true_change >= sp.change_low) & (sp.true_change <= sp.change_high)).mean()))

    reg = regions(P[P.split == 'BLIND'], tr_blind)
    reg.to_csv(OUT / 'regions.csv', index=False, float_format='%.4f')
    sv = site_value(P[P.split == 'BLIND'])
    chosen = plan(sv)
    quick = greedy(sv)
    sv['chosen'] = sv.site_id.isin(chosen)
    sv.sort_values(['chosen', 'value'], ascending=False).to_csv(OUT / 'verification.csv', index=False, float_format='%.4f')
    pick = sv[sv.chosen]
    assert pick.audit_cost.sum() <= BUDGET and (pick.groupby('region').size().reindex(sv.region.unique()).fillna(0) >= PER_REGION).all()

    summary = dict(
        evidence_weight=alpha, evidence_weight_sweep=sweep, validation=val, trend_check=trend_check,
        sites=dict(cal=int(len(cal)), blind=int(len(blind)), species=int(len(t['species'])), waves=WAVES),
        blind_overall=tr_blind[tr_blind.species_id == 'ALL'].to_dict('records'),
        blind_verdicts=tr_blind[tr_blind.species_id != 'ALL'].verdict.value_counts().to_dict(),
        regions=reg.to_dict('records'),
        verification=dict(budget=BUDGET, per_region=PER_REGION, sites=pick.site_id.tolist(), cost=int(pick.audit_cost.sum()),
                          value=float(pick.value.sum()), by_region=pick.groupby('region').size().to_dict(),
                          greedy_value=float(sv[sv.site_id.isin(quick)].value.sum()), greedy_cost=int(sv[sv.site_id.isin(quick)].audit_cost.sum())),
        rules=dict(change=CHANGE, sure=SURE, folds=FOLDS, seed=SEED))
    save_json(OUT / 'summary.json', summary)
    print('BLIND verdicts:', summary['blind_verdicts'])
    print('plan:', summary['verification'])
    print('trend check (CAL):', trend_check)


if __name__ == '__main__':
    main()
