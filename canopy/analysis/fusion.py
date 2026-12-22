"""Late fusion of per-modality evidence for one *genuinely paired* event.

Each modality votes only on labels in its own vocabulary, weighted by its validation reliability and
input quality. A missing modality simply abstains. Disagreement is reported, not hidden."""
from canopy.analysis.openset import KNOWN, UNFAMILIAR, NOISE, AMBIGUOUS


def fuse(evidence, prior=None, margin=.15):
    """evidence: list of dict(modality, probs={label: p}, weight, decision). prior: {label: plausibility}."""
    ev = [e for e in evidence if e and e.get('probs')]
    if not ev:
        return dict(label=None, score=0., decision=AMBIGUOUS, conflict=False, reasons=['no usable modality'])
    labels = set().union(*(e['probs'] for e in ev))
    fused = {}
    for l in labels:
        voters = [e for e in ev if l in e['probs']]
        w = sum(e['weight'] for e in voters)
        s = sum(e['weight'] * e['probs'][l] for e in voters) / w if w else 0.
        fused[l] = s * (prior.get(l, 1.) if prior else 1.)
    ranked = sorted(fused.items(), key=lambda kv: -kv[1])
    (top, score), second = ranked[0], (ranked[1][1] if len(ranked) > 1 else 0.)
    by = {e['modality']: e for e in ev}
    tops = {m: max(e['probs'], key=e['probs'].get) for m, e in by.items()}
    confident = {m: l for m, l in tops.items() if by[m]['probs'][l] >= .5}
    conflict = len(set(confident.values())) > 1
    noun = {'audio': 'sound', 'image': 'photo'}
    reasons = [f'{noun.get(e["modality"], e["modality"])} says {tops[e["modality"]]} ({e["probs"][tops[e["modality"]]]:.0%}); '
               f'trust {e["weight"]:.2f} from its test score; its own decision: {e.get("decision", "")}' for e in ev]
    missing = [m for m in ('audio', 'image') if m not in tops]
    if missing:
        reasons.append('no ' + ' or '.join(noun.get(m, m) for m in missing) + ' for this event, so the result uses what is available')
    decisions = {e.get('decision') for e in ev}
    if score - second < margin:
        decision = AMBIGUOUS
        reasons.append((f'sound and photo disagree ({confident}); ' if conflict else '') +
                       f'the two best answers are only {score - second:.2f} apart (needs {margin}), so this stays unresolved')
    elif score >= min(.5, 2 / len(labels)):
        decision = KNOWN
        if conflict:
            reasons.append(f'disagreement settled in favour of {top}, because the more reliable source backs it (gap {score - second:.2f})')
    elif UNFAMILIAR in decisions:
        decision = UNFAMILIAR
    elif decisions == {NOISE}:
        decision = NOISE
    else:
        decision = AMBIGUOUS
    return dict(label=top, score=float(score), decision=decision, conflict=conflict, reasons=reasons,
                fused={k: float(v) for k, v in ranked[:5]})
