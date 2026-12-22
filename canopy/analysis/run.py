"""End-to-end analysis with the locally trained models. Writes everything the dashboard needs to outputs/.

    python -m canopy.analysis.run
"""
import collections, json, subprocess, time
from pathlib import Path
import numpy as np

from canopy.common import DATA, MODELS, OUTPUTS, CACHE, ANIMAL_CATS, readcsv, write_csv, save_json, complete
from canopy.train.audio import annotations, local_wgh, split_fn
from canopy.train.image import items, COLLECTIONS
from canopy.analysis import openset as osr
from canopy.analysis.predict import AudioModel, ImageModel, AnimalDetector
from canopy.analysis.ecology import Ecology
from canopy.analysis.cluster import cluster, summarise, summarise_images
from canopy.analysis.fusion import fuse

STARTER_VIDEO = DATA / 'starter/video/jorhat-7193.webm'


def audio_sources(split_of_file):
    # the same audio is published under two site numbers (canopy/data/duplicates.py): analyse one copy only,
    # otherwise one call counts as 'repeating across recordings'
    dup = DATA / 'wgh-duplicates.csv'
    skip = {r['duplicate'] for r in readcsv(dup)} if dup.exists() else set()
    for p in local_wgh():
        if p.name not in skip:
            yield p, 'wgh', split_of_file(p.name)
    for p in local_wgh('wgh-unlabelled'):
        if p.name not in skip:
            yield p, 'wgh-unlabelled', 'unlabelled'
    for r in readcsv(DATA / 'esc50/esc50.csv'):
        p = DATA / 'esc50/audio' / r['filename']
        if r['fold'] == '5' and complete(p):     # ESC test fold only: the other folds trained the noise head
            yield p, 'esc50:' + r['category'], 'test'
    yield STARTER_VIDEO, 'starter-video', 'demo'


def priority(row, cluster_info, th_nov):
    """0-100 review priority with explicit reasons. Higher = look at this first."""
    reasons = []
    nov = min(1., row['novelty'] / (2 * th_nov))
    score = .35 * nov + .25 * row['p_bio'] + .1 * min(1., max(0., row['snr_db']) / 15)
    reasons.append(f'unfamiliarity {row["novelty"]:.2f}, animal-sound score {row["p_bio"]:.2f}, loudness above background {row["snr_db"]:.1f} dB')
    c = cluster_info.get(row.get('cluster', -1))
    if c and not c['likely_artefact']:
        rec = min(1., (c['recordings'] - 1) / 3)
        score += .2 * rec + .05
        reasons.append(f'repeats: group {c["cluster"]} has {c["size"]} similar sounds in {c["recordings"]} recordings')
    elif c:
        score -= .1
        reasons.append(f'group {c["cluster"]} is probably not an animal ({c["artefact_reasons"]})')
    if row['decision'] == osr.KNOWN and row.get('eco_plausibility', 1) < .55:
        score += .25
        reasons.append('known species at an unusual time or place: ' + row.get('eco_reasons', ''))
    if row['decision'] == osr.UNFAMILIAR:
        score += .1
    return round(100 * max(0., min(1., score)), 1), '; '.join(reasons)


def main():
    t0 = time.time()
    OUTPUTS.mkdir(exist_ok=True)
    am = AudioModel()
    sof = split_fn(am.cfg['split'])
    eco = Ecology(sof)
    ann = annotations()
    rows, embs = [], []
    for path, source, split in audio_sources(sof):
        if not path.exists():
            continue
        r, e = am.analyse(path)
        weather_mm, weather = eco.weather_note(path.name) if source == 'wgh' else (None, '')
        for row in r:
            t = row['time']
            truth = '+'.join(sorted({c for a, b, c in ann.get(path.name, []) if min(t + 2, b) - max(t, a) >= .1}))
            if source.startswith('esc50:'):
                truth = source.split(':')[1]
            row.update(file=path.name, source=source, split=split, truth=truth, rain_mm=weather_mm, weather=weather)
            if row['labels']:
                ctx = [eco.context(c, path.name) for c in row['labels'].split('+')]
                row['eco_plausibility'] = min(c[0] for c in ctx)
                row['eco_reasons'] = '; '.join(sum((c[1] for c in ctx), []))
            rows.append(row)
        embs.append(e)
    emb = np.concatenate(embs)
    # 2-D map of the learned embedding space (PCA, no learned weights)
    centred = emb - emb.mean(0)
    pcs = centred @ np.linalg.svd(centred[::max(1, len(centred) // 5000)], full_matrices=False)[2][:2].T
    for row, (x, y) in zip(rows, pcs):
        row['pc1'], row['pc2'] = float(x), float(y)

    # ---------------- recurring unfamiliar patterns
    # candidates need clear biological evidence; weak 'ambiguous' background would swamp the density estimate
    # grouping keeps the original clear-animal level (0.2): the recalibrated lower cut-off only stops calls being discarded
    clear_bio = max(am.th['bio'], am.cfg['thresholds']['bio'])
    cand = [i for i, r in enumerate(rows) if r['p_bio'] >= clear_bio and
            (r['decision'] == osr.UNFAMILIAR or (r['decision'] == osr.AMBIGUOUS and not r['labels']))]
    np.savez_compressed(CACHE / 'cluster_candidates.npz', emb=emb[cand], idx=np.array(cand))
    labels = cluster(emb[cand]) if cand else np.zeros(0, int)
    for i, l in zip(cand, labels):
        rows[i]['cluster'] = int(l)
    clusters = summarise(labels, [rows[i] for i in cand])
    cinfo = {c['cluster']: c for c in clusters}
    for r in rows:
        r.setdefault('cluster', -1)
        if r['decision'] in (osr.UNFAMILIAR, osr.AMBIGUOUS) or r.get('eco_plausibility', 1) < .55:
            r['priority'], r['priority_reasons'] = priority(r, cinfo, am.th['novelty'])
        else:
            r['priority'], r['priority_reasons'] = 0., ''
        r['model'] = am.version
    write_csv(OUTPUTS / 'audio_events.csv', rows)
    write_csv(OUTPUTS / 'clusters.csv', clusters)

    # ---------------- images, one model per collection
    img_rows, img_clusters = [], []
    img_models = {}
    det = AnimalDetector() if (MODELS / 'detector.pt').exists() else None
    for source in COLLECTIONS:
        if not (MODELS / f'image_{source}.pt').exists():
            continue
        im = img_models[source] = ImageModel(source)
        split = {r['file']: r['split'] for r in readcsv(MODELS / f'image_{source}-split.csv')}
        recs = items(source)
        paths = [x['path'] for x in recs]
        r, iemb = im.analyse(paths)
        found = det.animals(paths, im) if det and source in ('caltech', 'swg') else [None] * len(r)  # camera traps only
        for row, rec, f in zip(r, recs, found):
            row.update(collection=source, file=Path(rec['path']).name, truth=rec['label'],
                       split=split.get(Path(rec['path']).name, 'new'), boxes=json.dumps(rec['boxes']), model=im.version,
                       detections='' if f is None else json.dumps(f), animals='' if f is None else len(f), camera=rec['group'] or '')
        # recurring unfamiliar *visual* patterns: same idea as audio, on this collection's own embedding space
        # at least half-way to the unfamiliar limit: low-novelty 'ambiguous' photos are known animals the model was unsure about
        cand = [i for i, row in enumerate(r) if row['decision'] in (osr.UNFAMILIAR, osr.AMBIGUOUS) and row.get('p_empty', 0) < .5
                and row['novelty'] >= .5 * im.th['novelty']]
        groups = cluster(iemb[cand], min_size=3, min_samples=3) if cand else []
        for i, l in zip(cand, groups):
            r[i]['cluster'] = int(l)
        summ = summarise_images(groups, [r[i] for i in cand], source)
        img_clusters += summ
        cinfo_img = {c['cluster']: c for c in summ}
        for row in r:
            row.setdefault('cluster', -1)
            c = cinfo_img.get(row['cluster'])
            if row['decision'] in (osr.UNFAMILIAR, osr.AMBIGUOUS):
                row['priority'] = round(100 * min(1., .5 * row['novelty'] / (2 * im.th['novelty']) + .3 * (1 - row.get('p_empty', 0))
                                                  + .2 * (not row['quality_flags']) + (.15 * min(1., (c['size'] - 1) / 5)
                                                  if c and not c['likely_artefact'] else 0)), 1)
            else:
                row['priority'] = 0.
        img_rows += r
    write_csv(OUTPUTS / 'image_events.csv', img_rows)
    write_csv(OUTPUTS / 'image_clusters.csv', img_clusters)

    # ---------------- multimodal fusion on the one genuinely paired clip (same event, same file)
    fusion = {}
    if STARTER_VIDEO.exists() and 'inaturalist' in img_models:
        frame = CACHE / 'frames' / 'jorhat-7193_4s.jpg'
        frame.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '4', '-i', str(STARTER_VIDEO), '-frames:v', '1', str(frame)], check=True)
        win = [r for r in rows if r['source'] == 'starter-video' and 3 <= r['time'] <= 4]
        audio_p = {c: max(r[f'p_{c}'] for r in win) for c in am.classes}
        rep = json.loads((MODELS / 'audio_cnn.json').read_text())['test']
        a_ev = dict(modality='audio', probs=audio_p, weight=rep.get('known_macro_f1') or .5,
                    decision=collections.Counter(r['decision'] for r in win).most_common(1)[0][0])
        im = img_models['inaturalist']
        irow = im.analyse([frame])[0][0]
        irep = json.loads((MODELS / 'image_inaturalist.json').read_text())['test']
        i_ev = dict(modality='image', probs={c: irow[f'p_{c}'] for c in im.classes}, weight=irep.get('test_accuracy') or .3,
                    decision=irow['decision'])
        prior = {c: eco.context(c, 'video')[0] for c in set(am.classes) | set(im.classes)}
        fusion = dict(event='jorhat-7193 (Assam field video, frame at 4 s, audio 3-6 s)', source_label='rewbul (visible bird, per source)',
                      frame=str(frame), audio_windows=[r['time'] for r in win],
                      both=fuse([a_ev, i_ev], prior), audio_only=fuse([a_ev], prior), image_only=fuse([i_ev], prior),
                      image_row=irow, audio_evidence=a_ev, image_evidence=i_ev)
    save_json(OUTPUTS / 'fusion.json', fusion)

    summary = dict(generated=time.strftime('%Y-%m-%d %H:%M:%S'), seconds=round(time.time() - t0),
                   audio_model=am.version, image_models={k: v.version for k, v in img_models.items()},
                   detector=det.version if det else None,
                   audio_windows=len(rows), audio_decisions=dict(collections.Counter(r['decision'] for r in rows)),
                   image_decisions=dict(collections.Counter(r['decision'] for r in img_rows)),
                   duplicate_recordings_skipped=len({r['duplicate'] for r in readcsv(DATA / 'wgh-duplicates.csv')}) if (DATA / 'wgh-duplicates.csv').exists() else 0,
                   clusters=len(clusters), clusters_not_artefact=sum(not c['likely_artefact'] for c in clusters),
                   image_clusters=len(img_clusters), image_clusters_not_artefact=sum(not c['likely_artefact'] for c in img_clusters))
    save_json(OUTPUTS / 'summary.json', summary)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
