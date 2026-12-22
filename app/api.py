"""Beyond the Canopy web API + site server (offline, local only).

    .venv\\Scripts\\python.exe -m app.api            # http://127.0.0.1:8765  (serves app/web/dist)

Reads outputs/ (written by `python -m canopy.analysis.run`) through a SQLite index in cache/web.sqlite that is
rebuilt whenever an output file is newer. Media is only ever served for files listed in that index, so a request
cannot name an arbitrary path. Live analysis runs the locally trained checkpoints.
"""
import base64, functools, io, json, os, sqlite3, tempfile, threading, wave
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from canopy.common import CACHE, DATA, MODELS, OUTPUTS, FPS, MEL_HZ, SR, cached_logmel, decode, logmel, readcsv

ROOT = Path(__file__).resolve().parents[1]
DB = CACHE / 'web.sqlite'
DIST = Path(__file__).parent / 'web' / 'dist'
SOURCES = {'audio': 'audio_events.csv', 'images': 'image_events.csv', 'clusters': 'clusters.csv', 'mammalps': 'mammalps_events.csv',
           'image_clusters': 'image_clusters.csv'}
REVIEWS = ROOT / 'reviews' / 'reviews.sqlite'   # scientists' decisions: kept apart from the rebuildable index
REVIEW_STATUS = {'confirmed', 'rejected', 'investigate'}
REVIEW_KINDS = {'audio', 'image', 'audio-group', 'image-group', 'ghost-site'}
GHOST = OUTPUTS / 'ghost'   # The Ghost Population mission (python -m canopy.ghost.run)
DECISIONS = ['known', 'potentially unfamiliar', 'ambiguous', 'noise / false detection']
MAX_UPLOAD = 60 * 2**20
_lock = threading.Lock()

app = FastAPI(title='Beyond the Canopy', docs_url='/api/docs', openapi_url='/api/openapi.json')


# ------------------------------------------------------------------ index
def _stale():
    if not DB.exists():
        return True
    t = DB.stat().st_mtime
    return any((OUTPUTS / f).exists() and (OUTPUTS / f).stat().st_mtime > t for f in SOURCES.values())


def build_index():
    """outputs/*.csv -> SQLite, chunked so the 180 MB audio table never sits in RAM at once."""
    import pandas as pd
    tmp = DB.with_suffix('.building')
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    for table, name in SOURCES.items():
        p = OUTPUTS / name
        if not p.exists() or not p.stat().st_size:
            continue
        for chunk in pd.read_csv(p, chunksize=40000, low_memory=False):
            chunk.to_sql(table, con, if_exists='append', index=False)
    for sql in ['CREATE INDEX a_file ON audio(file, time)', 'CREATE INDEX a_prio ON audio(priority)',
                'CREATE INDEX a_cluster ON audio(cluster)', 'CREATE INDEX i_col ON images(collection, split)']:
        try:
            con.execute(sql)
        except sqlite3.OperationalError:
            pass  # table absent in this output set
    con.commit()
    con.close()
    os.replace(tmp, DB)


def db():
    with _lock:
        if _stale():
            DB.parent.mkdir(parents=True, exist_ok=True)
            build_index()
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def q(sql, *args):
    con = db()
    try:
        return [dict(r) for r in con.execute(sql, args)]
    except sqlite3.OperationalError as e:
        if 'no such table' in str(e):
            return []
        raise
    finally:
        con.close()


def jload(path):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else None


def clean(obj):
    """JSON-safe: NaN/inf -> None (pandas writes NaN for empty CSV cells)."""
    if isinstance(obj, float):
        return None if obj != obj or obj in (float('inf'), float('-inf')) else obj
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def ok(obj):
    return JSONResponse(clean(obj))


@functools.lru_cache(8)
def _ghost_csv(name, mtime):
    import pandas as pd
    return clean(pd.read_csv(GHOST / name).to_dict('records'))


def ghost_rows(name):
    p = GHOST / name
    return _ghost_csv(name, p.stat().st_mtime) if p.exists() else []


# ------------------------------------------------------------------ media resolution (index-only)
def audio_path(file):
    rows = q('SELECT source FROM audio WHERE file = ? LIMIT 1', file)
    if not rows:
        raise HTTPException(404, 'unknown recording')
    src = rows[0]['source']
    base = {'wgh': DATA / 'wgh/media', 'wgh-unlabelled': DATA / 'wgh-unlabelled/media'}.get(src)
    if base is None:
        base = DATA / 'esc50/audio' if src.startswith('esc50') else DATA / 'starter/video'
    p = (base / file).resolve()
    if base.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, 'media missing')
    return p


def image_path(collection, file):
    rows = q('SELECT path FROM images WHERE collection = ? AND file = ? LIMIT 1', collection, file)
    if not rows:
        raise HTTPException(404, 'unknown image')
    p = Path(rows[0]['path']).resolve()
    if DATA.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, 'media missing')
    return p


# ------------------------------------------------------------------ rendering
# Sequential single-hue ramp (magnitude): dark forest surface -> pale phosphor green.
_RAMP = np.array([[13, 19, 16], [10, 52, 44], [0, 104, 84], [0, 168, 136], [120, 220, 190], [236, 252, 244]], 'float32')


def colourise(z):
    z = np.clip(z, 0, 1) * (len(_RAMP) - 1)
    i = np.minimum(z.astype(int), len(_RAMP) - 2)
    f = (z - i)[..., None]
    return (_RAMP[i] * (1 - f) + _RAMP[i + 1] * f).astype('uint8')


def spec_png(spec, width=None):
    s = np.asarray(spec, dtype='float32')
    s = s - np.median(s, axis=1, keepdims=True)  # per-band median removal: steady hum and wind recede, calls stand out
    lo, hi = np.percentile(s, 55), np.percentile(s, 99.8)
    z = np.clip((s[::-1] - lo) / max(1e-6, hi - lo), 0, 1) ** 0.7  # low frequencies at the bottom
    img = Image.fromarray(colourise(z))
    if width:
        img = img.resize((int(width), 192), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, 'PNG', optimize=True)
    return buf.getvalue()


def wav_bytes(x):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())
    return buf.getvalue()


# ------------------------------------------------------------------ endpoints
@app.get('/api/overview')
def overview():
    summary = jload(OUTPUTS / 'summary.json') or {}
    by_source = q("SELECT CASE WHEN source LIKE 'esc50%' THEN 'esc50' ELSE source END source, decision, COUNT(*) n FROM audio GROUP BY 1, decision")
    by_collection = q('SELECT collection, decision, COUNT(*) n FROM images GROUP BY collection, decision')
    files = q("SELECT CASE WHEN source LIKE 'esc50%' THEN 'esc50' ELSE source END source, COUNT(DISTINCT file) n FROM audio GROUP BY 1")
    models = {}
    for name in ['audio_cnn', 'audio_cnn_v2', 'image_caltech', 'image_swg', 'image_inaturalist', 'detector', 'mammalps']:
        r = jload(MODELS / f'{name}.json')
        if r:
            r.pop('curves', None)
            r.pop('curve', None)
            models[name] = r
    compare = jload(MODELS / 'audio_cnn_v3-compare.json') or jload(MODELS / 'audio_cnn_v2-compare.json')   # newest candidate first
    openset = jload(MODELS / 'audio_cnn-openset.json')
    curves = (jload(MODELS / 'audio_cnn.json') or {}).get('curves')
    return ok(dict(summary=summary, audio_by_source=by_source, images_by_collection=by_collection, files=files,
                   models=models, compare=compare, openset=openset, audio_curves=curves, live_audio_model='audio_cnn'))


@app.get('/api/inventory')
def inventory():
    p = DATA / 'INVENTORY.md'
    rows = []
    for line in (p.read_text(encoding='utf8').splitlines() if p.exists() else []):
        cells = [c.strip() for c in line.strip('|').split('|')]
        if line.startswith('|') and len(cells) == 6 and cells[0] not in ('Source folder', '---'):
            rows.append(dict(zip(['source', 'complete', 'partial', 'size', 'splits', 'split_file'], cells)))
    return ok(dict(rows=rows, generated=(p.read_text(encoding='utf8').splitlines()[2] if p.exists() else None)))


@app.get('/api/recordings')
def recordings(source: str = '', split: str = '', search: str = '', sort: str = 'priority',
               limit: int = Query(200, le=2000), offset: int = 0):
    order = {'priority': 'max_priority DESC', 'unfamiliar': 'unfamiliar DESC', 'name': 'file'}.get(sort, 'max_priority DESC')
    where, args = ['1=1'], []
    if source:  # ESC rows carry their category (esc50:dog); 'esc50' selects them all
        where.append('source LIKE ?' if source == 'esc50' else 'source = ?'); args.append('esc50%' if source == 'esc50' else source)
    if split:
        where.append('split = ?'); args.append(split)
    if search:
        where.append('file LIKE ?'); args.append(f'%{search}%')
    rows = q(f"""SELECT file, source, split, COUNT(*) windows, MAX(time) + 2 duration,
                 SUM(decision = 'known') known, SUM(decision = 'potentially unfamiliar') unfamiliar,
                 SUM(decision = 'ambiguous') ambiguous, SUM(decision = 'noise / false detection') noise,
                 MAX(priority) max_priority, SUM(truth IS NOT NULL AND truth != '') annotated
                 FROM audio WHERE {' AND '.join(where)} GROUP BY file ORDER BY {order} LIMIT ? OFFSET ?""",
             *args, limit, offset)
    total = q(f"SELECT COUNT(DISTINCT file) n FROM audio WHERE {' AND '.join(where)}", *args)
    return ok(dict(rows=rows, total=total[0]['n'] if total else 0))


@app.get('/api/recordings/{file}')
def recording(file: str):
    rows = q('SELECT * FROM audio WHERE file = ? ORDER BY time', file)
    if not rows:
        raise HTTPException(404, 'unknown recording')
    for r in rows:
        r.pop('pc1', None), r.pop('pc2', None)
    ann = []
    if rows[0]['source'] == 'wgh':
        ann = [dict(start=float(a['Start Time (s)']), end=float(a['End Time (s)']), low=float(a['Low Freq (Hz)']),
                    high=float(a['High Freq (Hz)']), species=a['Species eBird Code'])
               for a in _annotations().get(file, [])]
    probs = [k[2:] for k in rows[0] if k.startswith('p_') and k not in ('p_noise', 'p_bio')]
    return ok(dict(file=file, source=rows[0]['source'], split=rows[0]['split'], weather=rows[0].get('weather'),
                   duration=rows[-1]['time'] + 2, classes=probs, windows=rows, annotations=ann,
                   mel_hz=[float(MEL_HZ[0]), float(MEL_HZ[-1])]))


@functools.lru_cache(1)
def _annotations():
    out = {}
    for a in readcsv(DATA / 'wgh/annotation.csv'):
        out.setdefault(a['Filename'], []).append(a)
    return out


@app.get('/api/spectrogram/{file}')
def spectrogram(file: str, t0: float = 0, t1: float = 30, width: int = Query(0, ge=0, le=4000)):
    spec = cached_logmel(audio_path(file))
    a, b = max(0, int(t0 * FPS)), min(spec.shape[1], int(max(t0 + .5, t1) * FPS))
    if b <= a:
        raise HTTPException(400, 'empty range')
    return Response(spec_png(spec[:, a:b], width or None), media_type='image/png',
                    headers={'Cache-Control': 'max-age=86400'})


@app.get('/api/audio/{file}')
def audio(file: str, t0: float = Query(0, ge=0), dur: float = Query(10, gt=0, le=120)):
    return Response(wav_bytes(decode(audio_path(file), t0, dur)), media_type='audio/wav')


@app.get('/api/images')
def images(collection: str = '', decision: str = '', split: str = '', limit: int = Query(48, le=500), offset: int = 0):
    where, args = ['1=1'], []
    for col, val in (('collection', collection), ('decision', decision), ('split', split)):
        if val:
            where.append(f'{col} = ?'); args.append(val)
    w = ' AND '.join(where)
    rows = q(f'SELECT * FROM images WHERE {w} ORDER BY priority DESC, file LIMIT ? OFFSET ?', *args, limit, offset)
    for r in rows:
        r['boxes'] = json.loads(r['boxes']) if r.get('boxes') else []
        r['detections'] = json.loads(r['detections']) if r.get('detections') else None
        with Image.open(r['path']) as im:
            r['width'], r['height'] = im.size
        r.pop('path', None)
    total = q(f'SELECT COUNT(*) n FROM images WHERE {w}', *args)
    facets = q('SELECT collection, split, COUNT(*) n FROM images GROUP BY collection, split')
    return ok(dict(rows=rows, total=total[0]['n'] if total else 0, facets=facets))


@app.get('/api/image/{collection}/{file}')
def image(collection: str, file: str, w: int = Query(640, ge=64, le=2048)):
    src = image_path(collection, file)
    out = CACHE / 'thumbs' / collection / f'{Path(file).stem}_{w}.jpg'
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            im.draft('RGB', (w, w))
            im = ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail((w, w))
            im.save(out, 'JPEG', quality=82)
    return FileResponse(out, media_type='image/jpeg', headers={'Cache-Control': 'max-age=86400'})


CREDITS = [
    ('Western Ghats soundscapes (WGH recordings and expert annotations)', 'Vijay Ramesh et al.', 'CC BY 4.0', 'https://zenodo.org/records/16881041'),
    ('ESC-50 environmental sounds', 'Karol J. Piczak, 2015; clip authors on Freesound', 'CC BY-NC 3.0 (ESC-10 subset CC BY 3.0)', 'https://github.com/karolpiczak/ESC-50'),
    ('Caltech Camera Traps', 'Beery, Van Horn and Perona, ECCV 2018', 'Community Data License Agreement, Permissive 1.0', 'https://lila.science/datasets/caltech-camera-traps'),
    ('Northern and Central Annamites Camera Traps 2.0 (SWG)', 'Saola Working Group, 2021', 'Community Data License Agreement, Permissive 1.0', 'https://lila.science/datasets/swg-camera-traps'),
    ('iNaturalist research-grade bird photos', 'Each photographer, listed below', 'CC0 or CC BY, per photo', 'https://www.inaturalist.org'),
    ('MammAlps field video', 'Gabeff et al., CVPR 2025', 'CC BY-NC 4.0', 'https://zenodo.org/records/15588220'),
    ('GBIF occurrence records', 'GBIF.org and the publishing institutions', 'per record (CC0, CC BY, CC BY-NC)', 'https://www.gbif.org'),
    ('Historical weather', 'Open-Meteo.com', 'CC BY 4.0', 'https://open-meteo.com'),
    ('ESA WorldCover 2021 v200 land cover', 'Zanaga et al., ESA', 'CC BY 4.0', 'https://esa-worldcover.org'),
    ('The Ghost Population detector outputs (synthetic)', 'Ooty Hacks 2026 organisers', 'provided for the hackathon', ''),
]


@app.get('/api/credits')
def credits():
    """Sources, licences and per-photo credits: every published copy of this site must carry them."""
    photos = [dict(file=Path(r['file']).name, credit=r['credit'], licence=r['licence'], url=r['source'])
              for r in readcsv(DATA / 'inaturalist/manifest.csv')] if (DATA / 'inaturalist/manifest.csv').exists() else []
    return ok(dict(sources=[dict(name=n, credit=c, licence=l, url=u) for n, c, l, u in CREDITS], photos=photos))


@app.get('/api/names')
def names():
    """Species code -> common name, so the site can say 'Red-whiskered Bulbul' instead of 'rewbul'."""
    out = {r['Species eBird Code']: r['Common Name'] for r in readcsv(DATA / 'wgh/species.csv')}
    out.update({'empty': 'Empty frame', 'common_palm_civet': 'Common palm civet', 'eurasian_wild_pig': 'Wild pig'})
    return ok(out)


@app.get('/api/image-clusters')
def image_clusters():
    rows = q('SELECT * FROM image_clusters ORDER BY likely_artefact, size DESC')
    for r in rows:
        r['files'] = str(r.get('files') or '').split('|') if r.get('files') else []
    return ok(rows)


@app.get('/api/clusters')
def clusters():
    return ok(q('SELECT * FROM clusters ORDER BY likely_artefact, recordings DESC'))


@app.get('/api/clusters/{cid}')
def cluster(cid: int, limit: int = Query(24, le=200)):
    rows = q("""SELECT file, time, decision, labels, truth, novelty, p_bio, p_noise, snr_db, reason, priority, source
                FROM audio WHERE cluster = ? ORDER BY novelty DESC LIMIT ?""", cid, limit)
    per_file = q('SELECT file, COUNT(*) n FROM audio WHERE cluster = ? GROUP BY file ORDER BY n DESC LIMIT 40', cid)
    return ok(dict(members=rows, recordings=per_file))


@app.get('/api/embedding')
def embedding(n: int = Query(5000, le=20000)):
    total = q('SELECT COUNT(*) n FROM audio')[0]['n'] if q('SELECT 1 FROM audio LIMIT 1') else 0
    step = max(1, total // n)
    return ok(q(f'SELECT pc1, pc2, decision, file, time, labels, truth, cluster FROM audio WHERE rowid % {step} = 0 LIMIT ?', n))


@app.get('/api/queue')
def queue(limit: int = Query(100, le=1000)):
    a = q("""SELECT 'audio' kind, file, time, decision, labels, reason, priority, priority_reasons, cluster, truth,
             novelty, nearest, source FROM audio WHERE priority > 0 ORDER BY priority DESC LIMIT ?""", limit)
    i = q("""SELECT 'image' kind, collection, file, decision, top, confidence, reason, priority, nearest, truth, animals
             FROM images WHERE priority > 0 ORDER BY priority DESC LIMIT ?""", limit)
    n = q("SELECT COUNT(*) n FROM audio WHERE priority > 0")
    return ok(dict(audio=a, images=i, audio_total=n[0]['n'] if n else 0))


def _names_only(o):
    """Local file paths -> file names: the browser never needs where things sit on this machine."""
    if isinstance(o, dict):
        return {k: Path(v).name if k in ('frame', 'path') and isinstance(v, str) else _names_only(v) for k, v in o.items()}
    return [_names_only(v) for v in o] if isinstance(o, list) else o


@app.get('/api/fusion')
def fusion():
    f = jload(OUTPUTS / 'fusion.json') or {}
    m = jload(MODELS / 'mammalps.json')
    return ok(_names_only(dict(event=f, mammalps=m, clips=q('SELECT * FROM mammalps'))))


@app.get('/api/fusion/frame')
def fusion_frame():
    f = jload(OUTPUTS / 'fusion.json') or {}
    p = Path(f.get('frame', '')).resolve()
    if not f or (CACHE.resolve() not in p.parents) or not p.is_file():
        raise HTTPException(404, 'no fusion frame')
    return FileResponse(p, media_type='image/jpeg')


@app.get('/api/ecology')
def ecology():
    rows = q("""SELECT file, decision, labels, truth, rain_mm FROM audio WHERE source = 'wgh'""")
    hours_det, hours_true, per_file = {}, {}, {}
    for r in rows:
        try:
            h = int(r['file'].split('_')[4][:2])
        except (IndexError, ValueError):
            continue
        f = per_file.setdefault(r['file'], dict(file=r['file'], hour=h, windows=0, noise=0, unfamiliar=0, pred=set(), true=set(),
                                                rain_mm=r['rain_mm']))
        f['windows'] += 1
        f['noise'] += r['decision'] == 'noise / false detection'
        f['unfamiliar'] += r['decision'] == 'potentially unfamiliar'
        if r['decision'] == 'known' and r['labels']:
            for s in str(r['labels']).split('+'):
                hours_det.setdefault(s, [0] * 24)[h] += 1
                f['pred'].add(s)
        if r['truth']:
            for s in str(r['truth']).split('+'):
                hours_true.setdefault(s, [0] * 24)[h] += 1
                f['true'].add(s)
    rec = [dict(f, pred=len(f['pred']), true=len(f['true']), noise_share=f['noise'] / f['windows']) for f in per_file.values()]
    top = sorted(hours_true, key=lambda s: -sum(hours_true[s]))[:6]
    g = jload(DATA / 'ecology/gbif-india.json') or {'results': []}
    gbif = {}
    for x in g['results']:
        if x.get('species'):
            gbif[x['species']] = gbif.get(x['species'], 0) + 1
    names = {r['Species eBird Code']: r['Common Name'] for r in readcsv(DATA / 'wgh/species.csv')}
    habitat = None
    hab = _habitat()
    if hab:
        from canopy.analysis.habitat import WGH_SITE
        site = hab.around(*WGH_SITE, 5000)
        classes = _audio_classes()
        habitat = dict(site=site, note='All recordings share one approximate point (Kodaikanal and Valparai), so this is the general area, not each recorder.',
                       species=[dict(code=c, name=names.get(c, c), overlap=o, reason=why) for c in classes for o, why in [hab.check(c, site)]])
    return ok(dict(species=top, names={k: names.get(k, k) for k in set(top) | set(hours_det)}, habitat=habitat,
                   detected_by_hour={s: hours_det.get(s, [0] * 24) for s in top},
                   annotated_by_hour={s: hours_true[s] for s in top}, recordings=rec,
                   gbif=sorted(gbif.items(), key=lambda kv: -kv[1])[:20], gbif_total=len(g['results'])))


# ------------------------------------------------------------------ scientist reviews
def reviews_db():
    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(REVIEWS)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS reviews (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, item TEXT NOT NULL,
                   status TEXT NOT NULL, label TEXT, note TEXT, reviewer TEXT, model TEXT, created TEXT NOT NULL)""")
    return con


class ReviewIn(BaseModel):
    kind: str = Field(max_length=20)
    item: str = Field(min_length=1, max_length=300)
    status: str = Field(max_length=20)
    label: str = Field('', max_length=80)
    note: str = Field('', max_length=4000)
    reviewer: str = Field('', max_length=80)


def item_row(kind, item):
    """The stored evidence for one reviewable item, or 404. Keys: audio 'file@time', image 'collection/file', groups 'id' / 'collection/id'."""
    try:
        if kind == 'audio':
            f, t = item.rsplit('@', 1)
            rows = q('SELECT * FROM audio WHERE file = ? AND ABS(time - ?) < 0.01', f, float(t))
        elif kind == 'image':
            c, f = item.split('/', 1)
            rows = q('SELECT * FROM images WHERE collection = ? AND file = ?', c, f)
        elif kind == 'audio-group':
            rows = q('SELECT * FROM clusters WHERE cluster = ?', int(item))
        elif kind == 'ghost-site':
            rows = [r for r in ghost_rows('verification.csv') if r['site_id'] == item]
        else:
            c, i = item.split('/', 1)
            rows = q('SELECT * FROM image_clusters WHERE collection = ? AND cluster = ?', c, int(i))
    except ValueError:
        raise HTTPException(400, 'badly formed item key')
    if not rows:
        raise HTTPException(404, 'unknown item')
    return rows[0]


@app.post('/api/reviews')
def add_review(r: ReviewIn):
    if r.kind not in REVIEW_KINDS or r.status not in REVIEW_STATUS:
        raise HTTPException(400, 'unknown kind or status')
    row = item_row(r.kind, r.item)
    import time as _t
    con = reviews_db()
    with con:
        cur = con.execute('INSERT INTO reviews (kind, item, status, label, note, reviewer, model, created) VALUES (?,?,?,?,?,?,?,?)',
                          (r.kind, r.item, r.status, r.label.strip(), r.note.strip(), r.reviewer.strip(), row.get('model') or '',
                           _t.strftime('%Y-%m-%d %H:%M:%S')))
    out = dict(con.execute('SELECT * FROM reviews WHERE id = ?', (cur.lastrowid,)).fetchone())
    con.close()
    return ok(out)


@app.get('/api/reviews')
def list_reviews(kind: str = '', item: str = ''):
    """With kind+item: that item's full history (newest first). Otherwise the latest review of every item."""
    con = reviews_db()
    if kind and item:
        rows = con.execute('SELECT * FROM reviews WHERE kind = ? AND item = ? ORDER BY id DESC', (kind, item)).fetchall()
    else:
        rows = con.execute('SELECT * FROM reviews WHERE id IN (SELECT MAX(id) FROM reviews GROUP BY kind, item) ORDER BY id DESC').fetchall()
    con.close()
    return ok([dict(r) for r in rows])


@app.get('/api/reviews.csv')
def export_reviews():
    import csv
    con = reviews_db()
    rows = [dict(r) for r in con.execute('SELECT * FROM reviews ORDER BY id')]
    con.close()
    buf = io.StringIO()
    w = csv.DictWriter(buf, ['id', 'kind', 'item', 'status', 'label', 'note', 'reviewer', 'model', 'created'])
    w.writeheader()
    w.writerows(rows)
    return Response(buf.getvalue(), media_type='text/csv', headers={'Content-Disposition': 'attachment; filename="reviews.csv"'})


def _fmt(v):
    return f'{v:.2f}' if isinstance(v, float) else '' if v is None else str(v)


@app.get('/api/report')
def report(kind: str, item: str):
    """A plain-text evidence report (Markdown) for one item, with its review history, ready to save or share."""
    if kind not in REVIEW_KINDS:
        raise HTTPException(400, 'unknown kind')
    row = clean(item_row(kind, item))
    common = json.loads(names().body)
    nm = lambda codes: ', '.join(f'{common.get(c, c)} ({c})' for c in str(codes or '').split('+') if c) or 'none'
    con = reviews_db()
    hist = [dict(r) for r in con.execute('SELECT * FROM reviews WHERE kind = ? AND item = ? ORDER BY id', (kind, item))]
    con.close()
    summary = jload(OUTPUTS / 'summary.json') or {}
    L = [f'# Evidence report: {kind} {item}', '', f'Generated from the analysis run of {summary.get("generated", "unknown date")}. '
         'All models were trained from scratch on this project\'s own data. This report is a lead for a scientist, not a species identification.', '']
    if kind == 'audio':
        L += ['## What the system decided', '', f'- Decision: **{row["decision"]}**', f'- Species named: {nm(row.get("labels"))}',
              f'- Why: {row["reason"]}', f'- Review priority: {_fmt(row.get("priority"))} / 100. {row.get("priority_reasons") or ""}',
              f'- Recording: {row["file"]}, {row["time"]:.0f}-{row["time"] + 2:.0f} s (source {row["source"]}, split {row["split"]})',
              f'- Weather: {row.get("weather") or "not known"}', f'- Ecology: {row.get("eco_reasons") or "no species named, so no check"}',
              f'- Repeating group: {row["cluster"] if (row.get("cluster") or -1) >= 0 else "none"}',
              f'- Closest training examples: {row.get("nearest") or "none"}',
              f'- Expert annotation (used only to measure accuracy): {nm(row.get("truth"))}', f'- Model: {row.get("model")}']
    elif kind == 'image':
        L += ['## What the system decided', '', f'- Decision: **{row["decision"]}**', f'- Best guess: {nm(row.get("top"))}, {_fmt(row.get("confidence"))}',
              f'- Why: {row["reason"]}', f'- Review priority: {_fmt(row.get("priority"))} / 100', f'- Photo: {row["collection"]}/{row["file"]} (camera or observer {row.get("camera") or "unknown"})',
              f'- Animals found by the detector: {row.get("animals") if row.get("animals") not in (None, "") else "not run"}',
              f'- Photo quality problems: {row.get("quality_flags") or "none"}', f'- Closest training photos: {row.get("nearest") or "none"}',
              f'- Label from the source (used only to measure accuracy): {nm(row.get("truth"))}', f'- Model: {row.get("model")}']
    elif kind == 'audio-group':
        L += ['## Repeating sound group', '', f'- {row["size"]} similar sounds in {row["recordings"]} recordings',
              f'- Probably not an animal: {"yes, " + row["artefact_reasons"] if row["likely_artefact"] else "no"}',
              f'- Average animal-sound score {_fmt(row["mean_biophony"])}, noise {_fmt(row["mean_noise"])}, unfamiliarity {_fmt(row["mean_novelty"])}',
              f'- Expert labels inside the group (evaluation only): {nm(row.get("truth_majority"))}, purity {_fmt(row.get("truth_purity"))}', '',
              '### Strongest members', '']
        L += [f'- {m["file"]} at {m["time"]:.0f} s: {m["decision"]}; {m["reason"]}' for m in
              q('SELECT file, time, decision, reason FROM audio WHERE cluster = ? ORDER BY novelty DESC LIMIT 10', int(item))]
    elif kind == 'ghost-site':
        pres = [r for r in ghost_rows('presence.csv') if r['site_id'] == item]
        L += ['## Field-verification site (The Ghost Population)', '', f'- Region {row["region"]}, visit cost {row["audit_cost"]} units',
              f'- In the chosen visit plan: {"yes" if row["chosen"] else "no"}; visit value {_fmt(row["value"])}',
              f'- Species most worth checking: {row["top_species"]}', '', '### Chance each species is present (W0 to W3) and of a real loss', '',
              '| Species | Guild | ' + ' | '.join(f'W{i}' for i in range(4)) + ' | Real loss | Detected at least once (W0 to W3) |', '|' + '---|' * 8]
        L += [f'| {r["species_id"]} | {r["guild"]} | ' + ' | '.join(f'{r[f"p_W{i}"]:.2f}' for i in range(4)) + f' | {r["p_loss"]:.2f} | '
              + ' '.join('yes' if r[f'naive_W{i}'] else 'no' for i in range(4)) + ' |' for r in pres]
    else:
        L += ['## Repeating photo group', '', f'- {row["size"]} similar photos from {row["cameras"]} camera(s) in {row["collection"]}',
              f'- Closest known animal: {nm(row["closest_known"])} ({_fmt(row["closest_share"])} of the group)',
              f'- Probably not an animal: {"yes, " + row["artefact_reasons"] if row["likely_artefact"] else "no"}',
              f'- Photos: {", ".join(str(row["files"]).split("|"))}']
    L += ['', '## Scientist review', '']
    L += [f'- {h["created"]}: **{h["status"]}**' + (f', label {h["label"]}' if h['label'] else '') + (f' by {h["reviewer"]}' if h['reviewer'] else '')
          + (f'. {h["note"]}' if h['note'] else '') for h in hist] or ['- Not reviewed yet.']
    L += ['', '## Data sources', ''] + (['The Ghost Population supplementary detector-output datasets (synthetic, provided by the organisers).', '']
                                        if kind == 'ghost-site' else ['Western Ghats bird recordings (WGH), ESC-50 sounds, camera-trap and iNaturalist photos as listed in '
          'datasets/SOURCES.md, with their original licences and credits. Exact sensitive locations are not included.', ''])
    safe = ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in f'{kind}_{item}')[:120]
    return PlainTextResponse('\n'.join(L), media_type='text/markdown',
                             headers={'Content-Disposition': f'attachment; filename="report_{safe}.md"'})


@app.get('/api/ghost')
def ghost():
    """The Ghost Population: corrected trends, priority regions, field-verification plan, validation and cleaning log."""
    summary = jload(GHOST / 'summary.json')
    if summary is None:
        raise HTTPException(404, 'not built yet: run python -m canopy.ghost.run')
    return ok(dict(summary=summary, trends=ghost_rows('trends.csv'), regions=ghost_rows('regions.csv'),
                   verification=ghost_rows('verification.csv'), conditions=ghost_rows('conditions.csv'),
                   cleaning=jload(GHOST / 'cleaning.json')))


@app.get('/api/ghost/presence')
def ghost_presence(site: str = '', species: str = '', region: str = '', split: str = ''):
    want = dict(site_id=site, species_id=species, region=region.upper(), split=split.upper())
    return ok([r for r in ghost_rows('presence.csv') if all(not v or r[k] == v for k, v in want.items())])


@functools.lru_cache(1)
def _habitat():
    from canopy.analysis.habitat import Habitat, TILE
    return Habitat() if TILE.exists() else None


@functools.lru_cache(1)
def _audio_classes():
    import torch
    return torch.load(MODELS / 'audio_cnn.pt', map_location='cpu', weights_only=True)['cfg']['classes']


# ------------------------------------------------------------------ live analysis
@functools.lru_cache(None)
def _audio_model():
    from canopy.analysis.predict import AudioModel
    return AudioModel()


@functools.lru_cache(None)
def _image_model(src):
    from canopy.analysis.predict import ImageModel
    return ImageModel(src)


@functools.lru_cache(None)
def _detector():
    from canopy.analysis.predict import AnimalDetector
    return AnimalDetector() if (MODELS / 'detector.pt').exists() else None


AUDIO_EXT, IMAGE_EXT = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}, {'.jpg', '.jpeg', '.png'}


async def _save_upload(file, d, kinds):
    suffix = Path(file.filename or '').suffix.lower()
    if suffix not in kinds:
        raise HTTPException(415, f'unsupported file type {suffix or "(none)"}')
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, 'file larger than 60 MB')
    p = Path(d) / f'{len(list(Path(d).iterdir()))}{suffix}'
    p.write_bytes(data)
    return p


def _image_result(p, collection):
    with Image.open(p) as im:
        im.verify()
    im_model = _image_model(collection)
    rows, _ = im_model.analyse([p])
    row = rows[0]
    row.pop('path', None)
    det = _detector()
    if det and collection != 'inaturalist':
        row['animals'] = det.animals([p], im_model)[0]
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        row['width'], row['height'] = im.size
        im.thumbnail((960, 960))
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=85)
    return dict(kind='image', model=im_model.version, classes=im_model.classes, result=row,
                preview='data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode())


def _audio_result(p):
    spec = logmel(decode(p))
    model = _audio_model()
    rows, _ = model.analyse_spec(spec)
    return dict(kind='audio', model=model.version, classes=model.classes, windows=rows, duration=spec.shape[1] / FPS,
                spectrogram='data:image/png;base64,' + base64.b64encode(spec_png(spec)).decode())


def _check_collection(collection):
    if collection not in ('caltech', 'swg', 'inaturalist') or not (MODELS / f'image_{collection}.pt').exists():
        raise HTTPException(400, 'unknown image model')


@app.post('/api/analyse')
async def analyse(file: UploadFile = File(...), collection: str = 'swg'):
    _check_collection(collection)
    with tempfile.TemporaryDirectory() as d:
        p = await _save_upload(file, d, AUDIO_EXT | IMAGE_EXT)
        try:
            return ok(_image_result(p, collection) if p.suffix in IMAGE_EXT else _audio_result(p))
        except HTTPException:
            raise
        except Exception as e:  # undecodable upload: report, never crash the server
            raise HTTPException(422, f'could not analyse this file ({type(e).__name__})')


@functools.lru_cache(None)
def _ecology():
    from canopy.analysis.ecology import Ecology
    from canopy.train.audio import split_fn
    return Ecology(split_fn(_audio_model().cfg['split']))


WEATHER = {'clear': 'clear', 'cloudy': 'cloudy', 'light rain': 'light rain', 'heavy rain': 'heavy rain', 'windy': 'windy', '': ''}


@app.post('/api/analyse/combined')
async def analyse_combined(audio: UploadFile | None = File(None), image: UploadFile | None = File(None),
                           collection: str = Form('inaturalist'), when: str = Form(''), lat: str = Form(''), lon: str = Form(''),
                           weather: str = Form(''), same_event: bool = Form(False), at: str = Form('')):
    """One report from whatever evidence is given: a sound, a photo, the time, the place and the weather.
    Sound and photo are combined only if the user confirms they come from the same moment."""
    import datetime
    from canopy.analysis import openset as osr
    from canopy.analysis.fusion import fuse
    from canopy.analysis.habitat import describe
    _check_collection(collection)
    if weather not in WEATHER:
        raise HTTPException(400, 'unknown weather')
    if not (audio and audio.filename) and not (image and image.filename):
        raise HTTPException(400, 'add a sound, a photo, or both')
    hour = None
    if when:
        try:
            hour = datetime.datetime.fromisoformat(when).hour
        except ValueError:
            raise HTTPException(400, 'time must look like 2024-03-05T06:30')
    site, site_note = None, 'no place given'
    if lat or lon:
        try:
            la, lo = float(lat), float(lon)
        except ValueError:
            raise HTTPException(400, 'latitude and longitude must be numbers')
        if not (-90 <= la <= 90 and -180 <= lo <= 180):
            raise HTTPException(400, 'latitude or longitude out of range')
        eco = _ecology()
        site = eco.habitat.around(la, lo, 500) if eco.habitat else None
        site_note = f'within 500 m: {describe(site)} (ESA WorldCover 2021)' if site else 'outside the land-cover map we have (roughly 9-12 N, 75-78 E)'
    out = dict(inputs=dict(hour=hour, weather=weather or None, place=site_note, same_event=same_event), notes=[])
    with tempfile.TemporaryDirectory() as d:
        try:
            if audio and audio.filename:
                out['audio'] = _audio_result(await _save_upload(audio, d, AUDIO_EXT))
            if image and image.filename:
                out['image'] = _image_result(await _save_upload(image, d, IMAGE_EXT), collection)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(422, f'could not analyse a file ({type(e).__name__})')
    eco = _ecology()
    evidence, notes = [], out['notes']
    if 'audio' in out:
        w = out['audio']['windows']
        counts = {k: sum(x['decision'] == k for x in w) for k in osr.DECISIONS}
        out['audio']['counts'] = counts
        near = w
        if at:
            try:
                t = float(at)
            except ValueError:
                raise HTTPException(400, 'photo moment must be a number of seconds')
            near = [x for x in w if t - 3 <= x['time'] <= t + 1] or w   # windows are 2 s long: those overlapping t +- 2 s
            out['inputs']['photo_at'] = t
        elif 'image' in out and out['audio']['duration'] > 10:
            notes.append('Long recording and no photo moment given: the whole recording is averaged, which blurs the comparison.')
        bio = [x for x in near if x['decision'] != osr.NOISE]
        if bio:
            pick = max if at or out['audio']['duration'] <= 10 else (lambda v: float(np.mean(list(v))))
            probs = {c: pick(x[f'p_{c}'] for x in bio) for c in out['audio']['classes']}
            main = max((k for k in osr.DECISIONS if k != osr.NOISE), key=lambda k: counts[k])
            rep = jload(MODELS / 'audio_cnn.json') or {}
            evidence.append(dict(modality='audio', probs=probs, weight=(rep.get('test') or {}).get('known_macro_f1') or .5, decision=main))
        if weather in ('light rain', 'heavy rain', 'windy') and counts[osr.NOISE] > len(w) / 2:
            notes.append(f'{counts[osr.NOISE]} of {len(w)} sound clips are noise, which fits the {weather} you reported.')
        elif weather in ('heavy rain', 'windy') and counts[osr.UNFAMILIAR]:
            notes.append(f'{weather.capitalize()} can distort calls: treat the unfamiliar sounds here with extra care.')
    if 'image' in out:
        r = out['image']['result']
        rep = jload(MODELS / f'image_{collection}.json') or {}
        evidence.append(dict(modality='image', probs={c: r[f'p_{c}'] for c in out['image']['classes']},
                             weight=(rep.get('test') or {}).get('test_accuracy') or .3, decision=r['decision']))
    labels = sorted(set().union(*(e['probs'] for e in evidence)) - {'empty'}) if evidence else []
    checks = {c: eco.assess(c, hour, site, 'this place') for c in labels}
    prior = {c: v[0] for c, v in checks.items()}
    if len(evidence) == 2 and not same_event:
        notes.append('Sound and photo are reported separately because you did not confirm they come from the same moment.')
        out['combined'] = None
    else:
        out['combined'] = fuse(evidence, prior) if evidence else None
    if out.get('combined') and 'audio' in out and not any(e['modality'] == 'audio' for e in evidence):
        out['combined']['reasons'] = [r if not r.startswith('no sound') else 'the sound holds only noise, so the result rests on the photo'
                                      for r in out['combined']['reasons']]
    if out.get('combined') and out['combined']['label']:
        top = out['combined']['label']
        common = json.loads(names().body)
        sc, why = checks.get(top, (1., []))
        out['combined']['ecology'] = dict(score=sc, reasons=why)
        if out['combined']['decision'] == osr.KNOWN and sc < .55:
            notes.append(f'{common.get(top, top)} is a confident match, but the time or place is unusual for it: worth a second look.')
    out['ecology'] = {c: dict(score=v[0], reasons=v[1]) for c, v in checks.items()}
    return ok(out)


# ------------------------------------------------------------------ site
if DIST.exists():
    app.mount('/assets', StaticFiles(directory=DIST / 'assets'), name='assets')


@app.get('/{path:path}', include_in_schema=False)
def site(path: str):
    if path.startswith('api/'):
        raise HTTPException(404)
    f = (DIST / path).resolve()
    if path and DIST.resolve() in f.parents and f.is_file():
        return FileResponse(f)
    index = DIST / 'index.html'
    if not index.exists():
        return JSONResponse({'error': 'site not built: run `npm run build` in app/web'}, status_code=503)
    return FileResponse(index, headers={'Cache-Control': 'no-cache'})  # hashed assets may cache; the entry page must not


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=int(os.environ.get('CANOPY_PORT', 8765)))
