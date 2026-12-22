"""Browser-based analysis plus saved results for hosting as static files (e.g. Vercel).

    cd app\\web; npm.cmd run build:static; cd ..\\..
    .\\.venv\\Scripts\\python.exe -m app.export_static        # writes app/web/dist-static/data/ and vercel.json

Each API answer the pages ask for is saved under data/<key>.<ext>, with the key rule of staticKey() in
app/web/src/lib/api.ts. The Analyse page uses local inference in the browser. Saved views include
every summary page, the review queue with its clips and photos, the top recordings' first 20 s, the camera
test-split photos, the discovery groups and the Ghost Population results. Anything else says it is offline-only.
Left out on purpose: the local review log (scientists' notes), uploads, and ESC-50/MammAlps sound (only WGH
recordings, CC BY 4.0, are published). The Credits page carries every source's credit and licence.
"""
import getpass, json, re, shutil, subprocess, sys
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient
from PIL import Image

from app.api import app

OUT = Path(__file__).parent / 'web' / 'dist-static'
DATA = OUT / 'data'
EXT = [('/spectrogram/', '.jpg'), ('/image/', '.jpg'), ('/audio/', '.mp3'), ('/fusion/frame', '.jpg')]
TOP_RECORDINGS = 30
PHOTO_W = 560   # all ~1,040 photos must fit the host's upload limit
LEAKS = re.compile(r'\b[A-Za-z]:(\\\\|/(?!/))|Users[\\/]|[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b'
                   + re.escape(getpass.getuser()) + r'\b', re.I)
c = TestClient(app)
size = {'json': 0, 'media': 0}
skipped = []


def enc(s):
    return quote(str(s), safe="-_.!~*'()")   # encodeURIComponent


def js(n):
    n = float(n)
    return str(int(n)) if n.is_integer() else repr(n)   # how JS prints a number in a template string


def key(path):
    p = re.sub(r'\?w=\d+$', '', path) if path.startswith('/image/') else path
    return re.sub(r'[^A-Za-z0-9._-]', '_', p)


def target(path):
    return DATA / (key(path) + next((e for p, e in EXT if path.startswith(p)), '.json'))


def get(path):
    """Save one JSON answer; return the parsed data (None if the API has no such item)."""
    f = target(path)
    if f.exists():
        return json.loads(f.read_text(encoding='utf8'))
    r = c.get('/api' + path)
    if r.status_code != 200:
        skipped.append(f'{path}: {r.status_code}')
        return None
    text = r.text
    assert not LEAKS.search(text), f'{path} contains a local path or personal detail'
    f.write_text(text, encoding='utf8')
    size['json'] += len(text)
    return r.json()


def media(path):
    f = target(path)
    if f.exists():
        return
    r = c.get('/api' + path)
    if r.status_code != 200:
        skipped.append(f'{path}: {r.status_code}')
        return
    if f.suffix == '.mp3':
        mp3 = subprocess.run(['ffmpeg', '-v', 'error', '-i', 'pipe:0', '-ac', '1', '-b:a', '64k', '-f', 'mp3', 'pipe:1'],
                             input=r.content, capture_output=True, check=True).stdout
        f.write_bytes(mp3)
    else:
        import io
        im = Image.open(io.BytesIO(r.content)).convert('RGB')
        im.save(f, 'JPEG', quality=80, optimize=True)
    size['media'] += f.stat().st_size


def wgh(file):
    return str(file).startswith('WGH_')   # only WGH sound is CC BY 4.0; ESC-50 and MammAlps are left out


def sound(file, t0, span):
    if wgh(file):
        media(f'/spectrogram/{enc(file)}?t0={js(t0)}&t1={js(t0 + span)}&width=1400')
        media(f'/audio/{enc(file)}?t0={js(t0)}&dur={js(min(span, 60))}')


def photo(collection, file):
    media(f'/image/{collection}/{enc(file)}?w={PHOTO_W}')


def main():
    if not (OUT / 'index.html').exists():
        sys.exit('build the site first: cd app\\web; npm.cmd run build:static')
    from app.export_inference import main as export_models
    export_models()
    shutil.rmtree(DATA, ignore_errors=True)
    DATA.mkdir(parents=True)
    for p in ['/overview', '/inventory', '/names', '/credits', '/ecology', '/fusion', '/clusters', '/image-clusters',
              '/embedding?n=5000', '/recordings?sort=priority&limit=60']:
        get(p)
    (DATA / (key('/reviews') + '.json')).write_text('[]')   # never publish the local review log
    media('/fusion/frame')

    g = get('/ghost')
    for site in sorted({v['site_id'] for v in g['verification']}):
        get(f'/ghost/presence?site={enc(site)}')

    # sounds: every list view (unfiltered; the page filters by text itself), detail + first 20 s of the top recordings
    for src in ['', 'wgh', 'wgh-unlabelled', 'esc50', 'starter-video']:
        for split in ['', 'train', 'val', 'test', 'new']:
            for sort in ['priority', 'unfamiliar', 'name']:
                get(f'/recordings?source={src}&split={split}&sort={sort}&search=&limit=300')
    files = [r['file'] for r in get('/recordings?source=wgh&split=&sort=priority&search=&limit=300')['rows'][:TOP_RECORDINGS]]
    files += [r['file'] for r in get('/recordings?source=wgh&split=test&sort=priority&limit=1')['rows']]
    for f in dict.fromkeys(files):
        rec = get(f'/recordings/{enc(f)}')
        if rec and rec['windows']:
            top = max(rec['windows'], key=lambda w: w['priority'])   # the page opens 4 s before its top moment (Recordings.tsx)
            sound(f, max(0, top['time'] - 4) if top['priority'] > 0 else 0, 20)

    # review queue: each clip's 8 s view, each photo
    q = get('/queue?limit=150')
    for it in q['audio']:
        get(f"/recordings/{enc(it['file'])}")
        sound(it['file'], max(0, it['time'] - 3), 8)
    for col in sorted({it['collection'] for it in q['images']}):
        get(f'/images?collection={col}&limit=500')
    for it in q['images']:
        photo(it['collection'], it['file'])

    # discovery: sound-group members (2 s each) and photo-group photos
    for cl in get('/clusters'):
        for m in get(f"/clusters/{cl['cluster']}?limit=12")['members']:
            sound(m['file'], m['time'], 2)
    for g in get('/image-clusters'):
        for f in g['files']:
            photo(g['collection'], f)

    # camera page: every collection x decision x split, every 'load more' page (each photo is saved once)
    for col in ['swg', 'caltech', 'inaturalist']:
        for decision in ['', 'known', 'potentially unfamiliar', 'ambiguous', 'noise / false detection']:
            for split in ['test', 'val', 'train', '']:
                offset = 0
                while True:
                    d = get(f'/images?collection={col}&decision={enc(decision)}&split={split}&limit=36&offset={offset}') or {}
                    for r in d.get('rows', []):
                        photo(r['collection'], r['file'])
                    offset += 36
                    if offset >= d.get('total', 0):
                        break

    (OUT / '.vercelignore').write_text('.env*\n.vercel\n.gitignore\n')   # the Vercel CLI writes a token to .env.local here
    (OUT / 'vercel.json').write_text(json.dumps({
        'rewrites': [{'source': '/((?!data/|assets/).*)', 'destination': '/index.html'}],   # missing data stays a 404
    }, indent=2))
    n = sum(1 for _ in DATA.iterdir())
    total = sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
    print(f'{n} files in data/: JSON {size["json"] / 2**20:.1f} MB, media {size["media"] / 2**20:.1f} MB; whole site {total / 2**20:.1f} MB')
    if skipped:
        print(f'{len(skipped)} not available:', *skipped[:10], sep='\n  ')


if __name__ == '__main__':
    main()
