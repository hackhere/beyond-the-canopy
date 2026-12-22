"""Web API checks against the real local outputs (read-only).

    .venv\\Scripts\\python.exe -m tests.test_api
"""
import io, tempfile, wave
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import app.api as A
from app.api import app

c = TestClient(app)
A.REVIEWS = Path(tempfile.mkdtemp()) / 'reviews.sqlite'   # never touch the real review log


def get(url, status=200):
    r = c.get(url)
    assert r.status_code == status, (url, r.status_code, r.text[:300])
    return r


def test_overview_and_inventory():
    o = get('/api/overview').json()
    assert o['summary']['audio_windows'] > 0 and 'audio_cnn' in o['models'] and o['live_audio_model'] == 'audio_cnn'
    assert get('/api/inventory').json()['rows']


def test_recording_media():
    rec = get('/api/recordings?source=wgh&limit=5').json()
    assert rec['total'] > 0 and len(rec['rows']) == 5
    f = rec['rows'][0]['file']
    detail = get(f'/api/recordings/{f}').json()
    assert detail['windows'] and detail['windows'][0]['time'] == 0 and 'pc1' not in detail['windows'][0]
    png = get(f'/api/spectrogram/{f}?t0=0&t1=10&width=800').content
    assert Image.open(io.BytesIO(png)).size == (800, 192)
    with wave.open(io.BytesIO(get(f'/api/audio/{f}?t0=0&dur=2').content)) as w:
        assert w.getframerate() == 16000 and w.getnframes() == 32000


def test_images_and_boxes():
    im = get('/api/images?collection=swg&limit=4').json()
    r = im['rows'][0]
    assert 'path' not in r and r['width'] > 0 and isinstance(r['boxes'], list)
    jpg = get(f"/api/image/swg/{r['file']}?w=320").content
    assert max(Image.open(io.BytesIO(jpg)).size) <= 320


def test_rest():
    assert get('/api/clusters').json()
    cid = get('/api/clusters').json()[0]['cluster']
    assert get(f'/api/clusters/{cid}').json()['members']
    assert len(get('/api/embedding?n=500').json()) > 100
    assert get('/api/queue?limit=5').json()['audio']
    assert get('/api/fusion').json()['event']
    assert get('/api/ecology').json()['recordings']


def test_paths_cannot_escape():
    for url in ['/api/spectrogram/..%2F..%2FREADME.md', '/api/audio/..%5C..%5Crequirements.txt',
                '/api/image/swg/..%2F..%2F..%2FREADME.md', '/api/recordings/nope.flac']:
        assert c.get(url).status_code in (404, 422), url


def test_live_analysis():
    buf = io.BytesIO()
    Image.new('RGB', (320, 240), (40, 90, 40)).save(buf, 'JPEG')
    r = c.post('/api/analyse?collection=swg', files={'file': ('x.jpg', buf.getvalue(), 'image/jpeg')})
    assert r.status_code == 200 and r.json()['result']['decision'], r.text[:300]
    assert c.post('/api/analyse', files={'file': ('x.exe', b'MZ', 'application/octet-stream')}).status_code == 415
    assert c.post('/api/analyse', files={'file': ('x.wav', b'not audio', 'audio/wav')}).status_code == 422


def test_names_and_photo_groups():
    assert get('/api/names').json()['rewbul'] == 'Red-whiskered Bulbul'
    groups = get('/api/image-clusters').json()
    assert isinstance(groups, list) and all(isinstance(g['files'], list) for g in groups)
    assert get('/api/ecology').json()['habitat']['site']['tree cover'] > .5


def test_review_workflow():
    w = get('/api/queue?limit=1').json()['audio'][0]
    item = f"{w['file']}@{w['time']}"
    r = c.post('/api/reviews', json=dict(kind='audio', item=item, status='investigate', note='odd whistle', reviewer='t'))
    assert r.status_code == 200 and r.json()['status'] == 'investigate', r.text
    c.post('/api/reviews', json=dict(kind='audio', item=item, status='confirmed'))
    hist = get(f'/api/reviews?kind=audio&item={item}').json()
    assert [h['status'] for h in hist] == ['confirmed', 'investigate']
    assert [x['status'] for x in get('/api/reviews').json()] == ['confirmed']   # latest per item
    rep = get(f'/api/report?kind=audio&item={item}').text
    assert 'odd whistle' in rep and w['decision'] in rep
    assert 'odd whistle' in get('/api/reviews.csv').text
    for bad in [dict(kind='audio', item=item, status='maybe'), dict(kind='x', item=item, status='confirmed'),
                dict(kind='audio', item='nope.flac@1', status='confirmed'), dict(kind='audio', item='no-at-sign', status='confirmed')]:
        assert c.post('/api/reviews', json=bad).status_code in (400, 404), bad
    assert c.get('/api/report?kind=audio&item=nope.flac@1').status_code == 404


def test_ghost_population():
    g = get('/api/ghost').json()
    plan = g['summary']['verification']
    chosen = [v for v in g['verification'] if v['chosen']]
    assert sorted(v['site_id'] for v in chosen) == sorted(plan['sites'])
    assert sum(v['audit_cost'] for v in chosen) <= 30 and min(plan['by_region'].values()) >= 2
    assert {t['region'] for t in g['trends']} == {'CENTRAL', 'NORTH', 'SOUTH'} and g['regions'][0]['priority'] == 1
    site = chosen[0]['site_id']
    rows = get(f'/api/ghost/presence?site={site}').json()
    assert len(rows) == 10 and all(r['split'] == 'BLIND' and 0 <= r['p_W3'] <= 1 for r in rows)
    assert len(get('/api/ghost/presence?split=blind&species=SP01').json()) == 60
    r = c.post('/api/reviews', json=dict(kind='ghost-site', item=site, status='investigate', note='visit in dry season'))
    assert r.status_code == 200, r.text
    rep = get(f'/api/report?kind=ghost-site&item={site}').text
    assert 'visit in dry season' in rep and 'Real loss' in rep and 'synthetic' in rep
    assert c.post('/api/reviews', json=dict(kind='ghost-site', item='SITE-999', status='confirmed')).status_code == 404


def test_combined_report():
    from canopy.common import DATA
    img = io.BytesIO()
    Image.new('RGB', (320, 240), (40, 90, 40)).save(img, 'JPEG')
    recording = 'WGH_0001_001_20181128_065000.flac'
    source = DATA / 'wgh/media' / recording
    audio = (source if source.exists() else DATA / 'starter/audio' / recording).read_bytes()
    files = {'audio': ('a.flac', audio, 'audio/flac'), 'image': ('b.jpg', img.getvalue(), 'image/jpeg')}
    form = dict(collection='inaturalist', when='2024-03-05T06:30', lat='10.3', lon='77.2', weather='heavy rain', at='12')
    d = c.post('/api/analyse/combined', files=files, data=form).json()
    assert d['combined'] is None and any('same moment' in n for n in d['notes'])   # not paired unless confirmed
    assert 'tree cover' in d['inputs']['place'] and d['inputs']['hour'] == 6
    d = c.post('/api/analyse/combined', files=files, data=dict(form, same_event='true')).json()
    assert d['combined']['decision'] and d['combined']['reasons']
    assert c.post('/api/analyse/combined', data=form).status_code == 400            # no evidence at all
    assert c.post('/api/analyse/combined', files=files, data=dict(form, lat='abc')).status_code == 400
    assert c.post('/api/analyse/combined', files=files, data=dict(form, weather='snowstorm')).status_code == 400


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
