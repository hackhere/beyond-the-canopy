"""Habitat context from the ESA WorldCover 2021 land-cover map (10 m, tile N09E075, CC BY 4.0).

Reads only the 1024 x 1024 tiles it needs straight from the GeoTIFF (DEFLATE, no predictor), so no GeoTIFF
library is required. A species' habitat profile is the land cover around its regional GBIF records; a site's
profile is the land cover within a radius of its coordinate. The two are compared by overlap (0-1).
Context only: it explains and adjusts review priority, it never changes what a model heard or saw.
"""
import collections, functools, json, zlib
import numpy as np
from PIL import Image

from canopy.common import DATA, readcsv

TILE = DATA / 'ecology/worldcover-N09E075.tif'
NAMES = {10: 'tree cover', 20: 'shrubland', 30: 'grassland', 40: 'cropland', 50: 'built-up', 60: 'bare ground',
         70: 'snow and ice', 80: 'water', 90: 'wetland', 95: 'mangroves', 100: 'moss and lichen'}
LAT0, LON0, STEP, SIZE = 12.0, 75.0, 1 / 12000, 36000   # top-left corner, degrees per pixel, pixels per side
WGH_SITE = (10.3, 77.2)   # datasets/wgh/recording_location.txt: one approximate coordinate for all recordings
MIN_RECORDS = 3


class Habitat:
    def __init__(self):
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(TILE) as im:
            t = im.tag_v2
            assert t[259] == 8 and t.get(317, 1) == 1 and t[322] == t[323] == 1024, 'unexpected WorldCover encoding'
            self.offsets, self.counts = t[324], t[325]
        self.per_row = -(-SIZE // 1024)
        self.sci = {r['Species eBird Code']: r['Scientific Name'] for r in readcsv(DATA / 'wgh/species.csv')}
        self.sci.update({r['label']: r['scientific_name'] for r in readcsv(DATA / 'inaturalist/available.csv')})

    @functools.lru_cache(64)
    def _tile(self, ty, tx):
        i = ty * self.per_row + tx
        with open(TILE, 'rb') as f:
            f.seek(self.offsets[i])
            raw = f.read(self.counts[i])
        return np.frombuffer(zlib.decompress(raw), 'uint8').reshape(1024, 1024)

    @staticmethod
    def covers(lat, lon):
        return LAT0 - 3 <= lat < LAT0 and LON0 <= lon < LON0 + 3

    def around(self, lat, lon, radius_m=500):
        """Share of each land-cover type within radius_m of (lat, lon), or None outside the map."""
        if not self.covers(lat, lon):
            return None
        r_px = max(1, int(radius_m / 9.26))      # ~9.26 m per pixel north-south at this latitude
        cy, cx = int((LAT0 - lat) / STEP), int((lon - LON0) / STEP)
        step = max(1, r_px // 150)                # sample at most ~300 x 300 pixels
        ys = np.arange(max(0, cy - r_px), min(SIZE, cy + r_px + 1), step)
        xs = np.arange(max(0, cx - r_px), min(SIZE, cx + r_px + 1), step)
        yy, xx = np.meshgrid(ys, xs, indexing='ij')
        keep = (yy - cy) ** 2 + ((xx - cx) * np.cos(np.radians(lat))) ** 2 <= r_px ** 2
        yy, xx = yy[keep], xx[keep]
        vals = np.empty(len(yy), 'uint8')
        for ty, tx in set(zip((yy // 1024).tolist(), (xx // 1024).tolist())):
            m = (yy // 1024 == ty) & (xx // 1024 == tx)
            vals[m] = self._tile(ty, tx)[yy[m] % 1024, xx[m] % 1024]
        vals = vals[vals > 0]
        if not len(vals):
            return None
        c = collections.Counter(vals.tolist())
        return {NAMES.get(k, str(k)): v / len(vals) for k, v in c.most_common()}

    @functools.cached_property
    def profiles(self):
        """Scientific name -> (land-cover share around its GBIF records, number of records)."""
        recs = json.loads((DATA / 'ecology/gbif-india.json').read_text(encoding='utf8'))['results']
        acc, n = collections.defaultdict(collections.Counter), collections.Counter()
        for r in recs:
            sp, lat, lon = r.get('species'), r.get('decimalLatitude'), r.get('decimalLongitude')
            mix = self.around(lat, lon, 100) if sp and lat is not None and lon is not None else None
            if mix:
                acc[sp].update(mix)
                n[sp] += 1
        return {sp: ({k: v / n[sp] for k, v in mix.items()}, n[sp]) for sp, mix in acc.items()}

    def check(self, code, site):
        """(overlap 0-1 or None, plain-language reason) for species `code` at a site land-cover mix."""
        sci = self.sci.get(code, code)
        prof, n = self.profiles.get(sci, ({}, 0))
        if site is None:
            return None, 'no land-cover map for this place'
        if n < MIN_RECORDS:
            return None, f'only {n} regional record{"s" * (n != 1)} of this species: too few to judge habitat'
        overlap = sum(min(v, prof.get(k, 0)) for k, v in site.items())
        main = max(prof, key=prof.get)
        word = 'matches' if overlap >= .5 else 'partly matches' if overlap >= .25 else 'does not match'
        return float(overlap), (f'habitat {word} its {n} regional records (mostly {main}, {prof[main]:.0%}); '
                                f'overlap {overlap:.0%}')


def describe(site, top=3):
    return ', '.join(f'{v:.0%} {k}' for k, v in list(site.items())[:top]) if site else 'unknown'


if __name__ == '__main__':
    h = Habitat()
    site = h.around(*WGH_SITE, 5000)
    print('WGH area (5 km):', describe(site))
    for code in ('rewbul', 'gyhcaf1', 'kerlau2', 'insbab1', 'whbsho3'):
        print(code, h.check(code, site))
