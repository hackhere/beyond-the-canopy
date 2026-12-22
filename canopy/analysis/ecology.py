"""Ecological context: is a prediction plausible for this hour, region and weather?

Sources (all local): WGH expert annotations (training split only) for hour-of-day activity,
GBIF regional occurrences (Nilgiris box), Open-Meteo daily weather,
ESA WorldCover land cover (canopy/analysis/habitat.py). Context adjusts review
priority and explanations; it never overrides acoustic or visual evidence."""
import collections, json
import numpy as np

from canopy.common import DATA, readcsv, wgh_meta
from canopy.analysis.habitat import Habitat, TILE, WGH_SITE


class Ecology:
    def __init__(self, split_fn=None):
        """split_fn(filename) -> 'train'|'val'|'test'. Only training files feed the activity prior."""
        self.names = {r['Species eBird Code']: r for r in readcsv(DATA / 'wgh/species.csv')}
        self.hours = collections.defaultdict(lambda: np.ones(24))   # Laplace-smoothed
        effort = np.ones(24)
        for a in readcsv(DATA / 'wgh/annotation.csv'):
            f = a['Filename']
            if split_fn and split_fn(f) != 'train':
                continue
            h = wgh_meta(f)['hour']
            self.hours[a['Species eBird Code']][h] += 1
        for f in {a['Filename'] for a in readcsv(DATA / 'wgh/annotation.csv')}:
            effort[wgh_meta(f)['hour']] += 1
        self.effort = effort / effort.sum()
        gbif = json.loads((DATA / 'ecology/gbif-india.json').read_text(encoding='utf8'))['results']
        self.gbif = collections.Counter(r.get('species') for r in gbif if r.get('species'))
        self.gbif_total = len(gbif)
        w = json.loads((DATA / 'ecology/wgh-weather.json').read_text())['daily']
        self.weather = {d.replace('-', ''): (p, hi, lo) for d, p, hi, lo in
                        zip(w['time'], w['precipitation_sum'], w['temperature_2m_max'], w['temperature_2m_min'])}
        self.habitat = Habitat() if TILE.exists() else None
        self.wgh_site = self.habitat.around(*WGH_SITE, 5000) if self.habitat else None  # one approximate point

    def name(self, code):
        r = self.names.get(code)
        return r['Common Name'] if r else code

    def activity(self, code, hour):
        """Effort-adjusted activity at this hour relative to the species' peak hour (0-1)."""
        rate = self.hours[code] / self.hours[code].sum() / self.effort
        return float(rate[hour] / rate.max())

    def context(self, code, filename):
        """Plausibility (0-1) and plain-language reasons for species `code` in WGH file `filename`."""
        try:
            hour = wgh_meta(filename)['hour']
        except (IndexError, ValueError):
            return self.assess(code)
        return self.assess(code, hour, self.wgh_site, 'the recording area')

    def assess(self, code, hour=None, site=None, where='this place'):
        """Time of day, regional records and habitat for species `code`. Missing inputs are skipped."""
        reasons = []
        score = 1.0
        if hour is not None and code in self.names:
            act = self.activity(code, hour)
            score *= .4 + .6 * act
            reasons.append(f'{"often" if act > .3 else "rarely"} heard around {hour:02d}:00 in training recordings')
        sci = self.names.get(code, {}).get('Scientific Name') or (self.habitat.sci.get(code) if self.habitat else None)
        if sci:
            n = self.gbif.get(sci, 0)
            if n:
                reasons.append(f'{n} sighting{"s" * (n != 1)} in the regional GBIF sample')
            else:
                score *= .8
                reasons.append('not in the regional GBIF sample (a small sample, so not proof it is absent)')
        if self.habitat and site:
            overlap, why = self.habitat.check(code, site)
            reasons.append(why.replace('habitat', f'habitat at {where}', 1) if overlap is not None else why)
            if overlap is not None:
                score *= .5 + .5 * min(1., 2 * overlap)
        return float(score), reasons

    def weather_note(self, filename):
        try:
            p, hi, lo = self.weather.get(wgh_meta(filename)['date'], (None, None, None))
        except (IndexError, ValueError):
            return None, ''
        if p is None:
            return None, ''
        return p, f'{p:.1f} mm rain that day, {lo:.0f}-{hi:.0f} °C (estimated regional weather)'
