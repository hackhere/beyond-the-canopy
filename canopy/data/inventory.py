"""Per-source inventory: complete media, partial/stale files, storage and examples per split.

    python -m canopy.data.inventory      # writes datasets/INVENTORY.md (read-only otherwise)
"""
import collections, datetime
from pathlib import Path

from canopy.common import DATA, MODELS, ROOT, readcsv, complete

MEDIA = {'.flac', '.wav', '.jpg', '.jpeg', '.png', '.mp4'}
PARTIAL = ('.part', '.segment', '.building', '.partial')
# source folder -> split CSV(s) whose rows say which split each example is in (newest model first)
SPLITS = {'wgh': ['audio_cnn_v2-split.csv', 'audio_cnn-split.csv'], 'esc50': ['audio_cnn_v2-split.csv', 'audio_cnn-split.csv'],
          'caltech': ['image_caltech-split.csv'], 'swg': ['image_swg-split.csv'], 'inaturalist': ['image_inaturalist-split.csv']}


def size(paths):
    return sum(p.stat().st_size for p in paths)


def split_counts(src):
    for name in SPLITS.get(src, []):
        f = MODELS / name
        if f.exists():
            rows = readcsv(f)
            key = {'wgh': 'wgh', 'esc50': 'esc'}.get(src)
            if key:
                rows = [r for r in rows if r['src'] == key]
                files = {}
                for r in rows:
                    files.setdefault(r['file'], r['split'])
                c = collections.Counter(files.values())
                return name, dict(c), 'recordings' if src == 'wgh' else 'clips'
            return name, dict(collections.Counter(r['split'] for r in rows)), 'images'
    if src == 'mammalps':
        return 'mammalps/pairs.csv', dict(collections.Counter(r['split'] for r in readcsv(DATA / 'mammalps/pairs.csv'))), 'pairs'
    return None, {}, ''


def main():
    lines = ['# Dataset inventory', '', f'Generated {datetime.datetime.now().astimezone().isoformat(timespec="seconds")} by '
             '`python -m canopy.data.inventory`. Complete = media with no partial suffix; partial = '
             f'{", ".join(PARTIAL)} (never used for training). Split counts come from the named model split file.', '',
             '| Source folder | Complete media | Partial / stale | Folder size | Examples per split | Split file |',
             '|---|---:|---:|---:|---|---|']
    stale = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        files = [p for p in d.rglob('*') if p.is_file()]
        media = [p for p in files if p.suffix.lower() in MEDIA and complete(p)]
        part = [p for p in files if p.name.endswith(PARTIAL)]
        for p in part:  # a .building beside its finished file is an orphan from an interrupted run
            base = p.with_name(p.name[:-len('.building')]) if p.name.endswith('.building') else None
            if base and any(q.suffix.lower() in MEDIA for q in base.parent.glob(base.name + '.*') if q != p):
                stale.append(p)
        name, counts, unit = split_counts(d.name)
        spl = ', '.join(f'{k} {v}' for k, v in sorted(counts.items())) + (f' {unit}' if counts else '')
        lines.append(f'| {d.name} | {len(media)} | {len(part)} | {size(files) / 2**20:,.0f} MB | {spl or "-"} | {name or "-"} |')
    lines += ['', f'Stale partials with a finished twin (safe to delete after review): {len(stale)}']
    lines += [f'- {p.relative_to(ROOT).as_posix()}' for p in stale[:50]]
    out = DATA / 'INVENTORY.md'
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:len(lines)]))


if __name__ == '__main__':
    main()
