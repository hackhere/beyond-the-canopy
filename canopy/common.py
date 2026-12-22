"""Shared paths, splits, feature extraction and quality checks. No learned weights here."""
import csv, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets'
MODELS = ROOT / 'models'
OUTPUTS = ROOT / 'outputs'
CACHE = ROOT / 'cache'
INCOMPLETE = ('.part', '.segment', '.building', '.partial')

SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 16000, 512, 160, 64, 150, 8000
WIN = 200           # frames per 2 s window
STEP = 100          # 1 s hop between windows
FPS = SR / HOP      # frames per second

NOISE_CATS = {'rain', 'wind', 'thunderstorm', 'engine', 'airplane', 'chainsaw', 'helicopter',
              'water_drops', 'sea_waves', 'train', 'crackling_fire', 'pouring_water'}
ANIMAL_CATS = {'dog', 'rooster', 'pig', 'cow', 'frog', 'cat', 'hen', 'insects', 'sheep', 'crow',
               'chirping_birds', 'crickets'}


def readcsv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def complete(path):
    """A media file is usable only when it exists and is not an in-progress download."""
    p = Path(path)
    return p.is_file() and p.stat().st_size > 0 and not p.name.endswith(INCOMPLETE)


def split_of(group, salt=0, val=.15, test=.15):
    """Deterministic group split. The same group always lands in the same split, so a file
    downloaded later never moves between train and test."""
    h = int(hashlib.sha1(f'{salt}:{group}'.encode()).hexdigest()[:8], 16) / 0xffffffff
    return 'test' if h < test else 'val' if h < test + val else 'train'


def wgh_meta(name):
    """WGH_<rec>_<site>_<yyyymmdd>_<hhmmss>.flac -> site, date, hour (local India time)."""
    parts = Path(name).stem.split('_')
    return dict(site=parts[2], date=parts[3], hour=int(parts[4][:2]), minute=int(parts[4][2:4]))


# ---------------------------------------------------------------- audio
def decode(path, start=None, duration=None):
    cmd = ['ffmpeg', '-v', 'error', '-nostdin']
    if start is not None:
        cmd += ['-ss', str(start)]
    if duration is not None:
        cmd += ['-t', str(duration)]
    cmd += ['-i', str(path), '-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout, dtype='<f4')


def _mel_bank():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = hz(np.linspace(mel(FMIN), mel(FMAX), N_MELS + 2))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    lo, mid, hi = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid))).astype('float32')


MEL = _mel_bank()
MEL_HZ = np.linspace(2595 * np.log10(1 + FMIN / 700), 2595 * np.log10(1 + FMAX / 700), N_MELS + 2)[1:-1]
MEL_HZ = 700 * (10 ** (MEL_HZ / 2595) - 1)


def logmel(x):
    """Waveform -> log mel power (N_MELS, frames), float32."""
    if len(x) < N_FFT:
        x = np.pad(x, (0, N_FFT - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT).astype('float32'), axis=1)) ** 2
    return np.log(spec @ MEL.T + 1e-8).T.astype('float32')


def cached_logmel(path):
    """Log-mel of a whole file, computed once and memory-mapped afterwards."""
    path = Path(path)
    out = CACHE / 'audio' / (path.stem + '.npy')
    if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, logmel(decode(path)).astype('float16'))
    return np.load(out, mmap_mode='r')


def windows(n_frames):
    """Start frames of 2 s windows every 1 s; short clips give one padded window."""
    return list(range(0, max(1, n_frames - WIN + 1), STEP))


def crop(spec, start):
    w = np.asarray(spec[:, start:start + WIN], dtype='float32')
    if w.shape[1] < WIN:
        w = np.pad(w, ((0, 0), (0, WIN - w.shape[1])), constant_values=np.log(1e-8))
    return w


def audio_quality(w):
    """Signal-processing quality flags for one log-mel window."""
    power = np.exp(w)
    energy = float(np.log10(power.mean() + 1e-12))
    frame_e = power.mean(0)
    # Peak-to-floor ratio: calls are short and loud against the background floor.
    snr = float(10 * np.log10((np.percentile(frame_e, 95) + 1e-12) / (np.percentile(frame_e, 20) + 1e-12)))
    flatness = float(np.exp(np.mean(w)) / (power.mean() + 1e-12))
    flags = []
    if energy < -7.5:
        flags.append('near-silent')
    if snr < 3:
        flags.append('low contrast')
    return dict(energy=energy, snr_db=snr, flatness=flatness, flags=flags)


# ---------------------------------------------------------------- images
def load_image(path, size):
    with Image.open(path) as im:
        im.draft('RGB', (size * 2, size * 2))
        im = ImageOps.exif_transpose(im).convert('RGB')
        return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def image_quality(path):
    with Image.open(path) as im:
        im.draft('RGB', (512, 512))
        im = ImageOps.exif_transpose(im).convert('RGB')
        g = np.asarray(im.convert('L').resize((256, 256)), dtype='float32')
        rgb = np.asarray(im.resize((64, 64)), dtype='float32')
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    sharp = float(lap.var())
    bright = float(g.mean())
    contrast = float(g.std())
    grey = float(np.abs(rgb - rgb.mean(2, keepdims=True)).mean() < 2)
    flags = []
    if sharp < 40: flags.append('blurred')
    if bright < 35: flags.append('dark')
    if bright > 225: flags.append('overexposed')
    if contrast < 18: flags.append('low contrast')
    return dict(sharpness=sharp, brightness=bright, contrast=contrast, infrared=bool(grey), flags=flags)
