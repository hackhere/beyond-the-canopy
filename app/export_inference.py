"""Export local Canopy inference for the static website. No media or file IDs."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from canopy.analysis.ecology import Ecology
from canopy.analysis.habitat import NAMES, SIZE
from canopy.analysis.predict import AnimalDetector, AudioModel, ImageModel
from canopy.common import MEL, MODELS, N_MELS, WIN
from canopy.train.audio import split_fn
from canopy.train.detector import G

OUT = Path(__file__).parent / 'web' / 'dist-static' / 'assets' / 'inference'


class Classifier(nn.Module):
    """Include class-specific reference distances, as in analysis/openset.py."""
    def __init__(self, model):
        super().__init__()
        self.net = model.model.cpu()
        self.audio = isinstance(model, AudioModel)
        self.ks = []
        for i, species in enumerate(model.classes):
            refs = model.bank[[species in str(label).split('+') for label in model.labels]]
            self.register_buffer(f'bank{i}', torch.from_numpy(refs.T.copy()))
            self.ks.append(min(10, len(refs)))

    def forward(self, x):
        logits, emb = self.net(x)
        emb = F.normalize(emb, dim=1)
        p = logits.sigmoid() if self.audio else logits.softmax(1)
        confidence, top = p[:, :len(self.ks)].max(1)
        distances = []
        for i, k in enumerate(self.ks):
            if k:
                sims = emb @ getattr(self, f'bank{i}')
                distances.append(1 - sims.topk(k, dim=1).values.mean(1))
            else:
                distances.append(torch.ones_like(confidence))
        dist = torch.stack(distances, 1).gather(1, top[:, None]).squeeze(1)
        return p, dist * (1.5 - confidence)


class Boxes(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model.model.cpu()

    def forward(self, x):
        out = self.net(x)
        h = out[:, :1].sigmoid()
        scores, idx = (h * (F.max_pool2d(h, 3, 1, 1) == h)).flatten(1).topk(20)
        w, height, dx, dy = [out[:, c].flatten(1).gather(1, idx) for c in range(1, 5)]
        return torch.stack([scores, (idx % G + dx) / G, (idx // G + dy) / G,
                            w.clamp(1 / G, 1), height.clamp(1 / G, 1)], 2)


def export_model(key, model):
    detector = key == 'detector'
    audio = key == 'audio'
    shape = (1, N_MELS, WIN) if audio else (3, model.cfg['size'], model.cfg['size'])
    outputs = ['boxes'] if detector else ['probs', 'novelty']
    module = Boxes(model) if detector else Classifier(model)
    path = OUT / f'{key}.onnx'
    torch.onnx.export(module.eval(), torch.zeros(1, *shape), str(path), dynamo=False,
                      input_names=['input'], output_names=outputs, opset_version=17,
                      dynamic_axes={name: {0: 'batch'} for name in ['input', *outputs]})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    asset = path.with_name(f'{key}-{digest}.onnx')
    path.replace(asset)
    print(asset.name, asset.stat().st_size, flush=True)
    entry = dict(file=asset.name, shape=shape, version=model.version, thresholds=model.th)
    if not detector:
        report = 'audio_cnn' if audio else f'image_{key}'
        metrics = json.loads((MODELS / f'{report}.json').read_text())['test']
        weight = metrics.get('known_macro_f1' if audio else 'test_accuracy') or (.5 if audio else .3)
        entry.update(classes=model.classes, weight=weight)
    return entry


def export_context(audio, species):
    eco = Ecology(split_fn(audio.cfg['split']))
    habitat = eco.habitat
    checks = {c: [eco.assess(c, hour) for hour in [*range(24), None]] for c in species}
    if not habitat:
        return dict(checks=checks)
    profiles = {c: habitat.profiles.get(habitat.sci.get(c, c), ({}, 0)) for c in species}
    # Sample every tenth pixel, one GeoTIFF block at a time. No GBIF locations are copied.
    ids = np.arange(5, SIZE, 10)
    cover = np.zeros((len(ids), len(ids)), 'uint8')
    parts = [np.flatnonzero(ids // 1024 == i) for i in range(habitat.per_row)]
    for ty, ys in enumerate(parts):
        for tx, xs in enumerate(parts):
            block = habitat._tile(ty, tx)
            cover[np.ix_(ys, xs)] = block[np.ix_(ids[ys] % 1024, ids[xs] % 1024)]
    Image.fromarray(cover).save(OUT / 'cover.png')
    return dict(checks=checks, profiles=profiles, names=NAMES)


def decimation_kernel():
    """Match the local FFmpeg 32 to 16 kHz filter used for the WGH recorder files."""
    phases = []
    for phase in [0, 1]:
        pulse = np.zeros(512, '<f4')
        pulse[256 + phase] = 1
        raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', '32000',
                                       '-ac', '1', '-i', '-', '-f', 'f32le', '-ar', '16000', '-'],
                                      input=pulse.tobytes())
        phases.append(np.frombuffer(raw, '<f4'))
    return [float(phases[i % 2][128 - i // 2]) for i in range(-32, 34)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audio = AudioModel()
    models = {'audio': export_model('audio', audio)}
    for key in ['caltech', 'swg', 'inaturalist']:
        models[key] = export_model(key, ImageModel(key))
    species = sorted({c for m in models.values() for c in m['classes']} - {'empty'})
    models['detector'] = export_model('detector', AnimalDetector())
    mel = [[[int(i), float(row[i])] for i in np.flatnonzero(row)] for row in MEL]
    data = dict(models=models, mel=mel, decimate=decimation_kernel(), context=export_context(audio, species))
    manifest = OUT / 'manifest.json'
    manifest.write_text(json.dumps(data, allow_nan=False, separators=(',', ':')), encoding='utf8')
    print('Wrote', manifest)


if __name__ == '__main__':
    main()
