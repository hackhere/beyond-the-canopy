"""Load locally trained checkpoints and analyse audio files or images."""
import hashlib, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from canopy.common import MODELS, FPS, windows, crop, cached_logmel, logmel, decode, audio_quality, image_quality, load_image
from canopy.nets import DEVICE, ConvNet, infer
from canopy.analysis import openset as osr


def _version(path):
    return Path(path).stem + '@' + hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8]


class AudioModel:
    def __init__(self, name='audio_cnn', recalibrated=True):
        ck = torch.load(MODELS / f'{name}.pt', map_location=DEVICE, weights_only=True)
        self.cfg, self.name = ck['cfg'], name
        self.classes, self.th = self.cfg['classes'], dict(self.cfg['thresholds'])
        cal = MODELS / f'{name}-openset.json'  # validation-only cut-off update (canopy/analysis/recalibrate.py)
        self.recalibrated = recalibrated and cal.exists()
        if self.recalibrated:
            self.th.update(json.loads(cal.read_text())['thresholds'])
        self.model = ConvNet(1, len(self.cfg['heads']), width=self.cfg.get('width', 32)).to(DEVICE)
        self.model.load_state_dict(ck['state'])
        self.model.eval()
        b = np.load(MODELS / f'{name}-bank.npz')
        self.bank = b['emb'].astype('float32')
        self.labels = b['labels'].tolist()
        self.ref = list(zip(b['files'].tolist(), (b['start'] / FPS).tolist(), self.labels))
        self.version = _version(MODELS / f'{name}.pt') + ('+' + _version(cal) if self.recalibrated else '')

    def analyse_spec(self, spec):
        starts = windows(spec.shape[1])
        X = np.stack([crop(spec, s) for s in starts])[:, None]
        z, emb = infer(self.model, X)
        p = 1 / (1 + np.exp(-z))
        nov, idx = osr.novelty(emb, p[:, :len(self.classes)], self.bank, self.labels, self.classes)
        rows = []
        k = len(self.classes)
        for i, s in enumerate(starts):
            q = audio_quality(X[i, 0])
            decision, labels, reason = osr.decide_audio(p[i], self.classes, nov[i], q['flags'], self.th)
            rows.append(dict(time=s / FPS, decision=decision, labels='+'.join(labels), reason=reason,
                             **{f'p_{c}': float(p[i, j]) for j, c in enumerate(self.classes)},
                             p_noise=float(p[i, k]), p_bio=float(p[i, k + 1]), novelty=float(nov[i]),
                             snr_db=q['snr_db'], quality_flags=';'.join(q['flags']),
                             nearest=' | '.join(f'{self.ref[j][0]}@{self.ref[j][1]:.0f}s {self.ref[j][2]}' for j in idx[i][:3])))
        return rows, emb

    def analyse(self, path, cache=True):
        return self.analyse_spec(cached_logmel(path) if cache else logmel(decode(path)))


class ImageModel:
    def __init__(self, source):
        name = f'image_{source}'
        ck = torch.load(MODELS / f'{name}.pt', map_location=DEVICE, weights_only=True)
        self.cfg = ck['cfg']
        self.classes, self.th, self.size = self.cfg['classes'], self.cfg['thresholds'], self.cfg['size']
        self.model = ConvNet(3, len(self.classes), width=self.cfg.get('width', 32)).to(DEVICE)
        self.model.load_state_dict(ck['state'])
        self.model.eval()
        b = np.load(MODELS / f'{name}-bank.npz')
        self.bank = b['emb'].astype('float32')
        self.labels = b['labels'].tolist()
        self.ref = list(zip(b['files'].tolist(), self.labels))
        self.version = _version(MODELS / f'{name}.pt')

    def analyse(self, paths):
        X = np.stack([load_image(p, self.size) for p in paths])
        return self.analyse_arrays(X, [image_quality(p) for p in paths], [str(p) for p in paths])

    def analyse_arrays(self, X, quality, paths):
        """X uint8 (n, size, size, 3); quality[i] from image_quality of the source frame."""
        X = X.transpose(0, 3, 1, 2).astype('float32') / 255
        z, emb = infer(self.model, X)
        p = torch.softmax(torch.as_tensor(z), 1).numpy()
        nov, idx = osr.novelty(emb, p, self.bank, self.labels, self.classes)
        rows = []
        for i, path in enumerate(paths):
            q = quality[i]
            decision, labels, reason = osr.decide_image(p[i], self.classes, nov[i], q['flags'], self.th)
            rows.append(dict(path=str(path), decision=decision, labels='+'.join(labels), reason=reason,
                             top=self.classes[int(p[i].argmax())], confidence=float(p[i].max()), novelty=float(nov[i]),
                             **{f'p_{c}': float(p[i, j]) for j, c in enumerate(self.classes)},
                             quality_flags=';'.join(q['flags']), sharpness=q['sharpness'], brightness=q['brightness'],
                             nearest=' | '.join(f'{Path(self.ref[j][0]).name} {self.ref[j][1]}' for j in idx[i][:3])))
        return rows, emb


class AnimalDetector:
    """Class-agnostic animal boxes (models/detector.pt); each box is then classified by a collection's ImageModel."""

    def __init__(self, name='detector'):
        from canopy.train.detector import Detector
        ck = torch.load(MODELS / f'{name}.pt', map_location=DEVICE, weights_only=True)
        self.cfg, self.th = ck['cfg'], ck['cfg']['threshold']
        self.model = Detector(self.cfg['width']).to(DEVICE)
        self.model.load_state_dict(ck['state'])
        self.model.eval()
        self.version = _version(MODELS / f'{name}.pt')

    def find(self, paths):
        """-> per image: [{'score', 'box': [x, y, w, h] in source pixels}] above the validation threshold."""
        from canopy.train.detector import detect, iou
        X = torch.as_tensor(np.stack([load_image(p, self.cfg['size']) for p in paths])).permute(0, 3, 1, 2).float() / 255
        out = []
        for p, dets in zip(paths, detect(self.model, X)):
            with Image.open(p) as im:
                W, H = im.size
            kept = []
            for s, *b in sorted(dets, reverse=True):
                if s >= self.th and all(iou(b, k) < .5 for _, k in kept):
                    kept.append((s, b))
            boxes = []
            for s, (cx, cy, w, h) in kept:
                x0, y0 = max(0., (cx - w / 2) * W), max(0., (cy - h / 2) * H)
                x1, y1 = min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H)
                if x1 - x0 >= 2 and y1 - y0 >= 2:
                    boxes.append(dict(score=round(s, 3), box=[x0, y0, x1 - x0, y1 - y0]))
            out.append(boxes)
        return out

    def animals(self, paths, image_model):
        """Detected boxes with a per-animal decision from image_model (crops share the frame's quality flags)."""
        from canopy.train.image import box_crop
        res = []
        for p, found in zip(paths, self.find(paths)):
            if found:
                crops = np.stack([box_crop(p, f['box'], image_model.size) for f in found])
                rows, _ = image_model.analyse_arrays(crops, [image_quality(p)] * len(found), [str(p)] * len(found))
                for f, r in zip(found, rows):
                    f.update(decision=r['decision'], top=r['top'], confidence=round(r['confidence'], 3),
                             novelty=round(r['novelty'], 3), reason=r['reason'])
            res.append(found)
        return res
