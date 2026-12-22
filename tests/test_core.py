"""Fast self-checks for the non-trivial logic. Run: python -m tests.test_core"""
import math
import numpy as np
import torch

from canopy.common import split_of, logmel, windows, WIN, audio_quality
from canopy.nets import mix_noise
from canopy.analysis import openset as osr
from canopy.analysis.fusion import fuse


def test_split_is_deterministic_and_covers_all():
    groups = [f'g{i}' for i in range(400)]
    a = [split_of(g, 3) for g in groups]
    assert a == [split_of(g, 3) for g in groups]
    share = {s: a.count(s) / len(a) for s in ('train', 'val', 'test')}
    assert .6 < share['train'] < .8 and .08 < share['test'] < .22, share


def test_features_and_windows():
    x = np.random.default_rng(0).standard_normal(16000 * 5).astype('float32') * .1
    s = logmel(x)
    assert s.shape[0] == 64 and abs(s.shape[1] - 497) <= 2
    assert windows(s.shape[1]) == [0, 100, 200] and windows(50) == [0]
    assert 'near-silent' in audio_quality(np.full((64, WIN), math.log(1e-8), 'float32'))['flags']


def test_mix_noise_hits_requested_snr():
    x = torch.randn(4, 1, 64, 200)
    n = torch.randn(4, 1, 64, 200)
    m = mix_noise(x, n, torch.tensor([0., 0., 10., 10.]))
    p = lambda a: a.exp().flatten(1).mean(1)
    added = p(m) - p(x)
    snr = 10 * torch.log10(p(x) / added)
    assert torch.allclose(snr, torch.tensor([0., 0., 10., 10.]), atol=.05), snr


def test_auroc():
    assert osr.auroc(np.array([2., 3.]), np.array([0., 1.])) == 1.
    assert osr.auroc(np.array([0., 1.]), np.array([2., 3.])) == 0.
    assert abs(osr.auroc(np.array([1., 1.]), np.array([1., 1.])) - .5) < 1e-9


def test_class_conditional_novelty():
    bank = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], 'float32')
    labels = ['a', 'a', 'b', 'b']
    emb = np.array([[1, 0], [0, 1]], 'float32')                   # both look like class a / b refs
    probs = np.array([[.9, .1], [.9, .1]])                         # but the classifier says 'a' for both
    nov, idx = osr.novelty(emb, probs, bank, labels, ['a', 'b'], k=2)
    assert nov[0] < .1 < .5 < nov[1], nov                          # 'a' that looks like 'b' is novel
    assert idx.shape == (2, 2)


def test_audio_decisions():
    classes = ['a', 'b']
    th = {'class': [.5, .5], 'novelty': .3, 'bio': .5, 'noise': .5, 'bio_low': .2}
    d = lambda p, nov, flags=(): osr.decide_audio(np.array(p), classes, nov, list(flags), th)[:2]
    assert d([.9, .8, .1, .9], .1) == (osr.KNOWN, ['a', 'b'])            # overlapping calls
    assert d([.9, .1, .1, .9], .6)[0] == osr.AMBIGUOUS                     # confident but far from references
    assert d([.1, .1, .1, .9], .6)[0] == osr.UNFAMILIAR                    # biological, unlike anything known
    assert d([.1, .1, .9, .3], .6)[0] == osr.NOISE                         # rain, no animal evidence
    assert d([.1, .1, .1, .05], .6)[0] == osr.NOISE                        # background only
    assert d([.1, .1, .1, .3], .6)[0] == osr.AMBIGUOUS                     # weak evidence: never a discovery claim
    assert d([.9, .9, .1, .9], .1, ['near-silent'])[0] == osr.NOISE


def test_fusion_missing_modality_and_conflict():
    a = dict(modality='audio', probs={'x': .9, 'y': .1}, weight=.8, decision=osr.KNOWN)
    i = dict(modality='image', probs={'x': .2, 'y': .8}, weight=.8, decision=osr.KNOWN)
    assert fuse([a, None])['label'] == 'x' and 'no photo for this event' in ' '.join(fuse([a])['reasons'])
    both = fuse([a, i])
    assert both['conflict'] and both['decision'] == osr.AMBIGUOUS
    strong = fuse([a, dict(i, weight=.1)])
    assert strong['label'] == 'x' and strong['decision'] == osr.KNOWN
    assert fuse([])['decision'] == osr.AMBIGUOUS


def test_detector_boxes_follow_augmentation_and_scoring():
    from canopy.train.detector import augment, evaluate, targets
    torch.manual_seed(1); np.random.seed(1)
    x = torch.zeros(8, 3, 256, 256)
    x[:, :, int(256 * .45):int(256 * .75), int(256 * .2):int(256 * .4)] = 1   # box cx .3 cy .6 w .2 h .3
    y, out = augment(x, [np.array([[.3, .6, .2, .3]])] * 8)
    for i in range(8):
        px = (y[i, 0] > y[i, 0].max() * .5).nonzero().float() / 256
        if len(out[i]) and len(px):
            got = [(px[:, 1].min() + px[:, 1].max()).item() / 2, (px[:, 0].min() + px[:, 0].max()).item() / 2]
            assert np.allclose(got, out[i][0][:2], atol=.02), (got, out[i][0])
    heat, _, mask = targets([[[.3, .6, .2, .3]]])
    assert heat.max().item() == 1 and mask.sum().item() == 1
    recs = [dict(boxes=[[.3, .6, .2, .3], [.7, .3, .1, .1]]), dict(boxes=[])]
    perfect = evaluate([[(.9, .3, .6, .2, .3), (.8, .7, .3, .1, .1)], [(.1, .5, .5, .1, .1)]], recs, .5)
    assert perfect['ap50'] == 1 and perfect['recall'] == 1 and perfect['count_exact'] == 1 and perfect['empty_with_false_box'] == 0



def test_habitat_and_image_groups():
    from canopy.analysis.habitat import Habitat, TILE
    from canopy.analysis.cluster import summarise_images
    if TILE.exists():
        h = Habitat()
        mix = h.around(10.3, 77.2, 500)
        assert abs(sum(mix.values()) - 1) < 1e-6 and h.around(20, 80) is None   # outside the tile
        assert h.check('rewbul', None)[0] is None
        overlap, why = h.check('rewbul', {'tree cover': 1.})
        assert 0 <= overlap <= 1 and 'regional records' in why
    rows = [dict(file=f'{i}.jpg', camera='c1' if i < 3 else 'c2', novelty=.5, top='bird', truth='bird', quality_flags='', p_empty=.1) for i in range(5)]
    g = summarise_images(np.array([0, 0, 0, 1, -1]), rows, 'swg')
    assert [x['size'] for x in g] == [3, 1] and g[0]['cameras'] == 1 and not g[0]['likely_artefact']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
