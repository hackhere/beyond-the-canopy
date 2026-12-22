"""Small CNNs trained from random initialization, plus GPU augmentations and the contrastive loss."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class ConvNet(nn.Module):
    """4 conv blocks -> mean+max pooling -> 128-d embedding -> heads. Used for spectrograms and photos."""

    def __init__(self, in_ch, n_out, width=32, emb=128):
        super().__init__()
        chans = [width, width * 2, width * 4, width * 4]
        self.features = nn.Sequential(*[_block(i, o) for i, o in zip([in_ch] + chans[:-1], chans)])
        self.embed = nn.Sequential(nn.Dropout(.2), nn.Linear(2 * chans[-1], emb), nn.BatchNorm1d(emb), nn.ReLU())
        self.head = nn.Linear(emb, n_out)
        self.proj = nn.Sequential(nn.Linear(emb, emb), nn.ReLU(), nn.Linear(emb, 64))  # SSL only

    def forward(self, x):
        f = self.features(normalise(x))
        e = self.embed(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))
        return self.head(e), e


def normalise(x):
    # Per-example standardisation: removes recorder gain and camera exposure differences.
    return (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-3)


def nt_xent(z1, z2, t=.2):
    with torch.autocast(z1.device.type, enabled=False):   # fp16 cannot hold the -1e9 self-mask
        z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
        s = z @ z.T / t
        s.fill_diagonal_(-1e9)
    n = len(z1)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(s, target)


def mix_noise(x, noise, snr_db):
    """Add noise to log-mel x in the power domain at the given SNR (dB). Shapes (B,1,M,T)."""
    lp = lambda a: torch.logsumexp(a.flatten(1), 1) - math.log(a[0].numel())
    offset = lp(x) - lp(noise) - snr_db * math.log(10) / 10
    return torch.logaddexp(x, noise + offset.view(-1, 1, 1, 1))


def augment_audio(x, noise_bank=None, p_noise=.5):
    """Returns augmented x and a mask of which examples received environmental noise."""
    b = len(x)
    dev = x.device
    mixed = torch.zeros(b, dtype=torch.bool, device=dev)
    if noise_bank is not None and len(noise_bank):
        mixed = torch.rand(b, device=dev) < p_noise
        if mixed.any():
            n = noise_bank[torch.randint(len(noise_bank), (int(mixed.sum()),), device=dev)]
            snr = torch.empty(len(n), device=dev).uniform_(-5, 15)
            x = x.clone()
            x[mixed] = mix_noise(x[mixed], n, snr)
    x = x + torch.randn(b, 1, 1, 1, device=dev) * .5                     # gain
    shift = int(torch.randint(-3, 4, ()).item())
    x = torch.roll(x, shift, 2)                                          # small pitch shift
    x = torch.roll(x, int(torch.randint(0, x.shape[-1], ()).item()), 3)  # time shift
    m, t = x.shape[2], x.shape[3]
    f0 = torch.randint(0, m - 8, (b, 1, 1, 1), device=dev)
    fw = torch.randint(0, 8, (b, 1, 1, 1), device=dev)
    t0 = torch.randint(0, t - 30, (b, 1, 1, 1), device=dev)
    tw = torch.randint(0, 30, (b, 1, 1, 1), device=dev)
    fi = torch.arange(m, device=dev).view(1, 1, -1, 1)
    ti = torch.arange(t, device=dev).view(1, 1, 1, -1)
    mask = ((fi >= f0) & (fi < f0 + fw)) | ((ti >= t0) & (ti < t0 + tw))
    return torch.where(mask, x.mean((2, 3), keepdim=True), x), mixed


def augment_image(x):
    """Random resized crop, flip, colour jitter, blur and occlusion. x float (B,3,H,W) in [0,1]."""
    b, _, h, w = x.shape
    dev = x.device
    scale = torch.empty(b, device=dev).uniform_(.55, 1)
    cx, cy = (torch.rand(b, device=dev) * 2 - 1) * (1 - scale), (torch.rand(b, device=dev) * 2 - 1) * (1 - scale)
    flip = torch.where(torch.rand(b, device=dev) < .5, -1., 1.)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = scale * flip, scale, cx, cy
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False, padding_mode='reflection')
    x = x * torch.empty(b, 1, 1, 1, device=dev).uniform_(.6, 1.4) + torch.empty(b, 1, 1, 1, device=dev).uniform_(-.15, .15)
    grey = torch.rand(b, device=dev) < .2                                 # mimic infrared night frames
    x[grey] = x[grey].mean(1, keepdim=True).expand(-1, 3, -1, -1)
    blur = torch.rand(b, device=dev) < .25
    if blur.any():
        x[blur] = F.avg_pool2d(x[blur], 5, 1, 2, count_include_pad=False)
    occ = torch.rand(b, device=dev) < .3                                  # partial obstruction
    s = h // 3
    for i in torch.nonzero(occ).flatten().tolist():
        y0, x0 = np.random.randint(0, h - s), np.random.randint(0, w - s)
        x[i, :, y0:y0 + s, x0:x0 + s] = x[i].mean()
    return x.clamp(0, 1)


@torch.no_grad()
def infer(model, x, batch=256):
    """Batched inference on a float32 numpy array -> (logits, L2-normalised embeddings) as numpy."""
    model.eval()
    outs, embs = [], []
    for i in range(0, len(x), batch):
        z, e = model(torch.as_tensor(np.asarray(x[i:i + batch]), device=DEVICE))
        outs.append(z.float().cpu())
        embs.append(F.normalize(e.float(), dim=1).cpu())
    if not outs:
        return np.zeros((0, model.head.out_features), 'float32'), np.zeros((0, model.head.in_features), 'float32')
    return torch.cat(outs).numpy(), torch.cat(embs).numpy()


def train_loop(model, n_train, batch_fn, epochs, steps_per_epoch, lr=2e-3, log=None):
    """Generic AdamW + cosine loop. batch_fn(step) returns a scalar loss tensor."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=total, pct_start=.15)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == 'cuda')
    curve = []
    for ep in range(epochs):
        model.train()
        losses = []
        for s in range(steps_per_epoch):
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == 'cuda'):
                loss = batch_fn(ep * steps_per_epoch + s)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
        if log:
            log(ep, curve[-1])
    return curve
