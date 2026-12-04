"""The string renderer's model: VIOLET's backbone (a diffusion transformer, rectified flow, guided per frame by
adaptive layer norm with zeroed gates, AdaLN-Zero), scaled to the data and the machine, generating mel spectrogram
frames from the guiding curves (features.py).

Each frame's guide: the pitch (log2 of Hz over 440, and whether anything is pitched), the loudness, and a note's
start, run through a small convolution so a frame knows its neighbours; plus the recording's labels (instrument,
technique, mute, fault, string, source), each its own embedding. During training each label is now and then replaced
by its own "unknown" (as VIOLET drops its conditions), so at render a label can be left unsaid, and a fault label
leaned on (classifier-free guidance). Attention is local, a window either side, so a piece of any length renders as
the short windows it was trained on.
"""
import math

import torch
from torch import nn

from chorale.string_net import features as F

LABEL_SIZES = [len(F.INSTRUMENTS), len(F.TECHNIQUES), len(F.MUTES), len(F.FAULTS), len(F.STRINGS), len(F.SOURCES)]
WINDOW = 128          # frames each side a frame attends to (about 1.5 s)
HARMONICS = 40        # a note's partials drawn into its harmonic template


def mel_basis():
    """BigVGAN's mel filterbank (librosa's, at its rate, window and bands), (frequency bins, mels)."""
    import librosa
    return torch.tensor(librosa.filters.mel(sr=F.SR, n_fft=F.N_FFT, n_mels=128, fmin=0, fmax=None).T,
                        dtype=torch.float32)


def harmonic_template(f0, basis):
    """(B, T) pitch in Hz, or (B, T, strings) one a string, to (B, T, mels): where the sounding notes' partials fall
    in the mel spectrogram, each 1/k as strong, every string's together, nothing where nothing is pitched. Handed to
    the model beside the frames it makes, so it supplies the tone around the partials, not their places (DDSP's
    harmonic source; VIOLET hands pitch over as a piano roll)."""
    if f0.dim() == 3:
        spec = sum(_partials(f0[..., s], basis) for s in range(f0.shape[-1]))
        return torch.log1p(10 * (spec @ basis))
    return torch.log1p(10 * (_partials(f0, basis) @ basis))


def _partials(f0, basis):
    bins = basis.shape[0]
    k = torch.arange(1, HARMONICS + 1, device=f0.device).float()
    pos = f0[..., None] * k / (F.SR / F.N_FFT)
    lo = pos.floor()
    frac = pos - lo
    w = ((f0[..., None] > 0) & (pos < bins - 1)).float() / k
    spec = torch.zeros(*f0.shape, bins, device=f0.device)
    lo = lo.long().clamp(0, bins - 2)
    spec.scatter_add_(-1, lo, w * (1 - frac))   # each partial at its exact frequency, between its two nearest bins
    spec.scatter_add_(-1, lo + 1, w * frac)
    return spec
LOUD_REF, LOUD_SPAN = -40.0, 20.0   # dB, centred and scaled for the network


def frame_guide(f0, loud, onset):
    """(B, T) curves to (B, T, 4) inputs: log2 pitch over A440, pitched or not, loudness, a note's start."""
    pitched = (f0 > 0).float()
    lp = torch.where(f0 > 0, torch.log2(f0.clamp(min=1.0) / 440.0), torch.zeros_like(f0))
    return torch.stack([lp, pitched, (loud - LOUD_REF) / LOUD_SPAN, onset], dim=-1)


PER_STRING = 7        # a string's inputs a frame: log2 pitch over A440, sounding, bowed, ringing, and its start
                      # (a new stroke, a finger change, a start of unknown kind)
BOW = 8               # the bow's: loudness, direction (1 down, -1 up, 0 unknown), place on the bow and whether it's
                      # known, contact point and whether known, speed and whether known
GUIDE1, GUIDE4 = 4, 4 * PER_STRING + BOW


def frame_guide4(pitch, bowed, ring, start, loud, down, bow_pos, contact, speed):
    """The instrument's curves (strings4.curves, of_played) to (B, T, GUIDE4) inputs: each string's (B, 4, T)
    pitch, bowed, ringing, start; the bow's (B, T) loudness (dB), direction, place (0 frog to 1 tip), contact (share
    of the string from the bridge), speed (m/s), each of the last three NaN where unknown."""
    per = []
    for s in range(4):
        f0 = pitch[:, s]
        lp = torch.where(f0 > 0, torch.log2(f0.clamp(min=1.0) / 440.0), torch.zeros_like(f0))
        st = start[:, s]
        per += [lp, (f0 > 0).float(), bowed[:, s].float(), ring[:, s].float(),
                (st == 1).float(), (st == 2).float(), (st == 3).float()]
    known = lambda x: (torch.isfinite(x).float(), torch.nan_to_num(x, nan=0.0))
    pk, pv = known(bow_pos); ck, cv = known(contact); sk, sv = known(speed)
    bow = [(loud - LOUD_REF) / LOUD_SPAN, down.float(), pv, pk, cv * 10, ck, torch.log2(sv.clamp(min=0.01) / 0.2) * sk, sk]
    return torch.stack(per + bow, dim=-1)


NEAR = 2              # frames either side a frame's guide is read with


def near(x):
    """(B, T, C) to (B, T, C * (2 NEAR + 1)): each frame with its neighbours, as a convolution reads them (written
    out with linear layers: MPS's convolution backward fails on the layouts this model hands it)."""
    T = x.shape[1]
    padded = nn.functional.pad(x, (0, 0, NEAR, NEAR))
    return torch.cat([padded[:, k:k + T] for k in range(2 * NEAR + 1)], dim=-1)


LONG = 1024           # a sequence longer than this attends in blocks (the same window, memory by its length)
BLOCK = 256


def local_attention(q, k, v):
    """Attention to the frames within WINDOW either side, a block of queries at a time against only the keys it can
    see: the same as the masked full attention, without its length-squared memory."""
    T = q.shape[2]
    scale = 1 / math.sqrt(q.shape[-1])
    out = []
    for a in range(0, T, BLOCK):
        b = min(T, a + BLOCK)
        ka, kb = max(0, a - WINDOW), min(T, b + WINDOW)
        w = (q[:, :, a:b] @ k[:, :, ka:kb].transpose(-1, -2)) * scale
        qi = torch.arange(a, b, device=q.device)[:, None]
        ki = torch.arange(ka, kb, device=q.device)[None, :]
        w = w.masked_fill((qi - ki).abs() > WINDOW, float('-inf'))
        out.append(w.softmax(dim=-1) @ v[:, :, ka:kb])
    return torch.cat(out, dim=2)


class Rotary(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer('inv', 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, x):   # (B, H, T, D)
        t = torch.arange(x.shape[2], device=x.device).float()
        f = torch.einsum('t,d->td', t, self.inv)
        cos, sin = f.cos()[None, None], f.sin()[None, None]
        h = x.shape[-1] // 2   # the half-split form (strided slices fail backward on MPS)
        x1, x2 = x[..., :h], x[..., h:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, width, heads, mels=128):
        super().__init__()
        self.heads = heads
        # the harmonic template again at every block: a low note's pitch is in the fine split of its energy between
        # the few lowest bands, which one look at the template on the way in doesn't keep (starts at zero, so a
        # network trained without it carries on unchanged)
        self.tmpl = nn.Linear(mels, width)
        nn.init.zeros_(self.tmpl.weight); nn.init.zeros_(self.tmpl.bias)
        self.n1 = nn.LayerNorm(width, elementwise_affine=False)
        self.n2 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.rot = Rotary(width // heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.mod = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.mod.weight); nn.init.zeros_(self.mod.bias)   # AdaLN-Zero: each block starts as identity

    def forward(self, x, c, mask, template=None):
        if template is not None:
            x = x + self.tmpl(template)
        s1, b1, g1, s2, b2, g2 = self.mod(c).chunk(6, dim=-1)
        h = self.n1(x) * (1 + s1) + b1
        B, T, W = h.shape
        q, k, v = self.qkv(h).reshape(B, T, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = self.rot(q).contiguous(), self.rot(k).contiguous(), v.contiguous()
        if mask is not None:
            w = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])   # written out: the fused kernel fails backward on MPS
            a = w.masked_fill(~mask, float('-inf')).softmax(dim=-1) @ v
        else:
            a = local_attention(q, k, v)
        x = x + g1 * self.proj(a.transpose(1, 2).reshape(B, T, W))
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class StringNet(nn.Module):
    def __init__(self, mels=128, width=384, depth=8, heads=6, strings=1, label_sizes=None):
        super().__init__()
        self.mels = mels
        self.strings = strings   # 1: one line, guided by frame_guide; 4: the instrument, by frame_guide4
        self.inp = nn.Linear(2 * mels, width)   # the frames, and the harmonic template beside them
        self.register_buffer('basis', mel_basis(), persistent=False)
        self.guide1 = nn.Linear((GUIDE4 if strings == 4 else GUIDE1) * (2 * NEAR + 1), width)
        self.guide2 = nn.Linear(width * (2 * NEAR + 1), width)
        # each label's values and its unknown (the last); a run trained before a value was added keeps its own sizes
        self.label_sizes = list(label_sizes or LABEL_SIZES)
        self.labels = nn.ModuleList([nn.Embedding(n + 1, width) for n in self.label_sizes])
        self.time = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList([Block(width, heads, mels) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_mod = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, mels)
        nn.init.zeros_(self.out_mod.weight); nn.init.zeros_(self.out_mod.bias)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    @staticmethod
    def time_features(t):
        half = 128
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
        a = t[:, None] * 1000 * f[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)

    def forward(self, x, t, guide, labels, template_gain=1.0):
        """x: (B, T, mels) noisy frames; t: (B,) flow time; guide: (B, T, GUIDE1 or GUIDE4); labels: (B, T, 6) frame by frame (or
        (B, 6) for the whole window), -1 for unknown."""
        B, T, _ = x.shape
        c = self.guide2(near(nn.functional.gelu(self.guide1(near(guide)))))
        if labels.dim() == 2:
            labels = labels[:, None, :].expand(B, T, labels.shape[-1])
        for k, emb in enumerate(self.labels):
            ids = labels[..., k].clone()
            ids[ids < 0] = self.label_sizes[k]
            c = c + emb(ids)
        c = c + self.time(self.time_features(t))[:, None, :]
        i = torch.arange(T, device=x.device)
        mask = (i[None, :] - i[:, None]).abs() <= WINDOW if T <= LONG else None   # a long piece: in blocks
        if self.strings == 4:   # each string's pitch where it sounds
            lp = guide[..., 0:4 * PER_STRING:PER_STRING]
            on = guide[..., 1:4 * PER_STRING:PER_STRING]
            f0 = torch.where(on > 0, 440.0 * torch.pow(2.0, lp), torch.zeros_like(lp))
        else:
            f0 = torch.where(guide[..., 1] > 0, 440.0 * torch.pow(2.0, guide[..., 0]), torch.zeros_like(guide[..., 0]))
        template = harmonic_template(f0, self.basis) * template_gain   # leaned on at render (> 1: where partials go)
        h = self.inp(torch.cat([x, template], dim=-1))
        for b in self.blocks:
            h = b(h, c, mask, template)
        s, b = self.out_mod(c).chunk(2, dim=-1)
        return self.out(self.out_norm(h) * (1 + s) + b)


def sample(net, guide, labels, steps=32, cfg=1.0, uncond_labels=None, seed=0, template_gain=1.0):
    """Frames for these guides: from noise at t=1 to the spectrogram at t=0 by Euler steps along the learnt flow;
    with cfg > 1, leaning toward the labels given and away from uncond_labels (the same, with what's leaned on
    unknown)."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    B, T, _ = guide.shape
    x = torch.randn(B, T, net.mels, generator=g).to(guide.device)
    ts = torch.linspace(1, 0, steps + 1, device=guide.device)
    with torch.inference_mode():
        for a, b in zip(ts[:-1], ts[1:]):
            t = torch.full((B,), float(a), device=guide.device)
            v = net(x, t, guide, labels, template_gain)
            if cfg != 1.0 and uncond_labels is not None:
                u = net(x, t, guide, uncond_labels, template_gain)
                v = u + cfg * (v - u)
            x = x + (b - a) * v
    return x
