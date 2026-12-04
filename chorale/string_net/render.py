"""Playing through the trained string renderer: guiding curves to mel frames (model.sample) to sound (BigVGAN v2).
Runs in the training environment (engine/strings/.venv).

Curves come from a recording (resynthesis: the model's own test, heard against the recording) or from a string
player's performance (string_player.Played), whose loudness is a level (expression.LEVEL's scale) mapped to the
decibels the model knows from the dynamics OrchideaSOL marks on its notes.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from chorale.string_net import features as F
from chorale.string_net.model import StringNet, frame_guide, sample

PROJECT = Path(__file__).resolve().parents[2]
RUNS = PROJECT / 'engine/strings/runs'
BIGVGAN = PROJECT / 'engine/strings/codecs/bigvgan'
DATA = PROJECT / 'engine/strings/data'
MARKED = {'pp': 0.2, 'mf': 0.55, 'ff': 0.85}   # expression.LEVEL of OrchideaSOL's three dynamics
RUN = 'long-1'        # the trained run --strings-renderer=neural plays with (engine/strings/runs/)


def device():
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


@lru_cache(maxsize=4)
def model(run: str, which: str = 'ema', checkpoint: str = 'last.pt'):
    """A run's network: its averaged weights (what it renders with) or its raw ones (early on, before the average
    has caught up)."""
    ck = torch.load(RUNS / run / checkpoint, map_location='cpu')
    w = ck[which] if which in ck else ck['net']
    sizes = [w[f'labels.{k}.weight'].shape[0] - 1 for k in range(len([x for x in w if x.startswith('labels.')]))]
    net = StringNet(label_sizes=sizes)   # with the label sizes it was trained with
    net.load_state_dict(ck[which] if which in ck else ck['net'])
    norm = np.load(RUNS / run / 'norm.npz')
    return net.to(device()).eval(), norm['mean'], norm['std'], ck['step']


def instruments_of(run: str) -> list:
    log = (RUNS / run / 'log.txt').read_text().splitlines()
    return next(json.loads(l)['instruments'] for l in log if l.startswith('{') and '"instruments"' in l)


def _fold_channels():
    """BigVGAN's anti-aliasing filters are grouped convolutions, one group a channel, which MPS rejects ("output
    channels > 65536"). The same filter on every channel is one ungrouped convolution with the channels folded into
    the batch: identical output, and it runs on the GPU."""
    from torch.nn import functional as Fn
    from alias_free_activation.torch import resample, filter as lowpass

    def up(self, x):
        # the transposed convolution in polyphase form: each output phase is an ordinary convolution with every
        # ratio-th tap of the filter, the phases interleaved (MPS caps a transposed convolution's output length)
        B, C, _ = x.shape
        x = Fn.pad(x, (self.pad, self.pad), mode='replicate').reshape(B * C, 1, -1)
        h = self.filter[0, 0]
        phases = []
        for p in range(self.stride):
            hp = h[p::self.stride]
            phases.append(Fn.conv1d(Fn.pad(x, (len(hp) - 1, len(hp) - 1)), hp.flip(0).view(1, 1, -1)))
        n = min(q.shape[-1] for q in phases)
        y = torch.stack([q[..., :n] for q in phases], dim=-1).reshape(B * C, 1, -1)
        full = (x.shape[-1] - 1) * self.stride + len(h)
        y = self.ratio * Fn.pad(y, (0, max(0, full - y.shape[-1])))[..., :full]
        return y.reshape(B, C, -1)[..., self.pad_left:-self.pad_right]

    def low(self, x):
        B, C, _ = x.shape
        if self.padding:
            x = Fn.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return Fn.conv1d(x.reshape(B * C, 1, -1), self.filter, stride=self.stride).reshape(B, C, -1)

    resample.UpSample1d.forward = up
    lowpass.LowPassFilter1d.forward = low


@lru_cache(maxsize=1)
def vocoder():
    sys.path.insert(0, str(BIGVGAN))
    import bigvgan
    from env import AttrDict
    h = AttrDict(json.load(open(BIGVGAN / 'config.json')))
    v = bigvgan.BigVGAN(h, use_cuda_kernel=False)
    v.load_state_dict(torch.load(BIGVGAN / 'bigvgan_generator.pt', map_location='cpu')['generator'])
    v.remove_weight_norm()
    _fold_channels()
    return v.eval().to(device())


VOICE_FRAMES, VOICE_MARGIN = 30, 16   # frames voiced at a time on the GPU, and the context either side of them:
                                      # MPS cannot convolve a sequence over 65,536 samples, and BigVGAN upsamples its
                                      # last layers to twice the audio rate: under 64 frames a chunk, margins and all


def to_sound(mel: np.ndarray) -> np.ndarray:
    """(mels, frames) to audio at 44.1 kHz, on the GPU, a chunk at a time with its context either side."""
    v = vocoder()
    T = mel.shape[1]
    out = []
    with torch.inference_mode():
        for a in range(0, T, VOICE_FRAMES):
            b = min(T, a + VOICE_FRAMES)
            lo, hi = max(0, a - VOICE_MARGIN), min(T, b + VOICE_MARGIN)
            y = v(torch.tensor(mel[:, lo:hi], dtype=torch.float32)[None].to(device()))[0, 0].cpu().numpy()
            out.append(y[(a - lo) * F.HOP:(a - lo) * F.HOP + (b - a) * F.HOP])
    return np.concatenate(out)


def play(run: str, f0, loud, onset, labels, steps=32, seed=0, which='ema') -> np.ndarray:
    """labels: one set for the whole piece, or one a frame."""
    return to_sound(play_mel(run, f0, loud, onset, labels, steps, seed, which))


SPAN_PAD_S, SPAN_JOIN_S = 0.5, 1.5   # around what sounds, and silences shorter than this kept in one stretch


def play_sounding(run: str, f0, loud, onset, labels, steps=32, seed=0, which='ema') -> np.ndarray:
    """play(), but only the stretches where something sounds (a chord's lower voice is mostly silence, a part has
    long rests): each stretch with a margin either side, the silence between left silent."""
    T = len(f0)
    sounding = (np.asarray(f0) > 0) | (np.asarray(loud) > -80)
    if not sounding.any():
        return np.zeros(T * F.HOP, dtype=np.float32)
    pad, join = int(SPAN_PAD_S * F.FRAME_HZ), int(SPAN_JOIN_S * F.FRAME_HZ)
    idx = np.nonzero(sounding)[0]
    spans, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - b > join:
            spans.append((a, b)); a = i
        b = i
    spans.append((a, b))
    out = np.zeros(T * F.HOP, dtype=np.float32)
    lab = np.asarray(labels)
    for a, b in spans:
        lo, hi = max(0, a - pad), min(T, b + pad + 1)
        y = play(run, f0[lo:hi], loud[lo:hi], onset[lo:hi], lab[lo:hi] if lab.ndim == 2 else lab, steps, int(seed + lo), which)
        y = y[:(hi - lo) * F.HOP]
        f = min(len(y), int(0.02 * F.SR))
        if lo > 0:
            y[:f] *= np.linspace(0, 1, f)
        if hi < T:
            y[-f:] *= np.linspace(1, 0, f)
        out[lo * F.HOP:lo * F.HOP + len(y)] += y
    return out


TEMPLATE_GAIN = {'bass': 2.0}   # the partials guide leaned on at render (measured on the current model's slow scale:
# the double bass's 55-110 Hz notes 78 cents off at 1, 48 at 2, 65 at 3; under 55 Hz 125 cents whatever the gain)


def play_mel(run: str, f0, loud, onset, labels, steps=32, seed=0, which='ema', template_gain=None) -> np.ndarray:
    """The model's spectrogram (mels, frames) for these curves: the GPU's part of playing; to_sound is the CPU's."""
    if template_gain is None:
        inst = F.INSTRUMENTS[int(np.asarray(labels).reshape(-1, 6)[0, 0])]
        template_gain = TEMPLATE_GAIN.get(inst, 1.0)
    net, mean, std, _ = model(run, which)
    d = device()
    t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))[None].to(d)
    guide = frame_guide(t(f0), t(loud), t(onset))
    lab = torch.tensor(np.asarray(labels, dtype=np.int64))[None].to(d)
    x = sample(net, guide, lab, steps=steps, seed=seed, template_gain=template_gain)[0].cpu().numpy()
    return (x * std[None, :] + mean[None, :]).T


@lru_cache(maxsize=4)
def loudness_of_marks(instrument: str) -> dict:
    """The median loudest frame (dB) of OrchideaSOL's ordinary notes at each marked dynamic, for this instrument."""
    abbr = {'violin': 'Vn', 'viola': 'Va', 'cello': 'Vc', 'bass': 'Cb'}[instrument]
    out = {}
    for mark in MARKED:
        vals = [float(np.load(f)['loud'].max()) for f in (DATA / 'orchidea').glob(f'{abbr}-ord-*-{mark}-*.npz')]
        out[mark] = float(np.median(vals)) if vals else -30.0
    return out


_TOP = {}


def loudness_top(instrument: str) -> float:
    """The loudest the training data holds for this instrument: the 99th percentile of every recording's frames
    within 40 dB of its loudest, all sources together (measured once, kept beside the data)."""
    if instrument not in _TOP:
        import json
        cache = DATA / 'loudness_top.json'
        tops = json.loads(cache.read_text()) if cache.exists() else {}
        if instrument not in tops:
            vals = []
            for f in DATA.glob('*/*.npz'):
                d = np.load(f)
                if F.INSTRUMENTS[int(d['labels'].reshape(-1, 6)[0, 0])] == instrument:
                    l = d['loud']; vals.append(l[l > l.max() - 40])
            tops[instrument] = float(np.percentile(np.concatenate(vals), 99)) if vals else 0.0
            cache.write_text(json.dumps(tops, indent=1))
        _TOP[instrument] = tops[instrument]
    return _TOP[instrument]


def level_to_db(level: np.ndarray, instrument: str) -> np.ndarray:
    """A level (expression.LEVEL's scale) as the renderer's loudness in dB: OrchideaSOL's measured pp, mf and ff,
    on the same slope beyond them, never past the loudest the training data holds."""
    return np.minimum(_level_to_db(level, instrument), loudness_top(instrument))


def _level_to_db(level: np.ndarray, instrument: str) -> np.ndarray:
    marks = loudness_of_marks(instrument)
    xs = [MARKED[m] for m in ('pp', 'mf', 'ff')]
    ys = [marks[m] for m in ('pp', 'mf', 'ff')]
    slope = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
    return np.interp(level, xs, ys, left=None, right=None) + np.where(level < xs[0], (level - xs[0]) * slope, 0) \
        + np.where(level > xs[-1], (level - xs[-1]) * slope, 0)


LEVEL_FLOOR = -0.5    # the quietest a sounding note's level goes (about 25 dB under pp)
RING_DB_S = {'violin': 76.0, 'viola': 78.0, 'cello': 78.0, 'bass': 47.0}   # a note dying away once the bow leaves
# it: the median fall from 10 to 40 dB under the held tone of OrchideaSOL's ordinary mf notes (measured)
RING_HEARD_DB = 40.0  # the ring's pitch held while it's within this of where the note ended
FAULT_LABEL = {'scratch': 'attack-pressure', 'squeak': 'richness-sultasto', 'bounce': 'attack-rebond',
               'bridge': 'richness-bridge', 'unsteady': 'timbre'}   # the player's faults as Good-sounds
# labels: a crunch is its over-pressed attacks; a whistle, the bow too light, nearest its playing too far over the
# fingerboard (by ear)


def curves_of_played(played, instrument: str, source='urmp', voice=0):
    """One voice of a performance (0 the top line, 1 and up a chord's lower notes) as frame curves: pitch from each
    note's pitch curve, loudness from its bow level, a start on each note's first frame; silence between; and each
    frame's labels, from its note (its string, and a fault for as long as the player's fault lasts)."""
    from chorale.string_player import CURVE_HZ
    everything = played
    played = [p for p in played if getattr(p, 'voice', 0) == voice]
    if not played:
        played = everything[:0]
    end = max(p.end for p in everything) + 0.5   # every voice the same length, to be summed
    n = int(end * F.FRAME_HZ) + 1
    f0 = np.zeros(n, dtype=np.float32)
    level = np.zeros(n, dtype=np.float32)
    inside = np.zeros(n, dtype=bool)   # frames a note covers; silence is only outside them
    onset = np.zeros(n, dtype=np.float32)
    labels = np.repeat(labels_for(instrument, source=source)[None], n, axis=0)
    for p in played:
        a, b = int(p.start * F.FRAME_HZ), int(p.end * F.FRAME_HZ)
        if b <= a:
            continue
        t = (np.arange(a, b) / F.FRAME_HZ - p.start) * CURVE_HZ
        idx = np.arange(len(p.cents))
        cents = np.interp(t, idx, p.cents)
        f0[a:b] = 440.0 * 2 ** ((p.midi + cents / 100 - 69) / 12)
        level[a:b] = np.interp(t, idx, p.level)
        inside[a:b] = True
        onset[a] = 1.0
        # the string isn't sent (this model hears a known string as the single-note libraries' sound); its
        # technique and mute are
        labels[a:b, 1] = F.TECHNIQUES.index(getattr(p, 'technique', 'ordinario'))
        labels[a:b, 2] = F.MUTES.index(getattr(p, 'mute', 'none'))
        fault = next((FAULT_LABEL[k] for k, _ in p.events if k in FAULT_LABEL), None)
        if fault and p.fault_s > 0:
            labels[a:a + max(1, int(p.fault_s * F.FRAME_HZ)), 3] = F.FAULTS.index(fault)
    # under pp (a bow change's dip, a string ringing before the bow catches it) is quieter on the same slope, not
    # silence
    loud = level_to_db(np.clip(level, LEVEL_FLOOR, 1.0), instrument)
    loud[~inside] = -90.0
    # after each note, the string rings on and dies away (the player's curves stop dead at the note's end; real
    # recordings, which the model learnt from, ring): until the next note or the ring has gone
    starts = sorted(int(p.start * F.FRAME_HZ) for p in played)
    rate = RING_DB_S[instrument] / F.FRAME_HZ
    for p in played:
        b = int(p.end * F.FRAME_HZ)
        if b <= 0 or b >= n or not inside[b - 1]:
            continue
        nxt = next((a for a in starts if a >= b), n)
        top, pitch = float(loud[b - 1]), float(f0[b - 1])
        for k in range(b, nxt):
            fall = (k - b + 1) * rate
            if fall > 60 or loud[k] > top - fall:
                break
            loud[k] = top - fall
            f0[k] = pitch if fall < RING_HEARD_DB else 0.0
            labels[k] = labels[b - 1]
    return f0, loud.astype(np.float32), onset, labels


def labels_for(instrument: str, source='urmp', string='unknown', fault='none'):
    return F.label_ids(dict(instrument=instrument, technique='ordinario', mute='none', fault=fault, string=string,
                            source=source))


def resynth(run: str, npz: Path, seconds: float, out_dir: Path):
    """A recording's own curves played by the model, beside the recording through BigVGAN: the model's test."""
    import soundfile as sf
    d = np.load(npz)
    n = int(seconds * F.FRAME_HZ)
    loud = d['loud']
    a = int(np.argmax(loud > loud.max() - 25))
    sl = slice(a, a + n)
    y = play(run, d['f0'][sl], loud[sl], d['onset'][sl], d['labels'])
    ref = to_sound(d['mel'][:, sl].astype(np.float32))
    for name, z in (('model', y), ('recording', ref)):
        sf.write(out_dir / f'{npz.stem}-{name}.wav', (z / max(np.abs(z).max(), 1e-9) * 0.9).astype(np.float32), F.SR)
