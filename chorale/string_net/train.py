"""Training the string renderer on the built data (build.py): windows of a few seconds, rectified flow (noise at t=1,
the spectrogram at t=0, the model learning the straight path's velocity), each label now and then dropped to unknown.
Checkpoints and a log go to engine/strings/runs/<name>/; a run picks up from its last checkpoint.

    engine/strings/.venv/bin/python -m chorale.string_net.train <name> <steps> [instrument,...] [strings=4|1] [init=<run>]

The mix is chosen, not left to the hours each corpus happens to have: connected playing (URMP's phrases, how notes
join, what a piece needs) is a small share of the hours, the bow's faults a smaller one. Each instrument gets an
equal share of windows, and within it each kind of material its own (MIX). Single notes are also joined into a
window, several to it with their own labels, so a label changing from one note to the next is something the model
has seen (string and fault do, in a performance).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from chorale.string_net import features as F
from chorale.string_net.model import StringNet, frame_guide, frame_guide4

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / 'engine/strings/data'
RUNS = PROJECT / 'engine/strings/runs'
FRAMES = 512          # a training window, about 6 s
BATCH = 8
LR, WARMUP, FLOOR = 2e-4, 1000, 0.1   # peak rate, its warm-up in steps, and where the cosine decay ends (of the peak)
EMA = 0.9995          # the averaged weights kept beside the trained ones (VIOLET renders from such a copy)
DROP = 0.15           # each label's chance of being dropped to unknown in a window (VIOLET drops each condition)
DROP_SOURCE = 0.5     # the source more often: it's tangled with what the other labels say (faults only in one room,
                      # strings only in the single-note sets, connected playing only in URMP)
JOIN = 0.5            # of single-note windows, the share made of several notes joined
GAP_S = (0.0, 0.4)    # silence between joined notes
NOTE_S = (0.25, 2.0)  # a joined note's length: a recording's long note cut to a performance's (6 s fills a window)
CUT_S, CUT_DB = 0.05, 40.0   # a cut note fades this long, by this much, like a bow lifting
QUIET_DB = 40.0       # a single note's pitch track ends where it has died this far under its loudest
MIX = {'connected': 0.25, 'bach': 0.20, 'ordinary': 0.25, 'technique': 0.15, 'fault': 0.15}   # bach: solo violin with its
                      # double stops, chords, slurs and ringing strings (an instrument without it gives its share on)
HELD_OUT = ('01_Jupiter',     # never trained on: what the model is judged by (scripts/strings/evaluate.py): URMP's
            'emil-telmanyi_bwv1001_mov1', 'john-garner_bwv1002_mov1', 'oliver-colbentson_bwv1006_mov1',
            'ko-donghwi_bwv1001_mov1', 'minji-kim_bwv1003_mov1', 'silei-li_bwv1003_mov1')
                             # phrase, and the Bach recordings' first movement of each violinist who has more than one
SAVE_EVERY, SNAPSHOT_EVERY = 1000, 10000
LOW_BANDS, LOW_WEIGHT = 11, 4.0   # the lowest mel bands (under 350 Hz, 31 Hz apart) count this much more in the loss:
                                  # a cello's or bass's pitch is in how its energy splits between them, a tiny part of
                                  # an even loss over 128 bands (the model put low notes at a band's centre)
REWARM = 500          # steps to ease back in after resuming with new parts (fresh optimizer state)


def take_weights(net, state: dict) -> list[str]:
    """A new network started from another run's weights wherever a part's shape is the same (the four-string model
    from the one-line one: all but the guide's first layer); the names taken."""
    own = net.state_dict()
    taken = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(taken, strict=False)
    return sorted(taken)


def audit_failures() -> list[str]:
    """scripts/strings/audit_inputs.py's checks on the built data: what fails."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('audit_inputs', PROJECT / 'scripts/strings/audit_inputs.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    return audit.failures(quiet=True)


def gate(pending=frozenset()):
    """Training starts only when everything a performance holds reaches the renderer (render.NOT_CARRIED holds only
    what's agreed can't be: render.CANT_CARRY) and the data's audit passes; otherwise it stops and says why."""
    from chorale.string_net import render as R
    missing = sorted(set(R.NOT_CARRIED) - set(R.CANT_CARRY) - set(pending))   # a trial may name inputs awaiting
    # the user's decision (it informs the decision); a full run names none
    bad = audit_failures()
    if missing or bad:
        raise SystemExit('not training:\n' + '\n'.join(
            [f'  not carried to the renderer: {k} ({R.NOT_CARRIED[k]})' for k in missing] + [f'  audit: {b}' for b in bad]))


def kind_of(labels) -> str:
    """A recording's kind, from its labels (one set, or one a frame: a fault recording by any frame's fault)."""
    lab = np.asarray(labels).reshape(-1, 6)
    if F.SOURCES[lab[0, 5]] == 'urmp':
        return 'connected'
    if F.SOURCES[lab[0, 5]] == 'bach':
        return 'bach'
    if (lab[:, 3] != F.FAULTS.index('none')).any():
        return 'fault'
    return 'ordinary' if F.TECHNIQUES[lab[0, 1]] in ('ordinario', 'sforzato') else 'technique'


def load_all(instruments):
    items = []
    for f in sorted(DATA.glob('*/*.npz')):
        if any(h in f.stem for h in HELD_OUT):
            continue
        d = np.load(f)
        if F.INSTRUMENTS[int(d['labels'].reshape(-1, 6)[0, 0])] not in instruments:
            continue
        x = {k: d[k] for k in ('mel', 'f0', 'loud', 'onset', 'labels')}
        for k in ('pitch4', 'bowed4', 'ring4', 'start4', 'contact', 'speed', 'down', 'top_hz', 'bow_pos'):
            if k in d:
                x[k] = d[k]
        if kind_of(x['labels']) != 'connected':   # a plucked or dying note: no pitch once it has faded
            x['f0'] = np.where(x['loud'] < x['loud'].max() - QUIET_DB, 0.0, x['f0']).astype(np.float32)
        x['kind'] = kind_of(x['labels'])
        items.append(x)
    return items


def weights_of(items, instruments):
    """Each recording's chance of starting a window: instruments equal, kinds by MIX within each, frames equal
    within a kind (a kind an instrument lacks gives its share to the others)."""
    w = np.zeros(len(items))
    for inst in instruments:
        mine = [k for k, x in enumerate(items) if F.INSTRUMENTS[int(x['labels'].reshape(-1, 6)[0, 0])] == inst]
        kinds = {x: [k for k in mine if items[k]['kind'] == x] for x in MIX}
        total = sum(MIX[x] for x in MIX if kinds[x])
        for x, ks in kinds.items():
            if not ks:
                continue
            frames = np.array([items[k]['mel'].shape[1] for k in ks], dtype=float)
            w[ks] = MIX[x] / total * frames / frames.sum() / len(instruments)
    return w / w.sum()


def stats(items):
    """Each mel band's mean and spread over the data, to train on normalised frames."""
    m = np.concatenate([x['mel'].astype(np.float32) for x in items], axis=1)
    return m.mean(axis=1), m.std(axis=1) + 1e-3


def piece(x, a, n):
    """n frames of a recording from frame a, padded with its own silence past its end."""
    T = x['mel'].shape[1]
    pad = max(0, a + n - T)
    cut = lambda y, fill: np.pad(y[..., a:a + n], [(0, 0)] * (y.ndim - 1) + [(0, pad)], constant_values=fill)
    out = dict(mel=cut(x['mel'].astype(np.float32), float(x['mel'].min())), f0=cut(x['f0'], 0.0),
               loud=cut(x['loud'], float(x['loud'].min())), onset=cut(x['onset'], 0.0),
               labels=frames_of(x['labels'], a, n))
    if 'pitch4' in x:   # the instrument; the bow's contact and speed where the recording marks them (else NaN)
        out.update(pitch4=cut(x['pitch4'], 0.0), bowed4=cut(x['bowed4'], 0), ring4=cut(x['ring4'], 0),
                   start4=cut(x['start4'], 0), contact=np.full(n, float(x.get('contact', np.nan)), np.float32),
                   speed=np.full(n, float(x.get('speed', np.nan)), np.float32),
                   down=cut(x['down'], 0) if 'down' in x else np.zeros(n, np.int8),
                   bow_pos=cut(x['bow_pos'], np.nan) if 'bow_pos' in x else np.full(n, np.nan, np.float32),
                   top=np.full(n, float(x.get('top_hz', np.nan)), np.float32))
    return out


def frames_of(labels, a, n):
    """n frames of a recording's labels from frame a (one set repeated, or its own frame by frame, the last frame's
    carried past its end)."""
    if labels.ndim == 1:
        return np.repeat(labels[None], n, axis=0)
    cut = labels[a:a + n]
    return np.concatenate([cut, np.repeat(labels[-1:], n - len(cut), axis=0)]) if len(cut) < n else cut


def sounding(x):
    """A single note's frames from its start to where it has died away."""
    on = int(np.argmax(x['onset'])) if x['onset'].any() else 0
    loud = x['loud']
    end = len(loud) - int(np.argmax(loud[::-1] > loud.max() - QUIET_DB))
    return max(0, on - 2), max(on + 8, end)


def window(items, weights, rng):
    x = items[rng.choice(len(items), p=weights)]
    T = x['mel'].shape[1]
    if x['kind'] in ('connected', 'bach') or rng.random() > JOIN:
        return piece(x, int(rng.integers(0, max(1, T - FRAMES))), FRAMES)
    parts, n = [], 0   # several single notes joined, each with its own labels
    while n < FRAMES:
        a, b = sounding(x)
        b = min(b, a + int(rng.uniform(*NOTE_S) * F.FRAME_HZ))
        p = piece(x, a, b - a)
        k = min(int(CUT_S * F.FRAME_HZ), b - a)
        if k > 1:   # the cut fades (the mel is a log magnitude: a fade is a subtraction)
            ramp = np.linspace(0, CUT_DB, k)
            p['mel'][:, -k:] -= ramp * np.log(10) / 20
            p['loud'][-k:] -= ramp
        gap = int(rng.uniform(*GAP_S) * F.FRAME_HZ)
        if gap:
            g = piece(x, x['mel'].shape[1] - 1, gap)   # this note's own silence: its last, quietest frame
            g['onset'][:] = 0.0; g['f0'][:] = 0.0
            for k in ('pitch4', 'bowed4', 'ring4', 'start4'):
                if k in g:
                    g[k][:] = 0
            p = {k: np.concatenate([p[k], g[k]], axis=-1 if k != 'labels' else 0) for k in p}
        parts.append(p)
        n += p['f0'].shape[0]
        x = items[rng.choice(len(items), p=weights)]
        while x['kind'] in ('connected', 'bach'):
            x = items[rng.choice(len(items), p=weights)]
    out = {k: np.concatenate([p[k] for p in parts], axis=-1 if k != 'labels' else 0) for k in parts[0]}
    return {k: (v[..., :FRAMES] if k != 'labels' else v[:FRAMES]) for k, v in out.items()}


@__import__('functools').lru_cache(maxsize=1)
def mel_centres() -> np.ndarray:
    """Each mel band's centre frequency (Hz): its filter's peak."""
    from chorale.string_net.model import mel_basis
    b = mel_basis().numpy()
    return np.fft.rfftfreq(F.N_FFT, 1 / F.SR)[b.argmax(0)]


def batch(items, weights, mean, std, rng, strings=1, masks=False):
    """A batch of windows: normalised frames, their guide (one line's, or the instrument's), their labels, each
    label now and then dropped to unknown, and so is each of the bow's known inputs (contact, speed)."""
    ws = [window(items, weights, rng) for _ in range(BATCH)]
    mel = np.stack([((w['mel'] - mean[:, None]) / std[:, None]).T for w in ws])
    labels = np.stack([w['labels'] for w in ws]).astype(np.int64)
    for b in range(BATCH):   # dropped for the whole window, as the render may leave a label unsaid
        for k in range(labels.shape[2]):
            if rng.random() < (DROP_SOURCE if k == 5 else DROP):
                labels[b, :, k] = -1
    t = lambda key: torch.tensor(np.stack([w[key] for w in ws]), dtype=torch.float32)
    if strings == 4:
        labels[:, :, 4] = -1   # the four strings' channels carry the string; the label is never sent with them
        for w in ws:
            for k in ('contact', 'speed'):
                if rng.random() < DROP:
                    w[k] = np.full_like(w[k], np.nan)
            # the bow's direction and the kind of each start, known only in the Bach data, now and then hidden: so
            # they mean the bow, not that source (and a performance may leave them unsaid)
            if rng.random() < DROP:
                w['down'] = np.zeros_like(w['down'])
                w['bow_pos'] = np.full_like(w['bow_pos'], np.nan)   # direction and place hidden together
            if rng.random() < DROP:
                w['start4'] = np.where(w['start4'] > 0, 3, 0).astype(w['start4'].dtype)
        T = mel.shape[1]
        guide = frame_guide4(t('pitch4'), t('bowed4'), t('ring4'), t('start4'), t('loud'), t('down'),
                             t('bow_pos'), t('contact'), t('speed'))
    else:
        guide = frame_guide(t('f0'), t('loud'), t('onset'))
    out = (torch.tensor(mel, dtype=torch.float32), guide, torch.tensor(labels))
    if masks:   # the bands each window's recording holds: none above a lossy encoder's wall
        tops = [float(np.nanmin(w['top'])) if 'top' in w and np.isfinite(w['top']).any() else np.inf for w in ws]
        out += (torch.tensor(np.stack([(mel_centres() < tp).astype(np.float32) for tp in tops])),)
    return out


def rate(step, steps):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = min(1.0, (step - WARMUP) / max(1, steps - WARMUP))
    return LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * p)))


def train(name, steps, instruments, strings=4, init=None, pending=frozenset()):
    """strings: 4, the instrument (four strings and the bow), or 1, one line; init: a run whose weights a new run
    starts from wherever their shapes allow."""
    gate(pending)
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    items = load_all(instruments)
    weights = weights_of(items, instruments)
    mean, std = stats(items)
    np.savez(out / 'norm.npz', mean=mean, std=std)
    net = StringNet(strings=strings).to(dev)
    ema = StringNet(strings=strings).to(dev)
    if init and not (out / 'last.pt').exists():
        taken = take_weights(net, torch.load(RUNS / init / 'last.pt', map_location=dev)['ema'])
        print(json.dumps(dict(init=init, parts_taken=len(taken), parts=len(net.state_dict()))), file=open(out / 'log.txt', 'a'), flush=True)
    ema.load_state_dict(net.state_dict())
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    step, rewarm_from = 0, None
    if (out / 'last.pt').exists():   # pick up where the run left off
        ck = torch.load(out / 'last.pt', map_location=dev)
        missing = net.load_state_dict(ck['net'], strict=False).missing_keys
        ema.load_state_dict(ck['ema'], strict=False)
        step = ck['step']
        if missing:   # parts added since: they start at zero, the optimizer starts fresh, and the rate eases back in
            rewarm_from = step
        else:
            opt.load_state_dict(ck['opt'])
    elif init:   # a new run from another's weights: the new parts fresh, the rate eased in
        rewarm_from = 0
    band_weight = torch.ones(128, device=dev)
    band_weight[:LOW_BANDS] = LOW_WEIGHT
    band_weight = band_weight / band_weight.mean()
    rng = np.random.default_rng(step)
    log = open(out / 'log.txt', 'a')
    kinds = {k: round(float(weights[[x['kind'] == k for x in items]].sum()), 3) for k in MIX}
    print(json.dumps(dict(recordings=len(items), params=sum(p.numel() for p in net.parameters()), device=dev,
                          instruments=instruments, steps=steps, resumed_at=step, mix=kinds,
                          pending_decisions=sorted(pending))), file=log, flush=True)
    t0, run, bad = time.time(), None, 0
    while step < steps:
        for g in opt.param_groups:
            g['lr'] = rate(step, steps) * (min(1.0, (step - rewarm_from + 1) / REWARM) if rewarm_from is not None else 1.0)
        mel, guide, lab, held = (x.to(dev) for x in batch(items, weights, mean, std, rng, strings, masks=True))
        noise = torch.randn_like(mel)
        t = torch.rand(mel.shape[0], device=dev)
        xt = (1 - t[:, None, None]) * mel + t[:, None, None] * noise
        w = band_weight[None, None, :] * held[:, None, :]   # no loss above a recording's top
        # the mean over the bands each window holds (with nothing masked, the band-weighted mean as before)
        loss = (((net(xt, t, guide, lab) - (noise - mel)) ** 2) * w).sum() / (w.sum() * mel.shape[1]).clamp(min=1)
        if not torch.isfinite(loss):   # never let a broken step into the weights
            bad += 1
            opt.zero_grad()
            if bad > 20:
                print(f'step {step} stopping: {bad} non-finite losses in a row', file=log, flush=True)
                sys.exit(2)
            continue
        bad = 0
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(EMA).add_(pn, alpha=1 - EMA)
        step += 1
        run = float(loss) if run is None else 0.98 * run + 0.02 * float(loss)
        if step % 100 == 0:
            print(f'step {step} loss {run:.4f} lr {rate(step, steps):.2e} {time.time() - t0:.0f}s', file=log, flush=True)
        if step % SAVE_EVERY == 0 or step == steps:
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                            strings=strings), out / 'tmp.pt')
            (out / 'tmp.pt').replace(out / 'last.pt')
        if step % SNAPSHOT_EVERY == 0:
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), step=step, strings=strings),
                       out / f'snap-{step:06d}.pt')
    print('done', file=log, flush=True)


if __name__ == '__main__':
    pos = [a for a in sys.argv[1:] if '=' not in a]
    opt = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
    train(pos[0], int(pos[1]), pos[2].split(',') if len(pos) > 2 else F.INSTRUMENTS,
          strings=int(opt.get('strings', 4)), init=opt.get('init'),
          pending=frozenset(x for x in opt.get('pending', '').split(',') if x))
