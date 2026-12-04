"""The harpsichord, the piano and the guide strings, played from their
recorded notes (VCSL and VSCO-2 CE, fetched by fetch_instruments.py). Each note takes the nearest recorded note
by measured pitch (alternating takes, so repeated notes aren't identical),
retuned by resampling. The harpsichord rings while the key is held, its
string damped at key-up with the recorded release; the piano's recordings
are pedal-down, so a note lasts until the pedal lifts (the next harmony, as
accompany.py hands it over), and it plays softer and darker or louder and
brighter by velocity, as a piano does. A string note is a held, bowed note
from the softer or the louder recording by velocity, sustained for as long as
it's written (the recording looped where a note outlasts it) and let go as the
bow leaves the string.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 24000
ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / 'engine' / 'instruments'
STRINGS = ('violin', 'violins', 'violas', 'cellos', 'bass')
DAMP = {'harpsichord': 0.03, 'piano': 0.18, **{s: 0.12 for s in STRINGS}}   # seconds a note takes to stop at key-up (pedal-up, bow off)
STRING_LAYER_DB = -5.0   # the softer recording under the louder: the library normalized both
STRING_SOFT_BELOW = 0.6  # velocity under which a string note is the softer recording
STRING_SOFT_LEVEL = 0.5  # a played note's loudness (expression.LEVEL) under which it's the softer recording
LOOP_FROM_S, LOOP_FADE_S = 1.0, 0.25   # a note outlasting its recording repeats it from here, crossfaded
# The piano's recorded dynamic layers, picked by how hard a note is played:
# (velocity up to which it's used, its level). The library normalized each
# layer, so the natural step between soft and loud is put back here.
PIANO_LAYERS = [(0.45, 2, -10.0), (0.72, 3, -4.0), (1.01, 4, 0.0)]
RELEASE_DB = -6                               # the harpsichord's key-up sound, under the note
RESTRIKE_S = 0.015   # a key struck again stops its own last sound this fast: one string, not two copies of it


@lru_cache(maxsize=None)
def _map(instrument: str) -> list[dict]:
    f = DIR / instrument / 'map.json'
    if not f.exists():
        raise FileNotFoundError(f'no {instrument} samples: run scripts/install.sh (or python -m chorale.fetch_instruments)')
    return json.loads(f.read_text())


@lru_cache(maxsize=512)
def _load(instrument: str, name: str) -> np.ndarray:
    y, sr = sf.read(DIR / instrument / name, dtype='float32', always_2d=True)
    y = y[:, :2] if y.shape[1] >= 2 else np.repeat(y, 2, axis=1)
    g = np.gcd(SR, sr)
    return resample_poly(y, SR // g, sr // g, axis=0).astype(np.float32)


def _retune(x: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-3:
        return x
    ratio = 2 ** (semitones / 12)
    idx = np.arange(0, len(x) - 1, ratio)
    return np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], 1)


def _nearest(instrument: str, midi: int, release: bool, turn: int, layer: int | None = None) -> tuple[dict, float]:
    entries = [e for e in _map(instrument) if e['release'] == release]
    if layer is not None and any(e.get('layer') == layer for e in entries):
        entries = [e for e in entries if e.get('layer') == layer]
    best = min(abs(e['midi'] - midi) for e in entries)
    near = [e for e in entries if abs(e['midi'] - midi) == best]
    e = near[turn % len(near)]
    return e, midi - e['midi']


RELEASE_BELOW_DB = -10.0   # a recording's held part ends where it falls this far under its typical level


def _envelope(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.convolve((x ** 2).mean(axis=1), np.ones(int(0.05 * SR)) / int(0.05 * SR), 'same'))


ATTACK_UP_DB = -3.0      # a recording's attack is over when its level is this near its held level
ATTACK_KEEP_S = 0.015    # of the recording's own attack kept, for the bow's bite (by ear)


@lru_cache(maxsize=512)
def attack_end(instrument: str, name: str) -> int:
    """Where a recording's tone has come up (its sustained takes' soft attacks run up to half a second): a bow
    change starts its note from here, the bow change itself the articulation."""
    x = _load(instrument, name)
    a, b = held_part(x)
    env = _envelope(x)
    ref = float(np.median(env[a:b])) if b > a else float(env.max())
    up = np.nonzero(env >= ref * 10 ** (ATTACK_UP_DB / 20))[0]
    return max(0, (int(up[0]) if len(up) else 0) - int(ATTACK_KEEP_S * SR))


def held_part(x: np.ndarray) -> tuple[int, int]:
    """Where a recording's held tone runs: from LOOP_FROM_S to where it falls into its release."""
    a = int(LOOP_FROM_S * SR)
    env = _envelope(x)
    if len(env) <= a:
        return 0, len(x)
    ref = np.percentile(env[a:], 75)
    loud = np.nonzero(env[a:] >= ref * 10 ** (RELEASE_BELOW_DB / 20))[0]
    return a, a + (int(loud[-1]) if len(loud) else len(env) - a)


def sustained(x: np.ndarray, n: int) -> np.ndarray:
    """A held recording at least n samples long that never falls into its release: past the end of its held part,
    the held part again from LOOP_FROM_S, crossfaded."""
    a, b = held_part(x)
    f = int(LOOP_FADE_S * SR)
    if n <= b or b - a < 2 * f:
        return x
    out = x[:b].copy()
    body = x[a:b]
    ramp = np.linspace(0, 1, f)[:, None]
    while len(out) < n:
        joined = out[-f:] * (1 - ramp) + body[:f] * ramp
        out = np.concatenate([out[:-f], joined, body[f:]])
    return out


@lru_cache(maxsize=512)
def _held_level(instrument: str, name: str) -> float:
    """A recording's held level (RMS over its held part): the library's soft takes are 7-16 dB under its loud ones,
    so every take is brought to one level and the player's loudness curve sets the dynamic."""
    x = _load(instrument, name)
    a, b = held_part(x)
    return float(np.sqrt((x[a:b] ** 2).mean())) or 1.0


def play(notes: list, instrument: str, seed: int = 0) -> np.ndarray:
    """Stereo sound for a list of accompany.Note on the harpsichord, piano or a guide string."""
    end = max(n.end for n in notes) + 2.0
    out = np.zeros((int(end * SR), 2))
    turns = {}
    damp = int(DAMP[instrument] * SR)
    order = sorted(notes, key=lambda n: n.start)
    again = {}   # each note's key, struck again: when
    by_key = {}
    for n in order:
        by_key.setdefault(n.midi, []).append(n)
    for ks in by_key.values():
        for a, b in zip(ks, ks[1:]): again[id(a)] = b.start
    for n in order:
        turns[n.midi] = turns.get(n.midi, -1) + 1 + seed
        layer, layer_db = None, 0.0
        if instrument == 'piano':
            top, layer, layer_db = next(l for l in PIANO_LAYERS if n.velocity <= l[0])
        elif instrument in STRINGS:
            layers = sorted({e['layer'] for e in _map(instrument)})
            soft = n.velocity < STRING_SOFT_BELOW
            layer, layer_db = (layers[0], STRING_LAYER_DB) if soft else (layers[-1], 0.0)
        e, shift = _nearest(instrument, n.midi, False, turns[n.midi], layer)
        x = _retune(_load(instrument, e['file']), shift)
        held = int(max(0.05, n.end - n.start) * SR)
        if instrument in STRINGS:
            x = sustained(x, held + damp) * 10 ** ((layer_db + 4 * (n.velocity - 0.6)) / 20)
        x = x[:held + damp].copy()
        k = min(damp, len(x))
        x[len(x) - k:] *= np.linspace(1, 0, k)[:, None]
        if id(n) in again:   # struck again before it has died away: the new strike takes the string over
            cut = max(1, int((again[id(n)] - n.start) * SR))
            if cut < len(x):
                f = min(int(RESTRIKE_S * SR), len(x) - cut)
                x[cut:cut + f] *= np.linspace(1, 0, f)[:, None]
                x = x[:cut + f]
        if instrument == 'piano':   # the layer's own colour, and within it a few dB by touch
            x = x * 10 ** ((layer_db + 6 * (n.velocity - 0.6)) / 20)
        i = int(n.start * SR)
        j = min(len(out), i + len(x))
        out[i:j] += x[:j - i]
        if instrument == 'harpsichord':
            r, rshift = _nearest(instrument, n.midi, True, turns[n.midi])
            y = _retune(_load(instrument, r['file']), rshift) * 10 ** (RELEASE_DB / 20)
            a = int(n.end * SR)
            b = min(len(out), a + len(y))
            out[a:b] += y[:b - a]
    end = len(out)
    while end > 0 and np.abs(out[end - 1]).max() < 1e-5:
        end -= 1
    out = out[:end]
    return out / max(np.abs(out).max(), 1e-9) * 0.9


STRING_LEVEL_DB = 20.0   # dB across the whole loudness scale (expression.LEVEL, 0..1), centred on mf (by ear)
LEVEL_MF = 0.55
GAP_KEEP = 0.6           # a broken note sounds this much of itself before the bow leaves the string
HELD_RMS = 0.1           # every string take's held level, before the loudness curve
LEGATO_S = 0.03          # a slurred note's handover: the note before fades into it, equal power (by ear)


STEP_CENTS = 50          # a jump in a note's pitch curve this big is a finger change, not a bend
FINGER_FADE_S = 0.008    # a finger changing the note on a sounding string (by ear)


def _read(instrument: str, name: str, root_shift: float, cents: np.ndarray, from_held: bool) -> np.ndarray:
    """A recording read through at the speed that gives these cents (against the note it was sampled for, shifted
    root_shift semitones): with no attack, from where its tone is held; else from where its tone has come up."""
    speed = 2 ** ((root_shift * 100 + cents) / 1200)
    pos = np.concatenate([[0.0], np.cumsum(speed[:-1])])
    src = _load(instrument, name)
    pos += held_part(src)[0] if from_held else attack_end(instrument, name)
    x = sustained(src, int(pos[-1]) + 2) * (HELD_RMS / _held_level(instrument, name))
    return np.stack([np.interp(pos, np.arange(len(x)), x[:, c]) for c in range(2)], 1)


GRABS = Path(__file__).resolve().parent.parent / 'assets' / 'strings'
GRAB_OF = {'violin': 'GDAA', 'viola': 'CGDA', 'cello': 'CGDA', 'violins': 'GDAA', 'violas': 'CGDA', 'cellos': 'CGDA',
           'bass': 'CGDA'}   # each string's grab, low to high (the recordings are a lower string instrument's four)
GRAB_TONE_S = 0.12      # the note's tone comes in under the grab's decay over this long


@lru_cache(maxsize=8)
def _grab(name: str) -> np.ndarray:
    """A real bow catching an open string before it speaks: the crunch of a stroke started too heavy (Bruce
    Burbank's "grabby bow", Freesound 220917, CC0; the close takes, cut one to a string)."""
    import soundfile as sf
    y, sr = sf.read(GRABS / f'grab-{name}.wav')
    return y if sr == SR else np.interp(np.arange(int(len(y) * SR / sr)) * sr / SR, np.arange(len(y)), y)


def play_curves(played: list, instrument: str, seed: int = 0) -> np.ndarray:
    """Stereo sound for a string player's performance (string_player.Played): each note from the nearest recording,
    its pitch bent by the note's curve (read through the recording at a varying speed), its level by the bow's
    curve. Where the curve jumps (a finger landing late or early, the string sounding another note for a moment),
    each pitch is read from its own recording and the two crossfaded, as a finger changes a sounding string; a note
    that follows on the same string takes the string over from the one before. Not normalized: a section's players
    add up."""
    from chorale import string_faults, fault_takes
    from chorale.string_player import CURVE_HZ
    if not played:
        return np.zeros((0, 2))
    rng = np.random.default_rng(seed)
    damp = int(DAMP[instrument] * SR)
    end = max(p.end for p in played) + 2.0
    out = np.zeros((int(end * SR), 2))
    layers = sorted({e['layer'] for e in _map(instrument)})
    turns = {}
    for k, p in enumerate(played):
        nxt = played[k + 1] if k + 1 < len(played) else None
        hands_over = nxt is not None and nxt.legato
        soft = float(np.mean(p.level)) < STRING_SOFT_LEVEL
        layer = layers[0] if soft else layers[-1]
        held = max(1, int((p.end - p.start) * SR))
        if any(k == 'gap' for k, _ in p.events):
            held = max(1, int(held * GAP_KEEP))
        drop = next((at for k, at in p.events if k == 'drop'), None)
        if drop is not None:
            held = max(1, int(drop * SR))
        fade = int(LEGATO_S * SR)
        if hands_over:   # the slur goes on into the next note: this one sounds until it takes over
            held = max(1, int((nxt.start - p.start) * SR))
        n = held + (fade if hands_over else damp)
        if nxt is not None and not hands_over and nxt.string == p.string:   # the next bow takes the string over
            n = max(held, min(n, int((nxt.start - p.start + FINGER_FADE_S) * SR)))
        t_curve = np.arange(len(p.cents)) / CURVE_HZ
        t = np.arange(n) / SR
        cents = np.interp(t, t_curve, p.cents)
        # the pitch's runs between finger changes, each from its own recording
        jumps = np.nonzero(np.abs(np.diff(p.cents)) > STEP_CENTS)[0] + 1
        cuts = [0.0] + [float(j) / CURVE_HZ for j in jumps] + [n / SR + 1.0]
        y = np.zeros((n, 2))
        ff = max(1, int(FINGER_FADE_S * SR))
        for r in range(len(cuts) - 1):
            a, b = int(cuts[r] * SR), min(n, int(cuts[r + 1] * SR))
            if b <= a:
                continue
            lo, hi = max(0, a - ff // 2), min(n, b + ff // 2)
            run = p.cents[min(len(p.cents) - 1, int(cuts[r] * CURVE_HZ)):max(int(cuts[r] * CURVE_HZ) + 1,
                                                                          min(len(p.cents), int(cuts[r + 1] * CURVE_HZ)))]
            midi = p.midi + int(round(float(np.median(run)) / 100))
            turns[midi] = turns.get(midi, -1) + 1 + seed
            e, shift = _nearest(instrument, midi, False, turns[midi], layer)
            z = _read(instrument, e['file'], shift, cents[lo:hi] - (midi - p.midi) * 100, p.legato or r > 0)
            w = np.ones(hi - lo)
            if r > 0:
                w[:min(ff, len(w))] = np.sqrt(np.linspace(0, 1, min(ff, len(w))))
            if r < len(cuts) - 2 and b < n:
                k2 = min(ff, len(w))
                w[-k2:] *= np.sqrt(np.linspace(1, 0, k2))
            y[lo:hi] += z[:hi - lo] * w[:, None]
        level = np.interp(t, t_curve, p.level)
        y *= (10 ** (STRING_LEVEL_DB * (level - LEVEL_MF) / 20))[:, None]
        if hands_over:
            k = min(2 * fade, n)
            y[n - k:] *= np.sqrt(np.clip(np.linspace(1 + (k - fade) / max(fade, 1), 0, k), 0, 1))[:, None]
        else:
            k = min(damp, n - held) if n > held else min(damp, n)
            k = max(k, 1)
            y[n - k:] *= np.linspace(1, 0, k)[:, None]
        if p.legato:
            k = min(fade, n)
            y[:k] *= np.sqrt(np.linspace(0, 1, k))[:, None]
        peak = float(np.abs(y[:held]).max()) if held else 0.0
        for kind, at in p.events:
            if kind in fault_takes.CLASS_OF and p.fault_s > 0:
                # the fault itself, recorded: a note played with this fault near this pitch, shifted to it, the
                # tone coming in as the fault ends (the crunch's bow grab where Good-sounds isn't installed)
                midi = p.midi + float(np.mean(p.cents)) / 100
                g = fault_takes.take(kind, instrument, midi, p.fault_s + GRAB_TONE_S, rng)
                if g is None and kind == 'scratch' and instrument in GRAB_OF:
                    g = _grab(GRAB_OF[instrument][min(p.string, 3)])
                if g is None:
                    continue
                a = int(at * SR)
                b = min(len(y), a + len(g))
                if b <= a:
                    continue
                g = g[:b - a]
                ref = float(np.sqrt((y[a:b] ** 2).mean())) or 1e-9
                g = g / max(float(np.sqrt((g ** 2).mean())), 1e-9) * ref
                tone = np.clip((np.arange(b - a) / SR - p.fault_s) / GRAB_TONE_S, 0, 1)
                y[a:b] = y[a:b] * tone[:, None] + (g * np.sqrt(1 - tone))[:, None]
                continue
            if kind != 'drop':
                continue
            z = string_faults.thud(peak, SR, rng)
            a = int(at * SR)
            if a + len(z) > len(y):
                y = np.concatenate([y, np.zeros((a + len(z) - len(y), 2))])
            y[a:a + len(z)] += z[:, None]
        i = int(p.start * SR)
        j = min(len(out), i + len(y))
        out[i:j] += y[:j - i]
    end = len(out)
    while end > 0 and np.abs(out[end - 1]).max() < 1e-6:
        end -= 1
    return out[:end]
