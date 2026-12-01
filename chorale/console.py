"""The organ console and wind, heard: an organ is a machine, and a silent one
gives itself away. Each stop drawn or pushed in is a wooden thunk with a short
slide, a hand pulling several in quick succession; a foot lever (the appel
d'anches, a coupler) hitches down with a heavier clack; the swell pedal's
linkage creaks while the shutters move and they thump shut; the key action
clatters faintly under each chord, a pedal key with a duller knock; the blower
hums under everything; and a big chord draws the wind down for a moment,
dipping the sound.

Everything is synthesized (filtered noise and damped resonances), seeded, and
quiet: it's heard from the nave, the console up in the gallery with the pipes.
render() gives the sounds as a stereo track and the wind's dip as a gain to
multiply the organ by.
"""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 24000
LEVEL_DB = {'stop': -34, 'foot': -31, 'swell': -44, 'shut': -38, 'key': -66, 'pedal_key': -62, 'blower': -62}
# The key action is heard only through the music, from the nave: it follows the organ's own level (a running
# figure's clicks at a fixed level tick through a pp with the box shut)
STOP_GAP = (0.07, 0.13)   # seconds between the stops of one hand's change
SAG_DB, SAG_PIPES = 0.6, 8   # a chord of more than SAG_PIPES new notes dips the wind this much


def _band(x, lo, hi):
    return sosfilt(butter(2, [lo, min(hi, SR / 2 * 0.95)], 'bandpass', fs=SR, output='sos'), x)


def _db(name):
    return 10 ** (LEVEL_DB[name] / 20)


def _thunk(rng, heavy=False):
    """A drawstop's wooden thunk and slide; heavy: a foot lever's clack."""
    n = int(0.12 * SR)
    t = np.arange(n) / SR
    body = _band(rng.standard_normal(n), 90 if heavy else 140, 450 if heavy else 700) * np.exp(-t / (0.035 if heavy else 0.022))
    click = _band(rng.standard_normal(n), 1800, 4500) * np.exp(-t / 0.003)
    slide = _band(rng.standard_normal(n), 350, 1600) * np.clip(1 - t / 0.05, 0, 1) * (0 if heavy else 0.35)
    x = body / (np.abs(body).max() or 1) + 0.4 * click / (np.abs(click).max() or 1) + slide / (np.abs(slide).max() or 1) * 0.3
    return x / np.abs(x).max()


def _key(rng, pedal=False):
    n = int(0.03 * SR)
    t = np.arange(n) / SR
    x = _band(rng.standard_normal(n), 120 if pedal else 1200, 400 if pedal else 3500) * np.exp(-t / (0.008 if pedal else 0.004))
    return x / (np.abs(x).max() or 1)


def _add(track, x, t, gain, pan=0.1):
    i = int(t * SR)
    if i >= len(track) or i + len(x) <= 0: return
    j = min(len(track), i + len(x))
    a = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    track[i:j, 0] += x[:j - i] * gain * a[0] * np.sqrt(2)
    track[i:j, 1] += x[:j - i] * gain * a[1] * np.sqrt(2)


def render(notes: list, changes: list, box, length: float, seed: int = 0, organ: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(stereo console and wind sounds, the wind's gain on the organ) for an organ part: notes as played
    (accompany.Note), the registration changes [(time, stops changed, 'hand'|'foot')], the swell pedal's
    course (times, openings) or None."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
    n = int(length * SR)
    track = np.zeros((n, 2))
    for t, count, kind in changes:
        if kind == 'foot':
            _add(track, _thunk(rng, heavy=True), t, _db('foot'), pan=-0.05)
        else:
            at = t - 0.5 * STOP_GAP[1] * max(0, count - 1)
            for k in range(max(1, count)):
                _add(track, _thunk(rng), at, _db('stop') * rng.uniform(0.7, 1.0), pan=float(rng.uniform(-0.3, 0.3)))
                at += rng.uniform(*STOP_GAP)
    if box is not None:
        times, opening = np.asarray(box[0]), np.asarray(box[1])
        speed = np.abs(np.gradient(opening, times)) if len(times) > 1 else np.zeros(1)
        creak = _band(rng.standard_normal(n), 220, 950) * (1 + 0.5 * np.sin(2 * np.pi * 7 * np.arange(n) / SR))
        move = np.interp(np.arange(n) / SR, times, np.clip(speed / 1.5, 0, 1))
        track += (creak * move * _db('swell') / (np.abs(creak).max() or 1))[:, None]
        shut = np.where((opening[1:] <= 0.11) & (opening[:-1] > 0.11))[0]
        for k in shut:
            _add(track, _thunk(rng, heavy=True), float(times[k + 1]), _db('shut'))
    starts = {}
    for note in notes:
        starts.setdefault(round(note.start, 3), []).append(note)
    gain_t, gain_v = [0.0], [1.0]
    if organ is not None:   # the organ's level around each moment, 0..1 of its loudest
        env = np.sqrt(np.convolve(organ.mean(1) ** 2, np.ones(int(0.2 * SR)) / int(0.2 * SR), 'same'))
        env = env / (env.max() or 1)
    for t, chord in sorted(starts.items()):
        pedal = any(c.voice.startswith('pedal') for c in chord)
        heard = float(env[min(int(t * SR), len(env) - 1)]) if organ is not None else 1.0
        _add(track, _key(rng), t - 0.01, _db('key') * heard * min(2.0, 0.6 + 0.2 * len(chord)), pan=float(rng.uniform(-0.2, 0.2)))
        if pedal:
            _add(track, _key(rng, pedal=True), t - 0.012, _db('pedal_key') * heard, pan=0.0)
        if len(chord) > SAG_PIPES:
            gain_t += [t, t + 0.06, t + 0.25]; gain_v += [1.0, 10 ** (-SAG_DB / 20), 1.0]
    hum_t = np.arange(n) / SR
    hum = (np.sin(2 * np.pi * 50 * hum_t) + 0.5 * np.sin(2 * np.pi * 100 * hum_t)) * 0.5 + 0.3 * _band(rng.standard_normal(n), 60, 400)
    track += (hum / (np.abs(hum).max() or 1) * _db('blower'))[:, None]
    order = np.argsort(gain_t)
    gain = np.interp(np.arange(n) / SR, np.array(gain_t)[order], np.array(gain_v)[order])
    return track, gain
