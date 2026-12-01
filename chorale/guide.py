"""A guide choir: each part sung on a vowel by a simple synthesized voice, following its written dynamics
(expression.sung), to
hear a whole arrangement (every entry, the timing, the balance, the
accompaniment) in seconds before an hour of SoulX. Not a singer: no words.

Source and filter, as voices are made: a buzz at the note's pitch (harmonics
falling 12 dB an octave, as a voice's do), with vibrato that comes in a moment
after the note starts and a little unsteadiness, through the resonances of a
sung "ah" for the voice type (formant frequencies, bandwidths and levels from
the classic singers' formant tables, as in Csound's), and a breath of air.
"""
import numpy as np
from scipy.signal import lfilter

SR = 24000
# a sung "ah": (Hz, bandwidth Hz, level dB) for the first five formants, per voice type
FORMANTS = {
    'Soprano': [(800, 80, 0), (1150, 90, -6), (2900, 120, -32), (3900, 130, -20), (4950, 140, -50)],
    'Alto':    [(800, 80, 0), (1150, 90, -4), (2800, 120, -20), (3500, 130, -36), (4950, 140, -60)],
    'Tenor':   [(650, 80, 0), (1080, 90, -6), (2650, 120, -7), (2900, 130, -8), (3250, 140, -22)],
    'Bass':    [(600, 60, 0), (1040, 70, -7), (2250, 110, -9), (2450, 120, -9), (2750, 130, -20)],
}
VIBRATO = (5.5, 25.0, 0.25)   # Hz, cents, seconds into a note before it comes in
ATTACK, RELEASE = 0.06, 0.08
BREATH_DB = -30


def _resonator(x: np.ndarray, f: float, bw: float) -> np.ndarray:
    r = np.exp(-np.pi * bw / SR)
    a = [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r]
    return lfilter([1 - r], a, x)


def sing(notes: list[tuple[float, float, int]], part: str, length: float, seed: int = 0) -> np.ndarray:
    """A part's notes (start s, seconds, midi) sung on "ah" by the guide voice, mono, length seconds."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, sum(map(ord, part))]))
    buzz = np.zeros(int(length * SR))
    rate, depth, delay = VIBRATO
    for start, secs, midi in notes:
        n = int((secs + RELEASE) * SR)
        t = np.arange(n) / SR
        f0 = 440 * 2 ** ((midi - 69) / 12)
        come_in = np.clip((t - delay) / 0.3, 0, 1)
        cents = depth * come_in * np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi)) + rng.normal(0, 2.0)
        phase = 2 * np.pi * np.cumsum(f0 * 2 ** (cents / 1200)) / SR
        y = sum(np.sin(h * phase) / h ** 2 for h in range(1, int(SR / 2 / f0)))   # -12 dB an octave
        env = np.minimum(1, t / ATTACK) * np.clip((secs + RELEASE - t) / RELEASE, 0, 1)
        i = int(start * SR)
        j = min(len(buzz), i + n)
        buzz[i:j] += (y * env)[: j - i]
    voice = sum(10 ** (db / 20) * _resonator(buzz, f, bw) for f, bw, db in FORMANTS[part])
    air = _resonator(rng.standard_normal(len(buzz)), FORMANTS[part][1][0], 600) * np.convolve(np.abs(buzz), np.ones(240) / 240, 'same')
    out = voice + air * 10 ** (BREATH_DB / 20)
    return out / (np.abs(out).max() or 1)


def part_notes(parts: dict, part: str, shift: int = 0) -> tuple[list, float]:
    """A part's notes (start s, seconds, midi) on the render's timeline, and where its timeline ends."""
    from chorale.sing_parts import lead_in
    t, notes = lead_in(parts), []
    for r in parts['parts'][part]:
        if r[0] is not None: notes.append((t, r[1], r[0] + shift))
        t += r[1]
    return notes, t


def stems(parts: dict, dynamics: bool = True) -> list[tuple[np.ndarray, object, str]]:
    """Every sung part of a parts file (score_parts.py) as a guide voice, on its timeline, at its seat, following
    its written dynamics (dynamics=False leaves that to the mix, as finish.py does for a render)."""
    from chorale import room, expression
    out = []
    for part in parts['parts']:
        notes, end = part_notes(parts, part)
        voice = sing(notes, part if part in FORMANTS else 'Alto', end + 1.0)
        out.append((expression.sung(voice, SR, parts, part) if dynamics else voice, room.SECTIONS.get(part, room.SECTIONS['Alto']), part))
    return out


def write(out_dir, parts: dict, cast: dict) -> None:
    """A render's singer tracks sung by the guide voice, where room.stems_of reads them (a soloist <part>.wav, a
    section's singers <part>-<k>.wav), each moved by its cast shift; finish.py mixes them as it does a render."""
    import soundfile as sf
    from pathlib import Path
    for part, singers in cast.items():
        files = [f'{part.lower()}-{k + 1}.wav' for k in range(len(singers))] if len(singers) > 1 else [f'{part.lower()}.wav']
        for k, (f, (_, shift)) in enumerate(zip(files, singers)):
            notes, end = part_notes(parts, part, int(shift))
            sf.write(Path(out_dir) / f, sing(notes, part if part in FORMANTS else 'Alto', end + 1.0, seed=k), SR)
