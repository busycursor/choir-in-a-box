"""Notes moved onto their beats. SoulX is given each note's length but decides
for itself when a note arrives, and it drifts: an alto in early on "gan-", a
soprano late into "sollt", each part on its own, so a quartet's onsets
straggle. After a phrase is sung, each note's arrival is found in it (where
the pitch crosses halfway from the note before; after a rest, where the voice
settles on the note) and the audio between arrivals is stretched or squeezed
(WSOLA: whole pitch periods moved, nothing resynthesized) so each lands where
it was asked to: its beat, plus whatever fault choir skill wrote into the
timing on purpose. Repeated pitches have no crossing to find and ride along
between their neighbours.

Skill sets what's left: at 1, a fine choir, every arrival within TIGHT of its
beat; lower, a share of SoulX's own drift is kept (all of it by LOOSE_AT).
"""
import numpy as np
import pyworld
from scipy.signal import correlate

TIGHT = 0.015        # seconds: a 1.0 choir's arrivals land within this of the beat
LOOSE_AT = 0.2       # skill at and below which SoulX's drift is kept as sung
SEARCH = 0.3         # seconds either side of a beat an arrival is looked for
HOLD = 0.03          # seconds the pitch must stay across the halfway line to count as arrived
CONS_S, MAX_LEAD = 0.05, 0.12   # sing_parts: a syllable's consonants start this much before its beat
RATIO = (0.6, 1.6)   # how far a stretch between two arrivals may go; an arrival needing more is left as sung
FRAME, HOP = 0.005, 0.005


def beats(seg: dict) -> list[tuple[float, int, int | None]]:
    """(beat seconds in the phrase's audio, pitch, pitch before or None) for each note that starts a
    new pitch: its start in the target, plus the lead its consonants were given."""
    durs = [float(x) for x in seg['duration'].split()]
    pitches = [int(x) for x in seg['note_pitch'].split()]
    phones = seg['phoneme'].split()
    t, prev, out = seg['time'][0] / 1000, None, []
    for d, p, ph in zip(durs, pitches, phones):
        if p and p != prev:
            cons = 0
            for x in (ph[3:].split('-') if ph.startswith('en_') else []):
                if x[-1:].isdigit(): break
                cons += 1
            out.append((t + min(CONS_S * cons, MAX_LEAD), p, prev))
        prev = p if p else None
        t += d
    return out


def arrivals(audio: np.ndarray, sr: int, segs: list[dict]) -> list[tuple[float, float]]:
    """(where the note arrived, where it was asked to) for each note found, in order."""
    f0, t = pyworld.harvest(audio.astype(np.float64), sr, frame_period=FRAME * 1000)
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), np.nan)
    hold = max(1, int(HOLD / FRAME))
    out = []
    for seg in segs:
        for beat, p, q in beats(seg):
            idx = np.where((t >= beat - SEARCH) & (t <= beat + SEARCH))[0]
            for i in idx:
                w = midi[i:i + hold]
                if len(w) < hold or np.isnan(w).any(): continue
                ok = (w >= (p + q) / 2).all() if q and p > q else (w <= (p + q) / 2).all() if q else (abs(w - p) < 0.7).all()
                if ok:
                    out.append((float(t[i]), beat)); break
    kept, last = [], (-1.0, -1.0)
    for m, b in sorted(out, key=lambda x: x[1]):
        if m > last[0] + 0.05 and b > last[1] + 0.05:
            kept.append((m, b)); last = (m, b)
    return kept


def plan(found: list[tuple[float, float]], skill: float, length: float) -> list[tuple[float, float]]:
    """(input seconds, output seconds) points of the time map: each arrival moved toward its beat by skill,
    the ends fixed; an arrival whose move would stretch audio past RATIO is left as sung."""
    keep = float(np.clip((1 - skill) / (1 - LOOSE_AT), 0, 1))
    pts = [(0.0, 0.0)]
    for m, b in found:
        d = m - b
        c = b + d * keep + float(np.clip(d * (1 - keep), -TIGHT, TIGHT))
        pts.append((m, c))
    pts.append((length, length))
    changed = True
    while changed:   # drop moves that would stretch too far, until every span is within RATIO
        changed = False
        for k in range(1, len(pts) - 1):
            (a0, b0), (a1, b1), (a2, b2) = pts[k - 1], pts[k], pts[k + 1]
            r1, r2 = (b1 - b0) / max(a1 - a0, 1e-6), (b2 - b1) / max(a2 - a1, 1e-6)
            if not (RATIO[0] <= r1 <= RATIO[1] and RATIO[0] <= r2 <= RATIO[1]) and b1 != a1:
                pts[k] = (a1, a1); changed = True
    return pts


def wsola(audio: np.ndarray, sr: int, pts: list[tuple[float, float]], win: float = 0.04, tol: float = 0.008) -> np.ndarray:
    """The audio played through the time map pts (input -> output seconds, same length), by WSOLA:
    each output frame copied from near where the map says, shifted up to tol to continue the frame
    before it smoothly, Hann windows overlap-added."""
    n, hs = int(win * sr), int(win * sr) // 4
    t_in, t_out = np.array([p[0] for p in pts]) * sr, np.array([p[1] for p in pts]) * sr
    w = np.hanning(n)
    pad = np.concatenate([np.zeros(n), audio, np.zeros(2 * n)])
    out, norm = np.zeros(len(audio) + 2 * n), np.zeros(len(audio) + 2 * n)
    k, prev, delta = int(tol * sr), None, 0
    for o in range(0, len(audio), hs):
        want = int(np.interp(o, t_out, t_in)) + n
        if prev is not None:
            ref = pad[prev + hs: prev + hs + n]
            cand = pad[max(0, want - k): want + k + n]
            if len(cand) >= n and np.any(ref):
                c = correlate(cand, ref, mode='valid', method='fft')
                delta = int(np.argmax(c)) - (want - max(0, want - k))
        src = min(max(0, want + delta), len(pad) - n)
        out[o: o + n] += pad[src: src + n] * w
        norm[o: o + n] += w
        prev = src
    return (out / np.maximum(norm, 1e-6))[: len(audio)]


def ontime(audio: np.ndarray, sr: int, segs: list[dict], skill: float = 1.0) -> np.ndarray:
    """The audio of phrases segs (their times in it) with each note's arrival moved onto its beat."""
    if skill <= LOOSE_AT:
        return audio
    pts = plan(arrivals(audio, sr, segs), skill, len(audio) / sr)
    if all(abs(a - b) < 1e-4 for a, b in pts):
        return audio
    return wsola(audio, sr, pts).astype(audio.dtype)
