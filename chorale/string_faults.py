"""The sound of a string player dropping the bow or the instrument (string_player.py's 'drop' event), synthesized
for the guide strings: a wooden thud. A break (the bow off the string) is silence, which sampler.play_curves makes
by cutting the note. A crunch is a recorded bow grab (sampler.play_curves, assets/strings); a whistle has no sound yet.
"""
import numpy as np
from scipy.signal import lfilter

THUD_S = 0.04
THUD_HZ = (150.0, 400.0)     # a wooden body's low resonance
THUD_DB = 0.0


def thud(peak: float, sr: int, rng) -> np.ndarray:
    """A short knock through a low wooden resonance, ringing briefly."""
    n = int(0.25 * sr)
    burst = np.zeros(n)
    k = int(THUD_S * sr)
    burst[:k] = rng.normal(0, 1, k) * np.linspace(1, 0, k)
    f = rng.uniform(*THUD_HZ)
    r = np.exp(-np.pi * 60 / sr)   # a 60 Hz-wide resonance
    out = lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / sr), r * r], burst)
    return peak * 10 ** (THUD_DB / 20) * out / max(np.abs(out).max(), 1e-9)
