"""A string renderer for the plugin tests: plays the violin only, a sine per player."""
import numpy as np


class Sine:
    own_levels = True

    def plays(self, kind):
        return kind == 'violin'

    def prepare(self, jobs):
        return {(key, n): f'sine|{desk}' for key, n, played, kind, desk in jobs}

    def render(self, jobs, seed):
        t = np.arange(4800) / 48000
        return {(key, n): np.stack([0.5 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1) for key, n, *_ in jobs}

    def gain(self, kind, nth, desk, accompanying):
        return 1.0 if accompanying else 0.5


def string_renderers():
    return {'sine': Sine()}
