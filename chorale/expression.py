"""A part's dynamic shape: one loudness curve over the piece, from what the
score writes (score_parts.py's marks): each dynamic holds until the next; a
cresc. or dim. (written, or a hairpin) moves smoothly from where it starts to
the dynamic it leads into, or a step further if none comes or the next one is
marked subito (the swell runs up to the mark, then drops); dolce sits a little
under its dynamic. Levels run 0 (silence) to 1 (as loud as it goes). Also
where the score asks for the tune to be brought out (marcato, il canto).

The accompaniment plays to this curve: the piano's touch, the organ's stops
and its swell box (registration.py).
"""
import numpy as np

LEVEL = {'ppp': 0.1, 'pp': 0.2, 'p': 0.33, 'mp': 0.45, 'mf': 0.55, 'f': 0.7, 'ff': 0.85, 'fff': 0.95,
         'sfz': 0.75, 'sf': 0.75, 'fp': 0.33}
STEP = 0.12          # a cresc. with nowhere written to go rises by this much
DOLCE = 0.05         # dolce sits this much under its dynamic
GRID = 0.125         # quarters between the curve's points
NEAR = 1.0           # quarters: a dynamic this close to a swell's end is where it leads
UNMARKED = 'mf'
ACCENTS = {'sf': 0.25, 'sfz': 0.3, 'fz': 0.25, 'rfz': 0.2, 'fp': 0.3}   # a sforzando is its note's accent over the dynamic in
                     # force, not a new one (any orchestration treatise): this much louder, on that note
ACCENT_Q = 0.5       # quarters the accent lasts from its note's start


def _merged(marks: dict, parts: list[str]) -> dict:
    out = {'dynamics': [], 'hairpins': [], 'words': []}
    for p in parts:
        for k in out:
            out[k] += marks.get(p, {}).get(k, [])
    out['dynamics'] = sorted({round(q, 4): v for q, v in sorted(out['dynamics'])}.items())
    return {k: sorted(v) for k, v in out.items()}


class Shape:
    """level(q): how loud at score position q (quarters); marcato(q): whether the tune is brought out there."""

    def __init__(self, marks: dict, parts: list[str], total_q: float):
        m = _merged(marks, parts)
        self.q = np.arange(0, total_q + GRID, GRID)
        dyn = [(q, LEVEL[v]) for q, v in m['dynamics'] if v in LEVEL and (v not in ACCENTS or v == 'fp')]   # fp: the
        # accent, then p held
        self.accents = [(q, ACCENTS[v]) for q, v in m['dynamics'] if v in ACCENTS]
        subito = [q for q, w in m['words'] if 'subito' in w]
        is_subito = lambda q: any(abs(q - s) <= NEAR for s in subito)
        level = np.full(len(self.q), LEVEL[UNMARKED] if not dyn or dyn[0][0] > 0 else dyn[0][1])
        for q, v in dyn:
            level[self.q >= q - 1e-6] = v
        swells = [(a, b, kind) for a, b, kind in m['hairpins']]
        for q, w in m['words']:
            kind = 'dim' if ('dim' in w or 'decresc' in w) else 'cresc' if 'cresc' in w else None   # poco a poco
            # cresc., sempre dim.
            if kind:
                nxt = next((d for d, _ in dyn if d > q + 1e-6), total_q)
                swells.append((q, nxt, kind))
        for a, b, kind in sorted(swells):
            at = np.searchsorted(self.q, a - 1e-6)
            start = level[min(at, len(level) - 1)]
            target = next(((d, v) for d, v in dyn if b - NEAR <= d <= b + NEAR and d > a), None)
            up = kind == 'cresc'
            if target is None or is_subito(target[0]) or (target[1] > start) != up:
                goal, end = float(np.clip(start + (STEP if up else -STEP), 0.05, 1.0)), b
            else:
                goal, end = target[1], target[0]
            span = (self.q >= a) & (self.q < end)
            level[span] = start + (goal - start) * (self.q[span] - a) / max(end - a, GRID)
            nxt = next((d for d, _ in dyn if d >= end - 1e-6), total_q + 1)
            level[(self.q >= end) & (self.q < nxt)] = goal   # held at the swell's top until the next mark (one right at its end, a subito, takes over)
        for q, w in m['words']:
            if 'dolce' in w:
                nxt = next((d for d, _ in dyn if d > q + 1e-6), total_q + 1)
                level[(self.q >= q) & (self.q < nxt)] -= DOLCE
        self.level_at = np.clip(level, 0.03, 1.0)
        self.tune = []
        for q, w in m['words']:
            if 'marcato' in w or 'canto' in w:
                nxt = next((d for d, _ in dyn if d > q + 1e-6), total_q)
                self.tune.append((q, nxt))

    def level(self, q: float) -> float:
        return float(np.interp(q, self.q, self.level_at))

    def accent(self, q: float) -> float:
        """How much louder a sforzando makes the note at q (0 where none is written)."""
        return max([v for a, v in self.accents if a - 1e-6 <= q < a + ACCENT_Q], default=0.0)

    def marcato(self, q: float) -> bool:
        return any(a <= q < b for a, b in self.tune)


def of(parts: dict, names: list[str]) -> Shape:
    """The shape of parts `names` of a parts file (score_parts.py)."""
    return Shape(parts.get('marks', {}), names, parts['timing']['total_q'])


# A voice's dynamics, sung: louder and brighter with the level, as a singer's voice is (soft singing is darker,
# not just quieter). By ear on the guide choir.
SUNG_DB = 18.0       # dB per unit of level: pp to ff about 12 dB in the mix (by ear: more buries the pp entries)
BRIGHT_DB = 10.0     # dB more (or less) above BRIGHT_HZ per unit of level, around mf
BRIGHT_HZ = 2000
SHARED = {'Soprano': ('SA', 'S A', 'Women'), 'Alto': ('SA', 'S A', 'Women'), 'Tenor': ('TB', 'T B', 'Men'), 'Bass': ('TB', 'T B', 'Men')}


def sung(stem, sr: int, parts: dict, part: str):
    """A voice part's track shaped by its own written dynamics (and its shared staff's, where it sings from one),
    on the render's timeline: level and brightness."""
    from scipy.signal import butter, sosfilt
    from chorale.timing import TempoMap
    from chorale.sing_parts import lead_in
    names = [part] + [n for n in SHARED.get(part, ()) if n in parts.get('marks', {})]
    shape = of(parts, names)
    tm, at = TempoMap.from_json(parts['timing']), lead_in(parts)
    times = np.array([at + tm.start(q) for q in shape.q])
    level = np.interp(np.arange(len(stem)) / sr, times, shape.level_at) - LEVEL['mf']
    gain = 10 ** (SUNG_DB * level / 20)
    top = sosfilt(butter(2, BRIGHT_HZ, 'highpass', fs=sr, output='sos'), stem)
    return (stem + top * (10 ** (BRIGHT_DB * level / 20) - 1)) * gain
