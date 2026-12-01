"""How well the accompanist plays (skill, 0..1: 1, the default, a fine
player; 0.6 a competent one). Applied to the notes an instrument's style
pass has made:

- Playing: performer.py. Every lateness, unevenness, wrong key and dropped
  note comes from what the music asks of the player's hands and feet against
  their limits, which shrink with skill: a fine player is near-perfect but
  still a body, a weaker one fails in the hard places first, and further
  down the piece is beyond them.
- Ornament: the style passes ask `chance()` for their trills, passing notes,
  broken chords and flourishes, so a skilled player ornaments more, and well.
- A breakdown, below BREAKDOWN_BELOW (where a player has stopped trying): a stretch played on the wrong chords,
  an abrupt stop, a few tentative notes looking for the place, and back in at
  the next phrase. Below TWICE_BELOW it can happen twice.

With a choir, where it breaks down and where it gives up on a choir that's
fallen apart come from the plan it shares with the choir (ensemble.py).

All seeded: a bad performance is as reproducible as a good one.
"""
import numpy as np

DEFAULT = 1.0
COMPETENT = 0.6         # at and above this, the style passes' human timing as it is
MISTAKES_BELOW = 0.45
BREAKDOWN_BELOW = 0.15
TWICE_BELOW = 0.07


def chance(base: float, skill: float) -> float:
    """An ornament's chance at this skill: none at 0, base at a competent player, up to twice base at 1."""
    return float(np.clip(base * (skill / COMPETENT if skill <= COMPETENT else 1 + (skill - COMPETENT) / (1 - COMPETENT)), 0, 1))


def _note(n, **kw):
    return type(n)(**{**{'start': n.start, 'end': n.end, 'midi': n.midi, 'velocity': n.velocity, 'voice': n.voice}, **kw})


def breakdown_spans(skill: float, rng, phrases: list[tuple[float, float]]) -> list[dict]:
    """Where the accompanist breaks down: a stretch of a phrase on the wrong
    chords, stopping there, and back in at the next phrase."""
    if skill >= BREAKDOWN_BELOW or len(phrases) < 3:
        return []
    count = 2 if skill < TWICE_BELOW and len(phrases) >= 5 else 1
    picks = sorted(rng.choice(np.arange(1, len(phrases) - 1), size=min(count, len(phrases) - 2), replace=False))
    out = []
    for k in picks:
        a, b = phrases[k]
        out.append({'kind': 'breakdown', 'a': a, 'b': b, 'stop': a + (b - a) * rng.uniform(0.4, 0.7),
                    'resume': phrases[k + 1][0], 'shift': int(rng.choice([-2, -1, 1, 2, 5]))})
    return out


def breakdowns(notes: list, spans: list[dict], rng) -> list:
    """Each breakdown: the right shape on the wrong chords, a stop, a few quiet
    notes looking for the place, and back in at the next phrase."""
    for sp in spans:
        a, b, stop, resume = sp['a'], sp['b'], sp['stop'], sp['resume']
        kept, tried = [], []
        for n in notes:
            if a <= n.start < stop:                 # the right shape on the wrong chords
                kept.append(_note(n, midi=n.midi + sp['shift']))
            elif stop <= n.start < resume:          # stopped
                continue
            else:
                kept.append(_note(n, end=min(n.end, stop) if n.start < stop < n.end else n.end))
        low = sorted(n.midi for n in notes if a <= n.start < b)[:1] or [48]
        t = stop + rng.uniform(0.4, 0.9)
        while t < resume - 0.3:                     # looking for the place: a few quiet, uncertain notes
            tried.append(type(notes[0])(t, t + rng.uniform(0.15, 0.4), int(low[0] + rng.choice([0, 2, 3, 5, 7, -2])),
                                        0.35, notes[0].voice))
            t += rng.uniform(0.35, 0.8)
        notes = kept + tried
    return notes


RALLY = 1.15   # how much harder the accompanist plays, carrying on alone to rally the choir


def given_up(notes: list, ev: dict) -> list:
    """The accompanist after the choir has fallen apart (ensemble.py): playing
    on harder to rally them (from rally to stop), stopping, then only its
    tries at leading them back in (each (from, to)), and back for good at
    `back` if the choir is coming back."""
    rally, stop, back, tries = ev['rally'], ev['stop'], ev.get('back'), ev.get('tries', [])
    out = []
    for n in notes:
        if n.start < stop:
            out.append(_note(n, end=min(n.end, stop + 0.15), velocity=min(1.0, n.velocity * RALLY) if n.start >= rally else n.velocity))
        elif back is not None and n.start >= back:
            out.append(n)
        else:
            for t0, t1 in tries:
                if t0 <= n.start < t1:
                    out.append(_note(n, end=min(n.end, t1 + 0.15)))
    return out


def perform(notes: list, skill: float, seed: int, scale: list[int], phrases: list[tuple[float, float]],
            events: list[dict] | None = None) -> list:
    """The notes as a player of this skill plays them. events (ensemble.py),
    when it plays with a choir: its breakdowns, and where it gives up on a
    choir that has fallen apart, instead of breaking down on its own."""
    from chorale import performer
    rng = np.random.default_rng(np.random.SeedSequence([seed, 311]))
    notes = performer.perform(notes, skill, seed, scale)   # every fault from the music against this player's body, reading and memory
    if events is None:
        notes = breakdowns(notes, breakdown_spans(skill, rng, phrases), rng)
        notes = performer.give_up(notes, skill, rng)   # alone, a player who can't play it stops partway
    else:
        notes = breakdowns(notes, [e for e in events if e['kind'] == 'breakdown'], rng)
        for e in events:
            if e['kind'] == 'give_up':
                notes = given_up(notes, e)
    return sorted(notes, key=lambda n: n.start)
