"""An organist's registration for a written organ part: which stops, when they
change, and the swell pedal between changes, in the style of the music's
period, following the dynamic shape the score writes (expression.py).

Two styles, told from the score's composer (or the dates written under the
title):

- Baroque (Bach and before): terraced. The organ of the period has no swell
  box; loudness comes from the registration, built from flutes up through the
  principal chorus to the plenum with its mixture and pedal reed, and it
  changes only where the music stops long enough for hands to reach the stops.
- French Romantic (Fauré, Franck, Widor; a Cavaillé-Coll organ): built on the
  8' fonds, with the Récit expressif's swell box doing the crescendos and
  diminuendos continuously. Bigger changes come by layers: the Récit alone
  (gambe and céleste, then its flutes), the Grand-Orgue's fonds coupled to it,
  the 4' and the Récit's reeds, and the grand choeur, whose reeds come on with
  the appel d'anches, a foot lever, so that change needs no free hand.

Hands change stops only in a gap in the manual playing; the swell pedal and
the appel d'anches can move anywhere. Where the score asks for the tune to be
brought out (il canto marcato), the top line goes to its own manual with a
solo stop and the rest to the Récit.

plan() gives each note its registration, the swell pedal's course, and every
change made at the console (for console.py's sounds).
"""
import re
from dataclasses import dataclass

import numpy as np

from chorale import expression
from chorale.organ import Registration

FRENCH = ('fauré', 'faure', 'franck', 'widor', 'vierne', 'saint-saëns', 'saint-saens', 'gounod', 'duruflé', 'durufle',
          'guilmant', 'dubois', 'tournemire', 'langlais', 'messiaen', 'alain', 'duparc', 'bizet', 'massenet', 'boëllmann',
          'boellmann', 'gigout', 'lefébure', 'lefebure')
BAROQUE = ('bach', 'buxtehude', 'pachelbel', 'handel', 'händel', 'telemann', 'scheidt', 'praetorius', 'schütz', 'schutz',
           'walther', 'böhm', 'bohm', 'couperin', 'purcell', 'bourgeois', 'crüger', 'cruger', 'neander')


@dataclass(frozen=True)
class Step:
    name: str
    reg: Registration
    range: tuple   # (lo, hi): the loudness it covers, the swell box spanning it


LADDERS = {
    'french_romantic': [
        # soft steps take a soft pedal: the box quiets only the Récit, so a full 16' would boom under it
        Step('fr_celeste', Registration(swell=('Bourdon 8', 'Viole de gambe 8', 'Voix céleste 8'), pedal=('Bourdon doux 16',), swell_to_pedal=True),
             (0.0, 0.27)),   # the celeste drawn, as French organists draw it, with a soft Bourdon under the strings
        Step('fr_recit', Registration(swell=('Flûte traversière 8', 'Viole de gambe 8', 'Bourdon 8'), pedal=('Bourdon doux 16',),
                                      swell_to_pedal=True), (0.2, 0.45)),
        Step('fr_fonds8', Registration(great=('Montre 8', 'Bourdon 8', 'Flûte harmonique 8'),
                                       swell=('Flûte traversière 8', 'Viole de gambe 8', 'Bourdon 8', 'Hautbois 8'),
                                       pedal=('Soubasse 16', 'Flûte 8'), swell_to_great=True, great_to_pedal=True), (0.4, 0.68)),
        Step('fr_fonds84', Registration(great=('Montre 8', 'Bourdon 8', 'Flûte harmonique 8', 'Prestant 4'),
                                        swell=('Flûte traversière 8', 'Viole de gambe 8', 'Bourdon 8', 'Flûte octaviante 4', 'Hautbois 8',
                                               'Trompette harmonique 8'),
                                        pedal=('Soubasse 16', 'Flûte 8', 'Basse 8'), swell_to_great=True, great_to_pedal=True), (0.6, 0.85)),
        Step('fr_grandchoeur', Registration(great=('Montre 8', 'Bourdon 8', 'Flûte harmonique 8', 'Prestant 4', 'Doublette 2', 'Plein jeu',
                                                   'Trompette 8', 'Clairon 4'),
                                            swell=('Flûte traversière 8', 'Viole de gambe 8', 'Bourdon 8', 'Flûte octaviante 4', 'Octavin 2',
                                                   'Hautbois 8', 'Trompette harmonique 8', 'Basson 16'),
                                            pedal=('Soubasse 16', 'Flûte 8', 'Basse 8', 'Bombarde 16'), swell_to_great=True, great_to_pedal=True),
             (0.8, 1.0)),
    ],
    'baroque': [
        Step('bq_gedackt', Registration(swell=('Gedackt 8',), pedal=('Subbass 16',)), (0.0, 0.3)),
        Step('bq_flutes', Registration(swell=('Gedackt 8', 'Flute 4'), pedal=('Subbass 16', 'Octavebass 8')), (0.3, 0.5)),
        Step('bq_principals', Registration(great=('Principal 8', 'Octave 4'), swell=('Gedackt 8', 'Flute 4'), pedal=('Subbass 16', 'Octavebass 8'),
                                           swell_to_great=True, great_to_pedal=True), (0.5, 0.7)),
        Step('bq_bright', Registration(great=('Principal 8', 'Octave 4', 'Superoctave 2'), swell=('Gedackt 8', 'Flute 4'),
                                       pedal=('Subbass 16', 'Octavebass 8', 'Choralbass 4'), swell_to_great=True, great_to_pedal=True), (0.7, 0.85)),
        Step('bq_plenum', Registration(great=('Bourdon 16', 'Principal 8', 'Octave 4', 'Quinte 2 2/3', 'Superoctave 2', 'Mixture IV'),
                                       swell=('Gedackt 8', 'Flute 4', 'Flageolet 2'), pedal=('Subbass 16', 'Octavebass 8', 'Choralbass 4', 'Posaune 16'),
                                       swell_to_great=True, great_to_pedal=True), (0.85, 1.0)),
    ],
}
SOLO = {'french_romantic': Registration(great=('Flûte harmonique 8', 'Bourdon 8')),
        'baroque': Registration(great=('Principal 8',))}
BOX = {'french_romantic': True, 'baroque': False}     # whether the style plays the swell pedal
# Changes made with the feet, no hand needed: on a Cavaillé-Coll organ the Grand-Orgue's fonds are prepared and
# coupled in with the accouplement pedal, the 4' and reeds with the appels d'anches
FOOT_STEPS = {'french_romantic': {('fr_recit', 'fr_fonds8'), ('fr_fonds8', 'fr_fonds84'), ('fr_fonds84', 'fr_grandchoeur')}}
HAND_GAP = {'french_romantic': 0.15, 'baroque': 0.35}  # seconds free of the manuals a hand change needs
BOX_SHUT, BOX_OPEN = 0.1, 1.0
# The box plays the written dynamic itself, whatever stops are drawn: nearly shut at ppp, open by f (the stops set the
# colour, the box the loudness, as a French organist uses it; scaled to a registration's own range, a pp left it
# three-quarters open and the organ's ppp came out as loud as its f)
BOX_LEVELS = (expression.LEVEL['ppp'], expression.LEVEL['f'])
BOX_SPEED = 1.5        # of the box's travel a second, at most: a foot, not a switch
# The right foot works the box; while it's needed on the pedals (a line the left foot can't take alone, by
# performer.py's feet) the box stays where it is


def style_of(parts: dict) -> str:
    """The organ style for the score: its composer, else the birth year in the dates written with it."""
    words = ' '.join(w for m in parts.get('marks', {}).values() for _, w in m.get('words', []))
    text = f"{parts.get('composer', '')} {parts.get('title', '')} {words}".lower()
    if any(n in text for n in FRENCH): return 'french_romantic'
    if any(n in text for n in BAROQUE): return 'baroque'
    years = [int(y) for y in re.findall(r'\b(1[4-9]\d\d)\b', text)]
    return 'french_romantic' if years and min(years) >= 1780 else 'baroque'


def stops(reg: Registration) -> set:
    return {(d, s) for d in ('great', 'swell', 'pedal') for s in getattr(reg, d)} | \
           {c for c in ('swell_to_great', 'great_to_pedal', 'swell_to_pedal') if getattr(reg, c)}


def hand_gaps(notes: list, gap: float) -> list[float]:
    """Moments a hand is free for the stops: the middle of each break of at least gap in either hand's
    part (the right hand's staff 'manual', the left's 'manual-lh'), the other hand playing on."""
    out = []
    for hand in ('manual', 'manual-lh'):
        spans = sorted((n.start, n.end) for n in notes if n.voice.split(':')[0] == hand)
        reach = None
        for a, b in spans:
            if reach is not None and a - reach >= gap:
                out.append((reach + a) / 2)
            reach = b if reach is None else max(reach, b)
    return sorted(out)


def by_foot(style: str, ladder: list[Step], a: int, b: int) -> bool:
    """Whether going from step a to b is all foot levers."""
    lo, hi = min(a, b), max(a, b)
    return all((ladder[k].name, ladder[k + 1].name) in FOOT_STEPS.get(style, set()) for k in range(lo, hi))


def right_foot_busy(notes: list, grid: np.ndarray, skill: float = 1.0) -> np.ndarray:
    """For each time in grid, whether the right foot is needed on the pedals (so it can't work the box): while
    a pedal note sounds that the left foot couldn't have reached alone (performer.one_foot_can)."""
    from chorale import performer
    pedal = sorted((n for n in notes if n.voice.startswith('pedal')), key=lambda n: n.start)
    busy = np.zeros(len(grid), bool)
    for a, b in zip(pedal, pedal[1:]):
        if not performer.one_foot_can(a, b, skill):
            busy[(grid >= b.start - 0.1) & (grid <= b.end)] = True
    return busy


LEAP_COST, BELOW_TOP_COST = 1.0, 4.0   # the tune: a semitone of leap, and each voice down from the top, cost this
STEADY = 3.0   # a solo line's leaps cost this much more: it keeps to one line, not hopping between voices for a beat


def melody(notes: list, steady: bool = False) -> list:
    """The tune through a passage of the right hand: at each moment a note is struck, the tune is on one note,
    struck now or still held (a long tune note over a running figure stays the tune; staying costs nothing);
    the line that moves most smoothly and keeps nearest the top, chosen over the whole passage."""
    if not notes: return []
    order = sorted(notes, key=lambda n: (n.start, -n.midi))
    times = []
    for n in order:
        if not times or n.start - times[-1] >= 0.03: times.append(n.start)
    moments = [sorted([n for n in order if n.start <= t + 0.03 and n.end > t + 0.03], key=lambda n: -n.midi) for t in times]
    moments = [m for m in moments if m]
    cost, back = [[BELOW_TOP_COST * r for r in range(len(moments[0]))]], []
    for prev, cur in zip(moments, moments[1:]):
        row, link = [], []
        for r, n in enumerate(cur):
            options = [cost[-1][j] + (0.0 if p is n else (LEAP_COST * (STEADY if steady else 1)) * abs(n.midi - p.midi)) for j, p in enumerate(prev)]
            j = int(np.argmin(options)); row.append(options[j] + BELOW_TOP_COST * r); link.append(j)
        cost.append(row); back.append(link)
    k = int(np.argmin(cost[-1])); path = [moments[-1][k]]
    for i in range(len(back) - 1, -1, -1):
        k = back[i][k]; path.append(moments[i][k])
    seen, out = set(), []
    for n in path[::-1]:
        if id(n) not in seen: seen.add(id(n)); out.append(n)
    return out


MIN_SECTION = 8.0       # seconds: structural points closer than this are one boundary
CHOIR_GAP = 2.0         # seconds of the choir silent that count as it falling silent (an interlude)
BOUNDARY_REACH = 4.0    # seconds either side of a boundary its change may be made, in a pause
CHARACTER = 0.75        # the share of a section's loudness its registration is chosen for (the box covers the rest)


def section_starts(parts: dict, shape, at) -> list[float]:
    """Where the piece's sections begin, in seconds: the choir coming in or falling silent, the cadences that close
    its phrases, and marked changes of character (il canto marcato, dolce), merged when closer than MIN_SECTION."""
    from chorale.sing_parts import lead_in
    L = lead_in(parts)
    sung = []
    for rows in parts.get('parts', {}).values():
        t = L
        for r in rows:
            if r[0] is not None: sung.append((t, t + r[1]))
            t += r[1]
    sung.sort()
    spans = []
    for a, b in sung:
        if spans and a - spans[-1][1] < CHOIR_GAP: spans[-1][1] = max(spans[-1][1], b)
        else: spans.append([a, b])
    points = [0.0] + [x for s in spans for x in s]
    points += [L + b for _, b in parts.get('phrases', [])]
    marks = [q for m in parts.get('marks', {}).values() for q, w in m.get('words', []) if 'marcato' in w or 'canto' in w or 'dolce' in w]
    points += [at(q, q)[0] for q in marks]
    out = []
    for p in sorted(points):
        if not out or p - out[-1] >= MIN_SECTION: out.append(p)
    return out


def character(ladder: list, levels: list[float], style: str) -> int:
    """A section's registration: the quietest step that covers most of how loud it gets (CHARACTER of its levels);
    the swell box takes it the rest of the way."""
    target = float(np.quantile(levels, CHARACTER))
    return next((k for k, s in enumerate(ladder) if s.range[1] >= target), len(ladder) - 1)


def plan(notes: list, parts: dict, staves: list[str], seed: int = 0, skill: float = 1.0, style: str | None = None):
    """(notes with each voice 'manual:<registration>' / 'pedal:<registration>' / 'great:solo', the registrations
    by name, the swell pedal's course (times, openings) or None, the console changes [(time, stops changed, 'hand'|'foot')])."""
    from chorale.accompany import clock, Note
    style = style or style_of(parts)
    ladder = LADDERS[style]
    shape = expression.of(parts, staves)
    at = clock(parts)
    qs = shape.q
    ts = np.array([at(q, q)[0] for q in qs])
    level = lambda t: float(np.interp(t, ts, shape.level_at))
    q_of = lambda t: float(np.interp(t, ts, qs))
    gaps = hand_gaps(notes, HAND_GAP[style])
    onsets = sorted({round(n.start, 4) for n in notes})

    # One registration a section, chosen for the section's character; the swell box does its dynamics. Sections
    # are the piece's structure, not its dynamics: where the choir comes in or falls silent, the cadences closing
    # its phrases, a marked change of character. A change is made at a boundary, by a free hand there or a foot.
    sections = section_starts(parts, shape, at)
    end = max(n.end for n in notes) if notes else 0.0
    bounds = sections + [end + 1]
    steps_at, changes, current = [], [], None
    for k, (a0, b0) in enumerate(zip(bounds, bounds[1:])):
        inside = [level(t) for t in onsets if a0 <= t < b0]
        if not inside: continue
        want = character(ladder, inside, style)
        if current is None:
            current = want; steps_at.append((a0, want)); continue
        if want == current: continue
        # in a pause: the break in the playing nearest the boundary, within reach of it (hands or a foot lever,
        # either way the music stops for it); without one the section keeps its stops and the box does what it can
        pause = [g for g in gaps if abs(g - a0) <= BOUNDARY_REACH]
        if not pause:
            continue
        made = (min(pause, key=lambda g: abs(g - a0)), 'foot' if by_foot(style, ladder, current, want) else 'hand')
        t = made[0]
        changes.append((t, len(stops(ladder[want].reg) ^ stops(ladder[current].reg)), made[1]))
        current = want; steps_at.append((t, want))
    steps = {o: next(w for t0, w in reversed(steps_at) if t0 <= o + 1e-6) if steps_at and o >= steps_at[0][0] - 1e-6 else (steps_at[0][1] if steps_at else 0)
             for o in onsets}

    regs = {s.name: s.reg for s in ladder} | {'solo': SOLO[style]}
    tune = {id(n) for n in melody([n for n in notes if n.voice.split(':')[0] == 'manual' and shape.marcato(q_of(n.start))], steady=True)}
    out = []
    for n in notes:
        k = steps[round(n.start, 4)]
        manual, pedal = n.voice.startswith('manual'), n.voice.startswith('pedal')
        if shape.marcato(q_of(n.start)) and manual:
            voice = 'great:solo' if id(n) in tune else f'swell:{ladder[k].name}'
        else:
            voice = f"{'pedal' if pedal else 'manual'}:{ladder[k].name}"
        out.append(Note(n.start, n.end, n.midi, n.velocity, voice))

    box = None
    if BOX[style]:
        grid = np.arange(0, (max(n.end for n in notes) if notes else 0) + 1, 0.05)
        want = []
        for t in grid:
            k = steps.get(next((o for o in reversed(onsets) if o <= t + 1e-6), onsets[0]), 0) if onsets else 0
            want.append(float(np.interp(level(t), BOX_LEVELS, [BOX_SHUT, BOX_OPEN])))
        busy = right_foot_busy(out, grid, skill)
        opening, o = [], want[0]
        for w, b in zip(want, busy):   # a foot on the pedal: it moves at most BOX_SPEED a second, and only when free
            if not b:
                o += float(np.clip(w - o, -BOX_SPEED * 0.05, BOX_SPEED * 0.05))
            opening.append(o)
        box = (grid, np.array(opening))
    return out, regs, box, changes


def changes_of(notes: list, regs: dict) -> list:
    """The console changes a played organ part implies: wherever its manual registration changes, the stops
    that differ, drawn in the break before (a hand), or on the beat if there's no break (a foot lever)."""
    manual = sorted((n for n in notes if ':' in n.voice and not n.voice.startswith(('pedal', 'great:solo'))), key=lambda n: n.start)
    out, prev = [], None
    for n in manual:
        name = n.voice.split(':')[1]
        if prev is not None and name != prev[0] and name in regs and prev[0] in regs:
            count = len(stops(regs[name]) ^ stops(regs[prev[0]]))
            gap = n.start - prev[1]
            out.append(((prev[1] + n.start) / 2 if gap > 0.1 else n.start - 0.02, count, 'hand' if gap > 0.1 else 'foot'))
        prev = (name, max(n.end, prev[1]) if prev and prev[0] == name else n.end)
    return out
