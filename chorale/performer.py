"""A keyboard player's body: what the music asks of each hand and foot, and
what this player can give. Every fault comes from load: what a moment asks
(a chord's stretch, a leap in the time there is to make it, notes faster than
fingers go, a pedal line faster than feet go), against this player's limits.
Skill shrinks the limits: at 1, the top of what trained players can do, so a
fine player is near-perfect but still a body (a wide leap lands a touch late,
a stretched chord isn't quite together); lower, the same passages climb the
same curve and fail in the same places first, until the piece is beyond them.
Below a load of 1 a note only carries a player's small unevenness; above it,
it's late, uneven, and as load grows struck wrong (a neighbouring key, on the
side the hand was travelling from, caught and put right by a better player)
or left out (an inner note first). What no hand can grab is adapted, as
players adapt it: a chord wider than the hand is rolled from the bottom.

First the notes are shared between the hands, as a player would share them
(a staff isn't a hand): at each moment, the split of the notes struck that
keeps each hand within its stretch and closest to where it already is, with
the notes it's still holding.

Limits at skill 1, with sources:
- SPAN_MM: a large male hand, 1-5 span 9.6 in. Boyle & Boyle 2009 (via PASK,
  paskpiano.org/hand-span-versus-interval-reach): a 9.4 in span plays a 10th
  with minimal comfort and an 11th on the edge; successful male performers
  averaged 9.2 in (Wagner 1984, via PASK). Comfort is COMFORT_MM less.
- KEY_MM: the standard keyboard's 6.5 in octave (PASK), over 7 white keys.
- RATE: 19.5 notes a second for one hand: Lubomyr Melnyk's speed, self-reported
  (not independently timed; his filmed 1985 hour averaged over 13 a second in
  each hand). Taken as the human ceiling, so anything a pianist plays is under it. Skilled pianists' fastest
  thumb-little finger alternation, a narrower motion, is 6.0-7.8 Hz
  (Scientific Reports 2015, 10.1038/srep15750).
- Leaps follow Fitts's law: time = a + b log2(2 distance / key width + 1).
  FITTS at 1.0 is set so the repertoire's fastest leaps are playable: Liszt's
  La campanella jumps two octaves (about 4.9 bits) in a sixteenth at 120,
  0.125 s, and top pianists play it clean. No study of piano leaps gives them.
- At 1.0 only the hand's full stretch limits a chord (a concert pianist plays
  at the edge of their reach without missing); a weaker player is held to
  comfort.
- The feet: PEDAL_RATE, FOOT_STEP and the reading load are set by ear.
"""
from dataclasses import replace

import numpy as np

KEY_MM = 6.5 * 25.4 / 7      # a white key's width
SPAN_MM = 9.6 * 25.4         # a 1.0 player's hand: thumb to little finger, stretched
COMFORT_MM = 27              # comfort is this much short of the stretch (Boyle & Boyle: a 10th comfortable at 9.4 in)
RATE = 19.5                  # notes a second, one hand (see above)
FITTS = (0.02, 0.022)        # seconds, seconds per bit, at 1.0 (see above)
PEDAL_RATE = 12.0            # pedal notes a second, both feet: above the repertoire's fast pedal sixteenths (by ear)
FOOT_STEP = (0.06, 0.018)    # a foot's move: seconds, and seconds per semitone (by ear)
READ = 24.0                  # notes a second a 1.0 player takes in, both hands (by ear)
JITTER_S = 0.003             # a fine player's unevenness, under no load
CHORD = 0.045                # seconds: notes struck within this are one chord (a played chord's notes spread)
HELD = 0.05                  # a note still sounding this much after a new one is held; less is legato's overlap
ROLL_S = (0.025, 0.04)       # seconds between a rolled chord's notes
WHITE = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4, 9: 5, 11: 6}


def x_mm(midi: int) -> float:
    """Where a key is along the keyboard, by its centre (a black key between its white neighbours)."""
    octave, pc = divmod(int(midi), 12)
    w = WHITE.get(pc)
    return (octave * 7 + (w if w is not None else WHITE[pc - 1] + 0.5)) * KEY_MM


class Limits:
    """What a player of this skill can do: everything shrinks from the 1.0 player's as skill falls."""
    def __init__(self, skill: float):
        s = float(np.clip(skill, 0.0, 1.0))
        self.span = SPAN_MM * (0.82 + 0.18 * s)
        self.comfort = self.span - COMFORT_MM
        self.reach = self.span * s + self.comfort * (1 - s)   # what loads a chord: the full stretch at 1.0, comfort at 0
        self.rate = RATE * (0.3 + 0.7 * s)
        self.fitts = (FITTS[0] * (1 + 1.5 * (1 - s)), FITTS[1] * (1 + 3 * (1 - s)))
        self.pedal_rate = PEDAL_RATE * (0.3 + 0.7 * s)
        self.foot = (FOOT_STEP[0] * (1 + 1.5 * (1 - s)), FOOT_STEP[1] * (1 + 2 * (1 - s)))
        self.read = READ * s ** 1.5 + 1.5   # reading falls fastest at the bottom: a 0.2 player struggles with a hymn
        self.jitter = JITTER_S * (1 + 5 * (1 - s))
        self.correct = s   # how likely a wrong key is caught and put right


STRAIN_S = 0.12             # seconds: how late an overloaded note can come, on top of a leap's own time
RUN = 4                     # a hand's speed is its pace over its last this many notes, not one gap
CATCH_UP_S = 0.15           # a note that would come later than this is left out, to stay with the beat (by ear)


def strain(rng, lim: Limits, load: float) -> float:
    """A note's timing under load: a player's own small unevenness either side, and past a comfortable load,
    lateness (a player under strain is behind, not ahead), growing with the load up to STRAIN_S."""
    over = float(np.clip((load - 0.6) / 1.4, 0, 1))
    return rng.normal(0, lim.jitter) + abs(rng.normal(0, STRAIN_S * over ** 1.5))


def leap_time(lim: Limits, distance_mm: float) -> float:
    """Fitts's law: the time a hand needs to move distance_mm."""
    return 0.0 if distance_mm <= 0 else lim.fitts[0] + lim.fitts[1] * np.log2(2 * distance_mm / KEY_MM + 1)


def shift(window: tuple | None, keys: list[int], lim: Limits) -> tuple[float, tuple]:
    """How far a hand must move for keys, and where it is then. A hand covers a comfortable window of the
    keyboard; keys inside it need no move, and otherwise it moves just far enough to take them."""
    lo, hi = x_mm(min(keys)), x_mm(max(keys))
    if window is None:
        mid = (lo + hi) / 2
        return 0.0, (mid - lim.comfort / 2, mid + lim.comfort / 2)
    a, b = window
    if lo >= a and hi <= b:
        return 0.0, window
    d = (lo - a) if lo < a else (hi - b)
    return abs(d), (a + d, b + d)


def foot_time(lim: Limits, semitones: int) -> float:
    return lim.foot[0] + lim.foot[1] * abs(semitones) if semitones else 0.0


def one_foot_can(a, b, skill: float = 1.0) -> bool:
    """Whether one foot can take pedal note b after a: time enough to move there."""
    return b.start - a.start >= foot_time(Limits(skill), b.midi - a.midi) + 0.12


def unison(notes: list) -> list:
    """Two voices on one key at once are one key pressed: the longer of them."""
    keep = {}
    for n in sorted(notes, key=lambda n: (n.start, n.midi)):
        k = next((key for key in keep if key[0] == n.midi and abs(key[1] - n.start) < CHORD), None)
        if k is None:
            keep[(n.midi, n.start)] = n
        elif n.end > keep[k].end:
            keep[k] = n
    return list(keep.values())


def _chords(notes: list) -> list[list]:
    out = []
    for n in sorted(notes, key=lambda n: (n.start, n.midi)):
        if out and n.start - out[-1][0].start < CHORD:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def _span(ms: list[int]) -> float:
    return x_mm(max(ms)) - x_mm(min(ms)) if ms else 0.0


BUSY_S = 0.1   # a hand that struck this recently is playing its own line, not free to take another's notes
# The hand a note is written for (its staff, or a hymn's voice part, as a pianist doubles a hymn): followed unless
# the music makes it impossible; giving a note to the other hand costs as much as moving this far (mm)
WRITTEN_HAND = {'manual': 'right', 'rh': 'right', 'soprano': 'right', 'alto': 'right',
                'manual-lh': 'left', 'lh': 'left', 'tenor': 'left', 'bass': 'left'}
AGAINST_STAFF_MM = 120


def share(chord: list, held: dict, centre: dict, lim: Limits, busy: dict | None = None) -> dict:
    """{'right': notes, 'left': notes} for a chord: the split by pitch that keeps both hands within their
    stretch (with what each still holds) and nearest where they are."""
    ms = sorted(chord, key=lambda n: n.midi)
    best, best_cost = None, None
    for k in range(len(ms) + 1):
        left, right = ms[:k], ms[k:]
        cost = 1000.0 * (max(0, len(left) - 5) + max(0, len(right) - 5))   # more notes than fingers: possible only by dropping some
        for hand, part in (('left', left), ('right', right)):
            keys = [n.midi for n in part] + held.get(hand, [])
            over = _span(keys) - lim.span
            cost += 1000 * max(0.0, over) + max(0.0, _span(keys) - lim.comfort)
            cost += AGAINST_STAFF_MM * sum(1 for n in part if WRITTEN_HAND.get(n.voice.split(':')[0], hand) != hand)
            if part and busy and busy.get(hand):
                cost += 200 * len(part)
            if part and centre.get(hand) is not None:
                cost += abs(np.mean([x_mm(n.midi) for n in part]) - centre[hand]) * 0.3
        if right and left and x_mm(right[0].midi) < x_mm(left[-1].midi): cost += 500
        if best_cost is None or cost < best_cost:
            best, best_cost = {'left': left, 'right': right}, cost
    return best


# How a weaker player's reading, fingers and memory fail (by ear, from notes on a 0.0 player):
PRACTICED = 0.25     # skill the opening gains from being what was practised most, gone by the end (times skill)
DECLINE = 0.6        # skill a weak player loses across a piece, tiring and losing confidence (times 1 - skill)
FAMILIAR = 0.2       # skill gained on music already played once in the piece: the part they know (times skill)
SLIP = 0.05          # chance a hand's next figure is misread from the wrong place, at skill 0 (falls as skill^2)
SLIP_NOTES = (3, 8)  # notes a misread figure runs before the player notices
ACCIDENTAL = 0.3     # chance a chromatic note is read as its in-key neighbour, at skill 0
SIGNATURE = 0.12     # chance a key-signature note is played as the white key, at skill 0
CRACK = 0.3          # chance a landing (a hand moved a full hand's width) catches the neighbouring key, at skill 0
CRACK_CALM_S = 1.0   # a hand that has just cracked a note is careful for this long
DUD = 0.1            # chance a key isn't pressed down enough to sound properly, at skill 0 (weak outer fingers more)
ENTRY = 0.35         # chance an entrance after a rest is confidently, loudly wrong, at skill 0
UNSURE = 0.45        # how much quieter a note an unsure player isn't sure of
MIN_RESTRIKE = (0.06, 0.16)   # seconds before one key sounds again: a fine player's repetition, a weak one's
GIVE_UP_BELOW, GIVE_UP_AT = 0.1, (0.45, 0.7)   # a player this weak gives up this far through, playing alone
TRIES_WITHIN_S = 10.0   # seconds after giving up that its tries to find the place again come in


def effective(skill: float, progress: float, familiar: float) -> float:
    """The skill a player plays a moment with: the opening better (practised), worse as the piece goes on
    for a weak player, better on music already met in the piece; none of it at 0, bad all the way."""
    return float(np.clip(skill * (1 + PRACTICED * (1 - progress) - DECLINE * (1 - skill) * progress + FAMILIAR * familiar), 0, 1))


def familiarity(chords: list) -> list[float]:
    """1 where a chord starts a run of moves (the top line's next 6 intervals) already heard over 4 s earlier."""
    tops = [max(n.midi for n in c) for c in chords]
    times = [c[0].start for c in chords]
    seen, out = {}, []
    for k in range(len(chords)):
        sig = tuple(b - a for a, b in zip(tops[k:k + 6], tops[k + 1:k + 7]))
        out.append(1.0 if len(sig) == 6 and sig in seen and seen[sig] < times[k] - 4 else 0.0)
        seen.setdefault(sig, times[k])
    return [max(out[max(0, k - 3):k + 4]) for k in range(len(out))]   # the bit around a familiar run too


def caught(midi: int, direction: float) -> int:
    """The key a finger landing on midi catches too: from a white key, the next white key the way the hand
    was travelling (it overshot); from a black key, the white key it slips onto."""
    if midi % 12 in (1, 3, 6, 8, 10):
        return midi + (1 if direction > 0 else -1)
    step = 1 if direction >= 0 else -1
    m = midi + step
    while m % 12 in (1, 3, 6, 8, 10):
        m += step
    return m


def scale_step(midi: int, steps: int, scale: list[int]) -> int:
    """midi moved steps along the scale (a semitone at a time where scale is empty)."""
    m = midi
    for _ in range(abs(steps)):
        m += 1 if steps > 0 else -1
        while scale and m % 12 not in scale:
            m += 1 if steps > 0 else -1
    return m


def misread(midi: int, rng, eff: float, scale: list[int]) -> int:
    """A note as a weak reader reads it: a chromatic note as its in-key neighbour, a key-signature
    (black-key) note as the white key, its flat or sharp forgotten."""
    pc = midi % 12
    if scale and pc not in scale and rng.random() < ACCIDENTAL * (1 - eff) ** 1.5:
        return min((scale_step(midi, -1, scale), scale_step(midi, 1, scale)), key=lambda m: abs(m - midi))
    if scale and pc in (1, 3, 6, 8, 10) and rng.random() < SIGNATURE * (1 - eff) ** 2:
        return midi + (1 if 10 in scale else -1)   # a flat key's flat forgotten is a semitone up; a sharp's, down
    return midi


def perform(notes: list, skill: float, seed: int, scale: list[int] | None = None, why: list | None = None) -> list:
    """The notes as this player's body plays them: an organ's 'pedal' voice by the feet, everything else by
    hand. scale (pitch classes of the key) for the reading slips. why: a list to add each overloaded moment
    to (time, hand or foot, what loads it), to see what the model finds hard."""
    from chorale.accompany import Note
    scale = scale or []
    rng = np.random.default_rng(np.random.SeedSequence([seed, 977]))
    hands = unison([n for n in notes if not n.voice.startswith('pedal')])
    feet = [n for n in notes if n.voice.startswith('pedal')]
    out = []
    centre, last, holding = {'left': None, 'right': None}, {'left': -1.0, 'right': -1.0}, {'left': [], 'right': []}
    window, slipping = {'left': None, 'right': None}, {'left': (0, 0), 'right': (0, 0)}   # (notes left, steps)
    cracked = {'left': -9.0, 'right': -9.0}
    played_as = {}   # each written note's index in out, to let go of it early
    asked = {'left': [], 'right': []}   # each hand's recent onsets as given (the score's pace, not this player's looseness)
    chords = _chords(hands)
    onsets = np.array([c[0].start for c in chords])
    t0, t1 = (onsets[0], onsets[-1]) if len(onsets) else (0.0, 1.0)
    known = familiarity(chords) if chords else []
    for k, chord in enumerate(chords):
        t = chord[0].start
        eff = effective(skill, (t - t0) / max(t1 - t0, 1e-6), known[k])
        lim = Limits(eff)
        for h in holding:
            holding[h] = [n for n in holding[h] if n.end > t + HELD]
        busy = {h: t - last[h] < BUSY_S for h in last}
        split = share(chord, {h: [n.midi for n in holding[h]] for h in holding}, centre, lim, busy)
        density = np.sum((onsets > t - 0.5) & (onsets <= t + 0.5)) * np.mean([len(c) for c in chords[max(0, k - 3):k + 4]])
        read_load = density / lim.read
        for hand, part in split.items():
            if not part: continue
            keys = [n.midi for n in part] + [n.midi for n in holding[hand]]
            if holding[hand] and _span(keys) > lim.reach:   # a held note out of reach is let go, not stretched for
                for h in holding[hand]:
                    i = played_as.get(id(h))
                    if i is not None and out[i].end > t:
                        out[i] = replace(out[i], end=max(out[i].start + 0.04, t))
                holding[hand] = []
                keys = [n.midi for n in part]
            span = _span(keys)
            new_centre = float(np.mean([x_mm(n.midi) for n in part]))
            avail = max(0.02, t - last[hand])
            distance, moved_to = shift(window[hand], keys, lim)
            move = leap_time(lim, distance)
            recent = asked[hand][-RUN:] + [t]
            pace = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
            load = max(span / lim.reach, move / avail, pace / lim.rate, read_load)
            if why is not None and load > 1.0:
                why.append((round(t, 2), hand, {'span': round(span / lim.reach, 2), 'leap': round(move / avail, 2), 'pace': round(pace / lim.rate, 2), 'read': round(read_load, 2)}, [n.midi for n in part], round(distance), round(avail, 3)))
            late = max(0.0, move - avail) + strain(rng, lim, load)
            if late > CATCH_UP_S:   # can't get there in time: let it go and stay with the beat
                continue
            spread = lim.jitter * (1 + 3 * max(0.0, span / lim.comfort - 0.8))
            roll = span > lim.span
            p_wrong = 0.6 * float(np.clip((load - 1.0) / 0.6, 0, 1)) ** 1.5
            p_miss = 0.5 * float(np.clip((load - 1.4) / 0.6, 0, 1))
            unsure = float(np.clip((load - 0.5) / 1.0, 0, 1)) * (1 - eff) + 0.15 * (1 - eff)
            direction = np.sign(new_centre - centre[hand]) if centre[hand] is not None else 0
            left, steps = slipping[hand]
            if left <= 0 and rng.random() < SLIP * (1 - eff) ** 2:   # this figure read from the wrong place
                left, steps = int(rng.integers(*SLIP_NOTES)), int(rng.choice([-1, 1]))
            entry = last[hand] >= 0 and avail > 0.8 and rng.random() < ENTRY * (1 - eff) ** 2
            ordered = sorted(part, key=lambda n: n.midi)
            for i, n in enumerate(ordered):
                inner = 0 < i < len(ordered) - 1
                if inner and rng.random() < p_miss:
                    continue
                start = max(0.0, n.start + late + (i * rng.uniform(*ROLL_S) if roll else rng.normal(0, spread)))
                end = max(start + 0.04, n.end + late)
                midi = misread(scale_step(n.midi, steps, scale) if left > 0 else n.midi, rng, eff, scale)
                vel = n.velocity * (1 - UNSURE * unsure) if midi == n.midi else n.velocity   # a misreading is played with confidence
                if entry and i == len(ordered) - 1:   # sure of the entrance, and wrong: loud, then put right
                    wrong = n.midi + int(rng.choice([-3, -2, -1, 1, 2, 3]))
                    fix = start + rng.uniform(0.25, 0.6)
                    out.append(Note(start, min(end, fix), wrong, min(0.98, n.velocity * 1.2), n.voice))
                    if fix < end - 0.05: out.append(Note(fix, end, n.midi, vel, n.voice))
                    continue
                if rng.random() < p_wrong:   # the neighbouring key, short of or past where the hand was going
                    way = -direction if direction else float(rng.choice([-1, 1]))   # short of or past where the hand was going
                    wrong = caught(midi, way)
                    if rng.random() < 0.3: wrong = caught(wrong, way)          # two keys off
                    if rng.random() < lim.correct:
                        fix = start + rng.uniform(0.05, 0.12 + 0.25 * (1 - eff))
                        out.append(Note(start, fix, wrong, vel * 0.9, n.voice))
                        out.append(Note(fix, max(end, fix + 0.04), midi, vel, n.voice))
                        continue
                    midi = wrong
                outer = i in (0, len(ordered) - 1) and len(ordered) > 1
                if rng.random() < DUD * (1 - eff) ** 2 * (1.6 if outer else 1.0):   # not pressed down: barely there, or not at all
                    if rng.random() < 0.5: continue
                    vel = 0.06
                landing = min(1.0, distance / lim.comfort)   # how far the hand moved to get here: in position, no crack
                if t - cracked[hand] > CRACK_CALM_S and rng.random() < CRACK * (1 - eff) ** 1.5 * landing:
                    out.append(Note(start, start + rng.uniform(0.06, 0.2), caught(midi, direction), vel * 0.5, n.voice))
                    vel *= 0.8
                    cracked[hand] = t
                played_as[id(n)] = len(out)
                out.append(Note(start, end, midi, vel, n.voice))
            slipping[hand] = (left - 1, steps) if left > 0 else (0, 0)
            centre[hand], last[hand], window[hand] = new_centre, t + max(0.0, late), moved_to
            asked[hand].append(t)
            holding[hand] += [n for n in part]
    lim = Limits(skill)
    foot = {'left': (None, -9.0), 'right': (None, -9.0)}   # where each foot is, and when it last played
    pedal_asked = []
    for n in sorted(feet, key=lambda n: n.start):
        def need(f):   # how late this foot would be: its travel against the time since it last played
            at, when = foot[f]
            return foot_time(lim, n.midi - at) - (n.start - when) if at is not None else -1.0
        # the foot that gets there soonest, the left a little preferred low and the right high, as feet share a line
        f = min(('left', 'right'), key=lambda f: need(f) + (0.02 if (f == 'left') != (n.midi < 48) else 0.0))
        if not pedal_asked or n.start - pedal_asked[-1] >= CHORD:   # two pedal notes together, one under each foot: one strike
            pedal_asked.append(n.start)
        recent = pedal_asked[-RUN:]
        pace = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        load = max((need(f) + 0.12) / 0.12 if need(f) > -0.12 else 0.0, pace / lim.pedal_rate)
        if why is not None and load > 1.0:
            why.append((round(n.start, 2), f'{f} foot', {'late by': round(need(f), 3), 'pace': round(pace / lim.pedal_rate, 2)}, [foot[f][0], n.midi], None, None))
        late = max(0.0, need(f)) * 0.5 + strain(rng, lim, load)
        midi = n.midi
        if rng.random() < 0.5 * float(np.clip((load - 1.0) / 0.6, 0, 1)) ** 1.5:
            midi = caught(n.midi, float(rng.choice([-1, 1])))
        out.append(Note(max(0.0, n.start + late), n.end + late, midi, n.velocity, n.voice))
        foot[f] = (n.midi, n.start + max(0.0, late))
    return restrikes(sorted(out, key=lambda n: n.start), skill)


def restrikes(notes: list, skill: float) -> list:
    """A key can't sound again faster than this player can repeat it: a strike sooner than that is lost."""
    gap = MIN_RESTRIKE[0] + (MIN_RESTRIKE[1] - MIN_RESTRIKE[0]) * (1 - skill)
    last, out = {}, []
    for n in notes:
        key = (n.voice.startswith('pedal'), n.midi)
        if key in last and n.start - last[key] < gap:
            continue
        last[key] = n.start
        out.append(n)
    return out


def give_up(notes: list, skill: float, rng) -> list:
    """A player too weak for the piece, alone: gives up partway, tries once or twice to find it again
    (a few quiet notes), and stops."""
    if skill >= GIVE_UP_BELOW or not notes:
        return notes
    from chorale.accompany import Note
    a, b = notes[0].start, max(n.end for n in notes)
    at = a + (b - a) * rng.uniform(*GIVE_UP_AT)
    kept = [n for n in notes if n.start < at]
    later = [n for n in notes if at + 1.5 <= n.start < at + TRIES_WITHIN_S]   # the tries come soon, or not at all
    for _ in range(int(rng.integers(1, 3))):   # a try at finding the place: a few notes, quiet, then nothing
        if not later: break
        k = int(rng.integers(0, max(1, len(later) // 2)))
        kept += [Note(n.start, n.end, n.midi, 0.3, n.voice) for n in later[k:k + int(rng.integers(3, 6))]]
        later = later[k + 8:]
    return [Note(n.start, min(n.end, at + 0.4), n.midi, n.velocity, n.voice) if n.start < at <= n.end else n for n in kept]
