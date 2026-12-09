"""The accompaniment: what an organist, harpsichordist or pianist plays with
the choir, from the score. Notes are placed on the performed timeline, the
same tempo map the choir sang to (fermata holds and all) plus the render's
lead-in, so the instrument holds and moves with the singers.
"""
from dataclasses import dataclass

import numpy as np

from chorale.timing import TempoMap
from chorale.sing_parts import lead_in


@dataclass(frozen=True)
class Note:
    start: float    # seconds into the render
    end: float
    midi: int
    velocity: float = 0.7   # 0..1
    voice: str = ''         # which hand or division plays it (instrument-specific)


def clock(parts: dict):
    """(start, end) in render seconds for a span of score quarters."""
    tm = TempoMap.from_json(parts['timing'])
    at = lead_in(parts)
    return lambda a, b: (at + tm.start(a), at + tm.end(b))


def score_notes(parts: dict, name: str) -> list[Note]:
    """A part's notes as written, on the performed timeline."""
    at = clock(parts)
    out = []
    for off, beats, midi in parts['events'][name]:
        a, b = at(off, off + beats)
        out.append(Note(a, b, int(midi)))
    return out


# How each instrument accompanies a chorale by default: the organ and the
# harpsichord realize the continuo; a piano plays the four parts, as a pianist
# accompanying a hymn does
STYLE = {'organ': 'continuo', 'harpsichord': 'continuo', 'piano': 'doubling'}
LIFT = 0.08          # seconds an organist lifts before a new phrase
ROLL = (0.012, 0.03)  # seconds between a rolled chord's notes (harpsichord), drawn per chord
ROLL_CADENCE = (0.05, 0.08)
RESTRIKE_Q = 2.0     # a harpsichord chord this many quarters long is struck again on the beat


def _jitter(rng, n: Note, secs: float) -> Note:
    d = rng.uniform(-secs, secs)
    return Note(max(0.0, n.start + d), n.end, n.midi, n.velocity, n.voice)


def continuo(parts: dict, instrument: str, seed: int = 0, score_key: str | None = None, voices: int = 3,
             skill: float = 1.0) -> list[Note]:
    """A realized continuo: the bass as written, the right hand's chords from
    realize.py, played the way the instrument is played."""
    from chorale import realize
    rng = np.random.default_rng(seed)
    at = clock(parts)
    sung = [p for p in parts.get('sung', parts['events']) if p in parts['events']]
    bass_part = parts.get('continuo') or next((n for n in parts['events'] if n not in sung), sung[-1])   # a continuo part if there is one
    scale, lead = realize.key_info(parts, score_key)
    if parts.get('figures'):
        chords = realize.chords_from_figures(parts['events'][bass_part], parts['figures'], scale)
    else:
        chords = realize.chords_from_voices(parts)
    voicings = realize.realize(chords, lead, seed=seed, voices=voices)
    out = []
    bass_voice = {'organ': 'pedal', 'harpsichord': 'lh', 'piano': 'lh'}[instrument]
    for off, beats, midi in parts['events'][bass_part]:
        a, b = at(off, off + beats)
        out.append(Note(a, b, int(midi), 0.7, bass_voice))
    held = {}   # organ: a note carried on through a chord that shares it
    for ch, voicing in zip(chords, voicings):
        a, b = at(ch.start_q, ch.end_q)
        if instrument == 'organ':
            for m in voicing:
                if m in held and abs(held[m].end - a) < 0.02:
                    held[m] = Note(held[m].start, b, m, held[m].velocity, held[m].voice)   # tied over
                else:
                    if m in held: out.append(held.pop(m))
                    held[m] = Note(a, b, m, 0.7, 'manual')
            for m in [m for m in held if m not in voicing]:
                out.append(held.pop(m))
    if instrument == 'harpsichord':
        out += harpsichord_figuration(chords, voicings, at, rng, scale, skill)
    out += list(held.values())
    if instrument == 'organ':   # a small lift before each new phrase, the way an organist breathes with the choir
        ends = [at(0, q)[1] for q in parts.get('fermatas_q', [])]
        out = [Note(n.start, n.end - LIFT if any(abs(n.end - e) < 0.6 and n.end < max(x.end for x in out) - 0.05 for e in ends) else n.end,
                    n.midi, n.velocity, n.voice) for n in out]
    return out


# The harpsichordist's figuration, chosen chord by chord (seeded): how the
# continuo treatises describe a player filling out the harmony rather than
# striking block chords
BROKEN = 0.5          # of long chords, the share broken into a figure across the beat
ACCIACCATURA = 0.15   # of short chords, the share struck with a crushed dissonance
PASSING = 0.5         # of leaps of a third in the top voice, the share filled with a passing note
TRILL_NOTE = 0.075    # seconds per note of a cadential trill
MORDENT = 0.12        # of long top notes, the share given a mordent (a skilled player's)
FLOURISH_ABOVE = 0.8  # skill above which a run sweeps into each cadence
TRILL_FROM = 0.3      # skill below which a player doesn't attempt the cadential trill


def _step(m: int, scale: list[int], up: bool) -> int:
    """The scale note next above (or below) m."""
    k = m + (1 if up else -1)
    while k % 12 not in scale:
        k += 1 if up else -1
    return k


def harpsichord_figuration(chords, voicings, at, rng, scale, skill: float = 1.0) -> list[Note]:
    from chorale.skill import chance, COMPETENT, MISTAKES_BELOW
    out = []

    def strike(t0, t1, ns, vel, roll):
        step = rng.uniform(*roll)
        for k, m in enumerate(sorted(ns)):
            out.append(Note(t0 + k * step, t1, int(m), vel, 'rh'))

    for i, (ch, voicing) in enumerate(zip(chords, voicings)):
        a, b = at(ch.start_q, ch.end_q)
        q = ch.end_q - ch.start_q
        notes = sorted(voicing)
        nxt = chords[i + 1] if i + 1 < len(chords) else None
        if ch.cadence:   # broad: rolled slowly, filled out, the bass doubled below
            fuller = notes + ([notes[-1] + 12 - (notes[-1] + 12 - ch.bass) % 12] if notes[-1] + 12 <= 79 else [])
            strike(a, b, fuller, 0.8, ROLL_CADENCE)
            if ch.bass - 12 >= 28:
                out.append(Note(a, b, ch.bass - 12, 0.7, 'lh'))
            continue
        if nxt is not None and nxt.cadence and skill >= TRILL_FROM:   # a trill on the top note into the cadence, from the note above
            top, upper = notes[-1], _step(notes[-1], scale, True)
            strike(a, b, notes[:-1], 0.7, ROLL)
            t, k = a, 0
            uneven = 0.4 * max(0.0, MISTAKES_BELOW - skill) / MISTAKES_BELOW   # an unsure player's trill stumbles
            while t < a + 0.75 * (b - a) - TRILL_NOTE:
                d = TRILL_NOTE * (1 + rng.uniform(-uneven, uneven))
                out.append(Note(t, t + d, upper if k % 2 == 0 else top, 0.6, 'rh')); t += d; k += 1
            out.append(Note(t, b, top, 0.65, 'rh'))
            if skill > FLOURISH_ABOVE:   # a run sweeping up to the cadence's top note in the last half beat
                target = max(voicings[i + 1])
                run, m = [], target
                for _ in range(5):
                    m = _step(m, scale, False); run.append(m)
                t0, _ = at(ch.end_q - 0.5, ch.end_q)
                for k2, m in enumerate(reversed(run)):
                    out.append(Note(t0 + k2 * (b - t0) / 6, t0 + (k2 + 1) * (b - t0) / 6, m, 0.55, 'rh'))
            continue
        if skill > COMPETENT and q >= 1.5 and rng.random() < chance(MORDENT, skill):   # a mordent on the top note: note, the one below, note
            low = _step(notes[-1], scale, False)
            out += [Note(a, a + 0.05, notes[-1], 0.6, 'rh'), Note(a + 0.05, a + 0.1, low, 0.55, 'rh')]
            a = a + 0.1
        if q >= RESTRIKE_Q and rng.random() < chance(BROKEN, skill):   # broken up and back across the chord, in eighths
            figure = notes + notes[-2:0:-1]
            eighths = int(q * 2)
            for k in range(eighths):
                t0, _ = at(ch.start_q + k * 0.5, ch.start_q + k * 0.5)
                out.append(Note(t0, b, figure[k % len(figure)], 0.7 if k == 0 else 0.6, 'rh'))
        elif q >= RESTRIKE_Q:
            for k in range(int(q)):
                t0, t1 = at(ch.start_q + k, min(ch.end_q, ch.start_q + k + 1))
                strike(t0, t1 if k + 1 < int(q) else b, notes if k == 0 else notes[1:], 0.75 if k == 0 else 0.6, ROLL)
        else:
            strike(a, b, notes, 0.75, ROLL)
            if rng.random() < chance(ACCIACCATURA, skill):   # a dissonance a step below the middle note, crushed in and let go
                crush = notes[len(notes) // 2] - 1
                # (in a chord of three notes or more: crushed against one note or a bare octave it isn't a chord's
                # colour, only a wrong note)
                if crush % 12 not in ch.pcs and len(notes) >= 3:
                    out.append(Note(a + 0.004, a + 0.06, crush, 0.55, 'rh'))
        if nxt is not None and q >= 1 and rng.random() < chance(PASSING, skill):   # fill a third in the top voice with a passing note
            nxt_top = max(voicings[i + 1])
            if abs(nxt_top - notes[-1]) in (3, 4):
                mid = _step(notes[-1], scale, nxt_top > notes[-1])
                if min(mid, nxt_top) < max(mid, nxt_top) and mid != nxt_top:
                    t0, _ = at(ch.end_q - 0.5, ch.end_q - 0.5)
                    out.append(Note(t0, b, mid, 0.55, 'rh'))
    return out


# The pianist: each phrase swells toward its middle and eases into its cadence,
# the tune voiced over the inner parts and a touch ahead of them
PHRASE_SWELL = 0.3     # velocity added at a phrase's peak
MELODY_LEAD = 0.008    # seconds the tune is ahead of the chord
TOUCH = 0.04           # random variation of each note's velocity


def doubling(parts: dict, seed: int = 0, skill: float = 1.0) -> list[Note]:
    """The four parts as written, the way a pianist accompanies a hymn: phrases
    shaped, the tune a little forward, cadences rolled, the pedal holding each
    harmony until the next."""
    from chorale import realize
    from chorale.skill import chance, COMPETENT as COMPETENT_SKILL
    rng = np.random.default_rng(seed)
    scale, _ = realize.key_info(parts)
    sung = [p for p in parts.get('sung', parts['events']) if p in parts['events']]
    bass_onsets = sorted({n.start for n in score_notes(parts, sung[-1])})
    phrases = [(lead_in(parts) + a, lead_in(parts) + b) for a, b in parts.get('phrases', [])] or [(0.0, 1e9)]
    fermata_starts = {round(at_q, 3) for at_q in (clock(parts)(q, q)[0] for q in parts.get('fermatas_q', []))}
    last_end = max(n.end for name in sung for n in score_notes(parts, name))

    def shape(t):
        for k, (a, b) in enumerate(phrases):
            if a - 0.05 <= t <= b + 0.05:
                pos = (t - a) / max(b - a, 0.1)
                return 0.75 + PHRASE_SWELL * np.sin(np.pi * min(pos / 0.8, 1.0)) - (0.06 if k == len(phrases) - 1 else 0)
        return 0.75

    out = []
    for i, name in enumerate(sung):
        base = 0.8 if i == 0 else (0.7 if i == len(sung) - 1 else 0.58)
        for n in score_notes(parts, name):
            nxt = next((t for t in bass_onsets if t > n.start + 1e-3), n.end)
            vel = float(np.clip(base * shape(n.start) + rng.uniform(-TOUCH, TOUCH), 0.2, 0.98))
            start = n.start - (MELODY_LEAD if i == 0 else 0)
            if round(n.start, 3) in fermata_starts:   # a rolled cadence chord, bass first
                start += (len(sung) - 1 - i) * 0.03
            out.append(Note(max(0.0, start), max(n.end, nxt), n.midi, vel, name.lower()))
            if i == 0 and skill > COMPETENT_SKILL and any(abs(f - n.end) < 0.02 for f in fermata_starts) and rng.random() < chance(0.6, skill):
                upper = n.midi + (2 if (n.midi + 2) % 12 in scale else 1)   # a grace note from above into the cadence's approach
                out.append(Note(max(0.0, start - 0.06), start, upper, vel * 0.8, name.lower()))
            if i == len(sung) - 1 and abs(n.end - last_end) < 0.01 and n.midi - 12 >= 24:   # the last bass doubled an octave down
                out.append(Note(n.start, n.end, n.midi - 12, vel, name.lower()))
    return out


def sections(parts: dict) -> list[int]:
    """Each phrase's section, the way an organist hears the form: a phrase whose
    tune repeats an earlier one starts the repeat (a chorale's first lines come
    back with new words), and what follows the repeat is the last section."""
    sung = [p for p in parts.get('sung', parts['events']) if p in parts['events']]
    ends = list(parts.get('fermatas_q', [])) or [max(o + b for o, b, _ in parts['events'][sung[0]])]
    tunes, start = [], 0.0
    for e in ends:
        tunes.append(tuple(m for o, b, m in parts['events'][sung[0]] if start - 1e-6 <= o <= e + 1e-6))
        start = e + 1e-6
    section, out, repeat_of = 0, [], None
    for k, tune in enumerate(tunes):
        first = tunes.index(tune)
        if first < k and repeat_of is None:      # the repeat begins
            section, repeat_of = 1, first
        elif repeat_of is not None and section == 1 and (first == k):   # past the repeat: the last section
            section = 2
        out.append(section)
    return out


ORGAN_PLANS = [   # registrations by section: the first statement, the repeat, the rest
    ('continuo', 'continuo_bright', 'chorale'),
    ('continuo', 'chorale', 'chorale'),
    ('continuo_bright', 'continuo', 'chorale'),
]
FULL_VOICES = 4   # the right hand in the fullest section
CHORD_TIMING = (0.005, 0.006)   # seconds: an organist's chord lands a little after the beat on average, never exactly
NOTE_SPREAD = 0.004             # ...and its notes not quite together
DETACH = (0.06, 0.12)           # a repeated bass note is lifted this much before it's struck again


def organ_plan(parts: dict, seed: int = 0) -> tuple[list[str], list[int]]:
    """Each phrase's registration and right-hand voice count, seeded."""
    rng = np.random.default_rng(seed)
    secs = sections(parts)
    plan = ORGAN_PLANS[rng.integers(len(ORGAN_PLANS))]
    return [plan[min(s, 2)] for s in secs], [FULL_VOICES if s == 2 else 3 for s in secs]


def humanized(notes: list[Note], seed: int) -> list[Note]:
    """An organist, not a sequencer: each chord a little off the beat, its notes
    not quite together, repeated bass notes detached, releases varying."""
    rng = np.random.default_rng(seed)
    out, chord_shift = [], {}
    for n in sorted(notes, key=lambda n: (n.start, n.midi)):
        key = round(n.start, 3)
        if key not in chord_shift:
            chord_shift[key] = float(np.clip(rng.normal(*CHORD_TIMING), -0.02, 0.03))
        d = chord_shift[key] + rng.uniform(-NOTE_SPREAD, NOTE_SPREAD)
        out.append(Note(max(0.0, n.start + d), max(n.start + d + 0.05, n.end - rng.uniform(0, 0.03)), n.midi, n.velocity, n.voice))
    bass = sorted((n for n in out if n.voice.startswith('pedal')), key=lambda n: n.start)
    for a, b in zip(bass, bass[1:]):
        if a.midi == b.midi and b.start - a.end < 0.05:
            out[out.index(a)] = Note(a.start, max(a.start + 0.05, b.start - rng.uniform(*DETACH)), a.midi, a.velocity, a.voice)
    return out


def organ_notes(parts: dict, seed: int = 0, score_key: str | None = None, skill: float = 1.0) -> list[Note]:
    """The organ continuo through its registration plan: each note's voice says
    which registration it sounds with ('manual:chorale')."""
    regs, voices = organ_plan(parts, seed)
    ends = [lead_in(parts) + TempoMap.from_json(parts['timing']).end(q) for q in parts.get('fermatas_q', [])] or [1e9]
    phrase_of = lambda t: next((k for k, e in enumerate(ends) if t < e - 0.05), len(ends) - 1)
    three = continuo(parts, 'organ', seed, score_key)
    four = continuo(parts, 'organ', seed, score_key, voices=FULL_VOICES) if FULL_VOICES in voices else three
    out = []
    for src, want in ((three, 3), (four, FULL_VOICES)):
        for n in src:
            k = phrase_of(n.start)
            if voices[k] == want or (n.voice == 'pedal' and want == 3):
                out.append(Note(n.start, n.end, n.midi, n.velocity, f'{n.voice}:{regs[k]}'))
    if skill > 0.6:   # a skilled organist's mordent on the top note before each cadence
        from chorale.skill import chance
        rng = np.random.default_rng(np.random.SeedSequence([seed, 17]))
        tops = {}
        for n in out:
            if n.voice.startswith("manual") and any(abs(n.end - e) < 0.15 for e in ends):
                tops[n.start] = max(tops.get(n.start, n), n, key=lambda x: x.midi)
        for n in tops.values():
            if rng.random() < chance(0.5, skill):
                below = n.midi - (1 if (n.midi - 1) % 12 in realize_scale(parts, score_key) else 2)
                out += [Note(n.start, n.start + 0.06, n.midi, n.velocity, n.voice), Note(n.start + 0.06, n.start + 0.12, below, n.velocity, n.voice)]
                out[out.index(n)] = Note(n.start + 0.12, n.end, n.midi, n.velocity, n.voice)
    return humanized(out, seed)


MARCATO = 0.12   # how much louder the piano brings out the tune where the score says so
# A pianist voices each chord (by ear: every note at one touch left the bass booming and the tune lost):
# (the tune, inner voices and figures, the bass): set apart in a sparse texture (a tune over an accompaniment),
# closer in a thick, chordal one where every voice is part of the harmony; a piano's low strings carry anyway
SPARSE_TOUCH, THICK_TOUCH = (1.08, 0.74, 0.82), (1.04, 0.88, 0.9)   # by ear: more contrast makes the tune too obvious
SPARSE_NOTES, THICK_NOTES = 2.0, 4.0   # notes struck together, on average around a moment: sparse, thick
LEGATO_RATIO = 0.75   # a note held this much of the way to the next in its hand is legato, pedalled through
LENGTH = {'staccato': 0.45, 'staccatissimo': 0.25}   # of the written length a detached note sounds
ACCENT = 0.12         # an accent's extra touch
PEDAL_MAX = 4.0  # seconds a pedal is held at most: changed with each bass note, as an organ part needs on a piano


def voiced(notes: list) -> list[Note]:
    """A written part voiced as a pianist voices it: the tune found and sung out (the smoothest line through
    the right hand, registration.melody), inner voices under it, the bass supporting, set further apart the
    sparser the texture."""
    from chorale.registration import melody
    tune = {id(n) for n in melody([n for n in notes if n.voice == 'rh'])}
    starts = {}
    for n in notes:
        starts.setdefault(round(n.start, 2), []).append(n)
    onsets = np.array(sorted(starts))
    sizes = np.array([len(starts[k]) for k in sorted(starts)])
    bass = {id(min(c, key=lambda n: n.midi)) for c in starts.values() if any(n.voice == 'lh' for n in c)}
    out = []
    for n in notes:
        near = sizes[(onsets > n.start - 1.0) & (onsets < n.start + 1.0)]
        thick = float(np.clip(((near.mean() if len(near) else 1) - SPARSE_NOTES) / (THICK_NOTES - SPARSE_NOTES), 0, 1))
        weights = [s + (t - s) * thick for s, t in zip(SPARSE_TOUCH, THICK_TOUCH)]
        touch = weights[0] if id(n) in tune else weights[2] if id(n) in bass else weights[1]
        out.append(Note(n.start, n.end, n.midi, float(np.clip(n.velocity * touch, 0.08, 0.98)), n.voice))
    return out


def pedalled(notes: list, pedal: list | None = None) -> list[Note]:
    """The damper pedal on what was played (after the hands: the pedal holds notes, the fingers don't). Where
    the score marks it (pedal: [(down, up)] seconds), exactly there; where it doesn't, only through legato
    writing (a note held LEGATO_RATIO of the way to its hand's next), changed with each new bass note, so a
    detached note is never pedalled."""
    starts = {}
    for n in notes:
        starts.setdefault(round(n.start, 2), []).append(n)
    bass = {id(min(c, key=lambda n: n.midi)) for c in starts.values() if any(n.voice == 'lh' for n in c)}
    changes = sorted({n.start for n in notes if id(n) in bass})
    by_hand = {}
    for n in notes:
        by_hand.setdefault(n.voice, []).append(n.start)
    for v in by_hand: by_hand[v] = sorted(set(by_hand[v]))
    out = []
    for n in notes:
        end = n.end
        if pedal is not None:
            span = next(((a, b) for a, b in pedal if a - 0.02 <= n.start < b), None)
            if span: end = max(end, span[1])
        else:
            following = next((t for t in by_hand[n.voice] if t > n.start + 0.02), None)
            if following is None or (n.end - n.start) >= LEGATO_RATIO * (following - n.start):
                nxt = next((t for t in changes if t > n.start + 0.05), n.end)
                end = max(end, min(nxt, n.start + PEDAL_MAX))
        out.append(Note(n.start, end, n.midi, n.velocity, n.voice))
    return out


# A fine player is never a sequencer (by ear: dead-on notes sound mechanical even with the chord jitter):
MOVE_S = 0.010   # a phrase's slow push and pull, either side of the beat, smooth over seconds (by ear: more is loose for a fine player)
LEAN_S = 0.004   # within a beat, the notes in its middle a touch late, caught up by the next beat
WEIGHT_S = 0.005 # a bar's first note given a moment's weight
LEGATO_S = 0.018 # an organist's legato: each manual note held into the next
SHARED = 0.6     # of the push and pull the hands and feet share; the rest is each one's own
PEDAL_COMPASS = (36, 67)   # the pedalboard's written range, C to g' (30 notes, Cavaille-Coll's and most since)
FEET_LAG_S = 0.012   # the pedal a little behind the hands


def movement(seed: int, skill: float = 1.0):
    """A player's slow push and pull: seconds early (-) or late (+) at time t, smooth over several seconds;
    a weaker player moves more."""
    r = np.random.default_rng(np.random.SeedSequence([seed, 53]))
    periods, phases = r.uniform(3.0, 9.0, 3), r.uniform(0, 2 * np.pi, 3)
    scale = MOVE_S * (1 + 2 * max(0.0, 1 - skill))
    return lambda t: scale * float(np.mean([np.sin(2 * np.pi * t / p + ph) for p, ph in zip(periods, phases)])) * 1.6


def organ_compass(notes: list[Note]) -> list[Note]:
    """Notes written below the organ's lowest key, C (a harmonium's F1, a piano's deep bass), played an octave
    up: in the pedal, whose 16' stops sound an octave below the key, that is the written pitch."""
    return [Note(n.start, n.end, n.midi + 12 * int(np.ceil((PEDAL_COMPASS[0] - n.midi) / 12)), n.velocity, n.voice)
            if n.midi < PEDAL_COMPASS[0] else n for n in notes]


def feet_can(notes: list[Note]) -> list[Note]:
    """Bass notes go to the pedal only where two feet can play them (performer.py's feet, at their best):
    a line too fast or jumpy for feet (a piano's left hand) stays in the left hand."""
    from chorale import performer
    lim = performer.Limits(1.0)
    foot = {'left': (None, -9.0), 'right': (None, -9.0)}
    out = []
    for n in sorted(notes, key=lambda n: n.start):
        if n.voice != 'pedal':
            out.append(n); continue
        late = {f: (performer.foot_time(lim, n.midi - at) - (n.start - when) if at is not None else -1.0) for f, (at, when) in foot.items()}
        f = min(late, key=late.get)
        if late[f] > 0:   # no foot gets there: the left hand takes it
            out.append(Note(n.start, n.end, n.midi, n.velocity, 'manual-lh')); continue
        foot[f] = (n.midi, n.start)
        out.append(n)
    return out


def written(parts: dict, instrument: str, seed: int = 0) -> list[Note]:
    """The score's own keyboard part, as written (parts['written']: every staff, each note), on the
    tempo map the choir sings to. The piano plays to the dynamic shape the score writes (expression.py),
    the tune brought out where it's marked; the organ's notes go to registration.py, which draws the
    stops, so here they're only told apart into manual and pedal (the lowest staff's lowest notes)."""
    from chorale import expression
    at = clock(parts)
    rng = np.random.default_rng(seed)
    staves = list(parts['written'])
    shape = expression.of(parts, staves)
    bar_q = parts['timing']['bar_q']
    together, limbs = movement(seed), {k: movement(seed + 1 + i) for i, k in enumerate(('right', 'left', 'feet'))}
    def moved(off, a, limb):
        """Where a note struck at score position off (time a) really lands: the phrase's push and pull (mostly
        shared, partly each hand's and the feet's own), the beat's shape, the bar's weight; the feet a little
        behind (a foot is slower than a finger)."""
        frac = off % 1.0
        return (a + SHARED * together(a) + (1 - SHARED) * limbs[limb](a) + LEAN_S * np.sin(np.pi * frac)
                + (WEIGHT_S if abs(off % bar_q) < 1e-6 else 0.0) + (FEET_LAG_S if limb == 'feet' else 0.0))
    out = []
    for name in staves:
        evs = parts['written'][name]
        lowest, highest = {}, {}
        for off, beats, midi, dyn, *_ in evs:
            k = round(off, 4)
            lowest[k], highest[k] = min(lowest.get(k, midi), midi), max(highest.get(k, midi), midi)
        for off, beats, midi, dyn, *rest in evs:
            art = rest[0] if rest else ''
            a, b = at(off, off + beats)
            b = a + (b - a) * LENGTH.get(art, 1.0)   # detached as marked
            pedal = (instrument == 'organ' and len(staves) > 1 and name == staves[-1] and midi == lowest[round(off, 4)]
                     and midi <= PEDAL_COMPASS[1])   # the bass to the feet (one written below the pedalboard too: organ_compass)
            limb = 'feet' if pedal else 'right' if name == staves[0] else 'left'
            a, b = moved(off, a, limb), moved(off + beats, b, limb)
            if instrument == 'organ':
                hand = 'manual' if name != staves[-1] or len(staves) == 1 else 'manual-lh'   # each hand's staff: one can draw stops while the other plays
                out.append(Note(a, b + (0 if pedal else LEGATO_S), int(midi), 0.7, 'pedal' if pedal else hand))
            else:
                tune = MARCATO if shape.marcato(off) and name == staves[0] and midi == highest[round(off, 4)] else 0.0
                vel = float(np.clip(0.2 + 0.75 * shape.level(off) + tune + (ACCENT if art == 'accent' else 0) + rng.uniform(-TOUCH, TOUCH), 0.12, 0.98))
                out.append(Note(a, b, int(midi), vel, 'rh' if name == staves[0] else 'lh'))
    if instrument == 'organ':
        return humanized(feet_can(organ_compass(out)), seed)
    return voiced(out)   # pedalled after the hands have played it (render)


def realize_scale(parts: dict, score_key: str | None) -> list[int]:
    from chorale import realize
    return realize.key_info(parts, score_key)[0]


def notes_for(parts: dict, instrument: str, style: str | None = None, seed: int = 0, score_key: str | None = None,
              skill: float = 1.0) -> list[Note]:
    style = style or ('written' if parts.get('written') else STYLE[instrument])   # a score's own part comes first
    if style == 'written':
        return written(parts, instrument, seed)
    if style == 'bass':       # the continuo's bass line alone, as written: no right hand, nothing realized
        line = parts.get('continuo') if parts.get('continuo') in parts['events'] else list(parts['events'])[-1]
        voice = 'pedal' if instrument == 'organ' else 'lh'
        return [Note(n.start, n.end, n.midi, 0.7, voice) for n in score_notes(parts, line)]
    if instrument == 'organ' and style == 'continuo':
        return organ_notes(parts, seed, score_key, skill)
    if instrument == 'organ':   # doubling on the organ: manual for the upper parts, pedal for the bass
        sung = [p for p in parts.get('sung', parts['events']) if p in parts['events']]
        return humanized([Note(n.start, n.end, n.midi, n.velocity, ('pedal' if n.voice == sung[-1].lower() else 'manual') + ':chorale')
                          for n in doubling(parts, seed, skill)], seed)
    return continuo(parts, instrument, seed, score_key, skill=skill) if style == 'continuo' else doubling(parts, seed, skill)


# Where each instrument stands and how loud it sits: (pan, distance), dB under
# the choir, dB more into the room. The organ is up in the gallery and fills
# the building; the harpsichord and piano are down by the basses with the
# continuo. Levels set by ear: the organ sits at a fixed 10 dB under the
# choir, an accompaniment the voices are heard over at every dynamic.
PLACE = {'organ': ((0.0, 0.9), -10.0, 3.0), 'harpsichord': ((0.3, 0.35), -7.0, 0.0), 'piano': ((0.35, 0.4), -6.0, 0.0)}


def render(parts: dict, instrument: str, style: str | None = None, registration: str | None = None,
           seed: int = 0, score_key: str | None = None, skill: float = 1.0, events: list[dict] | None = None,
           organ_style: str | None = None, level_db: float = 0.0):
    """The accompaniment's sound and where it goes: (stereo, room.Seat, dB under the choir, dB more into the room).
    skill (skill.py): 0.6 a competent player; higher ornaments more, lower makes mistakes, and very low breaks down.
    events (ensemble.py): how it plays with the choir when one of them falls apart. level_db: louder (or, negative,
    quieter) than where the instrument usually sits."""
    from chorale import organ, room, sampler, skill as playing, console, registration as stops
    style = style or ('written' if parts.get('written') else STYLE[instrument])
    notes = notes_for(parts, instrument, style, seed, score_key, skill)
    phrases = [(lead_in(parts) + a, lead_in(parts) + b) for a, b in parts.get('phrases', [])]
    notes = playing.perform(notes, skill, seed, realize_scale(parts, score_key), phrases, events)
    if instrument == 'piano' and style == 'written':   # the pedal on what the hands played
        notes = pedalled(notes, [clock(parts)(a, b) for a, b in parts.get('pedal', [])] or None)
    if instrument == 'organ':
        regs, box = organ.REGISTRATIONS, None
        changes = None
        if registration:   # one registration throughout
            notes = [Note(n.start, n.end, n.midi, n.velocity, n.voice.split(':')[0] + ':' + registration) for n in notes]
        elif style == 'written':   # the organist's own plan, from the period and the score's dynamics
            notes, regs, box, changes = stops.plan(notes, parts, list(parts['written']), seed, skill, organ_style)
        sound = organ.play_plan(notes, regs, seed, box)
        noises, wind = console.render(notes, stops.changes_of(notes, regs) if changes is None else changes, box, len(sound) / organ.SR, seed, organ=sound)
        n = min(len(sound), len(wind), len(noises))
        sound = sound[:n] * wind[:n, None] + noises[:n]
    else:
        sound = sampler.play(notes, instrument, seed)
    (pan, distance), under, fills = PLACE[instrument]
    return sound, room.Seat(pan, distance), under + level_db, fills
