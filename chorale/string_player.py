"""A string player's body playing a part, the way performer.py is a keyboard player's. Two hands, each busy
until its last motion is done: the left hand (where it sits on the neck, which finger is down) and the bow arm (its
direction, its string, its weight against its speed). The player's pulse asks for each note and the body gives it
when it can, never sooner, so a passage too hard for a player makes them late, and the lateness carries: they slow
down, catch up in a rest, or leave notes out to rejoin the beat. What's heard comes from the hands: a finger late on
a new bow sounds the old pitch or the open string first, a finger down early ends the note before a moment early, a hand
position's tuning is set where the shift lands and kept until the next, a note is put right only once it's been
heard, and the tone is the bow's weight against what its speed wants (a whistle too light, a crunch too heavy). Skill
shrinks every limit; at 1 they're the top of what trained players do, so a fine player plays anything humanly
possible without a fault. Below 0.1 the hand's grip tires and the bow is dropped.

The player's output is a performance, not a sound: each note's start and end, its pitch over time and its loudness
over time (the bow), with the faults as events, for the guide strings (sampler.play_curves) now and a string
renderer later.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Instrument:
    open: tuple[int, ...]   # the open strings, sounding MIDI, low to high
    string_mm: float        # vibrating length, nut to bridge
    bow_mm: float           # the bow's hair, frog to tip
    positions: int          # semitones up a string the hand plays (the fingerboard's end)


# Standard full-size instruments: tunings as written in any orchestration text; string lengths (Vienna Symphonic
# Library's instrument pages and luthiers' standards: violin 328 mm, viola 16 in body about 380 mm, cello 690 mm,
# 3/4 double bass about 1050 mm); bow hair (violin 650 mm of hair on a 750 mm stick and so on: the usable stroke is
# taken as USABLE of the stick, below). The double bass sounds an octave below its written line: these are sounding.
INSTRUMENTS = {
    'violin': Instrument((55, 62, 69, 76), 328.0, 750.0, 24),
    'viola': Instrument((48, 55, 62, 69), 380.0, 740.0, 24),
    'cello': Instrument((36, 43, 50, 57), 690.0, 720.0, 24),
    'bass': Instrument((28, 33, 38, 43), 1050.0, 690.0, 19),
}


def in_range(midi: int, kind: str) -> int:
    """A note the instrument can play: one below its lowest string, or above its top position (an edition's octave
    slip, a line written for another instrument), taken an octave up or down, as a player would."""
    inst = INSTRUMENTS[kind]
    while midi < inst.open[0]:
        midi += 12
    while midi > inst.open[-1] + inst.positions:
        midi -= 12
    return midi


def stops(midi: int, kind: str) -> list[tuple[int, int]]:
    """Every (string, semitones above it) that sounds midi, taken into the instrument's range first."""
    inst = INSTRUMENTS[kind]
    midi = in_range(midi, kind)
    return [(s, midi - o) for s, o in enumerate(inst.open) if 0 <= midi - o <= inst.positions]


def finger_mm(kind: str, semitones: int) -> float:
    """How far from the nut a finger stops a string to raise it this many semitones."""
    return INSTRUMENTS[kind].string_mm * (1 - 2 ** (-semitones / 12))


# The bow. A stroke has to sound its notes at their loudness for as long as they last, and the bow is only so long.
# Louder needs a faster bow, or more weight nearer the bridge, which takes control: Askenfelt's measurements of
# violinists (1989, "Measurement of the bowing parameters in violin playing II") put bow speeds at 0.05-0.3 m/s and
# show sustained forte held at the slow end by pressure and contact point. So a fine player's slowest bow for a
# loudness is low, a weaker one's faster (less control of weight and contact point).
USABLE = 0.9                 # of the stick, a stroke's usable hair (frog and tip margins)
SLOW_MM_S = (25.0, 120.0)    # a 1.0 player's slowest bow for a sustained tone: at level 0, and per unit of level
UNSURE_BOW = 1.5             # a 0.0 player's slowest bow is this much more than the 1.0 player's, per unit
RETAKE_S = 0.25              # a rest this long lets the bow be lifted and set again at the frog (by ear)
SPLIT_BELOW = 0.5            # a player under this splits a slur the bow can't hold; a note still too long, and a
                             # better player's long slur, is held with bow changes inside it, unheard at 1 (any string
                             # method's bow-change study), heard more as skill falls
MIN_NOTE_S = 0.03            # a grace note's time, at least


@dataclass
class Stroke:
    notes: list[int]         # indices into the part's notes
    down: bool
    length_mm: float         # bow used
    level: float             # the loudness the bow allows (at most what was asked)
    inner: int = 0           # bow changes made inside it (a long note or slur held by a player who can hide them)


def slowest_mm_s(level: float, skill: float) -> float:
    return (SLOW_MM_S[0] + SLOW_MM_S[1] * level) * (1 + UNSURE_BOW * (1 - skill))


def bow(starts: list[float], ends: list[float], levels: list[float], slur_of: list[int | None], kind: str,
        skill: float, downbeats: list[bool] | None = None) -> list[Stroke]:
    """The bow strokes for a part's notes (times in render seconds): a slur is one stroke, separate notes one
    each, alternating, a downbeat after a rest taken down-bow. A stroke the bow can't hold at its loudness is split
    at its middle note by a weaker player; what's still too long is held with bow changes inside it."""
    usable = INSTRUMENTS[kind].bow_mm * USABLE
    groups, cur = [], []
    for i, s in enumerate(slur_of):
        if cur and (s is None or slur_of[cur[-1]] != s):
            groups.append(cur); cur = []
        cur.append(i)
        if s is None:
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)

    def needs(g):   # bow length the group needs at its loudness, and how long it lasts
        dur = sum(max(MIN_NOTE_S, ends[i] - starts[i]) for i in g)
        return slowest_mm_s(max(levels[i] for i in g), skill) * dur, dur

    fitted = []
    for g in groups:
        todo = [g]
        while todo:
            h = todo.pop(0)
            if needs(h)[0] > usable and len(h) > 1 and skill < SPLIT_BELOW:
                mid = len(h) // 2
                todo[:0] = [h[:mid], h[mid:]]
            else:
                fitted.append(h)
    out, down = [], True
    for k, g in enumerate(fitted):
        if k:
            rest = starts[g[0]] - ends[fitted[k - 1][-1]]
            down = True if (downbeats and downbeats[g[0]] and rest >= RETAKE_S) else not out[-1].down
        need, dur = needs(g)
        level = max(levels[i] for i in g)
        inner = 0
        if need > usable:   # changes bow inside it, as smoothly as the player can (a weaker one is heard)
            inner = int(np.ceil(need / usable)) - 1
        out.append(Stroke(g, down, min(need, usable), level, inner))
    return out


# The left hand. Each note is stopped somewhere: a best path over the part, as a player fingers it, keeping the
# hand still (a shift costs its distance along the string), crossing few strings (more inside a slur, which wants
# one string's colour) and singing long notes on a stopped string rather than an open one (no vibrato there).
HAND_SPAN = 5        # semitones the four fingers cover from the first without moving the hand: a fourth in first
                     # position (any violin method's first position, first finger a tone above the nut)
CHORD_REACH = 9      # semitones apart a chord's stopped notes can be on different strings, at skill 1: a fingered tenth
                     # (first finger to fourth on the next string up, a fourth's frame stretched), which virtuosos
                     # play; HAND_SPAN + 1 at skill 0


STRETCH_MM = 20.0    # each semitone a chord's hand is stretched past HAND_SPAN + 1: taken only where nothing easier
                     # holds the chord (by ear, as a shift of about a tone)


def chord_reach(skill: float = 1.0) -> float:
    return HAND_SPAN + 1 + (CHORD_REACH - HAND_SPAN - 1) * skill
CROSS_MM = 4.0       # a string crossing's cost, in mm of shift (by ear: a crossing is far easier than a shift)
SLUR_CROSS_MM = 20.0  # more inside a slur
OPEN_MM = 30.0       # an open string for a note longer than OPEN_HELD_S: about a shift of a third, so a held
                     # note is stopped (and sings with vibrato) unless that costs a real shift
OPEN_HELD_S = 0.4    # long enough for vibrato to be heard (VIBRATO_AFTER_S + VIBRATO_IN_S)
HIGH_MM = 0.1        # per mm up the string: other things equal, the lower position (first position's open
                     # sound and easy intonation)
UNKNOWN_MM = 40.0    # per semitone above the positions a player knows (Limits.known)
LATE_MM = 2000.0     # per second a shift would run past the time it has (a fine player's shift, STEAL of the note
                     # before): a player doesn't choose a fingering they can't make in time


def cents_off(kind: str, semitones: int, mm: float) -> float:
    """How far out of tune a finger is that stops the string mm toward the bridge (sharp) from where this note is."""
    rest = INSTRUMENTS[kind].string_mm - finger_mm(kind, semitones)
    return float(1200 * np.log2(rest / max(rest - mm, 1.0)))


def _hands(p: int) -> list[int]:
    """Where the first finger can be (semitones above the nut) for a note p semitones up its string."""
    return list(range(max(1, p - HAND_SPAN), max(1, p - 1) + 1)) if p > 0 else []


def finger(midis: list[int], slur_of: list[int | None], kind: str, lengths: list[float] | None = None,
           hands: bool = False, known: float = 24.0, chorded: list[bool] | None = None,
           strings: list | None = None) -> list[tuple]:
    """A (string, semitones) for each note: the fingering a player would choose (a best path over the part);
    with hands, (string, semitones, where the first finger is). A chorded note (the top of a chord) may sit on an
    open string however long: the chord's lower notes want the strings below it. A note given a string in `strings`
    (not None) is played on it: a figure's note on the string its chord is stopped on."""
    if not midis:
        return []
    prev = None   # state (string, semitones, hand) -> (cost, path)
    for i, m in enumerate(midis):
        held = lengths[i] if lengths else 0.0
        cur = {}
        for s, p in stops(m, kind):
            if strings and strings[i] is not None and s != strings[i]:
                continue
            open_held = p == 0 and held > OPEN_HELD_S and not (chorded and chorded[i])
            extra = (OPEN_MM if open_held else 0.0) + HIGH_MM * finger_mm(kind, p)
            reach = _hands(p)
            if reach and min(reach) > known:   # a position this player doesn't know: only if nothing else reaches
                extra += UNKNOWN_MM * (min(reach) - known)
            if prev is None:
                for h in reach or [1]:
                    cur[(s, p, h)] = (extra, [(s, p, h)])
                continue
            for (s0, p0, h0), (c0, path) in prev.items():
                for h in reach or [h0]:   # an open string leaves the hand where it is
                    shift = abs(finger_mm(kind, h) - finger_mm(kind, h0))
                    cross = abs(s - s0) * (SLUR_CROSS_MM if slur_of[i] is not None and slur_of[i] == slur_of[i - 1] else CROSS_MM)
                    late = 0.0
                    if lengths and shift > 0:
                        late = max(0.0, SHIFT_S[0] + SHIFT_S[1] * shift - STEAL * lengths[i - 1])
                    c = c0 + shift + cross + extra + LATE_MM * late
                    if (s, p, h) not in cur or c < cur[(s, p, h)][0]:
                        cur[(s, p, h)] = (c, path + [(s, p, h)])
        prev = cur
    best = min(prev.values(), key=lambda v: v[0])[1]
    return best if hands else [(s, p) for s, p, h in best]


# The performance: a body playing through the part. Two hands, each busy until its last motion is done: the left
# hand (where it sits on the neck, which finger is down) and the bow arm (its direction, the string it's on, its
# weight against its speed). Each note is asked for by the player's own pulse and sounds when the body can give it,
# never before: the bow can't change again sooner than the arm can, a finger can't go down sooner than the last one
# came up, a shift takes its time. What's late stays late into the next note; the player gives way (a weaker one's
# pulse slows to what the hands can do), catches up in a rest or a long note, or leaves notes out to rejoin the beat.
# What's heard comes from the hands' states, not from the note: the pitch at any moment is whatever the finger is
# doing when the bow sounds (a finger late on a new bow sounds the old pitch, or the open string, until it lands);
# a hand position's tuning is set where the shift lands and kept until the next shift; the tone is the bow's weight
# against its speed (too light whistles, too heavy crunches).
#
# Limits at skill 1 are the top of what trained players do, so a skill-1 player plays anything humanly possible
# without a fault; they shrink as skill falls, and every error grows as the player nears a limit, not only past it.
# - SHIFT: the passagework shift, not the expressive one (60-150 ms, measured on slow shifts): professionals play
#   three-octave scales slurred in fours at sixteenths = 144 and Paganini's passagework without a slide or a
#   stumble, which puts a shift of a third high up within about 50 ms: 25 ms plus 0.4 ms a mm at skill 1.
# - FINGER_RATE, BOW_RATE: notes a second a finger change, and bow changes a second, at skill 0 and 1. At 1, the
#   top of virtuoso passagework (Paganini's caprices at tempo, about 16 notes a second); fast repeated bowing is
#   "typically 4-8 notes per second", 7.5 "still quite moderate" for advanced amateurs, students and professionals,
#   whose own tempi averaged 104, 109 and 123 bpm in sixteenths (Schoonderwaldt & Altenmueller 2014, PLOS ONE);
#   beginners change bow direction more slowly (Mizuho & Sugiura 2025). Below that no measured ladder exists: the
#   skill-0 ends are by ear, and the scale between them geometric.
# - LEAD_S: the fingers go down a moment before the bow; skilled players' finger-bow timing spreads over about
#   -12 to 60 ms without being heard (Baader, Kazennikov & Wiesendanger 2005).
# - INTONATION: professionals land within about 5-10 cents (Kantorski 1986; Geringer); a weak player's hand
#   position is off by 30 or so, more after a long shift, and the error is the hand's, kept across the position.
#   Players tend sharp rather than flat (Geringer, MacLeod & Sasanfar). A note is put right only once the player has
#   heard it (HEAR_S), and a weaker player hears less of it.
# - BOW: the tone holds between a least and a most bow weight for a speed and contact point (Schelleng); a
#   professional keeps the weight steady and well inside it, a beginner's weight ranges more, and speed is uneven
#   along the stroke, faster in the middle (Mizuho & Sugiura 2025). Weight outside the window: a whistle (too light)
#   or a crunch (too heavy); a weaker player's bow change lands heavy.
# - VIBRATO: violin about 6 Hz, a quarter-tone wide at most (peak deviation 15-25 cents: Seashore; MacLeod 2008),
#   the lower instruments a little slower and narrower; it starts a moment into a note and only on notes long enough.
CURVE_HZ = 100
GRACE_S = 0.07               # a grace note's time, taken just before its note (by ear)
GRACE_Q = 1e-3               # where a grace note is filed, just before its note's quarter
SHIFT_S = (0.025, 0.0004)    # seconds, and per mm, at skill 1
STEAL = 0.5                  # of the note before, the time a fingering may plan a shift to take from it
FINGER_RATE = (4.0, 16.0)    # finger changes a second, skill 0 and 1 (by ear at 0)
BOW_RATE = (3.0, 14.0)       # bow changes a second, skill 0 and 1 (by ear at 0)
CROSS_ARM_S = (0.06, 0.012)  # the bow arm's move to the next string, each string crossed, skill 0 and 1 (by ear)
LEAD_S = 0.015               # the finger goes down this long before the bow asks for the note
INTONATION_CENTS = 4.0       # a 1.0 player's landing, standard deviation
WEAK_INTONATION_CENTS = 30.0  # a 0.0 player's
FINGER_SHARE = 0.5           # of the landing error, a finger's own placing within the hand (the rest the hand's)
SHARP_CENTS = 6.0            # a 0.0 player's lean sharp (by ear)
HEAR_S = (0.35, 0.10)        # how long into a note before the player hears it and puts it right, skill 0 and 1
CORRECT_S = 0.12             # a correction's time
KNOWN = (5, 24)              # how far up the neck a player's hand knows its way (semitones above the nut, where the
                             # first finger sits), skill 0 and 1, growing as skill squared: a beginner plays in first
                             # position, the high positions come last (any method's order). Above it each semitone
                             # makes a shift UNKNOWN_SLOW times slower and its landing UNKNOWN_OFF times wider (by ear).
UNKNOWN_SLOW, UNKNOWN_OFF = 0.5, 0.25
AIM_S = (0.03, 0.0003)       # a shift's landing scatter, mm per (mm moved / seconds taken), skill 0 and 1, between
                             # them geometric. Schmidt's law of rapid aimed movement (Schmidt et al. 1979, Psych.
                             # Review): the scatter grows with distance over movement time. At 1 an octave's shift
                             # (130 mm) in 80 ms lands within about 0.5 mm, under 5 cents; at 0.1 within about a
                             # semitone, a wrong note as often as not (by ear, against the user's listening).
FORCE_SD = (0.16, 0.03)      # the bow's weight against what the tone wants, log10 spread, skill 0 and 1. By ear: at
                             # 0.30 a 0.3 player crunched a quarter of a hard passage's notes, far too often; at 0.16
                             # about one in ten there, almost none at 0.6
WINDOW = 0.45                # log10 half-width of the tone's weight window, soft (Schelleng's: about tenfold)
LOUD_NARROWS = 0.4           # of it lost at full loudness (near the bridge the window narrows)
LANDING_S = 0.08             # a heavy bow change's crunch, before the stroke settles (by ear)
# Three more of the bow's faults, from the same weight and the stroke it's in (each set by ear, as FORCE_SD was):
# a short separate stroke landing light bounces (attack-rebond: the bow springs off before it bites); a loud stroke's
# bow, nearer the bridge, strays onto it as a less controlled player places it (richness-bridge: glassy, until heard
# and moved); a long note's weight wavering past part of the window is an unsteady tone (timbre).
BOUNCE_S = 0.25              # a stroke this short or shorter can bounce (a sixteenth at 60)
BOUNCE_LIGHT = 0.5           # landing lighter than this share of the window toward a whistle
BRIDGE_SD = (1.2, 0.1)       # where a stroke's bow lands against where it's meant to, log2 of contact, skill 0 and 1
BRIDGE_MIN = 0.035           # nearer the bridge than this share of the string: glassy (sul ponticello's 0.02, Askenfelt)
UNSTEADY_S = 0.8             # a note this long can waver
UNSTEADY_SHARE = 0.3         # wavering past this share of the window
# The bow's physics under the level a player aims for. A bowed string's amplitude follows the bow's speed at a
# contact point (Helmholtz motion: doubling the speed doubles it, 6 dB; Cremer, The Physics of the Violin), and the
# arm's weight reaches the string less toward the tip, so a down-bow fades and an up-bow grows unless the player
# leans in. A player evens these out with weight and contact point, a fine one mostly, never wholly: what's left is
# the life in the line even at one dynamic. The strings themselves differ: at one marked dynamic OrchideaSOL's
# lowest string measures louder and its top one quieter (dB, low string to high, the median over pp, mf and ff,
# measured), what a professional leaves of it; a weaker player evens it out less.
# A stroke's loudness through the bow, past its attack and before its release: URMP's violin notes (2,182, 0.4-1.6 s,
# measured) rise from just after the attack to three quarters through, then ease (dB about the note's median, the
# attack's first and the release's last tenth left to the bow-change dips), and each tilts its own way about that
STROKE_SWELL_DB = (-1.7, -1.2, -0.9, -0.6, -0.2, 0.1, 0.4, 0.6, 0.8, 1.0, 1.0, 1.1, 1.1, 1.0, 0.8)
NOTE_SHAPED_S = 0.3          # a note this long gets its own swell and tilt, slurred or not (URMP's are measured
                             # note by note, slurred ones among them); shorter ones share their stroke's
STROKE_TILT_DB = (6.0, 5.0)  # sd of a stroke's swell or fade end to end, skill 0 and 1: URMP's spread about 5.7 dB
                             # (10th to 90th percentile -7.8 to +6.9) holds the score's own dynamics too (by ear)
# A long note's loudness as a solo violinist moves it: the Bach Violin Dataset's lone notes of 0.6 s and more (Garner,
# Ko, Kim, Telmanyi: 931 notes, each violinist weighted alike, the middle 10-90% of each, vibrato's own wobble
# smoothed out over 180 ms, measured) arch up to the middle and fall by the end, and move a median 7 dB (10th
# percentile 2.8): fitted as the arch scaled by about N(1, NOTE_ARCH_SD) and a tilt end to end, note by note
NOTE_SWELL_DB = (-1.0, -0.7, -0.3, 0.1, 0.6, 0.9, 1.1, 1.1, 1.0, 0.7, 0.3, -0.1, -0.7, -1.1, -1.9)
LONG_NOTE_S = 0.6
NOTE_ARCH_SD = 0.5
NOTE_TILT_DB = (15.0, 13.0)  # sd end to end, skill 0 and 1 (skill 1 fitted; a weaker player's less controlled)
LEVEL_DB = 32.0              # dB a unit of level (the renderer's violin scale, pp to ff, measured)
SPEED_DB = 6.0               # per doubling of bow speed, before the player evens it out
TIP_DB = 6.0                 # frog to tip at one arm weight, before the player evens it out (by ear)
EVEN = (0.3, 0.8)            # of the bow's speed and weight effects a player evens out, skill 0 and 1 (by ear)
FULL_BOW_S = 2.0             # a separate note this long takes the whole bow; shorter ones a share of it growing as
BOW_SHARE_POWER = 0.5        # this power of their length, so a short note's bow is faster (by ear)
STRING_DB = {'violin': (2.6, -1.1, -1.4, 0.4), 'viola': (2.2, 0.1, -1.7, -0.7), 'cello': (2.6, 1.3, -1.1, -2.1),
             'bass': (4.3, 3.8, -0.5, -5.9)}
STRING_UNEVEN = 0.5          # a 0.0 player's string differences this much wider than a professional's (by ear)
CONTACT = (0.14, 0.07)       # where the bow plays, soft to loud: nearer the bridge louder (Askenfelt 1989)
BOW_SPEED = (0.1, 0.35)      # m/s, soft to loud (Askenfelt 1989: 0.05-0.3 in performance)
HEAVY_CHANGE = 0.4           # a weaker player's bow change lands heavier by this many spreads (scaled by 1 - skill;
                             # by ear, with FORCE_SD)
BOW_UNEVEN = 0.15            # a 0.0 player's swell in the middle of a stroke, in level
WEIGHT_LEVEL = 0.15          # a stroke's weight off what the tone wants, in level per log10 of weight (heavier, louder)
VIBRATO = {'violin': (5.7, 18.0), 'viola': (5.5, 16.0), 'cello': (5.2, 16.0), 'bass': (4.8, 14.0)}   # Hz, peak cents:
# the violin's rate URMP's median (measured), the lower instruments' a little slower in the same proportions
VIBRATO_AFTER_S, VIBRATO_MIN_S, VIBRATO_IN_S = 0.15, 0.25, 0.2
VIBRATO_FROM = 0.4           # vibrato is learnt after the basics: none below this skill, slow, narrow and uneven
                             # just above it, regular at 1 (any method's order; the slow early vibrato by ear)
VIBRATO_EARLY_HZ = 4.0
# A fine player's vibrato isn't a dial: URMP's violins (504 held notes, measured) vary their rate about 8% from
# note to note and their width about 30%, each cycle's width about 22% from the last (its rate under the 8% the
# frame rate can resolve), and the width follows the bow, about 5% more for each dB louder within a note
VIB_NOTE_RATE, VIB_NOTE_WIDTH = 0.08, 0.30
VIB_CYCLE_RATE, VIB_CYCLE_WIDTH = 0.04, 0.22
VIB_PER_DB = 0.05
JITTER_S = 0.003             # a fine player's unevenness (performer.JITTER_S)
LOAD_NOISE = 1.0             # each error grows by this times the load squared, near and past the limit
BOW_CHANGE_LEVEL = -0.15     # a bow change's dip, in level (about -3 dB at the guide's 20 dB a unit), over...
BOW_CHANGE_S = 0.04
RINGING_LEVEL = -0.15        # the string ringing under a turning bow, before it catches: with the bow change's
                             # dip, the deepest tenth of note joins fall about 8 dB, as URMP's violins' do (measured)
QUIET_WORDS = ('sotto voce', 'piano')        # played quietly until the next dynamic (dolce: expression.py)
# Keeping time. Each player keeps their own pulse and stays with the others by listening: a section's first player
# to the conductor's beat (the tempo map the choir sings to), the rest to their first player, so a section moves
# together. Each note is asked for at the player's own pace from where the last one actually sounded; what they
# hear pulls them back by a share of how far off they are, but never sooner than the hands allow. Ensemble players
# are measured within about 20-30 ms of each other (Rasch 1979). A player behind by more than SKIP_BEHIND of a beat
# who is listening leaves out notes between beats to rejoin. After a long rest a weaker player may miscount and come
# in a beat off, hear it, and pull back over the next notes.
PACE_SD = (0.004, 0.03)     # a note's pace wandering, at skill 1 and 0 (by ear)
PACE_RETURN = 0.2           # of the pace's wander a player lets go each note (by ear)
GIVE = 0.5                  # a 0.0 player's pace moves this share of the way to the tempo their hands managed
LISTEN = (0.15, 0.75)       # of the gap to what they hear, put right each note, at skill 0 and 1 (by ear)
FOLLOW_S = 0.012            # a follower hears their first player this late
COUNT_REST_S = 2.0          # a rest this long is counted
MISCOUNT = 0.6              # chance at skill 0 an entry after a counted rest is a beat off (falls as (1 - skill) squared)
SKIP_BEHIND = 0.5           # of a beat behind what they hear, a player leaves notes out to rejoin
DROP_BELOW = 0.1            # a player under this tires their grip and drops the bow
GRIP = 12.0                 # the strain a hand's grip takes (seconds at a load of 1) before it lets go (by ear)
GRIP_REST = 0.3             # holding the bow strains the grip this much even on easy notes
DROP_PAUSE_S = (1.0, 3.0)


def _between(lo_hi, s):
    lo, hi = lo_hi
    return lo + (hi - lo) * s


def _geometric(lo_hi, s):
    lo, hi = lo_hi
    return lo * (hi / lo) ** s


class Limits:
    """What a string player of this skill can do."""
    def __init__(self, skill: float):
        s = float(min(1.0, max(0.0, skill)))
        self.skill = s
        self.shift = (SHIFT_S[0] * (1 + 2 * (1 - s)), SHIFT_S[1] * (1 + 2 * (1 - s)))
        self.finger_s = 1 / _geometric(FINGER_RATE, s)
        self.bow_s = 1 / _geometric(BOW_RATE, s)
        self.cross_s = _between(CROSS_ARM_S, s)
        self.intonation = INTONATION_CENTS + (WEAK_INTONATION_CENTS - INTONATION_CENTS) * (1 - s)
        self.jitter = JITTER_S * (1 + 5 * (1 - s))
        self.hear_s = _between(HEAR_S, s)
        self.force_sd = _between(FORCE_SD, s)
        self.known = KNOWN[0] + (KNOWN[1] - KNOWN[0]) * s * s
        self.aim = _geometric(AIM_S, s)

    def beyond(self, hand: int) -> float:
        """Semitones past where this player's hand knows its way."""
        return max(0.0, hand - self.known)

    def shift_s(self, mm: float) -> float:
        return self.shift[0] + self.shift[1] * mm if mm > 0 else 0.0


@dataclass
class Played:
    start: float
    end: float
    midi: int
    cents: 'np.ndarray'      # pitch against midi over the note, at CURVE_HZ
    level: 'np.ndarray'      # loudness over the note (expression.LEVEL's scale), at CURVE_HZ
    down: bool
    string: int
    events: list             # (kind, seconds into the note): 'squeak', 'scratch', 'bounce', 'bridge', 'unsteady',
                             # 'gap', 'drop'
    at_q: float = 0.0        # where the note is written, in score quarters
    legato: bool = False     # slurred from the note before: the bow goes on, no new attack
    voice: int = 0           # 0 the top line; 1 and up a chord's lower notes (a lone player's double stops)
    bow_at: float = 0.0      # seconds into the note the bow catches it (after a finger down early, the string rings)
    fault_s: float = 0.0     # how long a crunch or whistle lasts from the note's start
    beyond: float = 0.0      # how far past the tone's window the bow's weight went (log10)
    contact: float = 0.1     # where the bow touches the string, from the bridge, as a share of its length
    speed: float = 0.2       # the bow's speed, m/s
    bow_pos: 'np.ndarray' = None   # where on the bow over the note (0 the frog, 1 the tip), at CURVE_HZ
    technique: str = 'ordinario'   # how it's played (features.TECHNIQUES): the score's words and marks
    mute: str = 'none'             # features.MUTES


UNDER_LEVEL = 0.15           # how far under its written dynamic a part plays where it accompanies (about 5 dB)


def _levels(parts: dict, key: str, offs: list[float]) -> list[float]:
    from chorale import expression
    shape = expression.of(parts, [key])
    marks = parts.get('marks', {}).get(key, {})
    dyn_q = [q for q, _ in marks.get('dynamics', [])]
    quiet = [q for q, w in marks.get('words', []) if any(w.startswith(x) for x in QUIET_WORDS)]
    # where the part accompanies (the score reader's reading of the ensemble: tutti.under), it plays under the line
    beneath = parts.get('strings', {}).get(key, {}).get('under', [])
    out = []
    for o in offs:
        last_dyn = max([q for q in dyn_q if q <= o + 1e-6], default=-1.0)
        hushed = any(last_dyn < q <= o + 1e-6 for q in quiet)
        level = (min(shape.level(o), expression.LEVEL['p']) if hushed else shape.level(o)) + shape.accent(o)
        out.append(level - (UNDER_LEVEL if any(a - 1e-6 <= o < b - 1e-6 for a, b in beneath) else 0.0))
    return out


def chord_shape(pitches: list[int], kind: str, skill: float = 1.0, held: float = 0.0) -> dict | None:
    """How the hand stops a chord to play a figure over it: each note on its own string, the strings neighbours, the
    stopped notes within the hand; of those, the lowest on the neck (HIGH_MM), a note above a lower one's string
    preferred (an open string under a stopped one is fine). A chord held for `held` seconds, long enough for
    vibrato to be heard, keeps its two top notes (the ones that are sustained) off open strings where the hand can
    stop them instead: an open string can't vibrate. None if the hand can't hold it."""
    import itertools
    inst = INSTRUMENTS[kind]
    ps, best = sorted(set(pitches)), None
    for strs in itertools.permutations(range(len(inst.open)), len(ps)):
        if max(strs) - min(strs) != len(ps) - 1:
            continue
        semis = [m - inst.open[s] for m, s in zip(ps, strs)]
        if any(p < 0 or p > inst.positions for p in semis):
            continue
        stopped = [p for p in semis if p > 0]
        if stopped and max(stopped) - min(stopped) > chord_reach(skill):
            continue
        crossed = sum(1 for i in range(len(ps)) for j in range(i + 1, len(ps)) if strs[i] > strs[j])
        cost = sum(HIGH_MM * finger_mm(kind, p) for p in semis) + CROSS_MM * crossed \
            + STRETCH_MM * max(0, (max(stopped) - min(stopped) if stopped else 0) - HAND_SPAN - 1)
        if held > OPEN_HELD_S:
            cost += OPEN_MM * sum(1 for p in semis[-2:] if p == 0)
        if best is None or cost < best[0]:
            best = (cost, dict(zip(ps, strs)))
    return best[1] if best else None


ARPEGGIO_FIGURE = (1, 0, 2, 0)   # with no figure written out: middle, low, top, low (the Chaconne's own, bar 88)
ARPEGGIO_UNIT = 0.125            # quarters a note of it


# Techniques the score marks, as OrchideaSOL records them (measured on its notes): a pizzicato dies away at this
# many dB a second (the median over its first second, low strings ringing longer); a tremolo's loudness wavers at
# this rate (its bow changes) by this much (10th to 90th percentile); staccato and staccatissimo sound for this
# share of the note (by convention: half and a third), the string ringing on; an accent leans on the start like a
# sforzando (expression.ACCENTS) and is labelled sforzato, as OrchideaSOL's accented notes are.
PIZZ_DB_S = {'violin': 119.0, 'viola': 87.0, 'cello': 77.0, 'bass': 37.0}
TREMOLO_HZ = {'violin': 11.5, 'viola': 13.0, 'cello': 13.1, 'bass': 11.9}
TREMOLO_DB = {'violin': 9.5, 'viola': 8.8, 'cello': 6.1, 'bass': 5.4}
STACCATO_SHARE = {'staccato': 0.5, 'staccatissimo': 0.3}
ACCENT_LEVEL = 0.25
TECHNIQUE_WORDS = [   # (start of a word, what it sets): checked in order, the first that fits
    ('pizz', 'technique', 'pizzicato'), ('arco', 'technique', 'ordinario'), ('col legno', 'technique', 'col_legno'),
    ('sul pont', 'technique', 'sul_ponticello'), ('pont', 'technique', 'sul_ponticello'),
    ('sul tasto', 'technique', 'sul_tasto'), ('flautando', 'technique', 'sul_tasto'),
    ('ord', 'technique', 'ordinario'), ('nat', 'technique', 'ordinario'), ('modo ordinario', 'technique', 'ordinario'),
    ('con sord', 'mute', 'sordina'), ('mit d', 'mute', 'sordina'), ('senza sord', 'mute', 'none'),
    ('via sord', 'mute', 'none'), ('ohne d', 'mute', 'none'), ('sord', 'mute', 'sordina'),
]


def techniques_at(words: list, notations: list, offs: list, arts: list) -> tuple[list, list]:
    """Each note's technique and mute: the score's words in force at it (pizz. until arco, con sord. until senza
    sord., ...), a note's own marking (a tremolo, a harmonic) over that, an accent as sforzato."""
    marks = []
    for q, w in sorted(words):
        w = w.strip().lower()
        hit = next(((kind, value) for start, kind, value in TECHNIQUE_WORDS if w.startswith(start)), None)
        if hit:
            marks.append((q, *hit))
    tech, mute = [], []
    for o, art in zip(offs, arts):
        t = next((v for q, k, v in reversed(marks) if k == 'technique' and q <= o + 1e-6), 'ordinario')
        m = next((v for q, k, v in reversed(marks) if k == 'mute' and q <= o + 1e-6), 'none')
        own = next((kind for a, b, kind in notations if a - 1e-6 <= o < a + max(b, 1e-3) - 1e-6), None)
        if own:
            t = own
        elif art == 'accent' and t == 'ordinario':
            t = 'sforzato'
        tech.append(t); mute.append(m)
    return tech, mute


def arpeggios(notes: list, slurs: list, words: list) -> tuple[list, list, dict]:
    """Chords marked "arpeggio" played as a player plays them: broken into the figure written out where the mark is
    (its notes as ranks of the chord they spell: lowest, middle, top), carried over each chord that follows, bowed
    as it is written (its slurs), until the part is written as a single line again. A chord of two notes takes the
    figure's middle as its lower note; one of four takes its inner notes in turn. Notes are (onset, length, midi,
    dynamic, articulation), onsets in quarters; returns the notes and slurs to play, and which figure (one chord held
    by the hand) each of its notes belongs to, by onset."""
    notes, slurs = [tuple(n) for n in notes], [tuple(x) for x in slurs]
    shape, shapes = {}, 0
    for q0 in sorted(q for q, w in words if w.lower().startswith('arpeg')):
        real = [n for n in notes if n[1] > 1e-6]
        sounding = lambda q: sorted((n for n in real if n[0] - 1e-6 <= q < n[0] + n[1] - 1e-6), key=lambda n: n[2])
        onsets = sorted({n[0] for n in real if n[0] >= q0 - 1e-6})
        if not onsets:
            continue
        # the written-out figure: short notes under a longer chord, from the mark on
        model, cover = [], [n for n in real if abs(n[0] - onsets[0]) < 1e-6 and n[1] > min(x[1] for x in real if abs(x[0] - onsets[0]) < 1e-6) + 1e-6]
        if cover:
            span_end = min(n[0] + n[1] for n in cover)
            model = sorted((n for n in real if q0 - 1e-6 <= n[0] < span_end - 1e-6 and n not in cover), key=lambda n: n[0])
        chord = sorted({n[2] for n in cover})
        if model and all(n[2] in chord for n in model):
            ranks = [chord.index(n[2]) for n in model]
            size, unit = len(chord), model[0][1]
            period = next(k for k in range(1, len(ranks) + 1) if all(r == ranks[i % k] for i, r in enumerate(ranks)))
            figure = ranks[:period]
            idx = {round(n[0], 4): i for i, n in enumerate(model)}
            bowing = sorted({(idx[round(a, 4)] % period, idx[round(b, 4)] - idx[round(a, 4)]) for a, b in slurs
                             if round(a, 4) in idx and round(b, 4) in idx and idx[round(a, 4)] < period})
            start = span_end
            notes = [n for n in notes if n not in cover]
            shapes += 1
            shape.update({round(n[0], 4): shapes for n in model})
        else:
            figure, size, unit, bowing, start = list(ARPEGGIO_FIGURE), 3, ARPEGGIO_UNIT, [], onsets[0]
        # until the part is a single line again
        end = next((q for q in onsets if q >= start - 1e-6 and len(sounding(q)) < 2), max(n[0] + n[1] for n in real))
        keep = [n for n in notes if not (start - 1e-6 <= n[0] < end - 1e-6) or n[1] <= 1e-6
                or len(sounding(n[0])) < 2]
        made, made_slurs, k, q, last = [], [], 0, start, None
        while q < end - 1e-6:
            here = sounding(q)
            if len(here) >= 2:
                ps = sorted({n[2] for n in here})   # a pitch two voices share is one note
                if ps != last:
                    shapes, last = shapes + 1, ps
                shape[round(q, 4)] = shapes
                inner = ps[1:-1] or ps[:1]
                pick = lambda r: ps[0] if r == 0 else ps[-1] if r == size - 1 else inner[(r - 1 + k // len(figure)) % len(inner)]
                made.append((q, unit, pick(figure[k % len(figure)]), here[-1][3], ''))
                for a, length in bowing:
                    if k % len(figure) == a:
                        made_slurs.append((q, q + length * unit))
            k += 1
            q = start + k * unit
        notes = keep + made
        slurs = [x for x in slurs if not (start - 1e-6 <= x[0] < end - 1e-6)] + made_slurs
    return sorted(notes, key=lambda n: (n[0], n[2])), sorted(slurs), shape


HEAR_APART_S = 0.03         # parts this far apart are heard as apart (about where two onsets stop being one)
LOST_BEATS = 0.5            # a part further than this from the beat is lost, not leading: nobody follows it


def off_the_beat(parts: dict, others: list) -> list:
    """What a player hears of the rest of the ensemble: for each other part given (its notes as played), where its
    notes fell against the beat, as (written time s, seconds late), in time order."""
    from chorale.accompany import clock
    at = clock(parts)
    out = []
    for played in others:
        rows = sorted((at(p.at_q, p.at_q)[0], p.start - at(p.at_q, p.at_q)[0]) for p in played if p.voice == 0)
        if rows:
            out.append(rows)
    return out


def heard_late(heard_parts: list, t: float, beat: float) -> float:
    """How late the ensemble is heard to be at written time t (s; negative, early): the middle one of the other
    parts' notes nearest t (within a beat of it), a part more than LOST_BEATS of a beat out left aside as lost. 0
    unless that is more than HEAR_APART_S: players so close are together, and each keeps to the beat."""
    import bisect
    devs = []
    for rows in heard_parts:
        k = bisect.bisect_left(rows, (t, -1e9))
        near = [rows[j] for j in (k - 1, k) if 0 <= j < len(rows) and abs(rows[j][0] - t) <= beat]
        if near:
            d = min(near, key=lambda r: abs(r[0] - t))[1]
            if abs(d) <= LOST_BEATS * beat:
                devs.append(d)
    if not devs:
        return 0.0
    devs.sort()
    mid = devs[len(devs) // 2] if len(devs) % 2 else 0.5 * (devs[len(devs) // 2 - 1] + devs[len(devs) // 2])
    return mid if abs(mid) > HEAR_APART_S else 0.0


def through(played: list, falls: list, skill: float, beat: float, carries_on: float, who: str = '') -> list:
    """A string player through the ensemble's collapses (ensemble.plan's 'choir': each a fall, and the cue it comes
    back at, or 'final'): a player as good as `carries_on` plays straight on; a weaker one plays on a few beats
    (more the better they are), stops, and comes back in at the cue; after a final collapse they stop for good.
    `who` (a name for the player): nobody gives up at the same moment as another, some sooner and some later
    (from a third of that time to nearly twice it, by who they are)."""
    import zlib
    if not falls or skill >= carries_on:
        return played
    own = 0.3 + 1.4 * (zlib.crc32(who.encode()) % 1000) / 1000 if who else 1.0
    out = played
    for c in falls:
        stop = c['fall'] + (1 + 4 * skill) * beat * own
        back = float('inf') if c.get('final') else c['cue']
        out = [p for p in out if not (stop <= p.start < back)]
    return out


def perform(parts: dict, key: str, player: int, players: int, skill: float, seed: int, others: list | None = None,
            own_levels: bool = False) -> list[Played]:
    """How player `player` (0, 1, ...) of a section of `players` plays string part `key` (parts['strings']).
    `others`: the other parts already played (each its first player's notes), which this part's first player hears
    beside the beat: where they are audibly off it together (heard_late), that is where the beat is heard to be.
    `own_levels`: heard through instruments whose bow and strings make their own differences in loudness (each
    string's, the bow's speed and place on it): the loudness asked of each note is then what the score and the
    phrasing ask, without them; for sampled strings they are added here."""
    import zlib
    import numpy as np
    from chorale.accompany import clock
    part = parts['strings'][key]
    kind = part['instrument']
    inst = INSTRUMENTS[kind]
    octave = -12 if kind == 'bass' else 0   # the double bass sounds an octave below its line
    rng = np.random.default_rng(seed + zlib.crc32(key.encode()) + 1000 * player)
    contact_rng = np.random.default_rng(seed + zlib.crc32(key.encode()) + 1000 * player + 11)   # its own stream
    lim = Limits(skill)
    sk = lim.skill
    # one note per onset: a chord divided across the section, a lone player taking the top
    by_onset, graces = {}, []
    written, slurs, shape_at = arpeggios(part['notes'], part.get('slurs', []), parts.get('marks', {}).get(key, {}).get('words', []))
    for o, b, m, *rest in written:
        n = (o, b, m, rest[1] if len(rest) > 1 else '')
        (graces if b <= 1e-6 else by_onset.setdefault(round(o, 4), [])).append(n)
    notes, chords = [], {}
    for k in sorted(by_onset):
        chord = sorted(by_onset[k], key=lambda n: n[2])
        notes.append(chord[-1] if players == 1 else chord[player % len(chord)])
        if players == 1 and len(chord) > 1:   # a lone player stops the chord: its lower notes, low to high
            chords[k] = [in_range(n[2] + (-12 if kind == 'bass' else 0), kind) for n in chord[:-1]]
    notes = sorted(notes + graces, key=lambda n: (n[0], n[1] > 1e-6))   # a grace note just before its note
    if not notes:
        return []
    at = clock(parts)
    times = [at(o, o + b) if b > 1e-6 else (at(o, o)[0] - GRACE_S, at(o, o)[0]) for o, b, m, a in notes]
    w_start = [a for a, _ in times]
    w_end = [b for _, b in times]
    offs = [o - (GRACE_Q if b <= 1e-6 else 0.0) for o, b, *_ in notes]
    midis = [in_range(m + octave, kind) for _, _, m, _ in notes]
    slur_of = [next((j for j, (a, b) in enumerate(slurs) if a - 1e-6 <= o <= b + 1e-6), None) for o in offs]
    bar_q = parts['timing']['bar_q']
    downbeats = [abs(o / bar_q - round(o / bar_q)) < 1e-6 for o in offs]
    on_beat = [abs(o - round(o)) < 1e-6 for o in offs]
    asked = _levels(parts, key, offs)
    arts = [a for _, _, _, a in notes]
    tech, mute = techniques_at(parts.get('marks', {}).get(key, {}).get('words', []), part.get('notations', []), offs, arts)
    asked = [x + (ACCENT_LEVEL if a == 'accent' else 0.0) for x, a in zip(asked, arts)]   # an accent leans on its note
    strokes = bow(w_start, w_end, asked, slur_of, kind, skill, downbeats)
    stroke_of = {i: st for st in strokes for i in st.notes}
    chorded = [b > 1e-6 and round(o, 4) in chords for o, b, *_ in notes]
    # a figure over a chord is played from the chord stopped by the hand
    figure = {}
    for (o, b, m, _), mm in zip(notes, midis):
        if b > 1e-6 and round(o, 4) in shape_at:
            figure.setdefault(shape_at[round(o, 4)], set()).add(mm)
    figure = {k: chord_shape(sorted(v), kind, sk) for k, v in figure.items()}
    held_on = [(figure.get(shape_at.get(round(o, 4))) or {}).get(mm) if b > 1e-6 else None
               for (o, b, *_), mm in zip(notes, midis)]
    # a chord's top is fingered with the chord: on the string its stopping puts it (E5 on the A string over a G4 on
    # the D, not the open E with a string between them)
    for i, ((o, b, *_), mm) in enumerate(zip(notes, midis)):
        if chorded[i] and held_on[i] is None:
            held_on[i] = (chord_shape(chords[round(o, 4)] + [mm], kind, sk, held=w_end[i] - w_start[i]) or {}).get(mm)
    fingers = finger(midis, slur_of, kind, [e - s for s, e in zip(w_start, w_end)], hands=True, known=lim.known,
                     chorded=chorded, strings=held_on)

    # what this player hears: the beat, or their section's first player as played
    beat = 60 / parts['bpm']
    heard = list(w_start)
    if player > 0:
        lead = {round(x.at_q, 4): x.start for x in perform(parts, key, 0, players, skill, seed, others, own_levels)}
        heard = [lead.get(round(o, 4), w) + FOLLOW_S for o, w in zip(offs, w_start)]
    elif others:
        around = off_the_beat(parts, others)
        heard = [w + heard_late(around, w, beat) for w in w_start]
    pace_sd = PACE_SD[0] + (PACE_SD[1] - PACE_SD[0]) * (1 - sk)
    listen = LISTEN[0] + (LISTEN[1] - LISTEN[0]) * sk

    # pass 1: the body plays through the part, note by note
    events_of, rows = {}, []
    pace = 1.0
    last = None                 # the last note played: index, onset
    bow_free = left_free = -1e9
    hand, frame, held_by = None, 0.0, None   # where the hand sits, its tuning there, how long it's been heard
    grip = 0.0
    resume = None
    for i, (m, (s, p, h)) in enumerate(zip(midis, fingers)):
        st = stroke_of[i]
        new_stroke = i == st.notes[0] or last is None or last[0] != i - 1
        # the pulse asks for the note
        if last is None:
            want = heard[i]
        else:
            j, onset_j = last
            want = onset_j + (w_start[i] - w_start[j]) * pace
            if resume is not None:
                want = max(want, resume)
        want -= listen * (want - heard[i])
        if i and w_start[i] - w_end[i - 1] >= COUNT_REST_S and rng.random() < MISCOUNT * (1 - sk) ** 2:
            want += beat * rng.choice([-1, 1])   # came in a beat off, and hears it from here on
        # the left hand: a shift, or a finger changing
        shift_mm = abs(finger_mm(kind, h) - finger_mm(kind, hand)) if hand is not None and p > 0 else 0.0
        same = last is not None and midis[last[0]] == m and rows[-1]['string'] == s
        move = lim.shift_s(shift_mm) * (1 + UNKNOWN_SLOW * lim.beyond(h)) if shift_mm > 0 else (
            0.0 if same or p == 0 else lim.finger_s)
        # the bow arm: a bow change, and the move across to another string
        crossed = abs(s - rows[-1]['string']) if rows else 0
        arm = (lim.bow_s if new_stroke else 0.0) + lim.cross_s * crossed
        # how hard this is, against the time the pulse gives
        give = (want - last[1]) if last is not None else 1.0
        load = max(move / max(give, 1e-3), arm / max(give, 1e-3)) if last is not None else 0.0
        noise = 1 + LOAD_NOISE * min(load, 2.0) ** 2   # timing
        unsure = 1 + 0.5 * min(load, 2.0)              # tuning and bow weight, near and past the limit
        jit = lim.jitter * noise
        # behind what they hear: a listening player leaves out notes between the beats to rejoin
        floor = max(left_free + move, bow_free + arm)
        if last is not None and not on_beat[i] and floor - heard[i] > SKIP_BEHIND * beat and rng.random() < listen:
            continue
        if new_stroke:   # the bow sounds the note, timed to the finger: it waits for a finger still on its way,
            # and the two hands' own slips are what's left between them
            plan = max(want, bow_free + arm, left_free + move + LEAD_S)
            onset = plan + rng.normal(0, jit)
            if last is not None:
                onset = max(onset, last[1] + MIN_NOTE_S)
            left = max(plan - LEAD_S + rng.normal(0, jit), left_free + move)
        else:   # inside a slur the finger makes the note (and the arm, if it crosses)
            left = max(want, left_free + move) + rng.normal(0, jit)
            onset = max(left, bow_free + arm)
        if last is not None:   # a finger doesn't leave its note before the bow has sounded it
            left = max(left, last[1] + MIN_NOTE_S)
            onset = max(onset, last[1] + MIN_NOTE_S)
        # the player gives way to the hands: a weaker one's pace slows by how late the note came
        late = max(0.0, onset - want)
        written_gap = w_start[i] - w_start[last[0]] if last is not None else 1.0
        pace = 1 + (pace - 1) * (1 - PACE_RETURN) + rng.normal(0, pace_sd)
        if late > 0 and last is not None:   # toward the tempo the hands managed, not past it
            managed = (onset - last[1]) / max(written_gap, 1e-3)
            pace += GIVE * (1 - sk) * max(0.0, managed - pace)
        # where the hand lands: its tuning held across the position, each finger's own placing on top
        if hand is None or h != hand and p > 0:
            frame = rng.normal(0, lim.intonation * (1 - FINGER_SHARE) * unsure) + SHARP_CENTS * (1 - sk)
            if shift_mm > 0:   # where the shift lands: Schmidt's law, the scatter growing with distance over time
                took = max(left - left_free, 1e-3)
                miss = rng.normal(0, lim.aim * shift_mm / took * (1 + UNKNOWN_OFF * lim.beyond(h)))
                frame += cents_off(kind, p, miss)
        if p > 0:
            hand = h
        landing = 0.0 if p == 0 else frame + rng.normal(0, lim.intonation * FINGER_SHARE * unsure)
        # the bow's weight against what the tone wants
        if new_stroke:
            weight = rng.normal(0, lim.force_sd * unsure)
            heavy = abs(rng.normal(0, lim.force_sd)) * HEAVY_CHANGE * (1 - sk)
        else:
            weight = rows[-1]['weight'] + rng.normal(0, 0.5 * lim.force_sd * unsure)
            heavy = 0.0
        window = WINDOW * (1 - LOUD_NARROWS * st.level)
        ev = []
        beyond, lasting = 0.0, False
        length = w_end[i] - w_start[i]
        if weight + heavy > window:   # a crunch: the whole stroke too heavy, or only its landing
            ev.append(('scratch', 0.0))
            beyond, lasting = weight + heavy - window, weight > window
        elif weight < -window:        # a whistle: too light for the string to catch every period
            ev.append(('squeak', 0.0))
            beyond, lasting = -window - weight, True
        elif new_stroke and length <= BOUNCE_S and weight < -BOUNCE_LIGHT * window:   # a light landing springs off
            ev.append(('bounce', 0.0))
        if new_stroke and not ev:     # where the bow lands: a loud stroke near the bridge, and the player's aim
            aim = CONTACT[0] + (CONTACT[1] - CONTACT[0]) * st.level
            stray = aim * 2 ** contact_rng.normal(0, BRIDGE_SD[0] * (BRIDGE_SD[1] / BRIDGE_SD[0]) ** sk)
            if stray < BRIDGE_MIN:
                ev.append(('bridge', 0.0))
        if not ev and length >= UNSTEADY_S and lim.force_sd * unsure > UNSTEADY_SHARE * window:
            ev.append(('unsteady', 0.0))   # the weight wavers through the long stroke
        if not new_stroke and crossed and lim.cross_s * crossed > onset - last[1]:
            ev.append(('gap', 0.0))   # the arm lifted off the string getting across in time
        if sk < DROP_BELOW and resume is None:
            grip += (onset - last[1] if last is not None else 0.0) * (GRIP_REST + load)
            if grip > GRIP:
                ev.append(('drop', 0.0))
        rows.append(dict(i=i, onset=onset, left=left, string=s, p=p, landing=landing, weight=weight, ev=ev,
                         stroke=st, new=new_stroke, shift=shift_mm > 0, load=load, pace=pace,
                         beyond=beyond, lasting=lasting))
        bow_free = onset if new_stroke else bow_free
        left_free = left
        last = (i, onset)
        if any(k == 'drop' for k, _ in ev):
            resume = onset + rng.uniform(*DROP_PAUSE_S)
            grip = 0.0

    # where each stroke runs along the bow (0 the frog, 1 the tip) and how fast: a stroke sets off from where the
    # last one ended, a down-bow after a rest from the frog; a separate note takes a share of the bow by its length,
    # a slur at least what its loudness needs, so short notes go faster
    usable = inst.bow_mm * USABLE
    even = EVEN[0] + (EVEN[1] - EVEN[0]) * sk
    run, at_bow, ref_speed = {}, 0.0, usable / FULL_BOW_S
    for k, r in enumerate(rows):
        if not r['new']:
            continue
        z = next((x for x in range(k + 1, len(rows)) if rows[x]['new']), None)
        last_k = (z if z is not None else len(rows)) - 1
        dur = max(w_end[rows[last_k]['i']] - w_start[r['i']], MIN_NOTE_S) * r['pace']
        st = r['stroke']
        share = min(1.0, (dur / FULL_BOW_S) ** BOW_SHARE_POWER) * usable
        length = min(usable, max(st.length_mm / (st.inner + 1), share))
        if k and r['onset'] - rows[k - 1]['onset'] - (w_end[rows[k - 1]['i']] - w_start[rows[k - 1]['i']]) >= RETAKE_S and st.down:
            at_bow = 0.0
        a0 = at_bow if st.down else at_bow - length
        a0 = min(max(a0, 0.0), usable - length)
        frm, to = (a0, a0 + length) if st.down else (a0 + length, a0)
        run[k] = (frm / usable, to / usable, length / dur)
        at_bow = to

    # each stroke's own shape: some swell, some fade (a fine player's too: URMP's notes do both, widely)
    tilt_sd = STROKE_TILT_DB[0] + (STROKE_TILT_DB[1] - STROKE_TILT_DB[0]) * sk
    stroke_tilt = {id(r['stroke']): rng.normal(0, tilt_sd) for r in rows if r['new']}
    note_tilt = rng.normal(0, tilt_sd, len(rows))
    # a long note's own arch and tilt, from their own stream (the rest of the performance's draws stay as they were)
    long_rng = np.random.default_rng(seed + zlib.crc32(key.encode()) + 1000 * player + 7)
    long_tilt = long_rng.normal(0, NOTE_TILT_DB[0] + (NOTE_TILT_DB[1] - NOTE_TILT_DB[0]) * sk, len(rows))
    long_arch = long_rng.normal(1, NOTE_ARCH_SD, len(rows))

    # pass 2: what's heard, from the hands' states
    out = []
    for k, r in enumerate(rows):
        i, s = r['i'], r['string']
        st = r['stroke']
        nxt = rows[k + 1] if k + 1 < len(rows) else None
        legato = not r['new'] and k > 0 and not any(e in ('gap', 'drop') for e, _ in rows[k - 1]['ev'])
        start = r['onset']
        end = start + (w_end[i] - w_start[i]) * r['pace']   # held at the player's own pace
        if nxt is not None:
            end = nxt['onset'] if nxt['new'] is False else min(end, nxt['onset'])
        if any(e == 'drop' for e, _ in r['ev']):
            end = start + 0.5 * max(end - start, 0.1)
        end = max(end, start + MIN_NOTE_S)
        n = max(2, int(round((end - start) * CURVE_HZ)))
        t = np.arange(n) / CURVE_HZ
        m = midis[i]
        # the landing, put right once heard, as far as this player hears it
        heard_at = lim.hear_s
        cents = np.full(n, r['landing'])
        if end - start > heard_at:
            fixed = r['landing'] * (1 - sk)
            cents += (fixed - r['landing']) * np.clip((t - heard_at) / CORRECT_S, 0, 1)
        # a finger still on its way when the bow sounds: the string sounds what's under the bow until it lands
        if r['new'] and k > 0 and r['left'] > start:
            prev = rows[k - 1]
            under = midis[prev['i']] if prev['string'] == s else inst.open[s]
            wrong = min(r['left'] - start, end - start)
            cents += (under - m) * 100 * (t + 0.5 / CURVE_HZ < wrong)   # to the curve's nearest sample
        # a shift inside a slur on one string: the finger slides there while the bow goes on
        if not r['new'] and r['shift'] and k > 0 and rows[k - 1]['string'] == s:
            dur = min(lim.shift_s(1.0) + 0.02, 0.5 * (end - start))
            cents += (midis[rows[k - 1]['i']] - m) * 100 * np.clip(1 - t / max(dur, 1e-3), 0, 1) * (1 - sk)
        # the bow: the stroke's loudness, a dip at a change, a weaker player's swell mid-stroke and wavering weight
        # the loudness the score asks, moving from this note's toward the next one's through the note (a player
        # goes where the music goes, not by switches at bow changes), and the stroke's own shape over it
        nxt_asked = asked[nxt['i']] if nxt is not None else asked[i]
        level = asked[i] + (nxt_asked - asked[i]) * np.clip(t / max(end - start, 1e-3), 0, 1)
        a0 = rows[next(x for x in range(k, -1, -1) if rows[x]['new'])]['onset']
        z0 = next((x for x in range(k + 1, len(rows)) if rows[x]['new']), None)
        b0 = rows[z0]['onset'] if z0 is not None else end
        own = end - start >= NOTE_SHAPED_S   # a note long enough is shaped on its own, inside a slur too
        along = np.clip(t / max(end - start, 1e-3), 0, 1) if own else np.clip((start + t - a0) / max(b0 - a0, 1e-3), 0, 1)
        tilt = note_tilt[k] if own else stroke_tilt[id(st)]
        if end - start >= LONG_NOTE_S:   # a long note: the solo violinist's arch, and its own tilt, over its middle
            u = (along - 0.1) / 0.8      # as measured: 10-90% of the note (the arch held flat beyond it)
            level += (long_arch[k] * np.interp(u, np.linspace(0, 1, len(NOTE_SWELL_DB)), NOTE_SWELL_DB)
                      + long_tilt[k] * (np.clip(u, -0.1, 1.1) - 0.5)) / LEVEL_DB
        else:
            level += (np.interp(along, np.linspace(0, 1, len(STROKE_SWELL_DB)), STROKE_SWELL_DB)
                      + tilt * (along - 0.5)) / LEVEL_DB
        if r['new']:
            level += BOW_CHANGE_LEVEL * np.clip(1 - t / BOW_CHANGE_S, 0, 1)
        a = rows[next(x for x in range(k, -1, -1) if rows[x]['new'])]['onset']
        z = next((x for x in range(k + 1, len(rows)) if rows[x]['new']), None)
        b = rows[z]['onset'] if z is not None else end
        frac = np.clip((start + t - a) / max(b - a, 1e-3), 0, 1)
        level += BOW_UNEVEN * (1 - sk) * (np.sin(np.pi * frac) - 0.5)
        level += WEIGHT_LEVEL * r['weight']   # this stroke's weight: a little louder heavy, softer light
        # the bow's physics, as much as the player leaves of it: its speed, where on the bow, the string
        frm, to, speed = run[next(x for x in range(k, -1, -1) if rows[x]['new'])]
        seg = frac * (st.inner + 1)   # a long stroke's hidden bow changes turn the bow back each time
        back = np.floor(seg) % 2 == 1
        where = frm + (to - frm) * np.where(back, 1 - seg % 1, seg % 1)
        if not own_levels:
            level += (1 - even) * (SPEED_DB * np.log2(speed / ref_speed) - TIP_DB * (where - 0.5)) / LEVEL_DB
            level += STRING_DB[kind][s] * (1 + STRING_UNEVEN * (1 - sk)) / LEVEL_DB
        if nxt is not None and nxt['new']:   # the bow slows to turn
            level += BOW_CHANGE_LEVEL * np.clip(1 - (end - start - t) / BOW_CHANGE_S, 0, 1)
        if st.inner:   # bow changes inside a long stroke, as audible as the player's control lets them be
            for q in range(1, st.inner + 1):
                c = a + (b - a) * q / (st.inner + 1) - start
                if 0 <= c < end - start:
                    level += BOW_CHANGE_LEVEL * (1 - sk) * np.clip(1 - np.abs(t - c) / BOW_CHANGE_S, 0, 1)
        if tech[i] == 'pizzicato':   # plucked: from the pluck it dies away, no bow
            level = level[0] - PIZZ_DB_S[kind] * t / LEVEL_DB
        elif tech[i] == 'tremolo':   # the bow's quick strokes: the loudness wavers at their rate
            level = level + TREMOLO_DB[kind] / 1.9 * np.sin(2 * np.pi * TREMOLO_HZ[kind] * t) / LEVEL_DB
        if end - start >= VIBRATO_MIN_S and r['p'] > 0 and sk >= VIBRATO_FROM and tech[i] != 'harmonic':
            learnt = (sk - VIBRATO_FROM) / (1 - VIBRATO_FROM)
            rate, width = VIBRATO[kind]
            # each note its own rate and width, each cycle its own length and width (a fine player's as measured;
            # a learner's more uneven), and the width swelling and easing with the bow's loudness
            rate = (VIBRATO_EARLY_HZ + (rate - VIBRATO_EARLY_HZ) * learnt) * (1 + VIB_NOTE_RATE * rng.standard_normal())
            width *= max(0.3, 1 + VIB_NOTE_WIDTH * rng.standard_normal())
            jitter = VIB_CYCLE_RATE + (1 - learnt) * 0.25
            cycles = int(n / CURVE_HZ * rate) + 3
            cycle = rate * (1 + jitter * rng.standard_normal(cycles))
            starts_s = np.cumsum(np.concatenate([[0.0], 1 / cycle[:-1]]))
            phase = np.interp(t, starts_s, np.arange(cycles))
            each = np.maximum(0.2, 1 + VIB_CYCLE_WIDTH * rng.standard_normal(cycles))
            swell = np.interp(phase, np.arange(cycles), each)
            loud_db = (level - np.median(level)) * LEVEL_DB
            depth = width * (0.7 + 0.6 * st.level) * (0.5 + 0.5 * learnt) * swell * np.clip(1 + VIB_PER_DB * loud_db, 0.3, 2)
            ramp = np.clip((t - VIBRATO_AFTER_S) / VIBRATO_IN_S, 0, 1)
            cents += depth * ramp * np.sin(2 * np.pi * phase + rng.uniform(0, 2 * np.pi))
        ev = list(r['ev']) if tech[i] != 'pizzicato' else []   # no bow on a plucked note, no bow faults
        if any(e == 'drop' for e, _ in ev):
            ev = [(e, (0.5 * (end - start)) if e == 'drop' else x) for e, x in ev]
        fault_s = 0.0
        if r['beyond'] > 0 and tech[i] != 'pizzicato':   # until the player hears it and eases the bow, or the landing
            fault_s = min(end - start, lim.hear_s + CORRECT_S if r['lasting'] else LANDING_S)
        kinds = {e for e, _ in ev}
        if 'bounce' in kinds:
            fault_s = min(end - start, LANDING_S)
        elif 'bridge' in kinds:   # glassy until heard and the bow moved
            fault_s = min(end - start, lim.hear_s + CORRECT_S)
        elif 'unsteady' in kinds:
            fault_s = end - start
        share = STACCATO_SHARE.get(arts[i])
        if share:   # a short note: the bow stops partway, the string rings on
            keep = max(2, int(round(len(level) * share)))
            end, cents, level, where = start + share * (end - start), cents[:keep], level[:keep], np.asarray(where)[:keep]
        out.append(Played(start, end, m, cents, level, st.down, s, ev, offs[i], legato, fault_s=fault_s,
                          beyond=r['beyond'], contact=CONTACT[0] + (CONTACT[1] - CONTACT[0]) * st.level,
                          speed=BOW_SPEED[0] + (BOW_SPEED[1] - BOW_SPEED[0]) * st.level,
                          bow_pos=np.clip(where, 0.0, 1.0).astype(np.float32), technique=tech[i], mute=mute[i]))
    # a finger down early on the same string: the old pitch ends there, and the string rings quietly at the new one
    # until the bow catches it
    for x, y, r in zip(out, out[1:], rows[1:]):
        early = y.start - max(r['left'], x.start + MIN_NOTE_S)
        if r['new'] and y.string == x.string and early > 0.5 / CURVE_HZ:
            k = int(round(early * CURVE_HZ))
            x.end = min(x.end, y.start - early)
            x.cents, x.level = x.cents[:max(2, len(x.cents) - k)], x.level[:max(2, len(x.level) - k)]
            if x.bow_pos is not None:
                x.bow_pos = x.bow_pos[:len(x.level)]
            y.start -= early
            y.cents = np.concatenate([np.full(k, y.cents[0]), y.cents])
            y.level = np.concatenate([np.full(k, y.level[0] + RINGING_LEVEL), y.level])
            if y.bow_pos is not None:
                y.bow_pos = np.concatenate([np.full(k, y.bow_pos[0]), y.bow_pos])
            y.bow_at = early
    return leave_for_rolls(out + chord_stops(out, chords, kind, lim))


def leave_for_rolls(played: list) -> list:
    """A rolled chord's lower strings are bowed before its beat: the bow leaves what it was playing to roll them, so
    a note still bowed when a roll begins ends there (its string rings on; the time is taken from it)."""
    import numpy as np
    rolls = sorted({round(p.start, 6) for p in played if p.voice > 0 and p.start < _top_start(played, p) - 1e-6})
    for r in rolls:
        for p in played:
            if p.start < r - 1e-6 < p.end - 1e-6:
                keep = max(2, int(round((r - p.start) / max(p.end - p.start, 1e-6) * len(p.level))))
                p.end = r
                p.cents, p.level = p.cents[:keep], p.level[:keep]
                if p.bow_pos is not None:
                    p.bow_pos = p.bow_pos[:keep]
    return played


def _top_start(played, p):
    """When the top of p's chord comes in (its own start if it has none)."""
    return next((x.start for x in played if x.voice == 0 and abs(x.at_q - p.at_q) < 1e-6), p.start)


ROLL_S = 0.10        # a rolled chord's lower strings, bowed this long before the top two (skill 1; longer as it
                     # falls): a bow sounds two strings at once, so a three- or four-note chord is broken into its
                     # lower string or pair, then the top pair (by ear: 65 ms flicked notes sounded plucked)
ROLL_SHARE, ROLL_MAX_S = 0.2, 0.25   # a slow chord is broken more slowly: its lower strings bowed for this share of
                     # the chord's length, between ROLL_S and ROLL_MAX_S (by ear: in slow chords a fixed 0.1 s
                     # left the lower strings plucked)
ROLL_OVER_S = 0.03   # the lower strings still bowed as the top pair comes in (the bow rolls over, it doesn't jump)
UNDER_LEVEL = -0.05  # a stop's lower string a little under the top (the bow's weight leans to the melody)


def stop_chord(top: int, top_string: int, lower: list, kind: str, skill: float) -> list:
    """A chord's lower notes under its top (on top_string): [(midi, string, semitones)], high to low, as one shape
    where the top sits in it (chord_shape), else each on the next string down that gives it within the hand's reach;
    a note no string or the hand can reach left out."""
    inst = INSTRUMENTS[kind]
    top_p = top - inst.open[top_string]
    notes, string = [], top_string
    whole = chord_shape(list(lower) + [top], kind, skill)   # the chord stopped as one shape, where the top sits in it
    if whole and whole.get(top) == top_string and len(whole) == len(set(lower) | {top}):
        return [(m, whole[m], m - inst.open[whole[m]]) for m in sorted(set(lower) - {top}, reverse=True)]
    reach = lambda p: 0 <= p <= inst.positions and not (p > 0 and top_p > 0 and abs(p - top_p) > chord_reach(skill))
    for m in reversed(lower):   # down from the top, one string each: the next string down that gives it
        s = next((s for s in range(string - 1, -1, -1) if reach(m - inst.open[s])), None)
        if s is None:
            continue            # no string left for it in the hand's reach: left out
        string = s
        notes.append((m, string, m - inst.open[string]))
    return notes


def chord_stops(played: list, under: dict, kind: str, lim) -> list:
    """A lone player's chords: the top note is the line already played; its lower notes are stopped on the strings
    below it, by the same hand (its tuning and vibrato). Two notes sound together; three or four are rolled, the
    lower string or pair bowed together just before the beat, then the top two held. A note the strings below can't give (no string
    for it, or past what the hand reaches from where the top note is stopped) is left out, as a player would."""
    import numpy as np
    inst = INSTRUMENTS[kind]
    out = []
    slower = 1 + (1 - lim.skill)
    for x in played:
        lower = under.get(round(x.at_q, 4))
        if not lower or x.voice:
            continue
        roll = min(max(ROLL_SHARE * (x.end - x.start), ROLL_S), ROLL_MAX_S) * slower
        notes = stop_chord(x.midi, x.string, lower, kind, lim.skill)
        for k, (m, string, p) in enumerate(notes):
            # the note on the next string down sounds with the top (the bow holds two
            # neighbouring strings); the rest are rolled in before it
            held = string == x.string - 1
            if held:
                start, end = x.start, x.end
            else:
                start = x.start - roll   # the lower pair together, the top two on the beat
                # rolling over, the bow passes the string next to the top pair as they arrive; the lowest leaves
                # as they do (never four strings at once)
                nearest = max(st for _, st, _ in notes if st != x.string - 1)   # the highest rolled string
                end = x.start + ROLL_OVER_S if string == nearest else x.start
            n = max(2, int(round((end - start) * CURVE_HZ)))
            t = np.linspace(0, len(x.cents) - 1, n)
            cents = np.interp(t, np.arange(len(x.cents)), x.cents) if held else np.full(n, float(x.cents[0]))
            if held and p > 0 and x.midi == inst.open[x.string] and end - start >= VIBRATO_AFTER_S + VIBRATO_MIN_S \
                    and lim.skill >= VIBRATO_FROM:
                # under an open string, which can't vibrate, the stopped note held with it has the hand's vibrato
                # to itself (the top's own curve is flat)
                rate, width = VIBRATO[kind]
                secs = np.arange(n) / CURVE_HZ
                come_in = np.clip((secs - VIBRATO_AFTER_S) / VIBRATO_IN_S, 0, 1)
                cents = cents + width * (0.7 + 0.6 * float(np.median(x.level))) * come_in * np.sin(2 * np.pi * rate * secs)
            # rolled in before the top: the chord's own sound, at the level its top settles to, not the attack's dip
            level = (np.interp(t, np.arange(len(x.level)), x.level) if held else np.full(n, float(np.median(x.level))))
            pos = None if x.bow_pos is None else (np.interp(t, np.arange(len(x.bow_pos)), x.bow_pos) if held
                                                  else np.full(n, float(x.bow_pos[0])))
            out.append(Played(start, end, m, cents if p > 0 else np.zeros(n), level + UNDER_LEVEL, x.down, string, [],
                              x.at_q, False, voice=k + 1, contact=x.contact, speed=x.speed, bow_pos=pos,
                              technique=x.technique, mute=x.mute))
    return out
