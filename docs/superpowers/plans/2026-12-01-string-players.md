# String Players' Bodies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** String parts played by players with bodies (left hand, bow, skill), heard now through the guide strings.

**Architecture:** A new `chorale/string_player.py` holds the instrument data, the left hand's fingering search, the
bow plan and the performance (per-note pitch and loudness curves), mirroring `performer.py`. `score_parts.py` adds
each string part's slurs. `sampler.py` gains curve playback; `strings.py` drives it per player, `--strings=N`
players to a part, `--strings-skill`.

**Tech Stack:** Python 3.10, numpy, music21 (score reading), existing `sampler.py` / `room.py`.

**Spec:** `docs/superpowers/specs/2026-12-01-string-players-design.md`

## Global Constraints

- Tests run offline: `engine/soulx/.venv/bin/python -m pytest tests`; no samples needed by tests (synthetic audio).
- Seeded: every random choice takes a seed derived from stable values (part name via a fixed hash such as zlib.crc32, player number), never `hash()`.
- Physically possible at skill 1; faults only from load (what the passage asks against the limits).
- Every limit value carries its source or "by ear" in a comment next to it, as `performer.py` does.
- Docs in the same change: README.md, llms.txt, docs/how-it-works.md; present tense, no history.
- No personal names, paths or accounts in anything committed.
- Commit messages ASCII only; end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; no session line. Commit only when the user asks.

## Review Focus

- A note below the instrument's lowest open string (an edition's octave slip) is played an octave up, not dropped or crashed on. Test in Task 1.
- A chord in a string part (a double stop the body doesn't model yet) is played divided across the section's players, the top note when one plays. Test in Task 5.
- A part that is all rests or has no notes renders silence without error. Test in Task 6.
- A tempo change mid-slur (rall.) changes the bow speed the stroke needs: the plan reads note durations in seconds from the tempo map, not quarters. Test in Task 3.
- A grace note or zero-length note is given a minimum length and never divides by zero in bow speed. Test in Task 3.

---

### Task 1: Instruments and where a note can be played

**Files:**
- Create: `chorale/string_player.py`
- Test: `tests/test_string_player.py`

**Interfaces:**
- Produces:
  - `INSTRUMENTS: dict[str, Instrument]` keyed `'violin' | 'viola' | 'cello' | 'bass'`
  - `@dataclass(frozen=True) class Instrument: open: tuple[int, ...]  # sounding MIDI, low to high; string_mm: float; bow_mm: float; positions: int  # semitones up a string the hand reaches`
  - `stops(midi: int, kind: str) -> list[tuple[int, int]]` — every (string index, semitones above the open string) that sounds `midi`; a note below the lowest string is taken an octave up
  - `finger_mm(kind: str, semitones: int) -> float` — distance from the nut to that stop: `string_mm * (1 - 2 ** (-semitones / 12))`

Values (with sources in comments): violin open G3 D4 A4 E5 (55, 62, 69, 76), string 328 mm, bow 750 mm; viola C3 G3 D4 A4 (48, 55, 62, 69), 380 mm, 740 mm; cello C2 G2 D3 A3 (36, 43, 50, 57), 690 mm, 720 mm; double bass sounding E1 A1 D2 G2 (28, 33, 38, 43), 1050 mm, 690 mm. `positions`: violin/viola 24, cello 24, bass 19.

- [ ] **Step 1: Write the failing tests**

```python
from chorale import string_player as sp

def test_a_note_can_be_stopped_on_every_string_that_reaches_it():
    assert sorted(sp.stops(69, 'violin')) == [(0, 14), (1, 7), (2, 0)]   # A4: G string high, D string, open A

def test_a_note_below_the_lowest_string_is_played_an_octave_up():
    assert sp.stops(52, 'violin') == sp.stops(64, 'violin')

def test_a_semitone_is_shorter_higher_up_the_string():
    assert sp.finger_mm('violin', 1) > sp.finger_mm('violin', 13) - sp.finger_mm('violin', 12)
```

- [ ] **Step 2: Run to verify they fail** — `engine/soulx/.venv/bin/python -m pytest tests/test_string_player.py -v`; expected: ImportError.
- [ ] **Step 3: Implement** `Instrument`, `INSTRUMENTS`, `stops`, `finger_mm`.
- [ ] **Step 4: Run to verify they pass.**

---

### Task 2: Slurs from the score

**Files:**
- Modify: `chorale/score_parts.py` (the `STRINGS` block and the `json.dump` call: each string part gets `'slurs'`)
- Test: `tests/test_strings.py`

**Interfaces:**
- Produces: `parts['strings'][key]['slurs']: list[[start_q, end_q]]` — each slur's first and last note onsets in score quarters (as performed: after repeats, `--stop` cuts them like the notes).

- [ ] **Step 1: Write the failing test** — in `tests/test_strings.py`, extend `score()` with an optional `slur=(i, j)` that adds `spanner.Slur` over the violin's notes i..j; then:

```python
def test_a_string_parts_slurs_are_kept(tmp_path):
    parts = score(tmp_path, slur=(0, 1))
    assert parts['strings']['Violino I']['slurs'] == [[0.0, 2.0]]
```

- [ ] **Step 2: Run to verify it fails** (KeyError 'slurs').
- [ ] **Step 3: Implement** with `part.recurse().getElementsByClass(m21spanner.Slur)`, `getFirst()/getLast()` positions through `where()`.
- [ ] **Step 4: Run** `tests/test_strings.py` — all pass.

---

### Task 3: The bow plan

**Files:**
- Modify: `chorale/string_player.py`
- Test: `tests/test_string_player.py`

**Interfaces:**
- Consumes: `INSTRUMENTS`.
- Produces:
  - `@dataclass class Stroke: notes: list[int]  # indices into the part's notes; down: bool; length_mm: float; level: float  # the loudness the bow allows, <= asked`
  - `bow(starts: list[float], ends: list[float], levels: list[float], slur_of: list[int | None], kind: str, skill: float) -> list[Stroke]` — times in render seconds; `slur_of[i]` is the slur index a note belongs to, None for separate.

Rules (constants with comments): a slur is one stroke, separate notes one each, alternating; a stroke starting on a bar's first beat after a rest of at least `RETAKE_S = 0.25` (by ear) is taken down-bow. Bow speed needed = `BOW_SPEED_MM_S[level]` (louder needs faster: `40 + 260 * level` mm/s at skill 1, from Schelleng/Askenfelt's measured 0.05-0.3 m/s range for violin, cite in comment) times duration; if that exceeds `bow_mm * USABLE (0.9)`: split the slur at the note boundary nearest its middle when skill < `SPLIT_BELOW = 0.5`, else lower `level` to what the bow length allows (never below `MIN_LEVEL = 0.2`). Note durations under `MIN_NOTE_S = 0.03` are counted as that.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_slur_is_one_stroke_and_separate_notes_alternate():
    s = sp.bow([0, 1, 2, 3], [1, 2, 3, 4], [0.6] * 4, [0, 0, None, None], 'violin', 1.0)
    assert [x.notes for x in s] == [[0, 1], [2], [3]] and [x.down for x in s] == [True, False, True]

def test_a_long_loud_slur_is_played_lighter_by_a_fine_player_and_split_by_a_weak_one():
    fine = sp.bow([0, 8], [8, 16], [0.9, 0.9], [0, 0], 'violin', 1.0)
    weak = sp.bow([0, 8], [8, 16], [0.9, 0.9], [0, 0], 'violin', 0.3)
    assert len(fine) == 1 and fine[0].level < 0.9
    assert len(weak) == 2

def test_a_grace_note_never_divides_by_zero():
    assert sp.bow([0, 0], [0, 1], [0.6, 0.6], [None, None], 'violin', 1.0)

def test_the_bow_needs_more_for_a_slur_slowed_by_a_rall():
    plain = sp.bow([0, 1], [1, 2], [0.9, 0.9], [0, 0], 'violin', 1.0)[0].length_mm
    slowed = sp.bow([0, 1.5], [1.5, 3.2], [0.9, 0.9], [0, 0], 'violin', 1.0)[0].length_mm
    assert slowed > plain
```

- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement** `Stroke`, `bow`.
- [ ] **Step 4: Run to verify they pass.**

---

### Task 4: The left hand's fingering

**Files:**
- Modify: `chorale/string_player.py`
- Test: `tests/test_string_player.py`

**Interfaces:**
- Consumes: `stops`, `finger_mm`.
- Produces: `finger(midis: list[int], slur_of: list[int | None], kind: str) -> list[tuple[int, int]]` — one (string, semitones) per note.

Best path (Viterbi over each note's `stops`): cost = hand shift in mm (`|finger_mm(new) - finger_mm(old)|` relative to the hand's position, the hand covering `HAND_SPAN = 4` semitones from its first finger without shifting: by ear, a fourth in first position) + `CROSS = 8` mm-equivalent per string crossed + `OPEN = 6` for an open string in a held note over 0.5 s (a stopped note sings with vibrato) + `SLUR_CROSS = 20` for crossing inside a slur.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_scale_in_first_position_needs_no_shift():
    f = sp.finger([67, 69, 71, 72, 74], [None] * 5, 'violin')
    assert max(p for s, p in f) <= 5

def test_a_slur_stays_on_one_string_where_it_can():
    f = sp.finger([76, 77, 79, 81], [0, 0, 0, 0], 'violin')
    assert len({s for s, p in f}) == 1
```

- [ ] **Step 2–4:** run (fail), implement, run (pass).

---

### Task 5: The performance

**Files:**
- Modify: `chorale/string_player.py`
- Test: `tests/test_string_player.py`

**Interfaces:**
- Consumes: `bow`, `finger`, `INSTRUMENTS`, `expression.of(parts, [key]).level(q)`, `accompany.clock(parts)`.
- Produces:
  - `CURVE_HZ = 100`
  - `@dataclass class Played: start: float; end: float; midi: int; cents: np.ndarray; level: np.ndarray; down: bool; string: int` — curves sampled at CURVE_HZ from start to end.
  - `class Limits(skill)` with `shift_s(mm)`, `notes_per_s`, `intonation_cents`, `vibrato` (rate Hz, width cents), as `performer.Limits` (sources in comments: shift times 60-150 ms for violin shifts of a third to an octave; fast passages to about 16 notes/s at skill 1; vibrato 5.5-7 Hz, width 20-35 cents violin, wider and slower down the family).
  - `perform(parts: dict, key: str, player: int, players: int, skill: float, seed: int) -> list[Played]`

Behaviour: levels from the expression shape (sotto voce/dolce/piano words quiet, as `strings.notes_of` does now: move that logic here); a shift's time comes before the note: if it doesn't fit the gap the note is late by the shortfall (load), and a shift slower than `SLIDE_S = 0.08` is heard as a slide (cents curve from the old pitch over the shift); landing error ~ N(0, intonation_cents * (1 + shift_mm / 100)) corrected over `CORRECT_S = 0.12` by a player with skill >= 0.5; vibrato from `VIBRATO_AFTER_S = 0.15` on notes longer than `VIBRATO_MIN_S = 0.25`; level curve: the stroke's level, a `BOW_CHANGE_DB = -3` dip over 40 ms at each new stroke; jitter as `performer.JITTER_S`; a string crossing adds `CROSS_S = 0.01` (by ear); strain (load over 1, or a stroke
whose level the bow had to lower) is heard as a level wobble of `STRAIN_DB = 2` at 8-12 Hz on that note. Faults as skill falls, each from load where the passage asks it: intonation left uncorrected below `CORRECT_BELOW
= 0.5` (a weaker player stays out of tune); a squeak (the bow slipping into a harmonic: `squeak` event, a brief
high partial) on a fast crossing or a stroke started too light; a crunch or scratch (`scratch` event: too much
pressure for the bow speed, the Schelleng bound crossed) on accents and loud short strokes; a break (`gap` event:
the note stops early, the bow lifted or off the string) on wide crossings in a slur; and below `DROP_BELOW = 0.1`
a dropped bow or instrument (`drop` event: a thud, silence, a fumbling pick-up and back in at the next phrase, the
phrase-level breakdowns taken from `skill.breakdown_spans`). Events go in `Played.events: list[tuple[str, float]]`
(kind, seconds into the note). Player `d` of `players`: seed `seed + crc32(key) + d`; a chord in the part: player `d` plays note `d % n` of it, a lone player the top note.

- [ ] **Step 1: Write the failing tests** (build parts with `test_strings.score` helper)

```python
def test_a_fine_player_is_on_time_and_in_tune_on_an_easy_line(tmp_path):
    p = sp.perform(score(tmp_path), 'Violino I', 0, 1, 1.0, 0)
    assert all(abs(x.cents[len(x.cents) // 2]) < 40 for x in p)

def test_a_weaker_player_is_later_and_less_in_tune_in_the_same_place(tmp_path):
    fine, weak = (sp.perform(leaps(tmp_path), 'Violino I', 0, 1, s, 0) for s in (1.0, 0.3))
    assert sum(abs(x.cents[3]) for x in weak) > sum(abs(x.cents[3]) for x in fine)

def test_no_vibrato_on_a_short_note_and_vibrato_on_a_long_one(tmp_path): ...

def test_players_of_a_section_differ_a_little_and_the_same_seed_repeats(tmp_path): ...

def test_a_chord_is_divided_across_the_section(tmp_path): ...
```

(`leaps` builds a violin line of octave leaps at quarter = 120; `...` tests assert: vibrato's cents curve has a component at 5-7 Hz only on the long note; desks 0 and 1 start times differ but by under 30 ms, same seed gives identical curves; with a two-note chord and players=2 the desks play different notes.)

- [ ] **Step 2–4:** run (fail), implement, run (pass).

---

### Task 6: Hearing it through the guide strings

**Files:**
- Modify: `chorale/sampler.py` (new `play_curves`), `chorale/strings.py` (per-player render), `chorale/finish.py` (`string_skill`), `chorale/__main__.py` (`--strings-skill`, default `--skill`), README.md, llms.txt, docs/how-it-works.md
- Test: `tests/test_strings.py`

**Interfaces:**
- Consumes: `string_player.perform`, `Played`.
- Produces: `sampler.play_curves(played: list[Played], instrument: str, seed: int = 0) -> np.ndarray` (stereo at `sampler.SR`): each note from its sample, pitch bent by `cents` (time-varying resampling: phase increment `2 ** ((shift*100 + cents(t)) / 1200)`), level by `10 ** (STRING_LEVEL_DB * (level(t) - 0.6) / 20)` with `STRING_LEVEL_DB = 20` (by ear); `strings.render(parts, players, seed, skill=1.0)` sums each desk's playing per part (a section of `players`).
Fault events are synthesized in a new `chorale/string_faults.py` (seeded): `squeak` a 60-150 ms sine at 3-5x the
note's pitch with a fast rise and fall; `scratch` 80-200 ms of band-passed noise (1-6 kHz) amplitude-modulated at
the bow's stick-slip rate (`40-90 Hz`), the note under it lowered; `gap` silence over the note's tail; `drop` a
wooden thud (a 40 ms noise burst through a 150-400 Hz resonance) and, after 1-3 s, a few tentative notes.

- [ ] **Step 1: Write the failing tests** — `play_curves` on a monkeypatched sine sample (patch `sampler._map` and `sampler._load`): a +100-cent curve raises the measured frequency by a semitone ±10 cents; a rising level curve raises RMS in the note's second half; `strings.render` on a part of rests returns no extra for it.
- [ ] **Step 2–4:** run (fail), implement, run (pass).
- [ ] **Step 5: Docs** — README feature bullet and `--strings-skill` row; llms.txt line; how-it-works: the string player's body (instrument data, fingering search, bow plan, performance, skill), replacing "no bowing, no player's body yet".
- [ ] **Step 6: Full suite** — `engine/soulx/.venv/bin/python -m pytest tests -q`; expected: all pass.
- [ ] **Step 7: Listen** — render `in/Ws-moz-618f.mxl --choir=quartet --venue=church --guide` at `--strings-skill=1` and `0.3` to `engine/listen/ave-verum-strings-skill-1.mp3` and `-0.3.mp3` for the user.
