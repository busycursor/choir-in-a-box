# The string renderer's one training run: inputs, proof, plan

One run, for a model that plays a violin as it is: four strings under one bow, taking everything the player does
and everything the data records. Nothing trains until every input below is either carried and checked or named as
impossible, and `train.py` refuses to start otherwise.

## The model: one instrument, four strings, one bow

Today each voice (a chord's top line, each lower note) is rendered on its own and the voices summed: a double stop
is two instruments, a string the bow has left stops sounding, and each note is its own start. The new model renders
the instrument once, from these inputs a frame:

| Group | Input | From the player | From the data |
|---|---|---|---|
| Each string (4) | pitch it's stopped at (or open) | `string`, `midi`, `cents` of the notes on it | the note on that string, by the fingering search (below) |
| | bowed: the bow on it | the note's own span; a chord's rolled and held notes | the note's span |
| | ringing: sounding with the bow off it | from the bow leaving until a finger lifts or the string is bowed again | the same rule on the score's notes |
| | a start: a new stroke, or a finger change inside one | `legato` | single notes: new strokes; Bach: the score's slurs (agreement with the audio 57-67%); URMP: unknown (its MIDI has no slurs) |
| | the string sounding before the bow catches it (a finger down early) | `bow_at` | the ringing input, for the moment before the bow: no data labels it, so carried only if the trial shows it heard |
| The bow | loudness | `level` | measured |
| | direction, place on the bow | `down`, the stroke's bow position | `string_player.bow` run on each recording's score |
| | contact point, speed | `contact`, `speed` | Good-sounds' 222 cello notes, OrchideaSOL's ponticello and tasto |
| | the bow's weight past the tone's window | `beyond` | through the fault it makes (scratch, squeak), not its own input: no data measures bow force (proposed as "can't be carried") |
| Labels | instrument, technique, mute, fault, source | the part, the score's words, the player's faults; source sent unknown (the source dropout trains it) | the datasets' labels (fixed, step 2) |

The harmonic template is made per string and summed. The input layer changes shape; the transformer, its blocks and
BigVGAN are resumed from the current weights.

**Which string a recorded note was on** is found as the player finds it: the fingering search (`string_player.finger`,
`chord_shape` for chords) run on the recording's score. OrchideaSOL and Good-sounds label their own strings. This is
what makes the string label mean the string: today only the close-miked single-note libraries label one, and a known
string renders their bright sound (measured on the Chaconne: 11-12 dB more energy over 4 kHz with the string sent
than without; so the player sends it unknown until this run, `render.NOT_CARRIED`).

## What's proven now (2026-12-03)

**The current model is faithful to its data.** Rendered from a URMP violin recording's own curves, its brightness
(energy over 4 kHz against 0.2-2 kHz) is within 3 dB of the recording's (-24 to -37 dB), and BigVGAN on the true
spectrogram within 0.3 dB. The screech heard on the Chaconne was the string label (above), not the model's tone: with
it unknown the Chaconne's chords measure -24 dB, a violinist's recording of the same bars -23.

**The player's output is continuous where it should be.** In runs and the arpeggio figures the loudness the player
asks has no holes (dips at bow changes about 5 dB, at the 90th percentile), and the render follows it within 1.5-3 dB.
The broken sound of runs is the renderer starting the tone again at every note's start, slurred or not (`legato` not
carried).

**The performance's inventory is mechanical.** `string_net/render.py` names every field and event of a performance
as `CARRIED` or `NOT_CARRIED`; `test_everything_a_performance_holds_is_either_given_to_the_renderer_or_named_as_not`
fails when the player gains one neither names, and
`test_a_carried_field_changes_what_the_renderer_is_given_and_one_not_carried_does_not` checks each.

| | Today |
|---|---|
| Carried | start, end, midi, cents, level, voice (rendered as its own line and summed), fault_s, scratch, squeak |
| Not carried | string, down, legato, bow_at, beyond, contact, speed, gap, drop |
| Not sound | at_q |

**The score's marks** (`score_parts.py`):
- Read and used: dynamics, hairpins (in time, inside held notes too), expression words, slurs, fermatas, tempo marks,
  grace notes, ties, "arpeggio" passages (played as their figure).
- Read but unused by the string player: staccato, staccatissimo, spiccato, tenuto, accent.
- Not read: pizz., arco, col legno, sul pont., sul tasto, con sord., senza sord.; tremolo, harmonics, trills and other
  ornaments, glissandos; up-bow and down-bow marks, fingerings, string indications.

**The datasets' labels** (`scripts/strings/audit_inputs.py`, `scripts/strings/measure_bach.py`):
- Wrong: 9 notes below their labelled open string (Orchidea 4, Good-sounds 5); 13 Orchidea double bass tremolo notes
  over 50 cents off; Good-sounds' cello and violin name the same faults differently (`pitch` / `pitch-errors`,
  `timbre` / `timbre-errors`); a deliberate crescendo, decrescendo or vibrato labelled a fault; 222 cello notes at
  ponticello, tasto, slow, fast labelled ordinario.
- Mismatched with inference: a Good-sounds fault covers the whole note, at inference only `fault_s`; faults exist only
  in Good-sounds (violin, cello), 10-18 dB hotter than Orchidea, so fault, room and loudness are tangled.
- Left out: Good-sounds' 706 "improvement" notes (140 good, some pitch and timbre faults).
- Loudness: the player's loudest (-26 dB violin) is past URMP's 95th percentile (-33); capped to it, the Chaconne's ff
  chords render no differently in brightness, but `level_to_db`'s ends are still set from the data (step 2).
- Bach Violin Dataset (kept recordings, 3.3 h): 2.1 h one note at a time, the rest double stops and chords (which
  this model trains on, with every string's pitch from the score); its alignments 74-89% on pitch, boundaries late by
  12-31 ms (median), 95-144 ms at the 90th percentile, so every note's start is found again from the audio; most
  files have nothing above 16 kHz (Colbentson 12 kHz). The Chaconne is in none of them: it stays an unseen test.

## The work, in order (each step has its check)

1. **The gate.** Done: `audit_inputs.py` exits non-zero on a failed check (strings, pitch, fault names, fault extent,
   loudness top, what inference sends having been trained on); `train.gate()` stops a run while the audit fails or
   `NOT_CARRIED` holds anything beyond `CANT_CARRY` (today `at_q`). It names what's left: string, legato, down,
   bow_at, beyond, contact, speed, gap, drop. Each newly carried input gets its behaviour-test row.
2. **Fix the labels** (`build.py`, `features.py`). Done, all but the user's ear check of each fault class
   (`engine/listen/string-faults/`); applied to the built data by `build.py <kinds> relabel`, the audit passing: drop the 22 wrong notes; unify Good-sounds' fault classes
   (attack-pressure, attack-rebond, pitch, timbre, richness-bridge, richness-sultasto); relabel crescendo,
   decrescendo, vibrato and the dynamics errors as none; label the 222 cello notes with their contact and speed; build
   the improvement notes' good notes and their pitch and timbre faults; an attack fault over the attack only (its
   length from the audio), at inference the same; `level_to_db`'s ends from the data. Check: the audit passes; ear
   clips of each fault class approved.
3. **Strings for every recording** (done for URMP and the single notes, `build.py <kinds> strings`; the Bach data
   gets them when it's built, step 7; the audit checks every recording has them, none sounds below its open string,
   one string bowed at a time in a single line): the fingering search on URMP's scores (its MIDI) and the Bach scores gives every
   note its string; ringing per the rule above. Nothing records which string a URMP or Bach note was played on, so
   these are the search's choices, not ground truth (where a violinist chose otherwise, the label is wrong). Check:
   by ear on a sample (a passage the search puts high on the G string against the same notes on the D), and the
   trial's string criteria (step 10), which say whether the label has come to mean the string.
4. **The player sends the instrument, not voices** (done: `strings4.of_played`, with `Played.bow_pos`, the place on
   the bow, and `bow_at` as the string ringing before the bow catches it; `StringNet(strings=4)` takes it through
   `model.frame_guide4`, 7 inputs a string and 8 for the bow, the harmonic template from every sounding string;
   `train.py ... init=long-1` starts it from the current weights, all but the guide's first layer (115 of 116
   parts); a run records which it is, and `strings.neural` and the Chaconne script play a four-string run as the
   instrument. Measured on the GPU: 0.26 s a step, as before. Not carried yet: `voice` and `at_q` (bookkeeping),
   `beyond` (no data measures bow force), the bow lifting off and a dropped bow (step 6).
   The bow is never on four strings: a roll leaves the note before early, the lowest rolled string leaves as the top
   pair comes in): each string's
   pitch, bowed and ringing, the bow's inputs; `voice` leaves `CARRIED`, `string`, `legato`, `down`, `contact`,
   `speed` join it. Once a new stroke is its own input, the player's bow-change dip in the loudness
   (`BOW_CHANGE_LEVEL`, about 5 dB over 40 ms) would count the bow change twice: it is reduced to what the trial
   shows the model doesn't already make. (Today it alternates the Chaconne's figures by about 3 dB a note, the same
   in every beat, where a violinist's recording of them shows no fixed pattern.) Check: the behaviour test; a
   chord's notes land on four channels of one frame.
5. **The bow from the scores**: `string_player.bow` on each recording's score gives direction, slur and place on the
   bow; single notes unknown direction.
6. **Faults, techniques, articulations** (done: the player makes every fault class the data has but `pitch`, which
   its pitch curve carries; the score's technique words, tremolo and harmonic marks, staccato, staccatissimo and
   accent are played and labelled; the bow lifting off and a dropped bow carried; the gate's list empty. The new
   faults' rates are set by ear, still to be listened to): every fault class the data has, driven by the player (scratch to
   attack-pressure, squeak to richness-sultasto, a bounce to attack-rebond, too near the bridge to richness-bridge,
   unsteady tone to timbre; gap as silence; drop as the recorded thud mixed after); faults claimed only for violin and
   cello, sent with source unknown. The score reader reads pizz./arco, sul pont./sul tasto, con sord./senza sord.,
   tremolo, harmonics, col legno; the player plays each. Staccato, spiccato, accent, tenuto shape the stroke.
   Ornaments and glissandos realized by the player as notes and pitch curves.
7. **The Bach data** (`build.py`): each note's start found again from the recording's pitch (within 150 ms of the
   dataset's); chords and double stops kept, every string's pitch from the score; source `bach`, the loss masked
   above each file's top frequency; one movement per violinist held out. Check: 95% of lone notes on pitch, boundary
   error under 20 ms at the 90th percentile; ear clips with clicks at the found starts.
8. **The double bass's low register (#4)** (render-time part done: the partials guide leaned on, 2 for the bass,
   55-110 Hz from 78 to 48 cents; under 55 Hz unchanged at 125, left to a finer representation, not this run): guidance at sampling first, on the current model; else a finer
   low-frequency representation. Check: pitch error under 55 Hz, against today's 160 cents.
9. **The guide strings' crunch and whistle (#7, #8)** (done: every fault from Good-sounds' recordings of it,
   `fault_takes.py`; to be heard): Good-sounds' over-pressed and too-light notes at the note's
   pitch; by ear.
10. **A short trial** (about 3,000 steps). Each input flipped on a held-out passage, everything else held, must change
    the output the way its data does:
    - a new stroke against a slurred start: more noise at the start, the same loudness;
    - the string: a note on the G string against the same note on the D, darker, the brightness otherwise unchanged
      (and a known string no brighter than an unknown one, within 2 dB over 4 kHz);
    - a ringing string: decay after the bow leaves within the Bach recordings' measured range;
    - a double stop: one onset, both pitches, not louder than the sum of its notes alone;
    - sul ponticello, sul tasto, contact and speed, each fault: its signature as measured on its own training notes
      first, against clean notes of the same instrument and octave (energy over 4 kHz doesn't separate them: 26 of 37
      violin bridge notes have less top end than clean ones), the measure confirmed by ear before the trial uses it;
      the fault's loudness unchanged;
    - pizzicato: no sustain; a mute: less high energy;
    - URMP's held-out piece from its own curves: brightness within 3 dB of the recording (as now).
    An input that fails is fixed, or moved to "can't be carried" with the user's agreement. The step time is measured
    again.
11. **The run:** to its full length, never cut short; a low battery pauses training until it has charged, then it
    resumes (`scripts/strings/battery_guard.sh`). 75,000 steps (the last run's loss still falling at 44,000), about
    5.6 hours at 0.27 s a step, updated from the trial, plus GPU evaluation renders.

## What the run should get us

| Heard now | Why | What the run gives | How sure |
|---|---|---|---|
| Notes together sound like two instruments | voices rendered apart and summed | one instrument, four strings, from Bach's chords | moderate: 1.2 h of chord audio, strings from the fingering search, boundaries re-found |
| Runs and figures clipped, not one bow | every note starts the tone again | starts split: new stroke or finger change | moderate to weak: the slurred side's labels are Bach's editors' slurs, 57-67% agreed |
| Lower notes and open strings don't ring | the renderer's ring is a fixed 76 dB/s decay | ringing strings as an input, learnt from Bach | moderate |
| Up-bow and down-bow sound alike | not an input | direction, place on the bow | weak: no recording says which, labels from the bowing method |
| Bright tone | the string label | fixed already (sent unknown: strings sound more alike until the run); the run makes the string mean the string | the fix: measured; the string's own character: moderate, its labels are the fingering search's |
| Faults coarse | labels mixed | unified classes, timed | moderate |
| Techniques (pizz., sul pont., mutes) not played | not read | read, played, labelled | strong for what OrchideaSOL has |

## Decisions for the user

- **Settled:** bowing comes from the score and the bowing method, not the audio.
- **Contact point and bow speed** are labelled only for 222 cello notes plus OrchideaSOL's ponticello and tasto.
  Proposal: carry them, and keep them only if the trial shows the output follows them.
- **A violinist's recording of the Chaconne** (`in/`): kept out of training so the Chaconne stays an unseen test,
  unless the user decides otherwise.
