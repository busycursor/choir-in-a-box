# String players' bodies

## Intent

A score's string parts (violin, viola, cello, double bass) are played by players with bodies, the way the
keyboard players are (`performer.py`): what the music asks of each player's left hand and bow against their
limits, which shrink with skill. A fine player is near-perfect but still a body; a weaker one fails in the hard
places first. The same output drives the guide strings now and a neural string renderer later, so the playing can
be judged by ear before the sound is right.

## Goals

- Every note's timing, loudness over time, bow changes, shifts, intonation and vibrato come from the body.
- Physically possible: nothing the hand or bow can't do at skill 1; faults only from load.
- `--strings=N` players to a part, each their own seeded body, so a section blurs as a real one does.
- Audible now through the guide strings (`sampler.py`, VSCO-2 CE).

## Non-goals

- The sound itself (the renderer comes later, from VIOLET's design).
- Ornaments beyond what's written (a written trill is played; nothing is added).
- Pizzicato, tremolo, harmonics, double stops (later; a written chord is played divided or broken, see below).

## Anti-goals

- Faults dropped in at random rather than from what the passage asks.
- A body tuned to the Ave verum: it decides from any input.

## Approaches

The sound source was decided earlier (sampled guide strings now, our own neural renderer later). The body is
independent of it: one model, its output a per-note performance. Chosen with the user: build the body now and hear
it through the guide strings.

## Design

**Instrument** (`strings_body.py`, data per kind): open strings (violin G3 D4 A4 E5; viola C3 G3 D4 A4; cello C2
G2 D3 A3; double bass E1 A1 D2 G2, sounding), vibrating string length (violin 328 mm, viola 380, cello 690, bass
1050), bow length (violin 750 mm, viola 740, cello 720, bass 690 usable less a margin). Positions and finger spacing
from string length (a semitone is 1 - 2^(-1/12) of the remaining length).

**Left hand.** Each note gets a string and a hand position; a best-path search over the part (like the keyboard's
hand split) minimizes shift distance, string crossings, extensions and open strings where a stopped note sings
better, keeping a slur on one string where it can. A shift takes time growing with its distance; a slow-enough
shift is heard as a slide (portamento) into the note. Intonation: a landing error growing with shift distance and
falling with skill, corrected over the note's first moments by a better player. Vibrato: rate and width by
instrument, note length and loudness; none on short notes; it starts a little after the note.

**Bow.** A slur is one stroke; separate notes alternate; strokes are planned so strong beats come on a down-bow where
it costs little, retaking the bow in a rest. A stroke has a length, so its notes' duration and loudness set the bow
speed it needs; where a stroke can't be done at the written loudness without running out, the player plays it
lighter (the loudness asked is lowered to what the bow allows) or splits the slur at a beat (a weaker player sooner).
Speed, pressure and contact point stay inside the playable range (Schelleng's bounds, which narrow with skill's
control); a demand outside it is heard as strain (a later renderer's brightness and noise; for the guide, a level
wobble). Bow changes give a small dip; string crossings add a few ms.

**Dynamics.** Written dynamics, hairpins and words (`marks`) as the piano follows them (`expression.py`), with the
same phrase shaping; "sotto voce" quiet.

**Skill.** Limits shrink with skill as in `performer.py`: hand speed (notes a second per finger), shift speed,
intonation accuracy, bow control. Load over 1 makes a note late, out of tune, or strained, in that order.

**Sections.** N players per part, each a body seeded from the part and their place in the section: small differences in timing,
intonation and vibrato. Mixed at the part's seat (`strings.SEATS`).

**Output.** Per player, per note: start, end, a pitch curve (cents over time: slide, intonation, vibrato), a
loudness curve (bow: speed and pressure), bow direction and changes, string. The guide strings play it: each note
from the sample, its pitch bent by the curve (time-varying resampling), its level shaped by the loudness curve.

## Left to the builder

Exact limit values with sources, as `performer.py` keeps them; the search's costs; the guide's rendering of
curves. Values judged by ear go next to the code with their reason.
