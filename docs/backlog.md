# Backlog

Numbered so items can be referred to. Roughly in order of what matters most within each group.

## Strings: the renderer (`string_net/`)

1. **Carry the bow to the renderer.** The player decides each stroke's direction and which notes are slurred
   (`string_player.bow`), but only the level dip at a bow change reaches the renderer; every note starts the same
   way. Add the bow as frame inputs: a new stroke against a slurred note, where on the bow a stroke starts and how
   much it uses (standing in for up-bow and down-bow, which no dataset records). Training labels: OrchideaSOL and
   Good-sounds notes are each a stroke; URMP's slurs aren't marked, so label them from the audio (a bow change dips
   the level and adds noise at a note's start, a slurred note doesn't), checking a sample before training. Needs an
   overnight retrain from the current weights.
2. **Re-render the Chaconne** (BWV 1004, Mutopia's MIDI, `engine/strings/chaconne.py`): reading the MIDI exactly is
   fixed (music21's default rounding to sixteenths turned thirty-seconds and triplets into chords). About 14 minutes.
3. **The Chaconne's slurs.** Mutopia's MIDI has none; they're in its LilyPond source, which python-ly doesn't convert
   (the piece is written as several voices on one staff). Needs a reader for that layout, or another source.
4. **The double bass's low register** is muddy under about 55 Hz (A1 and below): pitch unclear, energy smeared between
   partials, 12-20 dB muddier than BigVGAN allows. Weighting the low mel bands helped, then it stopped improving.
   Needs another approach (more bass data, a finer low-frequency representation, or guidance at sampling).
5. **An A/B of what the player adds:** the same passage through the renderer from a mechanical performance (the
   score's timing, flat dynamics, exact pitch) and from the player's.

## Strings: the player and the guide strings

6. **Hear the new chords** (a lone player's double stops and rolled three- and four-note chords): untested by ear;
   the only render with them was the Chaconne with the rounding bug.
7. **The guide strings' crunch:** the recorded bow grabs are too frequent, too repetitive and badly blended. The rate
   is lowered (not yet heard). Replace the four grabs with Good-sounds' over-pressed notes, played at the note's
   pitch.
8. **The guide strings' whistle** has no sound (the neural renderer has one, through its fault label).
9. **Re-render the Ave verum with the choir** (the strings now ring after each note, and play chords): about 6
   minutes. The strings-only version is current.

## Housekeeping

10. **Move data to the external drive** with symlinks: the string samples (VSCO-2 CE), `engine/listen`, the datasets
    (URMP 2.2 GB, OrchideaSOL 10 GB, Good-sounds 3.5 GB) and the renderer's training data and weights (about 3 GB).
11. **The Chaconne script and score live in `engine/`** (not committed); fold them into a general way to render a
    solo string piece from a score.

## From before the strings

12. **Agnus Dei:** the bass divisi's chords run lyric words together ("Dopius", "doeis").
13. **Cantique, "voix":** measure each voice's range from its prompt (the soprano prompt covers only C4-G4), and
    record a higher soprano prompt (La Justa).
14. **Strings in the shared ensemble plan** (`ensemble.py`), so they join the choir's breakdowns.
15. **music21's corpus as a score source.**
16. **Ave verum's late desync**, a part fully beats off near the end, probably the score.
