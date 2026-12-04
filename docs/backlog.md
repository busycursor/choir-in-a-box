# Backlog

Numbered so items can be referred to; numbers stay put when items go. One more training run, not several: a
comprehensive model, everything the player does reaching it (bowing, slurs, chords, every fault, every technique the
data has), with every input, the performer and the model fixed and tested before it starts. Before it: the player's per-string output and the
data's string labels (the plan's steps 3-4), then everything that run needs (#1, #19, #20, #21, #17, and
a full audit of what the player decides against what the renderer is told); the plan is
`docs/string-training-plan.md`. The last run's training measured 0.27 s a step on the GPU (median), so
75,000 steps is about 5.6 hours of training, plus evaluation.

## Strings: the renderer (`string_net/`)

1. **Carry the bow to the renderer.** The player decides each stroke's direction and which notes are slurred
   (`string_player.bow`), but only the level dip at a bow change reaches the renderer; every note starts the same
   way. Add the bow as frame inputs: a new stroke against a slurred note, where on the bow a stroke starts and how
   much it uses (standing in for up-bow and down-bow, which no dataset records). Training labels: OrchideaSOL and
   Good-sounds notes are each a stroke; URMP's slurs aren't marked, so label them from the audio (a bow change dips
   the level and adds noise at a note's start, a slurred note doesn't), checking a sample before training. Needs an
   overnight retrain from the current weights.
17. **Train on the Bach Violin Dataset's recordings** (`engine/datasets/bach-violin/`), with #1's retrain: solo
    violin Bach aligned to the MusicXML scores (note by note, from the dataset's alignments), so slurs, double stops
    and chords come labelled from the score, which URMP lacks. Kept: public domain (Emil Telmanyi's whole set, 1.8 h,
    an old mono recording; Kinga Augustyn, 9 min), CC BY 3.0 (John Garner, Ko Donghwi / Team DR, MinJi Kim, 57 min,
    credited in the README once used), CC BY-NC 3.0 (Silei Li, Oliver Colbentson, 27 min: the weights trained on them
    are non-commercial). Deleted: the Isabella Stewart Gardner Museum's (CC BY-NC-ND). Not fetched: the YouTube-only
    collections (no licence). Needs: a builder in `string_net/build.py` (MP3/Opus at 128-320 kbps, so check the
    lossy top end against the mel range), a check by ear of what each recording sounds like before it goes in, and
    `scripts/install.sh` fetching it.
2. **Re-render the Chaconne** (once rendering is fixed): `engine/strings/chaconne.py`, from the MusicXML (#3). About
   14 minutes.
3. **The Chaconne's input.** The score is the Bach Violin Dataset's MusicXML (`in/bach-violin/`, public domain, all
   292 slurs reaching the player, bariolage slurred in pairs), with Kross's edition's dynamics and words carried onto
   it (`scripts/strings/edition_marks.py`, read by eye for bars 45-149). Still to do: Kross's marks for the rest of
   the piece (bars 0-44 and 150-257, the last page an ossia Audiveris can't read).
19. **One bow on four strings.** Each voice (a chord's top line, each lower note) is rendered on its own and the
    voices summed, so a double stop sounds like two instruments, in timing and sonority. The renderer plays one
    instrument: all four strings at once, what each is stopped at and whether the bow is on it, with the bow's
    stroke (#1), its contact point and speed (`Played.contact`, `Played.speed`) as inputs, a string left by the bow
    ringing on under the others.
20. **A run is one bow, not separate notes.** Fast notes, and the arpeggio figures (bars 88-119), come out as
    separate notes with gaps between them, where a violinist's are one continuous sound, the bow drawn across the
    strings, an open string sounding on under the figure (heard against a violinist's recording of the Chaconne).
21. **Strings ring too briefly.** Once the bow leaves, a note dies at `RING_DB_S` (76 dB/s on the violin); in a
    recording the lower notes of a rolled chord and an open string under a figure ring on 15-20 dB down for half a
    second and more (part of that is the hall, so measure it on close-miked data). With #19.

4. **The double bass's low register** is muddy under about 55 Hz (A1 and below): pitch unclear, energy smeared between
   partials. Leaning on the partials guide at render (`render.TEMPLATE_GAIN`, 2 for the bass) brings 55-110 Hz from
   78 to 48 cents off but leaves under 55 Hz at 125 cents. Needs a finer low-frequency representation beside the mel
   (the mel's bands there are about 31 Hz apart, the partials of an E1 41 Hz apart), or more bass data.

## Strings: the player and the guide strings


24. **Kross's other marks.** Kross's edition also marks strings (sul G, sul D), fingerings, bowings and "rester a la
    position"; the player could take them (a written string or fingering as the fingering's choice, a written
    bowing as the stroke's).
27. **A moving voice under a held double stop** (the Chaconne's bars 180 and 186: B4 A4 G4 in eighths under D5 and
    F#5 held): the player keeps the top as the line and rolls the moving note in under it; a violinist plays the
    moving voice and lets the held pair ring. Which voice the bow keeps is decided by the voices' rhythm, not pitch.

## Housekeeping

10. **Move data to the external drive** with symlinks: the string samples (VSCO-2 CE), `engine/listen`, the datasets
    (URMP 2.2 GB, OrchideaSOL 10 GB, Good-sounds 3.5 GB) and the renderer's training data and weights (about 3 GB).
11. **The Chaconne script and score live in `engine/`** (not committed); fold them into a general way to render a
    solo string piece from a score.
18. **A score with no sung part must be read as it is.** The score reader requires a sung part, so the Chaconne
    script adds a fake soprano (a held C5 a bar, syllable "A", its own tempo mark) to get the violin part read. No
    workaround should be needed: an instrumental score (solo violin, string quartet) is read and played straight from
    its file, its tempo from its own marks.

26. **The edition pipeline's install and docs.** Audiveris (`engine/tools/Audiveris.app`), its tessdata (eng, ita,
    deu, standard models) and `engine/tools/ocr_words` (built from `scripts/strings/ocr_words.swift`) aren't in
    `scripts/install.sh`; `edition_marks.py`, `label_bars.py` and the manual marks file aren't in the docs.

## From before the strings

12. **Agnus Dei:** the bass divisi's chords run lyric words together ("Dopius", "doeis").
13. **Cantique, "voix":** measure each voice's range from its prompt (the soprano prompt covers only C4-G4), and
    record a higher soprano prompt (La Justa).
14. **Strings in the shared ensemble plan** (`ensemble.py`), so they join the choir's breakdowns.
16. **Ave verum's late desync**, a part fully beats off near the end, probably the score.
