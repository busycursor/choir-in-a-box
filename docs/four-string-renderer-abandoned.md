# The four-string renderer (abandoned)

This branch holds a string renderer that is given the instrument as four strings under one bow (each string's
pitch, bowed, ringing and note-start kind, plus the bow's loudness, direction and place) instead of one pitch line,
trained with the Bach Violin Dataset's recordings added to its data. Its one full run (strings4-1, 75,000 steps from
long-1) is on the external drive under `engine/strings/runs/strings4-1`, with snapshots every 10,000 steps.

It was abandoned on listening. The renderer on main is long-1 (one line per voice).

## What was heard

- The whole Chaconne rendered by it sounds more like a violin than long-1 (technique, bow, double stops,
  character), but does not play like one: notes in fast runs blend, some come out weak ("like a wax cylinder"),
  some are missing outright (the G in the descending A-G-F-E-D at 1:25), ringing strings outsound the next note,
  and a few notes are mistuned.
- The same 11 seconds around 1:25 rendered with different starting noise: the G present in some renders and weak or
  gone in others. long-1 with the same noise plays it clearly every time.
- Blur and loss of energy are this model's: long-1 is clear on the same passages. The held-out Preludio (BWV 1006)
  from its recording's own inputs sounds terrible from this model whether told the recording is URMP or Bach; both
  models drop some notes there.
- Three treatments of ringing on Chaconne 10:20-10:40 (as performed, open strings only, none) were each wrong in a
  different way; ringing stopped once it's under the bowed note was better in tone but still had weak notes.

## What was only measured (not confirmed by ear)

- The Bach start finder (`bach.refine_start`) on URMP violin audio against its hand-marked starts: median error
  about one frame (11 ms); 15% of pitch changes off by more than 25 ms, 5% by more than 50 ms; repeated notes keep
  the dataset's alignment, whose accuracy was never measured.
- The Bach training notes measured present and strong in their recordings; the Bach data marks about 1.6 strings
  ringing under each note (URMP 0.86).
- The evaluation (`scripts/strings/evaluate.py`) sent held-out recordings' labels as stored, string label included,
  where four-string training always sends it unknown: its held-out phrase results for this run are unreliable.
- The Bach recordings were matched to URMP in level and long-term tone balance, but not in room: their reverb was
  never measured or removed, while the project adds the hall as its own step.

The causes were not established.
