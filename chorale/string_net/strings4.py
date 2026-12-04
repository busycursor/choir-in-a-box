"""The instrument as four strings under one bow: what the renderer is given, frame by frame, from notes placed on
strings. The same function makes it from a player's performance (each note on the string the player fingered it)
and from a recording's notes (each on the string its label gives, or the fingering search chooses), so a training
example and a performance mean the same thing.

Per string, per frame:
- pitch: what the string sounds at (Hz; 0 silent): the note's pitch curve while it's played, its pitch held while it
  rings;
- bowed: the bow on it (the note being played);
- ring: sounding with the bow off it. An open string rings until it's played again; a stopped one until it's
  played again or the hand moves away (a note stopped more than HAND_SPAN from it), at most RING_MAX_S. In a
  performance (of_played) a ringing string also stops once it has died RING_UNDER_DB under what the bow is playing
  on another string: under that it isn't heard, and left ringing the renderer sounds it too loud (it has no level
  per string), burying the bowed note;
- start: where a note begins: a new stroke, a finger change inside one (a slur), or a start of unknown kind.
"""
from dataclasses import dataclass

import numpy as np

from chorale.string_net import features as F

NEW_STROKE, FINGER, UNKNOWN = 1, 2, 3
RING_MAX_S = 2.0
RING_UNDER_DB = 6.0   # a ringing string stops once this far under the bowed note (by ear, Chaconne 10:20-10:40)


@dataclass
class Note:
    start: float            # s
    end: float              # s
    string: int             # 0 the lowest
    f0: np.ndarray          # Hz: one value, or a curve over the note (resampled to its frames)
    new: bool | None        # a new stroke (True), a finger change inside one (False), unknown (None)
    bowed_from: float = 0.0  # s into the note the bow catches it (before then the string rings: a finger down early)
    plucked: bool = False    # pizzicato: no bow, the string rings from its start


def curves(notes: list[Note], kind: str, frames: int) -> dict:
    from chorale import string_player as sp
    inst = sp.INSTRUMENTS[kind]
    out = dict(pitch=np.zeros((4, frames), np.float32), bowed=np.zeros((4, frames), np.uint8),
               ring=np.zeros((4, frames), np.uint8), start=np.zeros((4, frames), np.uint8))
    notes = sorted(notes, key=lambda n: (n.start, n.string))
    fr = lambda s: int(np.clip(round(s * F.FRAME_HZ), 0, frames))
    stopped, pitch_of = [], []
    for n in notes:
        hz = float(np.median(n.f0[n.f0 > 0])) if (n.f0 > 0).any() else 0.0
        midi = 69 + 12 * np.log2(hz / 440) if hz else None
        stopped.append(None if midi is None else round(midi - inst.open[n.string]))
        pitch_of.append(hz)
    for k, n in enumerate(notes):
        hz = pitch_of[k]   # this note's own pitch
        a, b = fr(n.start), max(fr(n.start) + 1, fr(n.end))
        b = min(b, frames)
        if a >= frames:
            continue
        f0 = n.f0 if len(n.f0) > 1 else np.full(1, n.f0[0])
        # a string can't sound below its open pitch: a pitch tracker's glitch there (an octave down, an onset's
        # noise) is the note's own pitch
        floor = 440 * 2 ** ((inst.open[n.string] - 0.5 - 69) / 12)
        f0 = np.where(f0 < floor, max(hz, floor * 2 ** (0.5 / 12)), f0)   # the whole note flat: its open pitch
        out['pitch'][n.string, a:b] = np.interp(np.linspace(0, 1, b - a), np.linspace(0, 1, len(f0)), f0)
        caught = b if n.plucked else min(b - 1, a + int(round(n.bowed_from * F.FRAME_HZ)))
        out['ring'][n.string, a:caught] = 1
        out['bowed'][n.string, caught:b] = 1
        out['start'][n.string, min(caught, b - 1) if not n.plucked else a] = \
            NEW_STROKE if n.new is True else FINGER if n.new is False else UNKNOWN
        # after it, the string rings until it's played again, or (stopped) the hand moves away
        p = stopped[k]
        if p is None:
            continue
        until = n.end + RING_MAX_S
        for j in range(k + 1, len(notes)):
            m = notes[j]
            if m.start < n.end:
                continue
            if m.string == n.string or (p > 0 and stopped[j] is not None and stopped[j] > 0
                                        and abs(stopped[j] - p) > sp.HAND_SPAN):
                until = min(until, m.start)
                break
        c, d = b, min(fr(until), frames)
        if d > c:
            held = max(hz, floor * 2 ** (0.5 / 12))   # the note's own pitch, not its last tracked frame
            free = out['bowed'][n.string, c:d] == 0
            out['ring'][n.string, c:d] = free
            out['pitch'][n.string, c:d] = np.where(free, held, out['pitch'][n.string, c:d])
    return out


def mask_ringing(out: dict, loud: np.ndarray, rate: float, notes: list[Note]) -> None:
    """In place: a string ringing after its note (not a finger down before the bow catches it) stops where its
    level, dying at rate dB a frame from the bow's loudness when the bow left it, is RING_UNDER_DB under the loudness
    of what's bowed on another string. Where nothing is bowed it rings on."""
    frames = out['pitch'].shape[1]
    pre = np.zeros((4, frames), bool)
    for n in notes:
        if n.bowed_from > 0 and not n.plucked:
            a = int(np.clip(round(n.start * F.FRAME_HZ), 0, frames))
            pre[n.string, a:a + int(round(n.bowed_from * F.FRAME_HZ)) + 1] = True
    other = out['bowed'].astype(bool)
    for s in range(4):
        bowed_elsewhere = np.delete(other, s, axis=0).any(0)
        last = None
        for t in range(frames):
            if out['bowed'][s, t]:
                last = (t, loud[t])
            elif out['ring'][s, t] and not pre[s, t] and last is not None and bowed_elsewhere[t] \
                    and last[1] - rate * (t - last[0]) < loud[t] - RING_UNDER_DB:
                out['ring'][s, t] = 0
                out['pitch'][s, t] = 0.0


def of_played(played, kind: str, frames: int, source=None) -> dict:
    """A performance as one instrument: its four strings (curves() from each played note on the string the player
    fingered it, slurred notes starting as finger changes) and the bow frame by frame: its loudness (the loudest
    bowed note's, through render.level_to_db), direction (1 down, -1 up, 0 off), place on the bow, contact point and
    speed (the top bowed note's), and the labels (render.curves_of_played's, a fault for as long as it lasts)."""
    from chorale.string_player import CURVE_HZ
    from chorale.string_net import render as R
    notes = []
    from chorale.sampler import GAP_KEEP
    for p in played:
        hz = 440 * 2 ** ((p.midi + np.asarray(p.cents) / 100 - 69) / 12)
        end = p.end
        if any(k == 'gap' for k, _ in p.events):   # the bow lifted off crossing: the string rings on from there
            end = p.start + GAP_KEEP * (p.end - p.start)
        drop = next((at for k, at in p.events if k == 'drop'), None)
        if drop is not None:                        # the bow dropped: the note stops (its thud: render.play_instrument)
            end = min(end, p.start + drop)
        keep = max(2, int(round(len(hz) * (end - p.start) / max(p.end - p.start, 1e-6))))
        notes.append(Note(p.start, end, int(p.string), hz[:keep].astype(np.float32), not p.legato, p.bow_at,
                          getattr(p, 'technique', 'ordinario') == 'pizzicato'))
    out = curves(notes, kind, frames)
    loud = np.full(frames, -90.0, np.float32)
    down, pos = np.zeros(frames, np.int8), np.zeros(frames, np.float32)
    contact, speed = np.full(frames, np.nan, np.float32), np.zeros(frames, np.float32)
    for p in sorted(played, key=lambda p: -p.voice):   # the top voice last: its bow wins a shared frame
        a, b = int(round(p.start * F.FRAME_HZ)), min(frames, max(int(round(p.start * F.FRAME_HZ)) + 1,
                                                                  int(round(p.end * F.FRAME_HZ))))
        if a >= frames:
            continue
        t = np.linspace(0, len(p.level) - 1, b - a)
        db = R.level_to_db(np.interp(t, np.arange(len(p.level)), p.level), kind)
        loud[a:b] = np.maximum(loud[a:b], db)
        down[a:b] = 1 if p.down else -1
        if p.bow_pos is not None:
            pos[a:b] = np.interp(np.linspace(0, len(p.bow_pos) - 1, b - a), np.arange(len(p.bow_pos)), p.bow_pos)
        # contact and speed as training knows them: the contact point only where the data marks it (sul
        # ponticello and sul tasto, as OrchideaSOL's are), the speed nowhere (only 222 cello notes have one)
        tech = getattr(p, 'technique', 'ordinario')
        contact[a:b] = {'sul_ponticello': F.CONTACT['ponticello'], 'sul_tasto': F.CONTACT['tasto']}.get(tech, np.nan)
        speed[a:b] = np.nan
    # where no string is bowed but one rings, the loudness dies away from where the bow left it, at the rate a
    # string rings (render.RING_DB_S), as the recordings' ringing frames are measured
    rate = R.RING_DB_S[kind] / F.FRAME_HZ
    bowed_any, ring_any = out['bowed'].any(0), out['ring'].any(0)
    last = None
    for t in range(frames):
        if bowed_any[t]:
            last = (t, loud[t])
        elif ring_any[t] and last is not None:
            loud[t] = max(-90.0, last[1] - rate * (t - last[0]))
    mask_ringing(out, loud, R.RING_DB_S[kind] / F.FRAME_HZ, notes)
    import dataclasses
    # the labels from every note, whichever line of a chord it's in (a lower note's fault too); the source left
    # unsaid unless asked (the model learnt it dropped half the time: no recording's room or microphone claimed)
    lab = R.curves_of_played([dataclasses.replace(p, voice=0) for p in played], kind, source or 'urmp', voice=0)[3]
    lab = lab.copy()
    lab[:, 4] = -1   # the four strings' channels carry the string; the label is never sent with them (as in training)
    if source is None:
        lab[:, 5] = -1
    n = min(frames, lab.shape[0])
    out.update(loud=loud, down=down, bow_pos=pos, contact=contact, speed=speed,
               labels=np.pad(lab[:n], ((0, frames - n), (0, 0)), mode='edge'))
    return out
