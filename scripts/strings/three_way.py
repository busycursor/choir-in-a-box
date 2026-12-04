"""The same passage three ways, to tell whether unnatural playing comes from the model or from the player's curves:
  1-recording  the URMP recording itself
  2-resynth    the model playing the recording's own measured pitch and loudness
  3-player     the model playing our player's performance of the piece's score (URMP's MIDI: no slurs, no dynamics)
Cut at the same notes. Output in engine/listen/three-way/.
  engine/soulx/.venv/bin/python scripts/strings/three_way.py
"""
import sys
from pathlib import Path
import numpy as np, soundfile as sf
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from music21 import converter, stream, note, meter, tempo
from chorale import pipeline, string_player as sp
from chorale.string_net import features as F, render as R

SECONDS = 20.0
URMP = PROJECT / 'engine/datasets/urmp'
OUT = PROJECT / 'engine/listen/three-way'; OUT.mkdir(parents=True, exist_ok=True)
WORK = PROJECT / 'engine/scratch/three-way'; WORK.mkdir(parents=True, exist_ok=True)
CASES = [('01_Jupiter_vn_vc', 1, 'vn', 'violin', 'held out'), ('01_Jupiter_vn_vc', 2, 'vc', 'cello', 'held out'),
         ('38_Jerusalem_vn_vn_va_vc_db', 3, 'va', 'viola', 'trained on'),
         ('38_Jerusalem_vn_vn_va_vc_db', 5, 'db', 'bass', 'trained on')]
NAMES = {'violin': 'Violino', 'viola': 'Viola', 'cello': 'Violoncello', 'bass': 'Contrabbasso'}


def save(path, y, rate=F.SR):
    sf.write(path, (y / max(np.abs(y).max(), 1e-9) * 0.9).astype(np.float32), rate)


for folder, k, kind, inst, seen in CASES:
    piece = '_'.join(folder.split('_')[:2])
    tag = f'{inst}-{piece}'
    notes = np.loadtxt(URMP / folder / f'Notes_{k}_{kind}_{piece}.txt', ndmin=2)
    t0 = notes[0, 0]
    last = int(np.searchsorted(notes[:, 0], t0 + SECONDS))          # notes starting inside the passage
    t1 = notes[last - 1, 0] + notes[last - 1, 2]
    # 1: the recording
    x, sr = sf.read(URMP / folder / f'AuSep_{k}_{kind}_{piece}.wav', always_2d=True)
    save(OUT / f'{tag}-1-recording.wav', x[int(t0 * sr):int(t1 * sr), :].mean(1), sr)   # at its own rate (URMP's is 48 kHz)
    # 2: the model on the recording's own curves
    d = np.load(PROJECT / f'engine/strings/data/urmp/AuSep_{k}_{kind}_{piece}.npz')
    a, b = int(t0 * F.FRAME_HZ), int(t1 * F.FRAME_HZ)
    save(OUT / f'{tag}-2-resynth.wav', R.play_sounding(R.RUN, d['f0'][a:b], d['loud'][a:b], d['onset'][a:b], d['labels'], seed=7))
    # 3: the model on our player's performance of the score
    midi = converter.parse(URMP / folder / f'Sco_{folder}.mid', quarterLengthDivisors=(16, 12))   # 64ths and triplets: the raw times hold durations MusicXML can't write
    src = midi.parts[k - 1]
    bpm = next(iter(midi.recurse().getElementsByClass('MetronomeMark')), None)
    part = stream.Part(); part.partName = NAMES[inst]; part.append(meter.TimeSignature('4/4'))
    for n in src.flatten().notes:
        part.insert(n.offset, n)
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    held = note.Note(72, quarterLength=float(midi.highestTime)); held.lyric = 'A'; sop.append(held)
    sop.insert(0, tempo.MetronomeMark(number=bpm.number if bpm else 100))
    s = stream.Score(); s.insert(0, sop); s.insert(0, part)
    s.write('musicxml', fp=str(WORK / f'{tag}.musicxml'))
    parts = pipeline.build_parts(WORK / f'{tag}.musicxml', WORK / f'{tag}-parts.json', literal=True)
    played = sp.perform(parts, NAMES[inst], 0, 1, 1.0, 0)
    top = sorted([p for p in played if p.voice == 0], key=lambda p: p.start)[:last]
    keep = [p for p in played if p.start <= top[-1].start + 1e-6]
    lo = top[0].start
    for p in keep:
        p.start -= lo; p.end -= lo
    ys = []
    for v in sorted({p.voice for p in keep}):
        f0, loud, onset, labels = R.curves_of_played(keep, inst, voice=v)
        ys.append(R.play_sounding(R.RUN, f0, loud, onset, labels, seed=101 * v))
    n = max(len(y) for y in ys)
    save(OUT / f'{tag}-3-player.wav', sum(np.pad(y, (0, n - len(y))) for y in ys))
    print(f'{tag}: {last} notes, {t1 - t0:.1f} s recorded, {n / F.SR:.1f} s played ({seen})', flush=True)
