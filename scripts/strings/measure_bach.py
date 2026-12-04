"""Two measurements on the Bach Violin Dataset before anything is trained on it.

1. Alignment, on notes nothing else sounds under (by the score): the share whose middle is heard on the score's pitch,
   the error at each boundary (where the pitch steps from one note to the next, against the alignment's start), and
   the share of the music where exactly one note sounds (the usable part of a monophonic renderer's training).
2. Slurs: do a score-slurred boundary and a score-separate one differ in the recording (the level dip and the noise
   at the change)? If they don't, a violinist's bowing can't be labelled from the score.
"""
import csv, collections, sys, zipfile, re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, librosa, music21 as m

ROOT = Path(sys.argv[1])
PROJECT = Path(__file__).resolve().parents[2]
WINDOW_S = 512 * 512 / 44100   # a training window (FRAMES frames at the renderer's hop)
sys.path.insert(0, str(PROJECT))
from chorale.written_marks import written_slurs
TPQ = 24
SR, HOP = 22050, 128
FR = SR / HOP
secs = lambda t: sum(float(x) * k for x, k in zip(reversed(t.split(':')), (1, 60, 3600)))


def slurred_onsets(mxl: Path):
    """Score onsets (quarters) of notes reached inside a slur: the bow goes on into them."""
    with zipfile.ZipFile(mxl) as z:
        inner = ET.fromstring(z.read('META-INF/container.xml')).find('.//{*}rootfile').get('full-path')
        xml = z.read(inner).decode('utf-8')
    s = m.converter.parse(mxl)
    starts = [float(x.getOffsetInHierarchy(s)) for x in s.parts[0].getElementsByClass('Measure')]
    marks = written_slurs(xml)[0]
    ends = {}
    for i, q, voice, grace, sl in marks:
        for kind, num in sl:
            ends.setdefault(num, []).append((starts[i] + q, kind == 'start'))
    spans = []
    for e in ends.values():
        open_ = None
        for at, st in sorted(e, key=lambda x: (x[0], x[1])):
            if st:
                open_ = at
            elif open_ is not None and at > open_:
                spans.append((open_, at)); open_ = None
    return spans


rows = list(csv.DictReader(open(ROOT / 'info.csv')))
slur_dip, sep_dip, slur_noise, sep_noise = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
tot = collections.Counter()
f0cache = {}
for r in rows:
    al = ROOT / 'alignments' / r['collection'] / f"{r['filename']}.csv"
    audio = ROOT / 'audio' / r['collection'] / r['source_filename']
    if not al.exists() or not audio.exists():
        continue
    who = r['violinist']
    a = list(csv.DictReader(open(al))); n = list(csv.DictReader(open(ROOT / 'notes' / r['collection'] / f"{r['filename']}.csv")))
    t0 = secs(r['start'])
    if str(audio) not in f0cache:
        f0cache.clear()
        x, _ = librosa.load(audio, sr=SR, mono=True)
        f0 = librosa.yin(x, fmin=150, fmax=2600, sr=SR, frame_length=2048, hop_length=HOP)
        rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=HOP)[0]
        flat = librosa.feature.spectral_flatness(y=x, n_fft=1024, hop_length=HOP)[0]
        f0cache[str(audio)] = (f0, 20 * np.log10(rms + 1e-9), flat)
    f0, db, flat = f0cache[str(audio)]
    on = np.array([int(x['onset']) for x in n]); off = np.array([int(x['offset']) for x in n]); pitch = np.array([int(x['pitch']) for x in n])
    S = np.array([float(x['start']) for x in a]) + t0; E = np.array([float(x['end']) for x in a]) + t0
    # alone: no other score note sounding at any moment of this one
    alone = np.array([not np.any((on < off[i]) & (off > on[i]) & (np.arange(len(n)) != i)) for i in range(len(n))])
    # the share of the movement (by score time) where exactly one note sounds
    grid = np.zeros(off.max() + 1, int)
    for a_, b_ in zip(on, off): grid[a_:b_] += 1
    tot[(who, 'one')] += (grid == 1).sum(); tot[(who, 'all')] += (grid > 0).sum()
    tot[(who, 'secs')] += (E.max() - S.min()) * (grid == 1).sum() / max(1, (grid > 0).sum())
    order = np.argsort(on)
    hit = []
    for i in np.where(alone & (E - S >= 0.1))[0]:
        lo, hi = int((S[i] + 0.3 * (E[i] - S[i])) * FR), int((S[i] + 0.7 * (E[i] - S[i])) * FR)
        if 0 <= lo < hi <= len(f0):
            c = 1200 * np.log2(np.median(f0[lo:hi]) / librosa.midi_to_hz(pitch[i]))
            hit.append(((c + 600) % 1200) - 600)
    hit = np.array(hit); tune = np.median(hit) if len(hit) else 0.0
    tot[(who, 'hit')] += int((np.abs(hit - tune) < 50).sum()); tot[(who, 'alone')] += len(hit)
    # stretches where one note sounds (by the alignment's times) long enough to fill a training window
    alone_t = sorted((S[i], E[i]) for i in np.where(alone)[0])
    run_a = run_b = None
    for x0, x1 in alone_t + [(1e9, 1e9)]:
        if run_b is not None and x0 - run_b < 0.05:
            run_b = max(run_b, x1); continue
        if run_a is not None and run_b - run_a >= WINDOW_S:
            tot[(who, 'window_secs')] += run_b - run_a
        run_a, run_b = x0, x1
    # boundaries between two consecutive alone notes of different pitch: where the pitch steps
    spans = slurred_onsets(ROOT / 'scores' / r['work'].lower() / f"{r['score_filename']}.mxl")
    for k in range(1, len(order)):
        i, j = order[k - 1], order[k]
        if not (alone[i] and alone[j]) or off[i] != on[j] or pitch[i] == pitch[j] or E[i] - S[i] < 0.08 or E[j] - S[j] < 0.08:
            continue
        lo, hi = int((S[j] - 0.15) * FR), int((S[j] + 0.15) * FR)
        if lo < 0 or hi > len(f0):
            continue
        seg = 1200 * np.log2(f0[lo:hi] / librosa.midi_to_hz(pitch[j]))
        near_new = np.abs(seg) < 50
        step = next((x for x in range(len(seg) - 2) if near_new[x:x + 3].all()), None)
        if step is None:
            continue
        t = (lo + step) / FR
        tot[(who, 'bdry')] += 1; tot[(who, 'bdry_err_sum')] += 0
        tot.setdefault((who, 'errs'), []) if False else None
        errs = tot.get((who, 'errs_list')) or []
        errs.append(t - S[j]); tot[(who, 'errs_list')] = errs
        # the change's sound: the level dip (the change's lowest against the two notes' middles) and the noise
        a0, a1 = int((t - 0.06) * FR), int((t + 0.03) * FR)
        mid_i = db[int((S[i] + 0.5 * (E[i] - S[i])) * FR)]; mid_j = db[int((S[j] + 0.5 * (E[j] - S[j])) * FR)]
        dip = min(mid_i, mid_j) - db[a0:a1].min()
        noise = np.log10(flat[a0:a1].max() + 1e-9) - np.log10(np.median(flat[int(S[j] * FR):int(E[j] * FR)]) + 1e-9)
        q = on[j] / TPQ
        inside = any(a_ < q - 1e-6 and q <= b_ + 1e-6 for a_, b_ in spans)
        (slur_dip if inside else sep_dip)[who].append(dip); (slur_noise if inside else sep_noise)[who].append(noise)
    print('.', end='', flush=True)

print()


def auc(x, y):
    """Chance a separate boundary scores higher than a slurred one (0.5: no difference)."""
    x, y = np.array(x), np.array(y)
    if not len(x) or not len(y):
        return float('nan')
    return float(np.mean([(b > x).mean() + 0.5 * (b == x).mean() for b in y]))


print(f"{'violinist':20} {'alone notes on pitch':>20} {'boundary error ms (median, p90 abs)':>36} {'one note sounding':>18} {'hours':>6} {'in windows':>10} {'slurred/separate':>17} {'dip AUC':>8} {'noise AUC':>9}")
for who in sorted({k[0] for k in tot}):
    errs = np.array(tot.get((who, 'errs_list')) or [0.0]) * 1000
    print(f"{who:20} {tot[(who, 'hit')] / max(1, tot[(who, 'alone')]):>19.0%} {np.median(errs):>18.0f} {np.percentile(np.abs(errs), 90):>8.0f} ({len(errs)})"
          f" {tot[(who, 'one')] / max(1, tot[(who, 'all')]):>17.0%} {tot[(who, 'secs')] / 3600:>6.2f} {tot[(who, 'window_secs')] / 3600:>10.2f}"
          f" {len(slur_dip[who]):>8}/{len(sep_dip[who]):<8} {auc(slur_dip[who], sep_dip[who]):>8.2f} {auc(slur_noise[who], sep_noise[who]):>9.2f}")
