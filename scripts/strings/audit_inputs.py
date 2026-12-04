"""What the string renderer's training data says, measured: every label checked against the audio it labels.

Prints one section per check, numbers only, then what fails; exits non-zero if anything does, and training
won't start (train.gate). Nothing here trains or renders.
  engine/soulx/.venv/bin/python scripts/strings/audit_inputs.py
"""
import collections, json, re, sys
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from chorale.string_net import features as F
from chorale.string_net import render as R
from chorale import string_player as sp

DATA = PROJECT / 'engine/strings/data'
GS = PROJECT / 'engine/datasets/good-sounds'
OPEN = {k: v.open for k, v in sp.INSTRUMENTS.items()}


def recordings(source):
    for f in sorted((DATA / source).glob('*.npz')):
        yield f, np.load(f)


def labels_of(d):
    """A recording's labels (its first frame's; its fault, any frame's)."""
    lab = d['labels'].reshape(-1, 6)
    faults = [x for x in lab[:, 3] if F.FAULTS[x] != 'none']
    row = lab[0].copy()
    if faults:
        row[3] = faults[0]
    return {name: vocab[int(i)] for name, vocab, i in zip(
        ('instrument', 'technique', 'mute', 'fault', 'string', 'source'),
        (F.INSTRUMENTS, F.TECHNIQUES, F.MUTES, F.FAULTS, F.STRINGS, F.SOURCES), row)}


def midi_of_hz(hz):
    return 69 + 12 * np.log2(hz / 440.0)


def held_pitch(d):
    """The recording's median pitch over its voiced frames within 20 dB of its loudest, in MIDI (None if unvoiced)."""
    f0, loud = d['f0'], d['loud']
    v = (f0 > 0) & (loud > loud.max() - 20)
    return float(np.median(midi_of_hz(f0[v]))) if v.sum() >= 5 else None


def gs_rows():
    rows = json.load(open(GS / 'sounds.json'))
    return {int(k): r for k, r in rows.items()} if isinstance(rows, dict) else {r['id']: r for r in rows}


def check_strings():
    """No note can sound below the open pitch of the string it's labelled on: any that do, the numbering is wrong."""
    print('\n== String labels: notes below their labelled open string (should be 0)')
    fails = []
    for source in ('orchidea', 'goodsounds'):
        bad, n, per = 0, 0, collections.Counter()
        for f, d in recordings(source):
            lab = labels_of(d)
            if lab['string'] == 'unknown' or lab['technique'] in ('harmonic',):
                continue
            m = held_pitch(d)
            if m is None:
                continue
            n += 1
            low = OPEN[lab['instrument']][int(lab['string'])]
            if m < low - 0.5:
                bad += 1; per[(lab['instrument'], lab['string'])] += 1
        print(f'  {source}: {bad} of {n} labelled notes below their string  {dict(per) if per else ""}')
        if bad:
            fails.append(f'strings: {bad} {source} notes below their labelled open string')
    return fails


def check_pitch():
    """A single note's measured pitch against the note it's labelled: off by more than 50 cents, the label or the
    pitch tracker is wrong."""
    print('\n== Pitch: single notes off their labelled note by more than 50 cents')
    fails = []
    gs = gs_rows()
    for source in ('orchidea', 'goodsounds'):
        off, n, worst = 0, 0, []
        for f, d in recordings(source):
            lab = labels_of(d)
            if lab['technique'] in ('harmonic', 'pizzicato', 'col_legno', 'other', 'off_string'):
                continue
            if source == 'orchidea':
                note = next((x for x in f.stem.split('-') if F.NOTE.match(x)), None)
                want = F.midi_of(note) if note else None
            else:
                r = gs.get(int(re.match(r'gs(\d+)-', f.stem).group(1)))
                want = F.midi_of(f"{r['note']}{r['octave']}") + 12 * np.log2((r.get('pitch_reference') or 440) / 440) if r else None
                if r and r['klass'] and 'pitch' in r['klass']:
                    continue   # played out of tune on purpose
            m = held_pitch(d)
            if want is None or m is None:
                continue
            n += 1
            c = 100 * (m - want)
            if abs(c) > 50:
                off += 1; worst.append((round(c), f.stem))
        worst.sort(key=lambda x: -abs(x[0]))
        print(f'  {source}: {off} of {n}  worst: {worst[:5]}')
        if off:
            fails.append(f'pitch: {off} {source} notes more than 50 cents off their labelled note')
    return fails


UNIFIED = {'none', 'attack-pressure', 'attack-rebond', 'pitch', 'timbre', 'richness-bridge', 'richness-sultasto'}


def check_goodsounds_faults():
    print('\n== Good-sounds: its classes as fault labels (instrument, class -> fault: notes)')
    gs = gs_rows()
    c = collections.Counter()
    fails = []
    for f, d in recordings('goodsounds'):
        r = gs.get(int(re.match(r'gs(\d+)-', f.stem).group(1)))
        built = labels_of(d)['fault']
        c[(r['instrument'], r['klass'], built)] += 1
        if built not in UNIFIED or built != F.goodsounds_fault(r['klass']):
            fails.append(f'faults: {f.stem} labelled {built}, its class {r["klass"]} says {F.goodsounds_fault(r["klass"])}')
    for (inst, k, fault), n in sorted(c.items(), key=lambda x: tuple(map(str, x[0]))):
        print(f'  {inst:7} {str(k):38} -> {fault:18} {n}')
    used = {k: v for k, v in R.FAULT_LABEL.items()}
    print(f'  the player emits: {used}; fault classes never driven at inference: '
          f'{[x for x in UNIFIED if x not in used.values() and x != "none"]}')
    emitted = {v for v in used.values() if v not in {x[2] for x in c}}
    if emitted:
        fails.append(f'faults: the player emits {sorted(emitted)}, which no training note carries')
    return fails[:5] + ([f'faults: and {len(fails) - 5} more'] if len(fails) > 5 else [])


def check_goodsounds_columns():
    print('\n== Good-sounds columns for its violin and cello notes (share filled in)')
    gs = [r for r in gs_rows().values() if r['instrument'] in ('violin', 'cello')]
    for k in sorted(gs[0]):
        filled = sum(r.get(k) not in (None, '') for r in gs)
        vals = collections.Counter(str(r.get(k)) for r in gs).most_common(4)
        print(f'  {k:16} {filled:5}/{len(gs)}  e.g. {vals}')


def check_fault_extent():
    print('\n== Fault labels: how much of each labelled recording carries its fault (an attack fault: its attack only)')
    shares = collections.defaultdict(list)
    for f, d in recordings('goodsounds'):
        lab = d['labels'].reshape(-1, 6); fault = labels_of(d)['fault']
        if fault != 'none':
            shares[fault].append(float(np.mean(lab[:, 3] != F.FAULTS.index('none'))))
    fails = []
    for fault, v in sorted(shares.items()):
        print(f'  {fault:18} {len(v):4} notes, share of frames labelled: median {np.median(v):.2f}')
        if fault in F.ATTACK_FAULTS and max(v) > 0.5:
            fails.append(f'fault extent: an {fault} note labelled over {max(v):.0%} of its frames (its attack only)')
    return fails


def check_loudness():
    print('\n== Loudness: training dB (frames within 40 dB of each recording\'s loudest) against what the player asks for')
    fails = []
    for inst in F.INSTRUMENTS:
        for source in ('urmp', 'orchidea', 'goodsounds'):
            vals = []
            for f, d in recordings(source):
                if labels_of(d)['instrument'] != inst:
                    continue
                l = d['loud']; vals.append(l[l > l.max() - 40])
            if vals:
                v = np.concatenate(vals)
                print(f'  {inst:6} {source:10} p5 {np.percentile(v, 5):6.1f}  median {np.median(v):6.1f}  p95 {np.percentile(v, 95):6.1f}')
        asked = R.level_to_db(np.array([0.0, 0.25, 0.5, 0.75, 1.0, 2.0]), inst)
        print(f'  {inst:6} player     level 0..1, 2 -> {np.round(asked, 1).tolist()}  data top {R.loudness_top(inst):.1f}')
        if asked.max() > R.loudness_top(inst) + 0.5:
            fails.append(f'loudness: the {inst} player asks {asked.max():.1f} dB, past the data\'s top {R.loudness_top(inst):.1f}')
    return fails


def check_onsets():
    print('\n== Onsets: what an onset means in each source')
    for source in ('urmp', 'orchidea', 'goodsounds'):
        per_s = []
        for f, d in recordings(source):
            voiced = (d['f0'] > 0).sum()
            if voiced:
                per_s.append(d['onset'].sum() / (voiced / F.FRAME_HZ))
        print(f'  {source}: {np.median(per_s):.2f} onsets a voiced second (median); every note marked, slurred or not')


def check_coverage():
    """Each label value by source, in frames: a combination the renderer is sent at inference that training never
    showed is a guess."""
    print('\n== Label coverage: voiced frames by source and value (inference sends source urmp, a known string,'
          ' technique ordinario, mute none, faults attack-pressure and richness-sultasto)')
    cols = ('instrument', 'technique', 'mute', 'fault', 'string')
    count = collections.Counter()
    for source in ('urmp', 'orchidea', 'goodsounds'):
        for f, d in recordings(source):
            lab = labels_of(d); v = int((d['f0'] > 0).sum())
            for c in cols:
                count[(c, source, lab[c])] += v
            count[('instrument+fault', source, lab['instrument'] + '/' + lab['fault'])] += v
    for c in cols + ('instrument+fault',):
        vals = sorted({k[2] for k in count if k[0] == c})
        print(f'  {c}:')
        for v in vals:
            print(f'    {v:28}' + ''.join(f'{s}={count[(c, s, v)] / F.FRAME_HZ / 60:7.1f} min  ' for s in ('urmp', 'orchidea', 'goodsounds')))
    # what the player sends, with its source, has to have been trained on (a known string with source urmp wasn't)
    sent = R.labels_for('violin')
    lab = {name: vocab[int(i)] for name, vocab, i in zip(cols + ('source',), (F.INSTRUMENTS, F.TECHNIQUES, F.MUTES,
                                                                              F.FAULTS, F.STRINGS, F.SOURCES), sent)}
    fails = [f'coverage: inference sends {c} {lab[c]} with source {lab["source"]}, never trained on'
             for c in cols if count[(c, lab['source'], lab[c])] == 0]
    return fails


def check_goodsounds_unbuilt():
    print('\n== Good-sounds violin and cello rows not built, by reason')
    root = GS
    packs = json.load(open(root / 'packs.json'))
    packs = {x['id']: x['name'] for x in (packs if isinstance(packs, list) else packs.values())}
    why = collections.Counter()
    for r in gs_rows().values():
        if r['instrument'] not in ('violin', 'cello'):
            continue
        name = packs.get(r['pack_id'])
        if not name: why['no pack'] += 1
        elif 'scales' in name: why['in a scales pack (no note-by-note annotation)'] += 1
        elif F.goodsounds_fault(r['klass']) is None: why[f'class too coarse to say what\'s wrong ({r["klass"]})'] += 1
        elif not (DATA / 'goodsounds' / f"gs{r['id']}-{r['pack_filename'].replace('.wav', '.npz')}").exists():
            why['dropped (its label doesn\'t fit its audio) or no neumann file'] += 1
        elif not r['note']: why['no note'] += 1
        elif not (root / 'sound_files' / name / 'neumann' / r['pack_filename']).exists(): why[f'no neumann file ({name})'] += 1
        else: why['built'] += 1
    for k, n in why.most_common():
        print(f'  {n:5}  {k}')


def check_strings4():
    """The instrument as four strings: every recording has its curves; no string sounds below its open pitch; one
    string bowed at a time (these recordings are single lines); and how much rings."""
    print('\n== Four strings: per source, share of sounding frames bowed on each string (low to high), ringing, and faults')
    fails = []
    for source in ('urmp', 'orchidea', 'goodsounds', 'bach'):
        bowed, ring, n, below, many, missing, frm = np.zeros(4), np.zeros(4), 0, 0, 0, 0, collections.Counter()
        for f, d in recordings(source):
            if 'pitch4' not in d:
                missing += 1; continue
            inst = labels_of(d)['instrument']
            frm[str(d['strings_from'])] += 1
            b, r, p = d['bowed4'], d['ring4'], d['pitch4']
            n += int(b.any(0).sum()); bowed += b.sum(1); ring += r.sum(1)
            # a single line bows one string at a time; Bach's chords two, three only rolling over
            many += int((b.sum(0) > (1 if source != 'bach' else 3)).sum())
            for s in range(4):
                on = p[s] > 0
                if on.any() and labels_of(d)['technique'] != 'harmonic':
                    low = 440 * 2 ** ((OPEN[inst][s] - 0.5 - 69) / 12)
                    below += int((p[s][on] < low).sum())
        if missing:
            fails.append(f'strings4: {missing} {source} recordings without four-string curves')
        if below:
            fails.append(f'strings4: {below} {source} frames sounding below their string')
        if many:
            fails.append(f'strings4: {many} {source} frames with more strings bowed than a bow can hold')
        if n:
            print(f'  {source:10} bowed {np.round(bowed / n, 2).tolist()}  ringing (frames per bowed frame) '
                  f'{np.round(ring / n, 2).tolist()}  strings from {dict(frm)}  below open {below}')
    return fails


CHECKS = (check_strings, check_strings4, check_pitch, check_goodsounds_faults, check_goodsounds_columns, check_fault_extent,
          check_loudness, check_onsets, check_coverage, check_goodsounds_unbuilt)


def failures(quiet=False) -> list[str]:
    """Every check run; what fails, one line each (empty: the data is fit to train on)."""
    import contextlib, io
    out = []
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        for check in CHECKS:
            out += check() or []
    return out


if __name__ == '__main__':
    bad = failures()
    print('\n== ' + ('FAILED:\n  ' + '\n  '.join(bad) if bad else 'all checks pass'))
    sys.exit(1 if bad else 0)
