"""The short trial's checks: does a four-string run follow each of its inputs the way its training data does?

Each check measures its signature on the training data first (never assumed: energy over 4 kHz turned out not to
separate a bow near the bridge), then flips that one input on a passage, everything else held (the same seed), and
asks the render to move the same measure the same way, by at least half as much. Prints each check and writes
<run>/trial.json; exits non-zero if any fails.

    engine/soulx/.venv/bin/python scripts/strings/trial.py <run>
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from chorale.string_net import features as F, render as R, strings4 as S4   # noqa: E402

DATA = PROJECT / 'engine/strings/data'
SEED = 3
HALF = 0.5                 # a render must move a measure by at least this share of the data's own difference
LOUD_SAME_DB = 2.0         # a fault or technique label may not move the loudness more than this
CENTRES = None


def centres():
    global CENTRES
    if CENTRES is None:
        from chorale.string_net.model import mel_basis
        CENTRES = np.fft.rfftfreq(F.N_FFT, 1 / F.SR)[mel_basis().numpy().argmax(0)]
    return CENTRES


# measures of a stretch of mel spectrogram (log magnitude, (mels, frames)), each one number
def flatness(m):
    p = np.exp(m)
    return float(np.mean(np.exp(np.mean(np.log(p + 1e-9), 0)) / np.mean(p, 0)))


def centroid(m):
    p = np.exp(m)
    return float(np.mean((p * centres()[:, None]).sum(0) / p.sum(0)))


def top_end(m):
    p = np.exp(2 * m).sum(1)
    c = centres()
    return float(10 * np.log10(p[c > 4000].sum() / p[(c > 200) & (c < 2000)].sum()))


def loudness(m):
    return float(10 * np.log10(np.exp(2 * m).sum(0).mean() + 1e-12))


MEASURES = {'flatness': flatness, 'centroid': centroid, 'top_end': top_end, 'loudness': loudness}


def sounding(d):
    """A single note's frames from its start until it has died 30 dB under its loudest."""
    on = int(np.argmax(d['onset'])) if d['onset'].any() else 0
    loud = d['loud']
    end = len(loud) - int(np.argmax(loud[::-1] > loud.max() - 30))
    return on, max(on + 10, end)


def notes_of(source, inst, **want):
    """Training single notes of an instrument whose first-frame labels (and fault, any frame's) match want."""
    out = []
    for f in sorted((DATA / source).glob('*.npz')):
        d = np.load(f)
        lab = d['labels'].reshape(-1, 6)
        row = dict(instrument=F.INSTRUMENTS[lab[0, 0]], technique=F.TECHNIQUES[lab[0, 1]], mute=F.MUTES[lab[0, 2]],
                   fault=next((F.FAULTS[x] for x in lab[:, 3] if x), 'none'), string=F.STRINGS[lab[0, 4]])
        if row['instrument'] == inst and all(row[k] == v for k, v in want.items()):
            out.append((f, d))
    return out


CLEAR = 0.5                # a class's data separates from clean notes by at least this effect size to be checked


def signature(cls_notes, clean_notes, frames=None, measures=('flatness', 'centroid', 'top_end')):
    """For each measure of the tone (not loudness: the model is told the loudness, a label can't be asked to move
    it), the median over a class's notes against the median over clean notes (the class's difference), and the
    effect size; the measure that separates them most. Undefined values (a silent stretch) are skipped."""
    def vals(notes):
        out = {k: [] for k in MEASURES}
        for _, d in notes:
            a, b = sounding(d)
            if frames:
                b = min(b, a + frames)
            m = d['mel'][:, a:b].astype(np.float32)
            for k, fn in MEASURES.items():
                out[k].append(fn(m))
        return out
    c, n = vals(cls_notes), vals(clean_notes)
    best = None
    for k in measures:
        ck, nk = np.array(c[k]), np.array(n[k])
        ck, nk = ck[np.isfinite(ck)], nk[np.isfinite(nk)]
        if len(ck) < 5 or len(nk) < 5:
            continue
        diff = float(np.median(ck) - np.median(nk))
        sd = float(np.sqrt((np.var(ck) + np.var(nk)) / 2)) or 1.0
        if best is None or abs(diff / sd) > abs(best[2]):
            best = (k, diff, diff / sd)
    if best is None:
        return dict(measure=None, data_difference=float('nan'), effect=0.0)
    return dict(measure=best[0], data_difference=round(best[1], 4), effect=round(best[2], 2))


def curves_of(d):
    T = d['mel'].shape[1]
    lab = d['labels'] if d['labels'].ndim == 2 else np.repeat(d['labels'][None], T, 0)
    lab = lab.copy(); lab[:, 4] = -1; lab[:, 5] = -1   # as the player sends them: no string label, no source
    return dict(f0=d['f0'].copy(), onset=d['onset'].copy(), pitch=d['pitch4'].copy(), bowed=d['bowed4'].copy(), ring=d['ring4'].copy(), start=d['start4'].copy(),
                loud=d['loud'].copy(), down=d['down'].copy() if 'down' in d else np.zeros(T, np.int8),
                bow_pos=d['bow_pos'].copy() if 'bow_pos' in d else np.full(T, np.nan, np.float32),
                contact=np.full(T, float(d.get('contact', np.nan)), np.float32),
                speed=np.full(T, float(d.get('speed', np.nan)), np.float32), labels=lab.copy())


def cut(c, a, b):
    return {k: (v[..., a:b] if k != 'labels' else v[a:b]) for k, v in c.items()}


WHICH = 'net'   # the trained weights, not the average (at a few thousand steps it still holds the start's)


def render(run, c, inst):
    if R.strings_of(run) == 1:   # a one-line run (the baseline): the recording's own line
        return R.play_mel(run, c['f0'], c['loud'], c['onset'], c['labels'], seed=SEED, which=WHICH)
    return R.play_curves4_mel(run, c, inst, seed=SEED, which=WHICH)


def heard_db(mel):
    """The loudness as the guide measures it (features.loudness on the sound, BigVGAN on the GPU), the median over
    the frames within 30 dB of the loudest."""
    l = F.loudness(R.to_sound(mel))
    return float(np.median(l[l > l.max() - 30]))


LEGACY = {('violin', 'timbre'): 'timbre-errors', ('violin', 'pitch'): 'pitch-errors', ('cello', 'richness-bridge'): 'richness'}
# what the one-line run long-1 learnt these faults as (Good-sounds' names before they were unified)


def as_trained(run, inst, col, value):
    """The label value a run learnt this class as (a one-line run: its own, older fault names)."""
    if col == 3 and R.strings_of(run) == 1:
        name = LEGACY.get((inst, F.FAULTS[value]))
        return F.FAULTS.index(name) if name else value
    return value


def own_curves_check(run, name, inst, col, value, clean_value, data_cls, data_clean, frames=None):
    """The fairer form: each of the class's own notes rendered from its own curves, with its label and with the
    clean label instead: with the label, the measure the data says separates the class must come closer to the
    note's own recording (the median over the notes) and move the way the data says. These are training notes."""
    if len(data_cls) < 5 or len(data_clean) < 5:
        return dict(check=name + ' (own curves)', result='no data', passed=None)
    sig = signature(data_cls, data_clean, frames)
    if abs(sig['effect']) < CLEAR:
        return dict(check=name + ' (own curves)', **sig, result='the data shows no clear signature', passed=None)
    fn = MEASURES[sig['measure']]
    better, moved = [], []
    for f, d in data_cls[:6]:
        a, b = sounding(d)
        b = min(b, a + (frames or 200))
        lo = max(0, a - 5)
        c = cut(curves_of(d), lo, b)
        c['labels'][:, col] = np.where(c['labels'][:, col] == value, as_trained(run, inst, col, value), c['labels'][:, col])
        rec = fn(d['mel'][:, lo + 5:b].astype(np.float32))
        with_label = fn(render(run, c, inst)[:, 5:])
        c2 = {k: x.copy() for k, x in c.items()}
        c2['labels'][:, col] = clean_value
        without = fn(render(run, c2, inst)[:, 5:])
        better.append(abs(without - rec) - abs(with_label - rec))
        moved.append(with_label - without)
    ok = float(np.median(better)) > 0 and np.sign(np.median(moved)) == np.sign(sig['data_difference'])
    return dict(check=name + ' (own curves)', **sig, closer_to_recording=round(float(np.median(better)), 4),
                moved=round(float(np.median(moved)), 4), training_notes=True, passed=bool(ok))


def label_check(run, name, inst, col, value, data_cls, data_clean, frames=None, loud_same=True, others=()):
    """A label (technique, mute or fault) set on clean notes against left as it was: the measure the data says
    separates that class moves the same way, by at least HALF of the data's difference, and further than a control
    label does (the same column set to another value whose data barely moves that measure: any unfamiliar label
    can change the sound, the right one has to change it the right way); the loudness, as the guide measures it,
    unchanged for a fault or technique."""
    if len(data_cls) < 5 or len(data_clean) < 5:
        return dict(check=name, result='no data', passed=None)
    sig = signature(data_cls, data_clean, frames)
    if abs(sig['effect']) < CLEAR:
        return dict(check=name, **sig, result='the data shows no clear signature', passed=None)
    fn = MEASURES[sig['measure']]
    control = None   # the other value whose data moves this measure least
    for v, notes in others:
        if len(notes) >= 5:
            e = abs(signature(notes, data_clean, frames, measures=(sig['measure'],))['effect'])
            if control is None or e < control[1]:
                control = (v, e)
    diffs, ctrl, louds = [], [], []
    for f, d in data_clean[:6]:
        a, b = sounding(d)
        b = min(b, a + (frames or 200))
        c = cut(curves_of(d), max(0, a - 5), b)
        base = render(run, c, inst)
        def with_value(v):
            c2 = {k: x.copy() for k, x in c.items()}
            c2['labels'][:, col] = v
            return render(run, c2, inst)
        flip = with_value(as_trained(run, inst, col, value))
        diffs.append(fn(flip[:, 5:]) - fn(base[:, 5:]))
        if control is not None:
            ctrl.append(fn(with_value(control[0])[:, 5:]) - fn(base[:, 5:]))
        if loud_same:
            louds.append(heard_db(flip) - heard_db(base))
    got = float(np.median(diffs))
    sign = np.sign(sig['data_difference'])
    ok = np.sign(got) == sign and abs(got) >= HALF * abs(sig['data_difference'])
    ctrl_got = float(np.median(ctrl)) if ctrl else None
    if ctrl_got is not None:
        ok = ok and sign * got > sign * ctrl_got
    if loud_same:
        ok = ok and abs(float(np.median(louds))) <= LOUD_SAME_DB
    return dict(check=name, **sig, rendered_difference=round(got, 4),
                control=None if control is None else (control[0], round(ctrl_got, 4)),
                loudness_change_db=round(float(np.median(louds)), 2) if louds else None, passed=bool(ok))


def check_new_stroke(run):
    """A slurred note's start made a new stroke: the Bach recordings' new-stroke starts against their finger-change
    starts (the first 50 ms), the render's the same way."""
    starts = {S4.NEW_STROKE: [], S4.FINGER: []}
    held = [f for f in sorted((DATA / 'bach').glob('*.npz'))]
    for f in held[:20]:
        d = np.load(f)
        st = d['start4'].max(0)
        for t in np.nonzero(st)[0][:400]:
            k = int(st[t])
            if k in starts and t + 5 < d['mel'].shape[1]:
                starts[k].append(flatness(d['mel'][:, t:t + 5].astype(np.float32)))
    if min(len(v) for v in starts.values()) < 20:
        return dict(check='new stroke against a slurred start', result='no data', passed=None)
    data_diff = float(np.median(starts[S4.NEW_STROKE]) - np.median(starts[S4.FINGER]))
    effect = data_diff / (float(np.sqrt((np.var(starts[S4.NEW_STROKE]) + np.var(starts[S4.FINGER])) / 2)) or 1.0)
    if abs(effect) < CLEAR:
        return dict(check='new stroke against a slurred start', measure='flatness (first 50 ms)',
                    data_difference=round(data_diff, 4), effect=round(effect, 2),
                    result='the data shows no clear signature', passed=None)
    from chorale.string_net import train as T
    d = np.load(DATA / 'bach' / f'{T.HELD_OUT[1]}.npz')
    c = cut(curves_of(d), 0, 1000)
    st = c['start'].max(0)
    fingers = [t for t in np.nonzero(st == S4.FINGER)[0] if 10 < t < 990][:20]
    base = render(run, c, 'violin')
    c2 = {k: v.copy() for k, v in c.items()}
    for t in fingers:
        s = int(np.argmax(c2['start'][:, t]))
        c2['start'][s, t] = S4.NEW_STROKE
    flip = render(run, c2, 'violin')
    got = float(np.median([flatness(flip[:, t:t + 5]) - flatness(base[:, t:t + 5]) for t in fingers])) if fingers else 0.0
    louds = heard_db(flip) - heard_db(base)
    ok = bool(fingers) and np.sign(got) == np.sign(data_diff) and abs(got) >= HALF * abs(data_diff) and abs(louds) <= LOUD_SAME_DB
    return dict(check='new stroke against a slurred start', measure='flatness (first 50 ms)',
                data_difference=round(data_diff, 4), rendered_difference=round(got, 4),
                loudness_change_db=round(louds, 2), flipped=len(fingers), passed=bool(ok))


def check_string(run, inst='violin'):
    """One pitch on two strings: OrchideaSOL's notes played at the same pitch on a string and the one below, the
    render with the string channel moved down."""
    by = {}
    for f, d in notes_of('orchidea', inst, technique='ordinario', mute='none'):
        if d['labels'].reshape(-1, 6)[0, 4] == 0:
            continue
        note = next((x for x in f.stem.split('-') if F.NOTE.match(x)), None)
        s = int(F.STRINGS[d['labels'].reshape(-1, 6)[0, 4]])
        by.setdefault(note, {}).setdefault(s, []).append(d)
    pairs = [(v[s], v[s - 1]) for v in by.values() for s in v if s - 1 in v]
    if len(pairs) < 5:
        return dict(check='string', result='no data', passed=None)
    diffs = [centroid(lo[0]['mel'][:, slice(*sounding(lo[0]))].astype(np.float32))
             - centroid(hi[0]['mel'][:, slice(*sounding(hi[0]))].astype(np.float32)) for hi, lo in pairs]
    data_diff = float(np.median(diffs))
    got = []
    for hi, lo in pairs[:6]:
        d = hi[0]
        a, b = sounding(d)
        c = cut(curves_of(d), max(0, a - 5), min(b, a + 200))
        s = int(np.argmax(c['bowed'].sum(1)))
        if s == 0:
            continue
        base = render(run, c, inst)
        c2 = {k: v.copy() for k, v in c.items()}
        for k in ('pitch', 'bowed', 'ring', 'start'):
            c2[k][s - 1], c2[k][s] = c[k][s], 0
        flip = render(run, c2, inst)
        got.append(centroid(flip[:, 5:]) - centroid(base[:, 5:]))
    g = float(np.median(got)) if got else 0.0
    ok = bool(got) and np.sign(g) == np.sign(data_diff) and abs(g) >= HALF * abs(data_diff)
    return dict(check='string (the same pitch a string lower)', measure='centroid', data_difference=round(data_diff, 1),
                rendered_difference=round(g, 1), pairs=len(pairs), passed=bool(ok))


def check_string_own_curves(run, inst='violin'):
    """The fairer form of the string check: a note recorded on a string, rendered from its own curves on that
    string and moved up one: on its own string, closer to its recording (the centroid; the median over the notes).
    These are training notes."""
    better = []
    for f, d in notes_of('orchidea', inst, technique='ordinario', mute='none')[:400]:
        if len(better) >= 6:
            break
        s0 = int(F.STRINGS[d['labels'].reshape(-1, 6)[0, 4]]) if d['labels'].reshape(-1, 6)[0, 4] else None
        if s0 is None or s0 >= 3:
            continue
        a, b = sounding(d)
        lo = max(0, a - 5)
        c = cut(curves_of(d), lo, min(b, a + 200))
        if not c['bowed'][s0].any():
            continue
        rec = centroid(d['mel'][:, lo + 5:min(b, a + 200)].astype(np.float32))
        own = centroid(render(run, c, inst)[:, 5:])
        c2 = {k: v.copy() for k, v in c.items()}
        for k in ('pitch', 'bowed', 'ring', 'start'):
            c2[k][s0 + 1], c2[k][s0] = c[k][s0], 0
        moved = centroid(render(run, c2, inst)[:, 5:])
        better.append(abs(moved - rec) - abs(own - rec))
    if len(better) < 3:
        return dict(check='string (own curves)', result='no data', passed=None)
    return dict(check='string (own curves)', closer_on_its_own_string=round(float(np.median(better)), 1),
                notes=len(better), training_notes=True, passed=bool(np.median(better) > 0))


def check_ringing(run):
    """A string left ringing after its note: louder after the note's end with the ringing on than off (5 dB or
    more), and dying away (quieter 0.3-0.5 s after than 0.1-0.3 s). Not against a level from the data: in the Bach
    recordings a string almost never rings alone (another note starts at once on another string), and the few
    cases found measure the next note's bleed, not a ring."""
    from chorale import string_player as sp
    T = 200
    n = int(0.7 * sp.CURVE_HZ)
    c = S4.of_played([sp.Played(0.1, 0.8, 69, np.zeros(n), np.full(n, 0.55), True, 2, [], 0.0)], 'violin', T)
    on = render(run, c, 'violin')
    c2 = {k: v.copy() for k, v in c.items()}; c2['ring'][:] = 0
    c2['pitch'] = np.where(c2['bowed'] > 0, c2['pitch'], 0)
    c2['loud'] = np.where(c2['bowed'].any(0), c2['loud'], -90.0).astype(np.float32)
    off = render(run, c2, 'violin')
    e = int(0.8 * F.FRAME_HZ)
    early, late = on[:, e + 9:e + 27], on[:, e + 27:e + 44]
    gap = loudness(early) - loudness(off[:, e + 9:e + 27])
    dies = loudness(early) - loudness(late)
    return dict(check='ringing', over_no_ringing_db=round(gap, 1), dies_by_db=round(dies, 1),
                passed=bool(gap >= 5.0 and dies > 0))


def check_double_stop(run):
    """Two strings bowed together, as a performance sends them (of_played: no source): both pitches heard (each at
    least half as strong as alone), and no louder than the two apart can be together (4 dB over the louder). Also
    with the source bach, the only data with double stops: heard there but not without would tie them to it."""
    from chorale.string_net import bach as B
    from chorale import string_player as sp
    import torch
    n = int(0.9 * sp.CURVE_HZ)
    note = lambda midi, string, voice: sp.Played(0.1, 1.0, midi, np.zeros(n), np.full(n, 0.55), True, string, [], 0.0,
                                                 voice=voice)
    T = 140
    out = {}
    for source in (None, 'bach'):
        def one(notes):
            return R.to_sound(render(run, S4.of_played(notes, 'violin', T, source), 'violin'))
        ya, yb, yab = one([note(69, 2, 0)]), one([note(62, 1, 0)]), one([note(69, 2, 0), note(62, 1, 1)])
        def sal(y, hz):
            X = B.spectrum(y)
            return float(B.salience(X, torch.full((X.shape[1],), hz, device=X.device))[20:80].mean())
        both = min(sal(yab, 440.0) / sal(ya, 440.0), sal(yab, 293.66) / sal(yb, 293.66))
        lv = lambda y: 10 * np.log10(np.mean(y[int(0.3 * F.SR):int(0.9 * F.SR)] ** 2) + 1e-12)
        out[source or 'unsaid'] = (round(both, 2), round(lv(yab) - max(lv(ya), lv(yb)), 1))
    both, over = out['unsaid']
    return dict(check='double stop (as a performance sends it)', both_heard=both, louder_than_either_db=over,
                with_source_bach=out['bach'], passed=bool(both >= 0.5 and over <= 4.0))


def check_direction(run):
    """A stroke's direction flipped: the render changes where it was flipped, more than elsewhere."""
    from chorale.string_net import train as T
    d = np.load(DATA / 'bach' / f'{T.HELD_OUT[1]}.npz')
    c = cut(curves_of(d), 0, 800)
    if not c['down'].any():
        return dict(check='bow direction', result='no direction in the held-out passage', passed=None)
    base = render(run, c, 'violin')
    c2 = {k: v.copy() for k, v in c.items()}
    a, b = 300, 400
    c2['down'][a:b] = -c2['down'][a:b]
    flip = render(run, c2, 'violin')
    inside = float(np.abs(flip[:, a:b] - base[:, a:b]).mean())
    outside = float(np.abs(flip[:, 600:] - base[:, 600:]).mean())
    return dict(check='bow direction', change_where_flipped=round(inside, 4), change_elsewhere=round(outside, 4),
                passed=bool(inside > 2 * outside))


def held_out_urmp():
    from chorale.string_net import train as T
    f = next((DATA / 'urmp').glob(f'*{T.HELD_OUT[0]}*vn*.npz'), None) or next((DATA / 'urmp').glob(f'*{T.HELD_OUT[0]}*.npz'))
    d = np.load(f)
    a = int(np.argmax(d['loud'] > d['loud'].max() - 25))
    return d, a, cut(curves_of(d), a, a + int(12 * F.FRAME_HZ))


def check_urmp_brightness(run):
    """The held-out URMP piece from its own curves: its top end within 3 dB of the recording's."""
    d, a, c = held_out_urmp()
    m = render(run, c, F.INSTRUMENTS[c['labels'][0, 0]])
    rec = top_end(d['mel'][:, a:a + int(12 * F.FRAME_HZ)].astype(np.float32))
    got = top_end(m)
    return dict(check='brightness against URMP', recording_db=round(rec, 1), rendered_db=round(got, 1),
                passed=bool(abs(got - rec) <= 3.0))


def check_bach_inputs_dont_brighten(run):
    """Direction, place on the bow and start kinds exist only in the Bach data (lossy, 10-16 kHz): sent as the player
    sends them on the held-out URMP line (every start a new stroke, the bow alternating, frog to tip and back), its top
    end within 3 dB of the same line with them unknown, so they mean the bow, not that source."""
    d, a, c = held_out_urmp()
    inst = F.INSTRUMENTS[c['labels'][0, 0]]
    base = render(run, c, inst)
    c2 = {k: v.copy() for k, v in c.items()}
    c2['start'] = np.where(c2['start'] > 0, S4.NEW_STROKE, 0).astype(c2['start'].dtype)
    sign = -1
    for t in range(c2['start'].shape[1]):
        if c2['start'][:, t].any():
            sign = -sign
        c2['down'][t] = sign if c2['bowed'][:, t].any() else 0
    from chorale.string_net import bach as B
    c2['bow_pos'] = B.bow_pos_of(c2['down'], c2['start'])
    told = render(run, c2, inst)
    diff = top_end(told) - top_end(base)
    return dict(check='direction, place and start kinds as the player sends them: no brighter',
                top_end_change_db=round(diff, 2), passed=bool(abs(diff) <= 3.0))


def check_double_stop_top(run):
    """A double stop's energy above 10 kHz no higher than one note's (3 dB): the Bach data, where double stops are,
    holds nothing above its wall, so those bands are learnt from the others."""
    from chorale import string_player as sp
    n = int(0.9 * sp.CURVE_HZ)
    note = lambda midi, string, voice: sp.Played(0.1, 1.0, midi, np.zeros(n), np.full(n, 0.55), True, string, [], 0.0,
                                                 voice=voice)
    T = 140
    one = render(run, S4.of_played([note(69, 2, 0)], 'violin', T), 'violin')
    two = render(run, S4.of_played([note(69, 2, 0), note(62, 1, 1)], 'violin', T), 'violin')
    hi = lambda m: float(10 * np.log10(np.exp(2 * m[centres() > 10000][:, 10:100]).sum() + 1e-12))
    return dict(check='double stop: nothing extra above 10 kHz', over_one_note_db=round(hi(two) - hi(one), 2),
                passed=bool(hi(two) - hi(one) <= 3.0))


def measure_contact_speed(run):
    """Not a gate: what sending the player's own contact point and bow speed would do (option B, against the player
    sending them unknown, as now): the Chaconne's bars 64-68 and 125-128 performed, rendered both ways; the change in
    top end, flatness and loudness."""
    from chorale import pipeline, string_player as sp
    w = PROJECT / 'engine/scratch/chaconne'
    parts = pipeline.build_parts(w / 'chaconne.musicxml', w / 'parts.json', literal=True)
    played = sp.perform(parts, 'Violin', 0, 1, 1.0, 0)
    out = {}
    for b0, b1 in ((64, 68), (125, 128)):
        q0, q1 = 2 + (b0 - 1) * 3, 2 + b1 * 3
        sel = [p for p in played if q0 <= p.at_q < q1]
        lo = min(p.start for p in sel) - 0.3
        for p in sel:
            p.start -= lo; p.end -= lo
        T = int((max(p.end for p in sel) + 0.5) * F.FRAME_HZ)
        c = S4.of_played(sel, 'violin', T)
        c2 = {k: v.copy() for k, v in c.items()}
        for p in sel:
            a, b = int(p.start * F.FRAME_HZ), min(T, int(p.end * F.FRAME_HZ))
            c2['contact'][a:b], c2['speed'][a:b] = p.contact, p.speed
        m1, m2 = render(run, c, 'violin'), render(run, c2, 'violin')
        out[f'bars {b0}-{b1}'] = dict(top_end_db=round(top_end(m2) - top_end(m1), 2),
                                      flatness=round(flatness(m2) - flatness(m1), 4),
                                      loudness_db=round(heard_db(m2) - heard_db(m1), 2))
    return dict(check='contact and speed sent as the player decides them, against unknown (a measurement)',
                **out, passed=None)


def main(run, labels_only=False):
    results = []
    for inst in ('violin', 'cello'):
        clean = notes_of('orchidea', inst, technique='ordinario', mute='none', fault='none')
        techs = ('sul_ponticello', 'sul_tasto', 'tremolo', 'harmonic', 'col_legno', 'sforzato')
        tech_notes = {t: notes_of('orchidea', inst, technique=t, mute='none') for t in techs}
        for tech in ('sul_ponticello', 'sul_tasto', 'tremolo', 'harmonic'):
            results.append(label_check(run, f'{inst} {tech}', inst, 1, F.TECHNIQUES.index(tech), tech_notes[tech], clean,
                                       others=[(F.TECHNIQUES.index(t), tech_notes[t]) for t in techs if t != tech]))
            results.append(own_curves_check(run, f'{inst} {tech}', inst, 1, F.TECHNIQUES.index(tech),
                                            F.TECHNIQUES.index('ordinario'), tech_notes[tech], clean))
        results.append(label_check(run, f'{inst} sordina', inst, 2, F.MUTES.index('sordina'),
                                   notes_of('orchidea', inst, technique='ordinario', mute='sordina'), clean,
                                   others=[(F.MUTES.index('piombo'),
                                            notes_of('orchidea', inst, technique='ordinario', mute='piombo'))]))
        gs_clean = notes_of('goodsounds', inst, fault='none')
        faults = ('attack-pressure', 'attack-rebond', 'timbre', 'richness-bridge', 'richness-sultasto', 'pitch')
        fault_notes = {x: notes_of('goodsounds', inst, fault=x) for x in faults}
        for fault in faults[:5]:
            frames = 40 if fault.startswith('attack') else None   # an attack fault over its attack
            results.append(label_check(run, f'{inst} {fault}', inst, 3, F.FAULTS.index(fault), fault_notes[fault],
                                       gs_clean, frames, others=[(F.FAULTS.index(x), fault_notes[x]) for x in faults
                                                                 if x != fault]))
            results.append(own_curves_check(run, f'{inst} {fault}', inst, 3, F.FAULTS.index(fault),
                                            F.FAULTS.index('none'), fault_notes[fault], gs_clean, frames))
    if labels_only:
        return finish(run, results)
    pz = [x for x in notes_of('orchidea', 'violin', technique='pizzicato', mute='none') if 'bartok' not in x[0].stem]
    if pz:   # an ordinary pizzicato (not a Bartok snap)
        d = pz[0][1]
        a, b = sounding(d)
        m = render(run, cut(curves_of(d), max(0, a - 5), a + 120), 'violin')
        drop = loudness(m[:, 5:10]) - loudness(m[:, 5 + int(0.5 * F.FRAME_HZ):10 + int(0.5 * F.FRAME_HZ)])
        results.append(dict(check='violin pizzicato: no sustain', drop_at_half_a_second_db=round(drop, 1),
                            passed=bool(drop >= 20)))
    for fn in (check_new_stroke, check_string, check_string_own_curves, check_ringing, check_double_stop, check_double_stop_top,
               check_direction, check_urmp_brightness, check_bach_inputs_dont_brighten, measure_contact_speed):
        results.append(fn(run))
    return finish(run, results)


def finish(run, results):
    def plain(v):   # numpy numbers to Python ones, inside tuples, lists and dicts too
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, dict):
            return {k: plain(x) for k, x in v.items()}
        return v
    results = [plain(r) for r in results]
    for r in results:
        print(('PASS ' if r['passed'] else 'n/a  ' if r['passed'] is None else 'FAIL ') + json.dumps(r), flush=True)
    (R.RUNS / run / f'trial-{WHICH}.json').write_text(json.dumps(results, indent=1))
    failed = [r['check'] for r in results if r['passed'] is False]
    print('\n' + ('FAILED: ' + ', '.join(failed) if failed else 'all checks pass'))
    return 1 if failed else 0


if __name__ == '__main__':
    if any(a.startswith('which=') for a in sys.argv):
        WHICH = next(a.split('=', 1)[1] for a in sys.argv if a.startswith('which='))
    sys.exit(main(sys.argv[1], labels_only='labels' in sys.argv[2:]))
