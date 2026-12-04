"""The Bach Violin Dataset (solo violin Bach, each recording aligned note by note to its MusicXML score) as training
data for the four-string renderer: chords and double stops kept, each note on the string and in the bow stroke the
player would choose for the score (string_player's own fingering search and bowing), its start found again from the
audio and its pitch tracked near where the score puts it.

The score says which pitch to expect at every moment, so no general pitch tracker is needed: a pitch's salience is
how strongly its partials sound in the recording's spectrum (computed on the GPU), and a note's pitch curve is the
pitch within a semitone of the written one whose partials sound strongest, frame by frame.
"""
import numpy as np
import torch

from chorale.string_net import features as F

N_FFT = 4096                 # a finer spectrum than the mel's, at the mel's hop: frames line up with the training data
HARMONICS = 8
CENTS = np.arange(-100, 101, 5)   # a note's pitch searched within a semitone of the written one
START_RADIUS_S = 0.15        # a start found again within this of the dataset's estimate


def _device():
    return 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'


def spectrum(y: np.ndarray) -> torch.Tensor:
    """(bins, frames) magnitude spectrum on the GPU, the mel's hop, centred."""
    x = torch.tensor(np.asarray(y, dtype=np.float32), device=_device())
    return torch.stft(x, N_FFT, hop_length=F.HOP, window=torch.hann_window(N_FFT, device=x.device),
                      center=True, return_complex=True).abs()


def salience(X: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """How strongly pitches f (Hz, (..., frames)) sound: their first HARMONICS partials' magnitudes, each read between
    its two nearest bins, the k-th weighted 1/sqrt(k)."""
    bins, T = X.shape
    k = torch.arange(1, HARMONICS + 1, device=X.device, dtype=torch.float32)
    pos = f[..., None] * k / (F.SR / N_FFT)                     # (..., T, K)
    lo = pos.floor().clamp(0, bins - 2)
    frac = (pos - lo).clamp(0, 1)
    lo = lo.long()
    t = torch.arange(T, device=X.device)
    t = t.view(*([1] * (f.dim() - 1)), T, 1).expand_as(lo)
    mag = X[lo, t] * (1 - frac) + X[lo + 1, t] * frac
    mag = torch.where(pos < bins - 1, mag, torch.zeros_like(mag))
    return (mag / k.sqrt()).sum(-1)


def track(X: torch.Tensor, expected: np.ndarray) -> np.ndarray:
    """A pitch curve (Hz a frame) near the expected one: the pitch within a semitone of it whose partials sound
    strongest; 0 where nothing is expected."""
    e = torch.tensor(np.asarray(expected, dtype=np.float32), device=X.device)
    c = torch.tensor(CENTS, dtype=torch.float32, device=X.device)
    f = e[None, :] * torch.pow(2.0, c[:, None] / 1200)              # (C, T)
    s = salience(X[:, :len(e)], f)
    best = f.gather(0, s.argmax(0, keepdim=True))[0]
    return torch.where(e > 0, best, torch.zeros_like(best)).cpu().numpy()


def refine_start(X: torch.Tensor, prev_hz: float, new_hz: float, guess: int) -> int:
    """Where a note begins: the frame, within START_RADIUS_S of the guess, where its pitch's partials overtake the
    note before's (the nearest such crossing to the guess); the guess if there's none (a repeated pitch)."""
    if not prev_hz or abs(12 * np.log2(new_hz / prev_hz)) < 0.5:
        return guess
    r = int(START_RADIUS_S * F.FRAME_HZ)
    a, b = max(1, guess - r), min(X.shape[1] - 1, guess + r)
    if b - a < 3:
        return guess
    T = X.shape[1]
    f = torch.tensor([[prev_hz] * T, [new_hz] * T], dtype=torch.float32, device=X.device)
    s = salience(X, f)[:, a - 1:b + 1].cpu().numpy()
    d = np.convolve(s[1] - s[0], np.ones(3) / 3, 'same')
    ups = [a - 1 + i for i in range(1, len(d)) if d[i - 1] <= 0 < d[i]]
    return min(ups, key=lambda x: abs(x - guess)) if ups else guess


def top_hz(y: np.ndarray) -> float:
    """The highest frequency a recording holds: a lossy encoder's wall, where its long-term spectrum falls 20 dB or
    more within 300 Hz and stays down to the top (an instrument's own top end falls gradually; the window's leakage
    leaves a floor, not silence, above a wall); the whole band if there's no wall."""
    X = spectrum(y[: F.SR * 120])
    p = (X ** 2).mean(1).cpu().numpy()
    f = np.fft.rfftfreq(N_FFT, 1 / F.SR)
    db = 10 * np.log10(np.convolve(p, np.ones(5) / 5, 'same') + 1e-20)
    step = int(300 / (F.SR / N_FFT))
    for i in range(len(db) - step - 1, int(4000 / (F.SR / N_FFT)), -1):
        if db[i] - db[i + step] >= 20 and db[i + step:].max() < db[i] - 15:
            return float(f[i])
    return float(f[-1])


def layout(notes: list, slurs: list, tpq: int, kind: str = 'violin') -> list:
    """Each score note as the player would play it: notes [(onset, offset, midi)] in ticks, slurs [(start, end)] in
    ticks. One note an onset is the line (the chord's top), fingered by string_player.finger, a chord's top on the
    string its stopping puts it; the line bowed by string_player.bow (a slurred note is a finger change, not a new
    stroke; slurs None: unknown); a chord's lower notes stopped as the player stops them (stop_chord), the one on the
    string next to the top held with it, the others rolled in before the beat. Returns a dict a note: onset, offset,
    midi, top, string, new (True, False, None), rolled, nearest (the rolled string next to the top pair)."""
    from chorale import string_player as sp
    by = {}
    for on, off, m in notes:
        by.setdefault(on, []).append((on, off, m))
    onsets = sorted(by)
    tops = [max(by[o], key=lambda n: n[2]) for o in onsets]
    lower = {o: sorted({n[2] for n in by[o]} - {max(n[2] for n in by[o])}) for o in onsets}
    starts = [o / tpq for o in onsets]
    ends = [max(off, o + 1) / tpq for o, off, _ in tops]
    slur_of = [None] * len(tops) if slurs is None else \
        [next((j for j, (a, b) in enumerate(slurs) if a <= o <= b), None) for o in onsets]
    midis = [sp.in_range(m, kind) for _, _, m in tops]
    chorded = [bool(lower[o]) for o in onsets]
    held_on = [(sp.chord_shape(lower[o] + [m], kind) or {}).get(m) if lower[o] else None for o, m in zip(onsets, midis)]
    strings = [s for s, _ in sp.finger(midis, slur_of, kind, [e - s for s, e in zip(starts, ends)], chorded=chorded,
                                       strings=held_on)]
    new = [None] * len(tops)
    if slurs is not None:
        strokes = sp.bow(starts, ends, [0.6] * len(tops), slur_of, kind, 1.0)
        for st in strokes:
            for k, i in enumerate(st.notes):
                new[i] = k == 0
    out = []
    for i, o in enumerate(onsets):
        out.append(dict(onset=o, offset=tops[i][1], midi=midis[i], top=True, string=strings[i], new=new[i],
                        rolled=False, nearest=False))
        stopped = sp.stop_chord(midis[i], strings[i], lower[o], kind, 1.0) if lower[o] else []
        rolled = [s for _, s, _ in stopped if s != strings[i] - 1]
        for m, s, _ in stopped:
            off = next(n[1] for n in by[o] if n[2] == m) if any(n[2] == m for n in by[o]) else tops[i][1]
            out.append(dict(onset=o, offset=off, midi=m, top=False, string=s,
                            new=True if s in rolled else new[i], rolled=s in rolled,
                            nearest=bool(rolled) and s == max(rolled)))
    return out



def leave_for_rolls(notes: list, rolls: list) -> list:
    """As the player does (string_player.leave_for_rolls): a rolled chord's lower strings are bowed before its beat
    (rolls: when each roll begins), so a note still bowed when a roll begins ends there (its string rings on)."""
    import dataclasses
    rolls = sorted(set(round(r, 6) for r in rolls))
    out = []
    for n in notes:
        r = next((r for r in rolls if n.start < r - 1e-6 < n.end - 1e-6), None)
        if r is not None:
            keep = max(2, int(round(len(n.f0) * (r - n.start) / max(n.end - n.start, 1e-6))))
            n = dataclasses.replace(n, end=r, f0=n.f0[:keep])
        out.append(n)
    return out


MEL_FLOOR = float(np.log(1e-5))   # BigVGAN's mel: the log of the magnitude, clipped at 1e-5
LEVEL_P95 = -32.9                  # URMP's connected playing: each recording's loud passages (95th percentile of
                                   # its frames within 40 dB of its loudest), median over the recordings, measured


def level_match(mel: np.ndarray, loud: np.ndarray, target_p95: float = LEVEL_P95):
    """A recording brought to the level the other connected playing sits at (its mastering gain taken out: the
    Bach recordings sit about 11 dB over URMP's): its loudness and spectrogram moved together by the same gain."""
    near = loud[loud > loud.max() - 40]
    g = float(target_p95 - np.percentile(near, 95))
    return (np.maximum(mel + g * np.log(10) / 20, MEL_FLOOR).astype(mel.dtype), (loud + g).astype(loud.dtype), g)


def match_levels() -> int:
    """level_match on every built Bach movement not yet matched (its gain kept, gain_db)."""
    from chorale.string_net import build as BLD
    done = 0
    for f in sorted((BLD.OUT / 'bach').glob('*.npz')):
        d = dict(np.load(f))
        if 'gain_db' in d:
            continue
        mel, loud, g = level_match(d['mel'].astype(np.float32), d['loud'])
        d.update(mel=mel.astype(np.float16), loud=loud, gain_db=np.float32(g))
        np.savez(f, **d); done += 1
    (BLD.OUT / 'loudness_top.json').unlink(missing_ok=True)
    return done


def bow_pos_of(down: np.ndarray, start4: np.ndarray) -> np.ndarray:
    """Where on the bow each frame is, from the bowing (string_player.bow's direction a frame, and where new strokes
    start): across each stroke from the frog (0) to the tip (1) on a down-bow, back on an up-bow; NaN where no
    stroke is known."""
    from chorale.string_net import strings4 as S4
    T = len(down)
    pos = np.full(T, np.nan, np.float32)
    new = (start4 == S4.NEW_STROKE).any(0)
    t = 0
    while t < T:
        if down[t] == 0:
            t += 1
            continue
        a = t
        t += 1
        while t < T and down[t] == down[a] and not new[t]:
            t += 1
        x = np.linspace(0, 1, t - a, dtype=np.float32) if t - a > 1 else np.zeros(1, np.float32)
        pos[a:t] = x if down[a] > 0 else 1 - x
    return pos


def add_bow_pos() -> int:
    """bow_pos_of on every built Bach movement (its stored direction and starts)."""
    from chorale.string_net import build as BLD
    done = 0
    for f in sorted((BLD.OUT / 'bach').glob('*.npz')):
        d = dict(np.load(f))
        d['bow_pos'] = bow_pos_of(d['down'], d['start4'])
        np.savez(f, **d); done += 1
    return done


EQ_SMOOTH = 9        # mel bands a tone balance is smoothed over (no notches: the room and microphone's broad tilt)
EQ_MAX_DB = 12.0


def long_term(mel: np.ndarray) -> np.ndarray:
    """A recording's long-term tone balance: each band's RMS over its sounding frames (log magnitude, as the mel)."""
    p = np.exp(2 * mel.astype(np.float32))
    loud = p.sum(0)
    on = loud > loud.max() * 1e-3
    return np.log(p[:, on].mean(1) + 1e-12) / 2


def tone_match(mel: np.ndarray, ref: np.ndarray, top: float):
    """A recording's broad tone balance brought to the reference's (the microphone, room and mastering taken out,
    the playing kept): the smoothed difference of long-term balances, its level over 200-2000 Hz left as it was,
    applied below the recording's wall (top Hz) only, at most EQ_MAX_DB either way. Returns the mel and the
    correction in dB a band."""
    from chorale.string_net import train as T
    c = T.mel_centres()
    d = ref - long_term(mel)
    d = np.convolve(np.pad(d, EQ_SMOOTH // 2, mode='edge'), np.ones(EQ_SMOOTH) / EQ_SMOOTH, 'valid')
    d -= d[(c > 200) & (c < 2000)].mean()
    lim = EQ_MAX_DB * np.log(10) / 20
    d = np.clip(d, -lim, lim) * (c < top)
    return np.maximum(mel + d[:, None].astype(mel.dtype), MEL_FLOOR).astype(mel.dtype), d * 20 / np.log(10)


def urmp_balance() -> np.ndarray:
    """The reference: URMP's violin recordings' long-term tone balance, the median over the recordings."""
    from chorale.string_net import build as BLD
    curves = [long_term(np.load(f)['mel']) for f in sorted((BLD.OUT / 'urmp').glob('AuSep_*_vn_*.npz'))]
    return np.median(np.array(curves), 0)


def match_tones() -> int:
    """tone_match on every built Bach movement not yet matched (its correction kept, eq_db)."""
    from chorale.string_net import build as BLD
    ref, done = urmp_balance(), 0
    for f in sorted((BLD.OUT / 'bach').glob('*.npz')):
        d = dict(np.load(f))
        if 'eq_db' in d:
            continue
        mel, eq = tone_match(d['mel'].astype(np.float32), ref, float(d['top_hz']))
        d.update(mel=mel.astype(np.float16), eq_db=eq.astype(np.float32))
        np.savez(f, **d); done += 1
    return done

ROOT_NAME = 'bach-violin'
KEPT = ('emil-telmanyi', 'john-garner', 'ko-donghwi', 'minji-kim', 'misc', 'oliver-colbentson')   # licensed, on disk
ON_PITCH = 0.8               # a movement is kept when this share of its lone notes is heard on its written pitch
TPQ = 24


def _secs(t: str) -> float:
    return sum(float(x) * k for x, k in zip(reversed(t.split(':')), (1, 60, 3600)))


def score_slurs(mxl, onsets_q: list) -> list | None:
    """The movement's slurs over the notes as played (repeats taken as the recording takes them), in quarters:
    each slur read from the written score (a start paired with the next stop of its number, score_parts'
    written_slurs), carried to every note played from a note under it; None if the score as played doesn't match
    the dataset's notes."""
    import zipfile
    import xml.etree.ElementTree as ET
    import music21 as m
    from chorale.written_marks import written_slurs
    with zipfile.ZipFile(mxl) as z:
        inner = ET.fromstring(z.read('META-INF/container.xml')).find('.//{*}rootfile').get('full-path')
        xml = z.read(inner).decode('utf-8')
    s = m.converter.parse(mxl)
    starts = [float(x.getOffsetInHierarchy(s)) for x in s.parts[0].getElementsByClass('Measure')]
    ends = {}
    for i, q, voice, grace, sl in written_slurs(xml)[0]:
        for kind, num in sl:
            ends.setdefault(num, []).append((starts[i] + q, kind == 'start'))
    raw = []
    for e in ends.values():
        open_ = None
        for at, st in sorted(e, key=lambda x: (x[0], x[1])):
            if st:
                open_ = at
            elif open_ is not None and at > open_:
                raw.append((open_, at)); open_ = None
    # the notes as the dataset counts them: a tied note once, no grace notes
    sounding = lambda sc: [x for x in sc.stripTies().recurse().notes if not x.duration.isGrace]
    count = lambda sc: sum(len(x.pitches) for x in sounding(sc))
    played = s
    if count(s) != len(onsets_q):
        played = s.expandRepeats()
        if count(played) != len(onsets_q):
            return None
    out, run, last = [], None, None
    notes = sounding(played)
    for x in sorted(notes, key=lambda n: n.getOffsetInHierarchy(played)):
        o = x
        while o.derivation.origin is not None:
            o = o.derivation.origin
        try:
            ro = float(o.getOffsetInHierarchy(s))
        except Exception:
            ro = float(x.getOffsetInHierarchy(played))
        q = float(x.getOffsetInHierarchy(played))
        span = next((k for k, (a, b) in enumerate(raw) if a - 1e-6 <= ro <= b + 1e-6), None)
        if span is not None and span == last:
            run[1] = q
        else:
            if run:
                out.append(tuple(run))
            run = [q, q] if span is not None else None
        last = span
    if run:
        out.append(tuple(run))
    return [(a, b) for a, b in out if b > a]


def build(only: str | None = None) -> dict:
    """Every kept movement as training data (engine/strings/data/bach/<filename>.npz): its mel, loudness, labels
    (violin, source bach), the instrument's curves (strings4) with each note on the string and in the stroke the
    player would choose, the bow's direction where the score's slurs give it, the recording's top frequency.
    A movement whose lone notes aren't heard on their written pitch often enough (ON_PITCH) is left out. Returns,
    per movement, what was found (on-pitch share, tuning, starts moved, kept)."""
    import csv
    import librosa
    from chorale import string_player as sp
    from chorale.string_net import build as BLD, strings4 as S4
    root = BLD.DATA / ROOT_NAME
    out_dir = BLD.OUT / 'bach'
    out_dir.mkdir(parents=True, exist_ok=True)
    mel_of = BLD.mel_maker()
    report = {}
    for r in csv.DictReader(open(root / 'info.csv')):
        if r['collection'] not in KEPT or (only and only not in r['filename']):
            continue
        audio = root / 'audio' / r['collection'] / r['source_filename']
        al = root / 'alignments' / r['collection'] / f"{r['filename']}.csv"
        nf = root / 'notes' / r['collection'] / f"{r['filename']}.csv"
        if not (audio.exists() and al.exists() and nf.exists()):
            continue
        t0, t1 = _secs(r['start']), _secs(r['end'])
        y, _ = librosa.load(audio, sr=F.SR, mono=True, offset=t0, duration=t1 - t0)
        mel = mel_of(y)
        T = mel.shape[1]
        loud = F.loudness(y)[:T]
        loud = np.pad(loud, (0, T - len(loud)), constant_values=loud.min())
        X = spectrum(y)[:, :T]
        rows = list(csv.DictReader(open(nf)))
        align = list(csv.DictReader(open(al)))
        notes = [(int(x['onset']), int(x['offset']), int(x['pitch'])) for x in rows]
        start_s = {}
        for x, a in zip(notes, align):   # the dataset's start of each onset (its first note's)
            start_s.setdefault(x[0], float(a['start']))
        mxl = root / 'scores' / r['work'].lower() / f"{r['score_filename']}.mxl"
        try:
            spans = score_slurs(mxl, [n[0] / TPQ for n in notes])
        except Exception:
            spans = None
        lay = layout(notes, None if spans is None else [(int(round(a * TPQ)), int(round(b * TPQ))) for a, b in spans],
                     TPQ)
        tops = [x for x in lay if x['top']]
        on_s = sorted(start_s)
        # the tuning: lone notes' tracked pitch against their written pitch, in the middle of each
        lone = [x for x in tops if not any((not z['top']) and z['onset'] == x['onset'] for z in lay)]
        def frames(o):
            return int(start_s[o] * F.FRAME_HZ)
        offs = []
        for k, x in enumerate(lone[:400]):
            nxt = next((o for o in on_s if o > x['onset']), None)
            if nxt is None:
                continue
            a, b = frames(x['onset']), frames(nxt)
            if b - a < 6:
                continue
            m = slice(a + (b - a) // 3, b - (b - a) // 3)
            exp = np.zeros(T); exp[m] = 440 * 2 ** ((x['midi'] - 69) / 12)
            f = track(X, exp)[m]
            if (f > 0).any():
                offs.append(1200 * np.log2(np.median(f[f > 0]) / exp[m][0]))
        tune = float(np.median(offs)) if offs else 0.0
        hz = lambda midi: 440 * 2 ** ((midi - 69 + tune / 100) / 12)
        # starts found again where the pitch steps, for the line's notes
        t_of, moved, prev = {}, [], None
        for x in tops:
            g = frames(x['onset'])
            s = refine_start(X, hz(prev['midi']) if prev else 0.0, hz(x['midi']), g) if prev else g
            moved.append(abs(s - g) / F.FRAME_HZ)
            t_of[x['onset']] = s / F.FRAME_HZ
            prev = x
        q = np.array(sorted(t_of)); tq = np.maximum.accumulate(np.array([t_of[o] for o in q]))
        at = lambda tick: float(np.interp(tick, q, tq, right=tq[-1] + (tick - q[-1]) / TPQ * 0.5))
        # is each lone note heard on its written pitch?
        hits = []
        for x in lone:
            a, b = int(at(x['onset']) * F.FRAME_HZ), int(at(x['offset']) * F.FRAME_HZ)
            if b - a < 6:
                continue
            m = slice(a + (b - a) // 3, b - (b - a) // 3)
            f = torch.tensor([[hz(x['midi'] + d)] * T for d in (-1, 0, 1)], dtype=torch.float32, device=X.device)
            s = salience(X, f)[:, m].mean(1).cpu().numpy()
            hits.append(s[1] >= s.max())
        share = float(np.mean(hits)) if hits else 0.0
        report[r['filename']] = dict(on_pitch=round(share, 3), tuning_cents=round(tune, 1), slurs=spans is not None,
                                     start_moved_median_ms=round(1000 * float(np.median(moved)), 1),
                                     kept=share >= ON_PITCH)
        if share < ON_PITCH:
            continue
        # the instrument: each note on its string, pitch tracked near the written one, timed as played
        s4, down, rolls = [], np.zeros(T, np.int8), []
        strokes_down = {}
        if spans is not None:
            starts = [o / TPQ for o in sorted({x['onset'] for x in tops})]
            # direction per stroke, as string_player.bow decides it
            st = sp.bow(starts, [x['offset'] / TPQ for x in tops], [0.6] * len(tops),
                        [next((j for j, (a, b) in enumerate(spans) if a - 1e-6 <= o <= b + 1e-6), None) for o in starts],
                        'violin', 1.0)
            for stroke in st:
                for i in stroke.notes:
                    strokes_down[tops[i]['onset']] = 1 if stroke.down else -1
        for x in lay:
            a_s, b_s = at(x['onset']), at(x['offset'])
            if x['rolled']:
                roll = min(max(sp.ROLL_SHARE * (b_s - a_s), sp.ROLL_S), sp.ROLL_MAX_S)
                a_s, b_s = a_s - roll, a_s + (sp.ROLL_OVER_S if x['nearest'] else 0.0)
                rolls.append(a_s)
            a, b = max(0, int(a_s * F.FRAME_HZ)), min(T, max(int(a_s * F.FRAME_HZ) + 1, int(b_s * F.FRAME_HZ)))
            if a >= T:
                continue
            exp = np.zeros(T); exp[a:b] = hz(x['midi'])
            f = track(X, exp)[a:b]
            s4.append(S4.Note(a_s, b_s, int(x['string']), f.astype(np.float32), x['new']))
            if x['top'] and x['onset'] in strokes_down:
                down[a:b] = strokes_down[x['onset']]
        c = S4.curves(leave_for_rolls(s4, rolls), 'violin', T)
        top_line = np.zeros(T, np.float32)
        onset = np.zeros(T, np.float32)
        for x in tops:
            a = int(at(x['onset']) * F.FRAME_HZ)
            if a < T and x['new'] is not False:
                onset[a] = 1
        bowed_pitch = np.where(c['bowed'] > 0, c['pitch'], 0)
        top_line = bowed_pitch.max(0)
        labels = np.repeat(F.label_ids(dict(instrument='violin', technique='ordinario', mute='none', fault='none',
                                            string='unknown', source='bach'))[None], T, axis=0)
        mel, loud, gain = level_match(mel, loud)   # its mastering gain taken out
        mel, eq = tone_match(mel, urmp_balance(), top_hz(y))   # and its microphone and room's tone balance
        np.savez(out_dir / f"{r['filename']}.npz", mel=mel.astype(np.float16), f0=top_line.astype(np.float32),
                 loud=loud.astype(np.float32), gain_db=np.float32(gain), eq_db=eq.astype(np.float32), onset=onset, labels=labels, pitch4=c['pitch'], bowed4=c['bowed'],
                 ring4=c['ring'], start4=c['start'], down=down, contact=np.float32(np.nan), speed=np.float32(np.nan),
                 top_hz=np.float32(top_hz(y)), strings_from=np.array('search'), bow_pos=bow_pos_of(down, c['start']))
    return report
