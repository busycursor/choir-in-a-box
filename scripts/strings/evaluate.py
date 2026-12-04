"""Renders and measures a trained string renderer against what it was asked to play: pitch (pYIN on the output
against the guiding pitch: median cents off and the share within 50 cents) and loudness (the output's level against
the asked level, correlated over sounding frames). The ear judges; this says when it's plainly wrong.

    engine/strings/.venv/bin/python scripts/strings/evaluate.py <run> <listen folder> [raw|ema] [quick]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

VOICED = []   # (path, mel): spectrograms made while training was paused, turned to sound once it's going again

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from chorale.string_net import features as F, render as R   # noqa: E402
from chorale import string_player as sp                      # noqa: E402

LOWEST = {'violin': 180.0, 'viola': 120.0, 'cello': 60.0, 'bass': 38.0}


def track(y, fmin):
    """The output's pitch frame by frame (YIN; pYIN is many times slower), unpitched where it's quiet."""
    import librosa
    frame = 4096 if fmin < 60 else 2048
    f = librosa.yin(y, fmin=fmin, fmax=2500, sr=F.SR, frame_length=frame, hop_length=F.HOP)
    loud = F.loudness(y)
    n = min(len(f), len(loud))
    return np.where(loud[:n] > loud.max() - 35, f[:n], 0.0)


def measure(y, f0, loud, fmin):
    heard = track(y, fmin)
    n = min(len(heard), len(f0))
    g, h = f0[:n], heard[:n]
    both = (g > 0) & (h > 0)
    d = 1200 * np.abs(np.log2(h[both] / g[both])) if both.any() else np.array([9999.0])
    out_loud = F.loudness(y)[:n]
    sounding = g > 0
    corr = float(np.corrcoef(out_loud[sounding], loud[:n][sounding])[0, 1]) if sounding.sum() > 10 else float('nan')
    return dict(median_cents=round(float(np.median(d)), 1), within_50=round(float(np.mean(d < 50)), 3),
                pitched=round(float(both.sum() / max(1, sounding.sum())), 3), loudness_corr=round(corr, 3))


def save(path, y):
    sf.write(path, (y / max(np.abs(y).max(), 1e-9) * 0.9).astype(np.float32), F.SR)


class Later:
    """A rendering whose spectrogram is made now and its sound (BigVGAN, on the GPU) when it's measured."""
    def __init__(self, path, mel):
        self.path, self.mel, self.y = path, mel, None

    def sound(self):
        if self.y is None:
            self.y = R.to_sound(self.mel)
            save(self.path, self.y)
        return self.y


def play(run, path, *args, **kw):
    return Later(path, R.play_mel(run, *args, **kw))


def line4(f0, loud, onset, inst, labels):
    """A one-line test (a scale, a swell) as the instrument: each note on the string the fingering search puts it,
    the curves strings4 makes, the loudness and labels as given."""
    from chorale.string_net import strings4 as S4
    starts = list(np.nonzero(onset)[0]) + [len(f0)]
    segs = []
    for a, b in zip(starts, starts[1:]):
        v = np.nonzero(f0[a:b] > 0)[0]
        if len(v):
            segs.append((a, a + v[-1] + 1))
    midis = [sp.in_range(int(round(69 + 12 * np.log2(np.median(f0[a:b]) / 440))), inst) for a, b in segs]
    strings = [x for x, _ in sp.finger(midis, [None] * len(midis), inst, [(b - a) / F.FRAME_HZ for a, b in segs])]
    notes = [S4.Note(a / F.FRAME_HZ, b / F.FRAME_HZ, s, f0[a:b].astype(np.float32), True)
             for (a, b), s in zip(segs, strings)]
    c = S4.curves(notes, inst, len(f0))
    lab = np.asarray(labels)
    c.update(loud=np.asarray(loud, np.float32), labels=lab if lab.ndim == 2 else np.repeat(lab[None], len(f0), 0))
    return c


def play_line(run, path, f0, loud, onset, labels, inst, which):
    """A one-line test through a run: as one line, or (a four-string run) as the instrument."""
    if R.strings_of(run) == 4:
        return Later(path, R.play_curves4_mel(run, line4(f0, loud, onset, inst, labels), inst, which=which))
    return play(run, path, f0, loud, onset, labels, which=which)


def held_out(run, out, which, name, seconds=12.0):
    d = np.load(PROJECT / f'engine/strings/data/urmp/{name}.npz')
    loud = d['loud']
    a = int(np.argmax(loud > loud.max() - 25))
    n = int(seconds * F.FRAME_HZ)
    f0, ld, on = d['f0'][a:a + n], loud[a:a + n], d['onset'][a:a + n]
    lab = d['labels'] if d['labels'].ndim == 1 else d['labels'][a:a + n]   # one set, or one a frame
    if R.strings_of(run) == 4 and 'pitch4' in d:   # the recording's own four-string curves
        cut = lambda k: d[k][..., a:a + n]
        c = dict(pitch=cut('pitch4'), bowed=cut('bowed4'), ring=cut('ring4'), start=cut('start4'), loud=ld,
                 labels=lab if np.asarray(lab).ndim == 2 else np.repeat(np.asarray(lab)[None], len(f0), 0))
        y = Later(out / f'{name}-model.wav', R.play_curves4_mel(run, c, F.INSTRUMENTS[int(np.asarray(lab).reshape(-1, 6)[0, 0])], which=which))
    else:
        y = play(run, out / f'{name}-model.wav', f0, ld, on, lab, which=which)
    Later(out / f'{name}-recording.wav', d['mel'][:, a:a + n].astype(np.float32)).sound()   # CPU only
    inst = F.INSTRUMENTS[int(d['labels'].reshape(-1, 6)[0, 0])]
    return ('measure', y, f0, ld, LOWEST[inst])


def scale(run, out, which, inst):
    """A slow chromatic octave from the instrument's lowest string, one second a note: does it hit its notes?"""
    low = {'violin': 55, 'viola': 48, 'cello': 36, 'bass': 28}[inst]
    n_note = int(F.FRAME_HZ)
    f0 = np.concatenate([np.r_[np.full(n_note - 6, F.hz_of(m)), np.zeros(6)] for m in range(low, low + 13)])
    loud = np.where(f0 > 0, R.level_to_db(np.full(len(f0), 0.55), inst), -90.0).astype(np.float32)
    on = np.zeros(len(f0), dtype=np.float32); on[::n_note] = 1.0
    y = play_line(run, out / f'scale-{inst}.wav', f0.astype(np.float32), loud, on, R.labels_for(inst, source='orchidea'),
                  inst, which)
    return ('measure', y, f0, loud, LOWEST[inst])


def dynamics(run, out, which, inst='violin'):
    """Held notes from pp up to ff and back (expression's levels), two seconds each: does the level follow?"""
    levels = [0.2, 0.33, 0.45, 0.55, 0.7, 0.85, 0.7, 0.55, 0.45, 0.33, 0.2]
    n_note = int(2 * F.FRAME_HZ)
    mid = {'violin': 69, 'viola': 62, 'cello': 50, 'bass': 40}[inst]
    f0 = np.concatenate([np.r_[np.full(n_note - 8, F.hz_of(mid)), np.zeros(8)] for _ in levels]).astype(np.float32)
    lv = np.concatenate([np.r_[np.full(n_note - 8, l), np.full(8, -1.0)] for l in levels])
    loud = np.where(lv >= 0, R.level_to_db(np.clip(lv, 0, 1), inst), -90.0).astype(np.float32)
    on = np.zeros(len(f0), dtype=np.float32); on[::n_note] = 1.0
    y = play_line(run, out / f'dynamics-{inst}.wav', f0, loud, on, R.labels_for(inst, source='urmp'), inst, which)
    return ('measure', y, f0, loud, LOWEST[inst])


def performance(run, out, which, parts, key, name, skill=1.0, source='urmp'):
    inst = parts['strings'][key]['instrument']
    played = sp.perform(parts, key, 0, 1, skill, 0)
    f0, loud, on, labels = R.curves_of_played(played, inst, source=source)
    if R.strings_of(run) == 4:   # the instrument: every note at once
        y = Later(out / f'{name}.wav', R.play_instrument_mel(run, played, inst, which=which))   # source unsaid
    else:
        y = play(run, out / f'{name}.wav', f0, loud, on, labels, which=which)
    return ('measure', y, f0, loud, LOWEST[inst]), y


def let_training_go():
    import os, subprocess
    if not os.path.exists(PROJECT / 'engine/strings/battery-paused'):
        subprocess.run(['pkill', '-CONT', '-f', 'chorale.string_net.train'])


PENDING = []   # measurements put off until the rendering is done


def later(key, fn, *args):
    PENDING.append((key, fn, args))


def main():
    run, folder = sys.argv[1], sys.argv[2]
    which = sys.argv[3] if len(sys.argv) > 3 else 'ema'
    quick = 'quick' in sys.argv[4:]
    out = PROJECT / 'engine/listen' / folder
    out.mkdir(parents=True, exist_ok=True)
    trained = R.instruments_of(run)
    report = dict(run=run, step=R.model(run, which)[3], weights=which)
    if 'violin' in trained:
        report['held-out violin phrase'] = held_out(run, out, which, 'AuSep_1_vn_01_Jupiter')
    if 'cello' in trained:
        report['held-out cello phrase'] = held_out(run, out, which, 'AuSep_2_vc_01_Jupiter')
    for inst in trained:
        report[f'scale {inst}'] = scale(run, out, which, inst)
    report['dynamics violin'] = dynamics(run, out, which)
    ave = json.load(open(PROJECT / 'engine/strings/aveverum-parts.json'))
    mix = []
    for key in ave['strings']:
        if ave['strings'][key]['instrument'] not in trained:
            continue
        m, y = performance(run, out, which, ave, key, 'ave-verum-' + key.lower().replace(' ', '-'))
        report['ave verum ' + key] = m
        mix.append(y)
        if quick:
            break
    let_training_go()   # the GPU's part is done: sound and measures on the CPU, training going again
    mix = [y.sound() for y in mix]
    if len(mix) > 1:
        n = max(len(y) for y in mix)
        save(out / 'ave-verum-strings.wav', sum(np.pad(y / max(np.abs(y).max(), 1e-9), (0, n - len(y))) for y in mix))
    if not quick and 'violin' in trained:
        etude = json.load(open(PROJECT / 'engine/strings/etude-parts.json'))
        for skill in (1.0, 0.3):
            report[f'etude {skill}'] = performance(run, out, which, etude, 'Violino', f'violin-etude-skill-{skill}',
                                                   skill)[0]
    let_training_go()
    for k, v in list(report.items()):
        if isinstance(v, tuple) and v and v[0] == 'measure':
            y = v[1].sound() if isinstance(v[1], Later) else v[1]
            report[k] = measure(y, *v[2:])
    json.dump(report, open(out / 'report.json', 'w'), indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
