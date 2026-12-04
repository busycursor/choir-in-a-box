"""Training data for the string renderer: each recording's mel spectrogram (BigVGAN's) and its guiding curves
(features.py), saved together, one file a recording. Runs in the training environment (engine/strings/.venv):

    engine/strings/.venv/bin/python -m chorale.string_net.build violin
"""
import json
import sys
from pathlib import Path

import numpy as np

from chorale.string_net import features as F

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / 'engine/datasets'
OUT = PROJECT / 'engine/strings/data'
BIGVGAN = PROJECT / 'engine/strings/codecs/bigvgan'
URMP_KIND = {'vn': 'violin', 'va': 'viola', 'vc': 'cello', 'db': 'bass'}


def mel_maker():
    import torch
    sys.path.insert(0, str(BIGVGAN))
    from env import AttrDict
    from meldataset import get_mel_spectrogram
    h = AttrDict(json.load(open(BIGVGAN / 'config.json')))

    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'

    def mel(x: np.ndarray) -> np.ndarray:   # on the GPU
        with torch.inference_mode():
            return get_mel_spectrogram(torch.tensor(x, dtype=torch.float32, device=device)[None], h)[0].cpu().numpy()
    return mel


def load(path) -> np.ndarray:
    import librosa
    import soundfile as sf
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=F.SR) if sr != F.SR else x


def urmp(kinds):
    for f in sorted((DATA / 'urmp').glob('*/AuSep_*.wav')):
        part, kind = f.stem.split('_')[1:3]
        if URMP_KIND.get(kind) not in kinds:
            continue
        piece = '_'.join(f.stem.split('_')[3:])   # AuSep_1_vn_01_Jupiter -> 01_Jupiter
        track = np.loadtxt(f.parent / f'F0s_{part}_{kind}_{piece}.txt')
        notes = np.loadtxt(f.parent / f'Notes_{part}_{kind}_{piece}.txt', ndmin=2)
        labels = dict(instrument=URMP_KIND[kind], technique='ordinario', mute='none', fault='none', string='unknown',
                      source='urmp')
        yield f, labels, ('track', track[:, 0], track[:, 1]), notes[:, 0]


def orchidea(kinds):
    for f in sorted((DATA / 'orchidea/OrchideaSOL2020/Strings').glob('*/*/*.wav')):
        labels = F.orchidea_labels(f)
        if labels is None or labels['instrument'] not in kinds or labels['midi'] is None:
            continue
        yield f, labels, ('near', F.hz_of(labels['midi'])), None


def goodsounds(kinds):
    """Good-sounds' single notes (violin, cello), good and deliberately bad, through its studio microphone: each
    note's pitch, string and label from its sound list; the 222 cello notes played at a marked contact point and bow
    speed carry them. Its improvement recordings (Neumann only) give their good notes and their pitch and timbre
    faults; their attack, richness and dynamics classes are too coarse to say what's wrong, and aren't built. Its
    scales have no note-by-note annotation, and aren't used."""
    root = DATA / 'good-sounds'
    rows = json.load(open(root / 'sounds.json'))
    rows = list(rows.values()) if isinstance(rows, dict) else rows
    packs = json.load(open(root / 'packs.json'))
    packs = {x['id']: x['name'] for x in (packs if isinstance(packs, list) else packs.values())}
    for r in rows:
        name = packs.get(r['pack_id'])
        fault = F.goodsounds_fault(r['klass'])
        if r['instrument'] not in kinds or not name or 'scales' in name or not r['note'] or fault is None:
            continue
        f = root / 'sound_files' / name / 'neumann' / r['pack_filename']
        if not f.exists():
            continue
        midi = F.midi_of(f"{r['note']}{r['octave']}") + 12 * np.log2((r.get('pitch_reference') or 440) / 440)
        string = str(4 - int(r['string'])) if r.get('string') and 1 <= int(r['string']) <= 4 else 'unknown'
        labels = dict(instrument=r['instrument'], technique='ordinario', mute='none', fault=fault, string=string,
                      source='goodsounds', midi=midi, off_on_purpose=fault == 'pitch',
                      contact=F.CONTACT.get(r.get('bridge_position') or '', np.nan),
                      speed=F.SPEED.get(r.get('bow_velocity') or '', np.nan))
        yield f.with_name(f"gs{r['id']}-{f.name}"), labels, ('near', F.hz_of(midi), f), None


def contact_of(labels: dict) -> float:
    """Where the bow touches (share of the string from the bridge): Good-sounds' marked notes, OrchideaSOL's sul
    ponticello and sul tasto; unknown (NaN) otherwise."""
    if not np.isnan(labels.get('contact', np.nan)):
        return float(labels['contact'])
    return {'sul_ponticello': F.CONTACT['ponticello'], 'sul_tasto': F.CONTACT['tasto']}.get(labels['technique'], np.nan)


def finish(labels: dict, f0, loud, onset, mel=None):
    """A recording's frame labels, contact and speed, or None if its label doesn't fit its audio (a note below the
    string it's labelled on, or off its note when it isn't meant to be)."""
    from chorale import string_player as sp
    string_open = None if labels['string'] == 'unknown' or labels['technique'] == 'harmonic' else \
        sp.INSTRUMENTS[labels['instrument']].open[int(labels['string'])]
    pitched = labels['technique'] not in ('harmonic', 'pizzicato', 'col_legno', 'other', 'off_string')
    if labels.get('midi') is not None and not F.note_ok(f0, loud, labels['midi'] if pitched else None, string_open,
                                                         labels.get('off_on_purpose', False)):
        return None
    return F.frame_labels(labels, loud, onset, mel), contact_of(labels), float(labels.get('speed', np.nan))


def build(kinds, sources=('urmp', 'orchidea', 'goodsounds')):
    mel = mel_maker()
    hours, dropped = 0.0, 0
    for gen in [g for name, g in (('urmp', urmp), ('orchidea', orchidea), ('goodsounds', goodsounds)) if name in sources]:
        for f, labels, how, onsets in gen(kinds):
            out = OUT / labels['source'] / (f.stem + '.npz')
            if out.exists():
                continue
            x = load(how[2] if how[0] == 'near' and len(how) > 2 else f)   # Good-sounds: the real file
            m = mel(x)
            frames = m.shape[1]
            loud = F.loudness(x)[:frames]
            loud = np.pad(loud, (0, frames - len(loud)), constant_values=loud.min())
            f0 = F.from_track(how[1], how[2], frames) if how[0] == 'track' else F.pitch(x, how[1], frames, loud)
            on = F.onsets_at(onsets, frames) if onsets is not None else F.single_note_onset(loud)
            done = finish(labels, f0, loud, on, m)
            if done is None:
                dropped += 1
                continue
            lab, contact, speed = done
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, mel=m.astype(np.float16), f0=f0.astype(np.float32), loud=loud.astype(np.float32),
                     onset=on, labels=lab, contact=np.float32(contact), speed=np.float32(speed))
            hours += len(x) / F.SR / 3600
    (OUT / 'loudness_top.json').unlink(missing_ok=True)   # measured again from the data as it now is
    print(f'built {hours:.2f} h, {dropped} recordings dropped (their labels don\'t fit their audio)', flush=True)


def relabel(kinds, sources=('orchidea', 'goodsounds')):
    """The labels of recordings already built, made again from their sources' lists (the spectrograms and curves
    kept): frame labels, contact, speed; a recording whose label doesn't fit its audio removed. A Good-sounds note
    no longer built (its class too coarse) is removed too."""
    kept, removed, changed = 0, 0, 0
    for name, gen in (('orchidea', orchidea), ('goodsounds', goodsounds)):
        if name not in sources:
            continue
        wanted = set()
        for f, labels, how, onsets in gen(kinds):
            out = OUT / labels['source'] / (f.stem + '.npz')
            wanted.add(out.name)
            if not out.exists():
                continue
            d = dict(np.load(out))
            done = finish(labels, d['f0'], d['loud'], d['onset'], d['mel'])
            if done is None:
                out.unlink(); removed += 1
                continue
            lab, contact, speed = done
            if d['labels'].shape != lab.shape or not np.array_equal(d['labels'], lab):
                changed += 1
            d.update(labels=lab, contact=np.float32(contact), speed=np.float32(speed))
            np.savez(out, **d); kept += 1
        for out in (OUT / name).glob('*.npz'):
            inst = F.INSTRUMENTS[int(np.load(out)['labels'].reshape(-1, 6)[0, 0])]
            if inst in kinds and out.name not in wanted:
                out.unlink(); removed += 1
    (OUT / 'loudness_top.json').unlink(missing_ok=True)
    print(f'relabelled {kept} ({changed} changed), removed {removed}', flush=True)


# The instrument as four strings (strings4.py): which string each recorded note was on. URMP's from the fingering
# search over its part (nothing records them; the search's choice, as the player makes it), its starts of unknown
# kind (its notes have no slurs); a single note on its labelled string (the search's where it has none), one new
# stroke from its start until it has died away.
def urmp_notes(onsets, freqs, lengths, f0, kind):
    from chorale import string_player as sp
    from chorale.string_net import strings4 as S4
    midis = [sp.in_range(int(round(69 + 12 * np.log2(h / 440))), kind) for h in freqs]
    strings = [s for s, p in sp.finger(midis, [None] * len(midis), kind, list(lengths))]
    out = []
    # a note ends where the next begins (the annotations overlap by a frame or so; one bow plays one line)
    lengths = [min(d, onsets[k + 1] - t) if k + 1 < len(onsets) else d for k, (t, d) in enumerate(zip(onsets, lengths))]
    for t, h, d, s in zip(onsets, freqs, lengths, strings):
        a, b = int(t * F.FRAME_HZ), max(int(t * F.FRAME_HZ) + 1, int((t + d) * F.FRAME_HZ))
        out.append(S4.Note(float(t), float(t + d), int(s), written(f0[a:b], h), None))
    return out


OFF_NOTE = 1.5   # semitones: a tracked frame further than this from the note's written pitch is the tracker's error
                 # (a wrong octave, a neighbour's transition), not vibrato or the note; it takes the written pitch


def written(track, hz):
    """A note's pitch curve: its tracked pitch, a frame unpitched or off its written pitch by more than OFF_NOTE
    taking the written pitch."""
    track = np.asarray(track, dtype=np.float32)
    if not len(track):
        return np.array([hz], dtype=np.float32)
    off = (track <= 0) | (np.abs(12 * np.log2(np.maximum(track, 1e-3) / hz)) > OFF_NOTE)
    return np.where(off, hz, track).astype(np.float32)


def single_notes(labels, f0, loud, onset, midi=None):
    from chorale import string_player as sp
    from chorale.string_net import strings4 as S4
    kind = labels['instrument']
    on = int(np.argmax(onset)) if onset.any() else 0
    end = len(loud) - int(np.argmax(loud[::-1] > loud.max() - 40))
    track = np.asarray(f0[on:max(end, on + 1)], dtype=np.float32)
    hz = F.hz_of(midi) if midi is not None else float(np.median(track[track > 0])) if (track > 0).any() else 0.0
    if labels['string'] != 'unknown':
        s = int(labels['string'])
    elif hz:
        s = sp.finger([sp.in_range(int(round(69 + 12 * np.log2(hz / 440))), kind)], [None], kind, [len(track) / F.FRAME_HZ])[0][0]
    else:
        return []
    return [S4.Note(on / F.FRAME_HZ, end / F.FRAME_HZ, int(s), written(track, hz), True,
                    plucked=labels.get('technique') == 'pizzicato')]


def strings(kinds, sources=('urmp', 'orchidea', 'goodsounds')):
    """Each built recording's four-string curves (strings4.curves), added beside its other curves: pitch4, bowed4,
    ring4, start4, and where its strings came from (label or search)."""
    from chorale.string_net import strings4 as S4
    done = 0
    written_midi = {}   # each single note's labelled pitch (checked against its audio when it was built)
    for name, gen in (('orchidea', orchidea), ('goodsounds', goodsounds)):
        if name in sources:
            for f, labels, how, onsets in gen(kinds):
                if labels['technique'] not in ('harmonic',):
                    written_midi[f.stem + '.npz'] = labels['midi']
    for source in sources:
        for out in sorted((OUT / source).glob('*.npz')):
            d = dict(np.load(out))
            lab = d['labels'].reshape(-1, 6)[0]
            kind = F.INSTRUMENTS[int(lab[0])]
            if kind not in kinds:
                continue
            T = d['mel'].shape[1]
            if source == 'urmp':
                part, k = out.stem.split('_')[1:3]
                piece = '_'.join(out.stem.split('_')[3:])
                txt = next((DATA / 'urmp').glob(f'*/Notes_{part}_{k}_{piece}.txt'))
                n = np.loadtxt(txt, ndmin=2)
                notes, frm = urmp_notes(n[:, 0], n[:, 1], n[:, 2], d['f0'], kind), 'search'
            else:
                labels = dict(instrument=kind, string=F.STRINGS[int(lab[4])], technique=F.TECHNIQUES[int(lab[1])])
                notes = single_notes(labels, d['f0'], d['loud'], d['onset'], written_midi.get(out.name))
                frm = 'label' if labels['string'] != 'unknown' else 'search'
            c = S4.curves(notes, kind, T)
            d.update(pitch4=c['pitch'], bowed4=c['bowed'], ring4=c['ring'], start4=c['start'], strings_from=np.array(frm))
            np.savez(out, **d); done += 1
    print(f'four-string curves for {done} recordings', flush=True)

if __name__ == '__main__':
    kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['violin']
    relabel(kinds) if 'relabel' in sys.argv[2:] else strings(kinds) if 'strings' in sys.argv[2:] else build(kinds)
