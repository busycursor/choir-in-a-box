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

    def mel(x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return get_mel_spectrogram(torch.tensor(x, dtype=torch.float32)[None], h)[0].numpy()   # (mels, frames)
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
        yield f, labels, ('near', F.hz_of(labels.pop('midi'))), None


def goodsounds(kinds):
    """Good-sounds' single notes (violin, cello), good and deliberately bad, through its studio microphone: each
    note's pitch, string and label from its sound list. Its scales and practice recordings have no note-by-note
    annotation, and aren't used."""
    root = DATA / 'good-sounds'
    rows = json.load(open(root / 'sounds.json'))
    rows = list(rows.values()) if isinstance(rows, dict) else rows
    packs = json.load(open(root / 'packs.json'))
    packs = {x['id']: x['name'] for x in (packs if isinstance(packs, list) else packs.values())}
    for r in rows:
        name = packs.get(r['pack_id'])
        if r['instrument'] not in kinds or not name or 'scales' in name or 'improvement' in name or not r['note']:
            continue
        f = root / 'sound_files' / name / 'neumann' / r['pack_filename']
        if not f.exists():
            continue
        midi = F.midi_of(f"{r['note']}{r['octave']}")
        string = str(4 - int(r['string'])) if r.get('string') and 1 <= int(r['string']) <= 4 else 'unknown'
        labels = dict(instrument=r['instrument'], technique='ordinario', mute='none', fault=F.goodsounds_fault(r['klass']),
                      string=string, source='goodsounds')
        yield f.with_name(f"gs{r['id']}-{f.name}"), labels, ('near', F.hz_of(midi), f), None


def build(kinds, sources=('urmp', 'orchidea', 'goodsounds')):
    mel = mel_maker()
    hours = 0.0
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
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, mel=m.astype(np.float16), f0=f0.astype(np.float32), loud=loud.astype(np.float32),
                     onset=on, labels=F.label_ids(labels))
            hours += len(x) / F.SR / 3600
    print(f'built {hours:.2f} h', flush=True)


if __name__ == '__main__':
    build(sys.argv[1].split(',') if len(sys.argv) > 1 else ['violin'])
