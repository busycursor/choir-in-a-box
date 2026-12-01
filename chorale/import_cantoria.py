"""Voices from the Cantoría dataset (fetch_cantoria.py): the professional
vocal quartet Cantoría, each singer recorded alone over an organ guide track,
so every track is one voice with nothing else in it. Each singer's prompt is
their opening of Escobar's "Virgen bendita sin par", the slowest, most legato
singing in the set: a prompt's delivery carries into what SoulX sings, and the
quick dance songs (Riu riu chiu) came out choppy.

The dataset has no lyrics or notes, so they are here. The words are the
poem's first three lines (public domain). Each syllable's onset was found by
forcing those words onto the singer's track (torchaudio's MMS aligner) and
is kept below, so building a voice needs no aligner. Notes come from the
dataset's CREPE contour: a syllable's pitch is the rounded pitch it holds,
and a second pitch held PITCH_HOLD or longer within it is a melisma. Spanish
goes through espeak-ng into SoulX's phonemes, as the VocalSet Italian does.

Usage: python -m chorale.import_cantoria [<dataset dir>]
Names: cn-soprano, cn-alto, cn-tenor, cn-bass.
"""
import csv, json, sys
from pathlib import Path

import librosa, numpy as np, pyworld, soundfile as sf

from chorale import prompt, voices
from chorale.fetch_cantoria import OUT as DATASET, SONG
from chorale.import_vocalset import phonemes

ROOT_DIR = 'CantoriaDataset_v1.0.0'
CONFIDENT = 0.5    # CREPE confidence below this is no pitch
PITCH_HOLD = 0.12  # seconds a pitch is held to count as a note of its own
REACH = 2
# Virgen bendita sin par / de quien toda virtud mana / vos sois digna de loar:
# (syllable, onset s) per part; None is a breath, at where the voice stops. (start, end) is the clip.
SYLLABLES = {
    'S': ([('Vir', 3.30), ('gen', 4.06), ('ben', 4.46), ('di', 5.06), ('ta', 5.38), ('sin', 5.96), ('par', 6.30), (None, 7.24),
           ('de', 7.57), ('quien', 7.83), ('to', 8.15), ('da', 8.75), ('vir', 9.09), ('tud', 9.71), ('ma', 10.01), ('na', 10.61),
           (None, 10.97), ('vos', 11.23), ('sois', 11.51), ('dig', 11.85), ('na', 12.19), ('de', 12.83), ('loar', 13.47), (None, 14.62)],
          (3.0, 14.9)),
    'A': ([('Vir', 3.34), ('gen', 3.98), ('ben', 4.40), ('di', 5.06), ('ta', 5.34), ('sin', 5.64), ('par', 6.33), (None, 7.29),
           ('de', 7.61), ('quien', 7.81), ('to', 8.15), ('da', 8.79), ('vir', 9.11), ('tud', 9.69), ('ma', 9.99), ('na', 10.57),
           ('vos', 10.91), ('sois', 11.51), ('dig', 11.87), ('na', 12.21), ('de', 12.84), ('loar', 13.50), (None, 14.79)],
          (3.0, 15.1)),
    'T': ([('Vir', 3.34), ('gen', 4.02), ('ben', 4.40), ('di', 5.04), ('ta', 5.36), ('sin', 5.62), ('par', 6.25), (None, 7.23),
           ('de', 7.59), ('quien', 7.87), ('to', 8.23), ('da', 8.77), ('vir', 9.09), ('tud', 9.71), ('ma', 10.03), ('na', 10.65),
           ('vos', 10.95), ('sois', 11.53), ('dig', 11.89), ('na', 12.52), ('de', 12.86), ('loar', 13.18), (None, 14.70)],
          (3.0, 15.0)),
    'B': ([('Vir', 3.32), ('gen', 4.04), ('ben', 4.44), ('di', 5.08), ('ta', 5.38), ('sin', 5.68), ('par', 6.33), (None, 7.16),
           ('de', 7.61), ('quien', 7.85), ('to', 8.19), ('da', 8.81), ('vir', 9.15), ('tud', 9.69), ('ma', 10.03), ('na', 10.59),
           ('vos', 10.93), ('sois', 11.55), ('dig', 11.91), ('na', 12.26), ('de', 12.92), ('loar', 13.26), (None, 14.84)],
          (3.0, 15.1)),
}
# name, sex, voice type, and a trained ensemble singer's usual range for it (MIDI)
SINGERS = {'S': ('cn-soprano', 'F', 'soprano', 60, 81), 'A': ('cn-alto', 'F', 'alto', 53, 74),
           'T': ('cn-tenor', 'M', 'tenor', 48, 69), 'B': ('cn-bass', 'M', 'bass', 40, 62)}


def contour(text: str) -> tuple[np.ndarray, np.ndarray]:
    """CREPE rows (time, Hz, confidence) -> times and MIDI pitch (nan where there is none)."""
    t, f, c = np.array([[float(x) for x in r] for r in csv.reader(text.splitlines()) if r]).T
    return t, np.where((f > 0) & (c > CONFIDENT), 69 + 12 * np.log2(np.maximum(f, 1e-9) / 440), np.nan)


def held(t: np.ndarray, midi: np.ndarray, a: float, b: float) -> list[tuple[int, float]]:
    """(pitch, start) of each note sung between a and b: runs of one rounded pitch held PITCH_HOLD
    or longer, the same pitch again merged; with none, the stretch's median pitch from a."""
    sel = (t >= a) & (t < b)
    runs = []
    for p, x in zip(np.round(midi[sel]), t[sel]):
        if np.isnan(p): continue
        if runs and runs[-1][0] == p: runs[-1][2] = x
        else: runs.append([p, x, x])
    out = []
    for p, x0, x1 in runs:
        if x1 - x0 >= PITCH_HOLD and (not out or out[-1][0] != p):
            out.append((int(p), x0))
    if out:
        return [(out[0][0], a)] + out[1:]
    sung = midi[sel][~np.isnan(midi[sel])]
    return [(int(np.round(np.median(sung))) if len(sung) else 0, a)]


def notes(syllables: list, clip: tuple[float, float], t: np.ndarray, midi: np.ndarray) -> list[tuple]:
    """(text, phonemes, seconds, midi, type) for prompt.meta: 1 rest, 2 a new syllable, 3 it continues."""
    start, end = clip
    out = [('<SP>', '<SP>', syllables[0][1] - start, 0, 1)]
    for (s, on), (_, nxt) in zip(syllables, syllables[1:]):
        if s is None:
            out.append(('<SP>', '<SP>', nxt - on, 0, 1)); continue
        ph = phonemes(s.lower(), 'es')
        sung = held(t, midi, on, nxt)
        bounds = [x for _, x in sung] + [nxt]
        out += [(s, ph, bounds[k + 1] - bounds[k], p, 2 if k == 0 else 3) for k, (p, _) in enumerate(sung)]
    out.append(('<SP>', '<SP>', end - syllables[-1][1], 0, 1))
    return out


def convert(wav: Path, crepe: Path, part: str, out_dir: Path) -> None:
    syllables, (start, end) = SYLLABLES[part]
    t, midi = contour(crepe.read_text())
    ns = notes(syllables, (start, end), t, midi)
    x, sr = sf.read(wav)
    audio = librosa.resample(x[int(start * sr): int(end * sr)], orig_sr=sr, target_sr=prompt.SR)
    out_dir.mkdir(parents=True, exist_ok=True)
    sf.write(out_dir / 'prompt.wav', audio, prompt.SR)
    a = audio.astype(np.float64)
    f0, ft = pyworld.dio(a, prompt.SR, frame_period=1000 / prompt.FPS)
    f0 = pyworld.stonemask(a, f0, ft, prompt.SR)
    json.dump(prompt.meta(out_dir.name, ns, f0), open(out_dir / 'prompt.json', 'w'), indent=1)


def import_all(dataset: Path = DATASET) -> list[voices.Voice]:
    out = []
    for part, (name, sex, kind, low, high) in SINGERS.items():
        wav = dataset / ROOT_DIR / 'Audio' / f'Cantoria_{SONG}_{part}.wav'
        if not wav.exists():
            print('no audio for', wav.name, file=sys.stderr); continue
        convert(wav, dataset / ROOT_DIR / 'F0_crepe' / f'Cantoria_{SONG}_{part}.csv', part, voices.PROMPTS / name)
        v = voices.Voice(name, 'es', low, high, (low + high) // 2, f'Cantoría {SONG} {kind}', str(voices.PROMPTS / name),
                         sex=sex, type=kind, reach=REACH)
        voices.save(v); out.append(v)
    return out


if __name__ == '__main__':
    for v in import_all(Path(sys.argv[1]) if len(sys.argv) > 1 else DATASET):
        print(f'{v.name:12} {v.type:8} {voices.note_name(v.low)}-{voices.note_name(v.high)}')
