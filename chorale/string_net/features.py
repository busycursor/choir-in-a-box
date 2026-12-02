"""The curves that guide the string renderer, frame by frame at the mel spectrogram's rate, measured from a
recording for training (the same curves a string player's performance gives at render):

- pitch: Hz, 0 where nothing is pitched;
- loudness: dB of the frame's level;
- onset: 1 on a frame where a note (a bow, or a finger in a slur) starts;
- labels, one for the whole recording: instrument, technique, mute, fault, string, and the recording's source (each
  corpus has its own room and microphones, so the renderer can be asked to sound like one of them).
"""
import re

import numpy as np

SR = 44100            # BigVGAN v2's rate, hop and window (its config.json)
HOP = 512
N_FFT = 2048
FRAME_HZ = SR / HOP

INSTRUMENTS = ['violin', 'viola', 'cello', 'bass']
TECHNIQUES = ['ordinario', 'sforzato', 'sul_ponticello', 'sul_tasto', 'tremolo', 'harmonic', 'pizzicato',
              'col_legno', 'off_string', 'other']
MUTES = ['none', 'sordina', 'piombo']
FAULTS = ['none', 'attack', 'attack-pressure', 'attack-rebond', 'timbre', 'timbre-errors', 'richness',
          'richness-bridge', 'richness-sultasto', 'pitch', 'pitch-errors', 'dynamics', 'other']
STRINGS = ['unknown', '0', '1', '2', '3']   # low to high, as string_player numbers them
SOURCES = ['urmp', 'orchidea', 'goodsounds']

SILENT_DB = -60.0     # a frame this far under the recording's loudest is silence (no pitch, no onset)
ONSET_DB = 30.0       # a single note starts where its level first comes within this of its loudest


def loudness(x: np.ndarray) -> np.ndarray:
    """Each frame's level in dB, framed as BigVGAN frames its mel spectrogram (padded, not centred)."""
    pad = (N_FFT - HOP) // 2
    y = np.pad(x, (pad, pad), mode='reflect')
    n = 1 + (len(y) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[::HOP][:n] * np.hanning(N_FFT)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-6)


def pitch(x: np.ndarray, near_hz: float, frames: int, loud: np.ndarray) -> np.ndarray:
    """The pitch of a single held note, tracked within three semitones of the note it's known to be (YIN)."""
    import librosa
    lo, hi = near_hz * 2 ** (-3 / 12), near_hz * 2 ** (3 / 12)
    f = librosa.yin(x, fmin=lo, fmax=hi, sr=SR, frame_length=N_FFT, hop_length=HOP, center=True)
    f = np.interp(np.arange(frames), np.arange(len(f)), f)
    f[loud < loud.max() + SILENT_DB] = 0.0
    return f


def from_track(times: np.ndarray, hz: np.ndarray, frames: int) -> np.ndarray:
    """A pitch track (seconds, Hz; 0 unpitched) at the frame rate."""
    t = (np.arange(frames) + 0.5) / FRAME_HZ
    f = np.interp(t, times, hz, left=0.0, right=0.0)
    near = np.interp(t, times, (hz > 0).astype(float), left=0.0, right=0.0)
    return np.where(near > 0.5, f, 0.0)


def onsets_at(seconds, frames: int) -> np.ndarray:
    out = np.zeros(frames, dtype=np.float32)
    for s in seconds:
        k = int(round(s * FRAME_HZ))
        if 0 <= k < frames:
            out[k] = 1.0
    return out


def single_note_onset(loud: np.ndarray) -> np.ndarray:
    """A recording of one note: it starts where its level first comes near its loudest."""
    k = int(np.argmax(loud >= loud.max() - ONSET_DB))
    out = np.zeros(len(loud), dtype=np.float32)
    out[k] = 1.0
    return out


NOTE = re.compile(r'^([A-G]#?)(-?\d)$')
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_of(name: str) -> int:
    m = NOTE.match(name)
    return 12 * (int(m.group(2)) + 1) + NAMES.index(m.group(1))


def hz_of(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def orchidea_labels(path) -> dict | None:
    """An OrchideaSOL string recording's labels, from its folders and name (e.g. Strings/Violin+sordina/ordinario/
    Vn+S-ord-A4-pp-2c-N.wav: the instrument, its mute, the technique, the note, the dynamic, the string)."""
    from pathlib import Path
    p = Path(path)
    inst_dir, tech = p.parts[-3], p.parts[-2]
    inst = {'Violin': 'violin', 'Viola': 'viola', 'Violoncello': 'cello', 'Contrabass': 'bass'}.get(inst_dir.split('+')[0])
    if inst is None:
        return None
    mute = 'piombo' if 'piombo' in inst_dir else 'sordina' if '+sordina' in inst_dir else 'none'
    technique = ('ordinario' if tech == 'ordinario' else 'sforzato' if tech == 'sforzato'
                 else 'tremolo' if tech == 'tremolo' else 'sul_ponticello' if tech.startswith('sul_ponticello')
                 else 'sul_tasto' if tech.startswith('sul_tasto') else 'harmonic' if 'harmonic' in tech
                 else 'pizzicato' if tech.startswith('pizzicato') else 'col_legno' if tech.startswith('col_legno')
                 else 'off_string' if tech.startswith('behind') else 'other')
    fields = p.stem.split('-')
    note = next((f for f in fields if NOTE.match(f)), None)
    string = next((f for f in fields if re.fullmatch(r'\dc', f)), None)
    # OrchideaSOL counts strings from the top (1c the highest); string_player counts from the bottom
    s = str(4 - int(string[0])) if string and 1 <= int(string[0]) <= 4 else 'unknown'
    return dict(instrument=inst, technique=technique, mute=mute, fault='none', string=s, source='orchidea',
                midi=midi_of(note) if note else None)


def goodsounds_fault(klass: str | None) -> str:
    """A Good-sounds note's label as a fault: its good notes are none; its bad ones by what's bad."""
    if not klass or klass.startswith('good') or klass.startswith('scale-good'):
        return 'none'
    k = klass.replace('scale-', '').replace('bad-', '')
    for f in sorted(FAULTS, key=len, reverse=True):
        if f != 'none' and k.startswith(f):
            return f
    return 'other'


def label_ids(labels: dict) -> np.ndarray:
    return np.array([INSTRUMENTS.index(labels['instrument']), TECHNIQUES.index(labels['technique']),
                     MUTES.index(labels['mute']), FAULTS.index(labels['fault']), STRINGS.index(labels['string']),
                     SOURCES.index(labels['source'])], dtype=np.int64)
