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
SOURCES = ['urmp', 'orchidea', 'goodsounds', 'bach']   # appended: the earlier ones keep their indices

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


def goodsounds_fault(klass: str | None) -> str | None:
    """A Good-sounds note's label as a fault, one name for one fault whichever instrument recorded it (the violin's
    "errors" are the cello's "stability-errors", its "bridge" the cello's "ponticello"). A deliberate crescendo,
    decrescendo, tremolo, uneven loudness or vibrato is none: the loudness and pitch curves carry what it is. None
    for a class too coarse to say what's wrong (the improvement recordings' "bad-attack", "bad-richness",
    "bad-dynamics"): such a note isn't built."""
    if not klass or klass.startswith('good') or klass.startswith('scale-good'):
        return 'none'
    k = klass.replace('scale-', '').replace('bad-', '').replace('-stability', '')
    if k.startswith('dynamics-') or k in ('pitch-vibrato',):
        return 'none'
    named = {'attack-pressure': 'attack-pressure', 'attack-rebond': 'attack-rebond', 'pitch-errors': 'pitch',
             'pitch': 'pitch', 'timbre-errors': 'timbre', 'timbre': 'timbre', 'richness-bridge': 'richness-bridge',
             'richness-ponticello': 'richness-bridge', 'richness-sultasto': 'richness-sultasto'}
    if k in named:
        return named[k]
    if k.startswith('timbre'):   # a scale's timbre fault (staccato and the like)
        return 'timbre'
    return None


ATTACK_FAULTS = ('attack-pressure', 'attack-rebond')   # faults of a stroke's start: labelled over its attack only
ATTACK_DB, ATTACK_MAX_S = 3.0, 0.8   # an attack lasts until the note is within this of its held level, at most this
ATTACK_NOISE = 1.5   # ... and until its spectral flatness is within this factor of its held tone's (a crunch is loud
                     # at once, and noisy: Good-sounds' over-pressed attacks stay noisy a median 360 ms, good notes 58)

# Good-sounds' bow columns (222 cello notes) as numbers: where the bow touches, as a share of the string's length from
# the bridge, and its speed in m/s, each category's middle within the ranges Askenfelt measured violinists play in
# (bow-bridge distance about 1/50 to 1/5 of the string; bow speed about 0.05 to 1 m/s)
CONTACT = {'ponticello': 0.02, 'middle': 0.08, 'tasto': 0.2}
SPEED = {'slow': 0.1, 'medium': 0.3, 'fast': 0.8}


def note_ok(f0: np.ndarray, loud: np.ndarray, want: float | None, string_open: int | None,
            off_on_purpose: bool = False) -> bool:
    """Whether a single note's label fits its audio: its held pitch (voiced frames within 20 dB of its loudest) not
    below the open string it's labelled on, and within 50 cents of its labelled note unless it's out of tune on
    purpose (Good-sounds' pitch faults)."""
    v = (f0 > 0) & (loud > loud.max() - 20)
    if v.sum() < 5:
        return True
    m = float(np.median(69 + 12 * np.log2(f0[v] / 440.0)))
    if string_open is not None and m < string_open - 0.5:
        return False
    return off_on_purpose or want is None or abs(m - want) <= 0.5


def attack_frames(loud: np.ndarray, onset: np.ndarray, mel: np.ndarray | None = None) -> int:
    """Frames from a note's start until its level first comes within ATTACK_DB of its held level (the median of its
    frames within 20 dB of its loudest) and, given its mel spectrogram (log magnitude), its spectral flatness has
    come within ATTACK_NOISE of its held tone's for three frames running; at most ATTACK_MAX_S."""
    on = int(np.argmax(onset)) if onset.any() else 0
    after = loud[on:]
    near = after > after.max() - 20
    held = float(np.median(after[near]))
    reached = np.nonzero(after >= held - ATTACK_DB)[0]
    n = reached[0] if len(reached) else len(after)
    if mel is not None:
        m = np.exp(np.asarray(mel, dtype=np.float32))[:, on:]
        flat = np.exp(np.mean(np.log(m + 1e-9), 0)) / np.mean(m, 0)
        tone = float(np.median(flat[near[:flat.shape[0]]]))
        noisy = next((i for i in range(len(flat)) if flat[i:i + 3].max() < ATTACK_NOISE * tone), len(flat))
        n = max(n, noisy)
    return int(min(n, ATTACK_MAX_S * FRAME_HZ))


def frame_labels(labels: dict, loud: np.ndarray, onset: np.ndarray, mel: np.ndarray | None = None) -> np.ndarray:
    """A recording's labels frame by frame (frames, 6): an attack fault on its attack only, none after (as the player
    sends it: a fault lasts fault_s from the note's start); every other label over the whole recording."""
    out = np.repeat(label_ids(labels)[None], len(loud), axis=0)
    if labels['fault'] in ATTACK_FAULTS:
        on = int(np.argmax(onset)) if onset.any() else 0
        out[:, 3] = FAULTS.index('none')
        out[on:on + max(1, attack_frames(loud, onset, mel)), 3] = FAULTS.index(labels['fault'])
    return out


def label_ids(labels: dict) -> np.ndarray:
    return np.array([INSTRUMENTS.index(labels['instrument']), TECHNIQUES.index(labels['technique']),
                     MUTES.index(labels['mute']), FAULTS.index(labels['fault']), STRINGS.index(labels['string']),
                     SOURCES.index(labels['source'])], dtype=np.int64)
