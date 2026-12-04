"""The bow's faults as the guide strings play them: real recordings of each fault (Good-sounds' violin and cello
notes played deliberately badly, the ones whose labels the training data's audit kept), a note near the played
note's pitch, shifted to it, so a crunch, a whistle, a bounce, a glassy bridge or an unsteady tone is the real thing
at the right pitch rather than one recording repeated. A viola borrows the violin's, a double bass the cello's.
Without Good-sounds installed: None (the sampler falls back to its bow grabs for a crunch)."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
GS = PROJECT / 'engine/datasets/good-sounds'
BUILT = PROJECT / 'engine/strings/data/goodsounds'
CLASS_OF = {'scratch': 'attack-pressure', 'squeak': 'richness-sultasto', 'bounce': 'attack-rebond',
            'bridge': 'richness-bridge', 'unsteady': 'timbre'}
FAMILY = {'violin': 'violin', 'violins': 'violin', 'viola': 'violin', 'violas': 'violin',
          'cello': 'cello', 'cellos': 'cello', 'bass': 'cello', 'basses': 'cello'}
NEAREST = 3          # a take chosen among this many recordings nearest the note's pitch (seeded), not always one


def available() -> bool:
    return (GS / 'sounds.json').exists() and BUILT.exists()


@lru_cache(maxsize=1)
def _index() -> dict:
    """(family, fault class) -> [(midi, wav path)] for every Good-sounds note the training data kept."""
    from chorale.string_net import features as F
    rows = json.load(open(GS / 'sounds.json'))
    rows = list(rows.values()) if isinstance(rows, dict) else rows
    packs = json.load(open(GS / 'packs.json'))
    packs = {x['id']: x['name'] for x in (packs if isinstance(packs, list) else packs.values())}
    out = {}
    for r in rows:
        name, fault = packs.get(r['pack_id']), F.goodsounds_fault(r['klass'])
        if not name or not fault or fault == 'none' or not r['note']:
            continue
        if not (BUILT / f"gs{r['id']}-{Path(r['pack_filename']).stem}.npz").exists():
            continue   # left out by the audit (its label doesn't fit its audio), or never built
        midi = F.midi_of(f"{r['note']}{r['octave']}") + 12 * np.log2((r.get('pitch_reference') or 440) / 440)
        out.setdefault((r['instrument'], fault), []).append((float(midi), GS / 'sound_files' / name / 'neumann' /
                                                             r['pack_filename']))
    return out


@lru_cache(maxsize=64)
def _load(path: str, sr: int) -> np.ndarray:
    import soundfile as sf
    y, r = sf.read(path, always_2d=True)
    y = y.mean(1)
    return y if r == sr else np.interp(np.arange(int(len(y) * sr / r)) * r / sr, np.arange(len(y)), y)


def take(kind: str, instrument: str, midi: float, seconds: float, rng) -> np.ndarray | None:
    """seconds of a recorded fault of this kind (string_player's event: scratch, squeak, bounce, bridge,
    unsteady), from its note's start, shifted to midi; mono at the sampler's rate."""
    from chorale.sampler import SR
    if not available() or kind not in CLASS_OF or instrument not in FAMILY:
        return None
    pool = _index().get((FAMILY[instrument], CLASS_OF[kind]))
    if not pool:
        return None
    near = sorted(pool, key=lambda x: abs(x[0] - midi))[:NEAREST]
    src_midi, path = near[int(rng.integers(len(near)))]
    y = _load(str(path), SR)
    env = np.abs(y)
    start = int(np.argmax(env > env.max() * 0.03))            # where the note starts sounding
    ratio = 2 ** ((midi - src_midi) / 12)                     # read faster to go up
    n = int(seconds * SR)
    pos = start + np.arange(n) * ratio
    pos = pos[pos < len(y) - 1]
    return np.interp(pos, np.arange(len(y)), y) if len(pos) else None
