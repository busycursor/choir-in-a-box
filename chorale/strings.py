"""The score's string parts (violins, violas, cellos, double basses: score_parts.py finds them by name), played by
string players with bodies (string_player.py: fingering, bowing, shifts, intonation, vibrato, and the faults a
weaker player makes) and heard through the guide strings: sampled, held, vibrato notes (VSCO-2 CE), bent and shaped
by each player's curves (sampler.play_curves), each part in its place in the room.

players: how many play each part. One to a part takes the solo violin's and solo double bass's recordings; more
take the section recordings (the library has the viola and cello only as sections, so they're used at any size).
"""
import math

from chorale import room

# Where the strings sit, as heard from the nave: in front of the choir, first violins on the left, seconds beside
# them, violas and cellos to the right, the bass behind the cellos; (pan, distance), and dB under the choir each
# part sits (four parts together come to about 6 dB under). Set by ear.
SEATS = {'violin': [room.Seat(-0.6, 0.2), room.Seat(-0.3, 0.2)], 'viola': [room.Seat(0.25, 0.2)],
         'cello': [room.Seat(0.5, 0.22)], 'bass': [room.Seat(0.65, 0.3)]}
UNDER_DB = -12.0
SECTION_DB_PER_DOUBLING = 1.5   # a bigger section is a little louder, not twice as loud


def samples_for(kind: str, players: int) -> str:
    if kind == 'violin':
        return 'violin' if players == 1 else 'violins'
    return {'viola': 'violas', 'cello': 'cellos', 'bass': 'bass'}[kind]


def skills(spec: str | float, keys: list[str]) -> dict[str, float]:
    """Each string part's skill from --strings-skill: a number for every part, and part=number for one part (by
    its name in the score, any case): "0.9,Viola=0.2" is a fine quartet with a weak viola."""
    default, own = 1.0, {}
    for item in str(spec).split(','):
        if '=' in item:
            name, value = item.rsplit('=', 1)
            match = next((k for k in keys if k.lower() == name.strip().lower()), None)
            if match is None:
                raise ValueError(f'--strings-skill: no string part named {name.strip()!r} (the parts are {", ".join(keys)})')
            own[match] = float(value)
        elif item.strip():
            default = float(item)
    return {k: own.get(k, default) for k in keys}


def guide(played: list, samples: str, seed: int) -> 'np.ndarray':
    """A player's performance through the guide strings, each line of a stop on its own, summed."""
    import numpy as np
    from chorale import sampler
    voices = [sampler.play_curves([p for p in played if p.voice == v], samples, seed + 101 * v)
              for v in sorted({p.voice for p in played})]
    n = max(len(y) for y in voices)
    return sum(np.pad(y, ((0, n - len(y)), (0, 0))) for y in voices)


def neural(played: list, kind: str, seed: int) -> 'np.ndarray':
    """A player's performance through the trained string renderer (string_net/), stereo at the mix's rate."""
    import numpy as np
    from scipy.signal import resample_poly
    from chorale import sampler
    from chorale.string_net import features as F, render as R
    if R.strings_of(R.RUN) == 4:   # the instrument: four strings under one bow, every note at once
        y = R.play_instrument(R.RUN, played, kind, seed=seed)
    else:
        voices = []
        for v in sorted({p.voice for p in played}):   # a one-line model: each line of a stop on its own, summed
            f0, loud, onset, labels = R.curves_of_played(played, kind, voice=v)
            voices.append(R.play_sounding(R.RUN, f0, loud, onset, labels, seed=seed + 101 * v))
        n = max(len(y) for y in voices)
        y = sum(np.pad(y, (0, n - len(y))) for y in voices)
    y = resample_poly(y, sampler.SR, F.SR)
    return np.stack([y, y], axis=1)


def made_by(parts: dict, key: str, players: int, seed: int, skill: float, renderer: str) -> str:
    """A name for everything a part's sound comes from: the parts, this part's settings, the player's and the
    renderer's code, and for the neural renderer its trained weights. A part kept under it is only reused when none
    of these has changed."""
    import hashlib
    import json
    from pathlib import Path
    here = Path(__file__).resolve().parent
    h = hashlib.sha1(json.dumps(parts, sort_keys=True).encode())
    h.update(f'{key}|{players}|{seed}|{skill}|{renderer}'.encode())
    code = ['string_player.py', 'strings.py', 'sampler.py', 'string_faults.py', 'expression.py']
    if renderer == 'neural':
        from chorale.string_net import render as R
        code += ['string_net/render.py', 'string_net/model.py', 'string_net/features.py']
        ck = R.RUNS / R.RUN / 'last.pt'
        h.update(f'{R.RUN}|{ck.stat().st_size}|{ck.stat().st_mtime_ns}'.encode() if ck.exists() else b'no-weights')
    for name in code:
        h.update((here / name).read_bytes())
    return h.hexdigest()[:16]


def render(parts: dict, players: int = 1, seed: int = 0, skill: str | float = 1.0, renderer: str = 'guide',
           keep=None) -> list[tuple]:
    """Each string part as an extra for room.mix: (stereo, Seat, dB under the choir), every player of the section
    with a body (string_player.py) at the part's skill (skills()), heard through the guide strings or, with
    renderer='neural', the trained string renderer. With keep (a render folder), each part is saved there as it's
    made and reused by any later render made the same way (made_by), so a remix doesn't play the strings again."""
    import numpy as np
    from pathlib import Path
    from chorale import sampler, string_player
    out, seen = [], {}
    each_skill = skills(skill, list(parts.get('strings', {})))
    for i, (key, part) in enumerate(parts.get('strings', {}).items()):
        kind = part['instrument']
        kept = None
        if keep is not None:
            kept = Path(keep) / 'strings' / f"{key.lower().replace(' ', '-')}-{renderer}-{made_by(parts, key, players, seed, each_skill[key], renderer)}.npy"
        if kept is not None and kept.exists():
            sound = np.load(kept)
        else:
            each = [string_player.perform(parts, key, n, players, each_skill[key], seed) for n in range(players)]
            if renderer == 'neural':
                sounds = [neural(p, kind, seed + 7 * i + n) for n, p in enumerate(each) if p]
            else:
                sounds = [guide(p, samples_for(kind, players), seed + 7 * i + n) for n, p in enumerate(each) if p]
            if not sounds:
                continue
            n = max(len(x) for x in sounds)
            sound = sum(np.pad(x, ((0, n - len(x)), (0, 0))) for x in sounds)
            sound = (sound / max(np.abs(sound).max(), 1e-9) * 0.9).astype(np.float32)
            if kept is not None:
                kept.parent.mkdir(parents=True, exist_ok=True)
                np.save(kept, sound)
        seats = SEATS[kind]
        seat = seats[min(seen.get(kind, 0), len(seats) - 1)]
        seen[kind] = seen.get(kind, 0) + 1
        out.append((sound, seat, UNDER_DB + SECTION_DB_PER_DOUBLING * math.log2(max(1, players))))
    return out
