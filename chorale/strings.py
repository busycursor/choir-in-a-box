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
# where each part of a kind sits, the first parts first (a third part of a kind between or beside the others)
SEATS = {'violin': [room.Seat(-0.6, 0.2), room.Seat(-0.3, 0.2), room.Seat(-0.45, 0.24)],
         'viola': [room.Seat(0.25, 0.2), room.Seat(0.1, 0.22), room.Seat(-0.05, 0.24)],
         'cello': [room.Seat(0.5, 0.22), room.Seat(0.38, 0.24), room.Seat(0.62, 0.24)], 'bass': [room.Seat(0.65, 0.3)]}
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
    voices = []
    for v in sorted({p.voice for p in played}):   # each line of a stop played on its own, then summed
        f0, loud, onset, labels = R.curves_of_played(played, kind, voice=v)
        voices.append(R.play_sounding(R.RUN, f0, loud, onset, labels, seed=seed + 101 * v))
    n = max(len(y) for y in voices)
    y = sum(np.pad(y, (0, n - len(y))) for y in voices)
    y = resample_poly(y, sampler.SR, F.SR)
    return np.stack([y, y], axis=1)


BUILT_IN = ('guide', 'neural')


def renderer_of(name: str):
    """The string renderer called `name`: None for the built-in ones (BUILT_IN), else a plugin's (plugins.py). One
    that isn't there stops the run, before anything is sung or played."""
    if name in BUILT_IN:
        return None
    from chorale import plugins
    found = plugins.string_renderers()
    if name not in found:
        raise SystemExit(f'no string renderer called {name} (there are: {", ".join([*BUILT_IN, *sorted(found)])})')
    return found[name]


def players_together(sounds: list, normalise: bool = True) -> 'np.ndarray':
    """A part's players summed into one sound, brought to a part's usual peak unless its renderer's instruments set
    their own level (then kept as they gave it, and brought to the ensemble's level in render)."""
    import numpy as np
    n = max(len(x) for x in sounds)
    sound = sum(np.pad(x, ((0, n - len(x)), (0, 0))) for x in sounds)
    if normalise:
        sound = sound / max(np.abs(sound).max(), 1e-9) * 0.9
    return sound.astype(np.float32)


def _built_in_print(renderer: str, samples: str) -> str:
    """What a built-in renderer's sound depends on besides the notes: its code, and the recordings or the trained
    weights it plays them with."""
    import hashlib
    from pathlib import Path
    from chorale import fingerprint, sampler
    here = Path(__file__).resolve().parent
    out = [fingerprint.functions([guide, neural, players_together])]
    if renderer == 'neural':
        from chorale.string_net import render as R
        out.append(fingerprint.code([here / 'string_net' / f for f in ('render.py', 'model.py', 'features.py')]))
        ck = R.RUNS / R.RUN / 'last.pt'
        out.append(R.RUN + '|' + (hashlib.sha1(ck.read_bytes()).hexdigest() if ck.exists() else 'no-weights'))
    else:
        from chorale import fault_takes
        out.append(fingerprint.code([here / f for f in ('sampler.py', 'string_faults.py', 'fault_takes.py')]))
        out.append(fingerprint.files([sampler.DIR / samples, sampler.GRABS, fault_takes.GS / 'sounds.json',
                                      fault_takes.GS / 'packs.json']))
        out.append(fingerprint.files([fault_takes.BUILT], contents=False))
    return '|'.join(out)


def part_name(renderer: str, each: list, per_player: list[str]) -> str:
    """The name a part's sound is saved under: what its players play (every note, every value) and, for each
    player, what the renderer plays them with (per_player). Nothing else: the score, the skills and the ensemble's
    plan reach the sound only through what is played, and the mix (seats, levels, the hall) comes after."""
    import hashlib
    from chorale import fingerprint
    h = hashlib.sha1(f'{renderer}|{fingerprint.played(each)}'.encode())
    for x in per_player:
        h.update(b'|' + x.encode())
    return h.hexdigest()[:16]


def render(parts: dict, players: int = 1, seed: int = 0, skill: str | float = 1.0, renderer: str = 'guide',
           keep=None, plan: dict | None = None, accompanying: bool = False) -> list[tuple]:
    """Each string part as an extra for room.mix: (stereo, Seat, dB under the choir), every player of the section
    with a body (string_player.py) at the part's skill (skills()), heard through the guide strings, with
    renderer='neural' the trained string renderer, or a plugin's renderer by its name (plugins.py; the kinds it
    doesn't play are heard through the guide strings). With keep (a render folder), each part is saved there as it's
    made and reused by any later render that would make the same sound (part_name), so a remix doesn't play the
    strings again. The parts play as an ensemble: each part's first player hears the parts above it in the score
    beside the beat (string_player.perform's `others`), and with `plan` (ensemble.plan) each player goes through the
    choir's collapses as their skill has them (string_player.through). `accompanying`: the strings are under a choir
    (a plugin's renderer may level its parts differently then)."""
    import numpy as np
    from functools import lru_cache
    from pathlib import Path
    from chorale import string_player
    plugin = renderer_of(renderer)
    on_plugin = lambda kind: plugin is not None and plugin.plays(kind)
    out, seen, levelled = [], {}, []
    each_skill = skills(skill, list(parts.get('strings', {})))
    # what every player plays, worked out first: a part hears the parts above it
    falls = (plan or {}).get('choir') or []
    playing, leaders = {}, []
    for key in parts.get('strings', {}):
        own = on_plugin(parts['strings'][key]['instrument']) and plugin.own_levels
        each = [string_player.perform(parts, key, n, players, each_skill[key], seed, leaders, own)
                for n in range(players)]
        leaders = leaders + [each[0]]
        if falls:
            from chorale import ensemble
            each = [string_player.through(p, falls, each_skill[key], 60 / parts['bpm'], ensemble.CARRIES_ON, f'{key} {n}')
                    for n, p in enumerate(each)]
        playing[key] = each
    where = {}       # which of its kind each part is (0 the first)
    for key, part in parts.get('strings', {}).items():
        if any(playing[key]):
            where[key] = sum(1 for k in where if parts['strings'][k]['instrument'] == part['instrument'])
    jobs = [(key, n, p, parts['strings'][key]['instrument'], where[key] + n)
            for key in where if on_plugin(parts['strings'][key]['instrument']) for n, p in enumerate(playing[key]) if p]
    prints = plugin.prepare(jobs) if jobs else {}
    built_in = lru_cache(maxsize=None)(_built_in_print)
    kept_at = {}
    for i, (key, part) in enumerate(parts.get('strings', {}).items()):
        kind = part['instrument']
        if on_plugin(kind):
            per = [f'{prints[key, n]}|{seed}|{where[key] + n}' for n, p in enumerate(playing[key]) if p]
            name = renderer
        else:
            name = 'neural' if renderer == 'neural' else 'guide'
            samples = samples_for(kind, players)
            per = [f'{built_in(name, samples)}|{samples}|{seed + 7 * i + n}' for n, p in enumerate(playing[key]) if p]
        if keep is not None:
            kept_at[key] = Path(keep) / 'strings' / f"{key.lower().replace(' ', '-')}-{name}-{part_name(name, playing[key], per)}.npy"
    todo = [job for job in jobs if not (job[0] in kept_at and kept_at[job[0]].exists())]
    from_plugin = plugin.render(todo, seed) if todo else {}
    for i, (key, part) in enumerate(parts.get('strings', {}).items()):
        kind = part['instrument']
        kept = kept_at.get(key)
        if kept is not None and kept.exists():
            sound = np.load(kept)
        else:
            each = playing[key]
            if on_plugin(kind):
                # each part of a kind, and each player of a part, on an instrument of their own
                sounds = [from_plugin[key, n] for n, p in enumerate(each) if p]
            elif renderer == 'neural':
                sounds = [neural(p, kind, seed + 7 * i + n) for n, p in enumerate(each) if p]
            else:
                sounds = [guide(p, samples_for(kind, players), seed + 7 * i + n) for n, p in enumerate(each) if p]
            if not sounds:
                continue
            sound = players_together(sounds, normalise=not on_plugin(kind))
            if kept is not None:
                kept.parent.mkdir(parents=True, exist_ok=True)
                np.save(kept, sound)
        seats = SEATS[kind]
        seat = seats[min(seen.get(kind, 0), len(seats) - 1)]
        if len(parts.get('strings', {})) == 1 and not parts.get('parts'):
            seat = room.Seat(0.0, seat.distance)       # one player and nobody singing: in the middle, not at a desk
        seen[kind] = seen.get(kind, 0) + 1
        if on_plugin(kind):
            # the renderer's level on this part, here and not in the part's saved sound, so a change to it remixes
            # the parts already played. (A part of several players is levelled as its first player's instrument.)
            sound = (sound * plugin.gain(kind, seen[kind] - 1, where.get(key, seen[kind] - 1), accompanying)).astype(np.float32)
        out.append((sound, seat, UNDER_DB + SECTION_DB_PER_DOUBLING * math.log2(max(1, players))))
        levelled.append(on_plugin(kind))
    # a renderer's parts are balanced as its instruments and their gains have them: brought up together, the loudest
    # to where a part alone would be, not each to its own peak
    peak = max((float(np.abs(x[0]).max()) for x, own in zip(out, levelled) if own), default=0.0)
    if peak > 0:
        out = [((x[0] * (0.9 / peak)).astype(np.float32), *x[1:]) if own else x for x, own in zip(out, levelled)]
    return out
