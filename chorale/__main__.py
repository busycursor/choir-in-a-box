"""Sing a score: a web page with MusicXML on it, a MusicXML file, or a number
from the chorale site, sung by a choir from choirs/, mixed in a venue and
written as an MP3 (finish.py).

Usage:
  python -m chorale <link|number|file.musicxml> [--choir=full|quartet] [--bpm=N] [--lang=de|en|fr|la|...]
                    [--steps=128] [--cfg=3] [--out=engine/renders/<id>] [--literal] [--dry-run] [--guide]
--guide sings every part on a vowel with a simple synthesized voice instead of SoulX: the whole arrangement in
seconds (entries, timing, balance, dynamics, accompaniment), to hear before a long render.
--literal sings the score exactly as written, rather than as a chorale is sung (timing.py).
--stop=<bar>.<beat> brings everyone to a close together there (a canon that would go round forever).
--transpose=N moves the whole piece N semitones (-2: a tone down), for a top no voice can reach.
Mixing: [--venue=small_church|church|large_church|larger_church|theatre] [--audience[=0.35]]
        [--applause=applause|applause_hesitant|applause_finale|none] [--before=5 seconds of the hall before the first note] [--conductor[="his line"]] [--seed=N]
--mix-only remixes an existing render (no singing) with new mixing options.
Accompaniment: [--accompaniment=organ|harpsichord|piano] [--accompaniment-style=written|continuo|doubling|bass] [--accompaniment-db=0 louder or quieter than usual, dB] [--organ-style=baroque|french_romantic]
        [--registration=continuo|continuo_bright|chorale|soft|plenum|reed]  (organ: one registration throughout,
        instead of changing by section)
Strings: a score's string parts (violins, violas, cellos, double bass, by their names) are played as written by
        string players (string_player.py) heard through guide strings (sampled); [--strings=N] players to a part
        (1 with a quartet, 3 with a full choir); [--strings-skill=N] how well they play (default --skill, else 1.0:
        lower drifts and miscounts rests, shifts late, plays out of tune and stays there, squeaks, scratches,
        breaks, near 0 drops the bow), one part by its name: --strings-skill=0.9,Viola=0.2.
        [--strings-renderer=guide|neural|<a plugin's>] heard through sampled strings (the default), the trained string
        renderer (string_net/: needs engine/strings, trained as in the README), or a renderer a plugin in plugins/
        gives (the kinds it doesn't play stay sampled).
Skill: [--choir-skill=1.0] [--accompaniment-skill=1.0] [--skill=N sets both]  (1 the default, 0.6 competent.
        The accompanist: higher ornaments more, lower makes mistakes, very low breaks down and finds its way back.
        The choir: lower goes pitchy, then wrong and hunted-for notes, mispronunciation and missed cues, then losing
        the place, then collapses until one part finds an entrance, and at 0 falls apart for good. All of it
        is sung in (below 0.6 each singer is sung twice: a take, then its pitch curve with the faults);
        an accompaniment chosen with --mix-only reacts to what the choir sang.)
  python -m chorale <page> --all [...]   (every score on a page)
Writes <out>/<part>.wav, mix.wav, parts.json and render.json (what it was sung with).
"""
import json, subprocess, sys
from pathlib import Path

from chorale import choir, pipeline, scores, voices


def score_for(ref: str) -> tuple[str, Path]:
    """A score file, a link to one, or a web page with MusicXML on it (scores.py)."""
    s = scores.resolve(ref)
    return s.id, s.path


def git_hash() -> str:
    r = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=voices.ROOT, capture_output=True, text=True)
    return r.stdout.strip()


def sing(ref: str, opt: dict, dry: bool, flags: frozenset = frozenset()) -> Path:
    id, score = score_for(ref)
    out = Path(opt.get('out') or voices.ROOT / 'engine' / 'renders' / id)
    data = json.loads(score.read_text()) if score.suffix == '.json' else {}
    bpm = choir.tempo(id, float(opt['bpm']) if 'bpm' in opt else None, data.get('bpm'))
    if 'mix-only' in flags and (out / 'parts.json').exists():
        parts = json.loads((out / 'parts.json').read_text())   # the parts it was sung from, whatever options made them
    else:
        parts = pipeline.build_parts(score, out / 'parts.json', bpm=bpm, lang=opt.get('lang'), literal='literal' in flags, stop=opt.get('stop'),
                                     transpose=int(opt['transpose']) if 'transpose' in opt else None)
    bpm = parts['bpm']   # what the parts were built at: --bpm, the table's, else the score's own tempo
    singers = choir.load_choir(opt.get('choir', 'full'))
    sitting_out = []
    cast = choir.cast(singers, parts['parts'], sitting_out, 128 if 'guide' in flags else voices.CEILING)   # the guide voice sings anything; SoulX not above the ceiling
    print(f'{id}  {bpm:g} bpm  {parts["lang"]}')
    for part, singing in cast.items():
        names = {v.dir: v.name for v in singers[part]}
        print(f'  {part:8} ' + ', '.join(f'{names[d]}{f" ({s:+d})" if s else ""}' for d, s in singing))
    for line in sitting_out:
        print(f'  sitting out: {line}')
    if dry:
        return out
    if parts.get('strings'):
        from chorale import strings
        strings.renderer_of(opt.get('strings-renderer', 'guide'))   # one that isn't there stops here, before singing
    if 'mix-only' not in flags:
        opt = {**opt, 'choir-skill': opt.get('choir-skill', opt.get('skill', '1'))}
        if parts['parts']:
            sing_it(out, parts, cast, singers, sitting_out, id, score, bpm, opt, flags)
        else:
            played_only(out, parts, id, score, bpm, opt, flags)
    from chorale.finish import finish
    from chorale import audience, conductor
    live = None if 'audience' not in opt and 'audience' not in flags else float(opt.get('audience', audience.LIVELY))
    line = (opt.get('conductor') or conductor.LINE) if ('conductor' in opt or 'conductor' in flags) else None
    if line is not None and live is None:
        live = audience.LIVELY   # he speaks to an audience
    return finish(out, opt.get('venue', 'large_church' if opt.get('choir', 'full') != 'quartet' else 'church'),
                  live, opt.get('applause', 'applause'), line, int(opt.get('seed', 0)),
                  opt.get('accompaniment'), opt.get('accompaniment-style'), opt.get('registration'),
                  float(opt.get('accompaniment-skill', opt.get('skill', 1.0))), opt.get('organ-style'),
                  int(opt.get('strings', 1 if opt.get('choir', 'full') == 'quartet' else 3)),
                  opt.get('strings-skill', opt.get('skill', '1.0')), opt.get('strings-renderer', 'guide'),
                  float(opt['before']) if 'before' in opt else None, float(opt.get('accompaniment-db', 0)))


def played_only(out, parts, id, score, bpm, opt, flags=frozenset()):
    """A score nobody sings (an instrumental piece): nothing is sung, and the render is its instruments alone (its
    string parts, and an accompaniment if asked), mixed as any render is. What a sung render records is recorded:
    where the score starts in the audio, the ensemble's plan, and what it was made with."""
    from chorale import ensemble
    from chorale.sing_parts import LEAD_IN
    seed = int(opt.get('seed', 0))
    playing = float(opt.get('accompaniment-skill', opt.get('skill', 1.0))) if opt.get('accompaniment') else None
    phrases = [(a + LEAD_IN, b + LEAD_IN) for a, b in parts.get('phrases') or []]
    # players alone fall apart as a choir does: an ensemble as poor as a choir that cannot recover (its weakest
    # string part's skill) falls apart for good partway through, and the accompanist answers that as it would a choir
    from chorale import choir_skill, strings
    import numpy as np
    weakest = min(strings.skills(opt.get('strings-skill', opt.get('skill', '1.0')), list(parts.get('strings', {}))).values(),
                  default=1.0)
    falls = []
    if weakest < choir_skill.UNRECOVERABLE_BELOW and phrases:
        begin, end = phrases[0][0], phrases[-1][1]
        at = begin + (end - begin) * np.random.default_rng(np.random.SeedSequence([seed, 77])).uniform(*choir_skill.FALLS_APART)
        falls = [{'fall': float(at), 'final': True, 'cues': [], 'order': []}]
    together = ensemble.plan(1.0, playing, phrases, [], seed, 60 / parts['bpm'], sung=falls)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'plan.json').write_text(json.dumps(together, indent=1) + '\n')
    (out / 'parts.json').write_text(json.dumps({**parts, 'lead_in': LEAD_IN}, ensure_ascii=False))
    (out / 'render.json').write_text(json.dumps({
        'id': id, 'score': str(score.resolve().relative_to(voices.ROOT.resolve())) if score.resolve().is_relative_to(voices.ROOT.resolve()) else str(score),
        'bpm': bpm, 'lang': parts['lang'], 'choir': 'none', 'voices': {}, 'sitting_out': [], 'shifts': {}, 'git': git_hash(),
        'options': {k: opt[k] for k in ('stop', 'transpose') if k in opt} | ({'literal': True} if 'literal' in flags else {})},
        indent=1) + '\n')


def sing_it(out, parts, cast, singers, sitting_out, id, score, bpm, opt, flags=frozenset()):
    steps = int(opt.get('steps', 128))
    cfg = float(opt['cfg']) if 'cfg' in opt else None
    tries = int(opt['tries']) if 'tries' in opt else None
    choir_skill = float(opt.get('choir-skill', 1.0))
    seed = int(opt.get('seed', 0))
    # who falls apart where, and how the accompanist (if any) reacts: made now, as the choir sings its part of it
    from chorale import ensemble
    from chorale.sing_parts import LEAD_IN
    playing = float(opt.get('accompaniment-skill', opt.get('skill', 1.0))) if opt.get('accompaniment') else None
    together = ensemble.plan(choir_skill, playing, [(a + LEAD_IN, b + LEAD_IN) for a, b in parts.get('phrases') or []],
                             list(cast), seed, 60 / parts['bpm'])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'plan.json').write_text(json.dumps(together, indent=1) + '\n')
    if 'guide' in flags:   # the guide choir: every part on a vowel, in seconds, to hear the arrangement first
        from chorale import guide
        sung = {**json.loads((out / 'parts.json').read_text()), 'lead_in': LEAD_IN}   # where the score starts, as a sung render records it
        (out / 'parts.json').write_text(json.dumps(sung, ensure_ascii=False))
        guide.write(out, sung, cast)
    else:
        pipeline.sing(out / 'parts.json', out, cast, steps=steps, cfg=cfg, skill=choir_skill, seed=seed, plan=out / 'plan.json', tries=tries)
    (out / 'render.json').write_text(json.dumps({
        'id': id, 'score': str(score.resolve().relative_to(voices.ROOT.resolve())) if score.resolve().is_relative_to(voices.ROOT.resolve()) else str(score), 'bpm': bpm, 'lang': parts['lang'], 'steps': steps, 'cfg': cfg,
        'choir': opt.get('choir', 'full'), 'voices': {p: [v.name for v in singers[p] if v.dir in dict(c)] for p, c in cast.items()},
        'sitting_out': sitting_out,
        'shifts': {p: [s for _, s in c] for p, c in cast.items()}, 'git': git_hash(),
        **({'guide': True} if 'guide' in flags else {}),
        'options': {k: opt[k] for k in ('stop', 'transpose') if k in opt} | ({'literal': True} if 'literal' in flags else {})
                   | ({'choir-skill': choir_skill, 'seed': int(opt.get('seed', 0))} if choir_skill < 1 else {})},
        indent=1) + '\n')


def main(argv: list[str]) -> None:
    args = [a for a in argv if not a.startswith('--')]
    opt = dict(a[2:].split('=', 1) for a in argv if a.startswith('--') and '=' in a)
    flags = {a[2:] for a in argv if a.startswith('--') and '=' not in a}
    if 'all' in flags:   # every score on a page
        for s in scores.find(args[0]):
            try:
                print(sing(str(s.path), opt, 'dry-run' in flags, frozenset(flags)), flush=True)
            except (voices.RangeError, KeyError, ValueError) as e:
                print(f'{s.id}: skipped: {e}', flush=True)
        return
    if not args:
        raise SystemExit(__doc__)
    print(sing(args[0], opt, 'dry-run' in flags, frozenset(flags)))


if __name__ == '__main__':
    main(sys.argv[1:])
