"""The string parts as an ensemble: a part's first player hears the others beside the beat, and every player goes
through the ensemble's collapses. With everyone playing well and nothing going wrong, each plays as they would alone."""
from dataclasses import replace

from chorale import string_player
from tests.test_strings import score


def _alone(parts, key, skill=1.0):
    return string_player.perform(parts, key, 0, 1, skill, 0)


def test_fine_players_together_play_exactly_as_each_would_alone(tmp_path):
    parts = score(tmp_path)
    above = [_alone(parts, 'Violino I'), _alone(parts, 'Vilino II')]
    with_them = string_player.perform(parts, 'Viola', 0, 1, 1.0, 0, above)
    assert [(p.start, p.end, p.midi) for p in with_them] == [(p.start, p.end, p.midi) for p in _alone(parts, 'Viola')]


def test_a_player_follows_the_others_when_they_are_audibly_late_together(tmp_path):
    parts = score(tmp_path)
    late = [[replace(p, start=p.start + 0.08, end=p.end + 0.08) for p in _alone(parts, k)]
            for k in ('Violino I', 'Vilino II')]
    alone = _alone(parts, 'Viola')
    following = string_player.perform(parts, 'Viola', 0, 1, 1.0, 0, late)
    moved = [b.start - a.start for a, b in zip(alone, following)]
    assert all(0.04 < m < 0.1 for m in moved)         # with them from the first note
    assert moved[1] < moved[0]                        # and after it part way: they listen, and keep their own pulse too


def test_nobody_follows_a_part_that_is_lost(tmp_path):
    parts = score(tmp_path)
    lost = [[replace(p, start=p.start + 1.0, end=p.end + 1.0) for p in _alone(parts, 'Violino I')]]   # a beat out
    assert [p.start for p in string_player.perform(parts, 'Viola', 0, 1, 1.0, 0, lost)] == \
           [p.start for p in _alone(parts, 'Viola')]


def test_the_middle_of_the_other_parts_is_what_is_heard():
    rows = lambda late: [(t, late) for t in (0.0, 1.0, 2.0)]
    hear = lambda *lates: string_player.heard_late([rows(x) for x in lates], 1.0, 1.0)
    assert hear(0.01, 0.02, -0.01) == 0.0              # together: the beat is the beat
    assert hear(0.08, 0.09, 0.10) == 0.09
    assert hear(0.08, 0.09, 0.0) == 0.08               # one of three on the beat: the middle one is still late
    assert hear(0.0, 0.0, 0.09) == 0.0                 # one of three late: not the ensemble
    assert hear(0.9) == 0.0                            # lost


def test_a_section_follows_its_leader_who_hears_the_ensemble(tmp_path):
    parts = score(tmp_path)
    late = [[replace(p, start=p.start + 0.08, end=p.end + 0.08) for p in _alone(parts, 'Violino I')]]
    lead = string_player.perform(parts, 'Viola', 0, 2, 1.0, 0, late)
    second = string_player.perform(parts, 'Viola', 1, 2, 1.0, 0, late)
    apart = [abs(b.start - a.start) for a, b in zip(lead, second)]
    assert max(apart) < 0.04 and lead[0].start > string_player.perform(parts, 'Viola', 0, 2, 1.0, 0)[0].start


def test_a_fine_player_plays_through_a_collapse_and_a_weak_one_stops_and_comes_back(tmp_path):
    parts = score(tmp_path)
    played = _alone(parts, 'Violino I')
    first, second = played[0], played[1]
    falls = [{'fall': first.start + 0.1, 'cue': second.start + 0.5}]
    assert string_player.through(played, falls, 1.0, 1.0, 0.45) == played
    weak = string_player.through(played, [{'fall': first.start - 3.0, 'cue': second.start - 0.1}], 0.0, 1.0, 0.45)
    assert [p.start for p in weak] == [second.start]          # stopped a beat after the fall, back at the cue
    gone = string_player.through(played, [{'fall': first.start - 3.0, 'final': True, 'cues': []}], 0.2, 1.0, 0.45)
    assert gone == []
    assert string_player.through(played, [], 0.0, 1.0, 0.45) == played


def test_a_player_alone_sits_in_the_middle_and_one_of_several_at_their_desk(tmp_path):
    from chorale import strings
    parts = score(tmp_path)
    assert [x[1].pan for x in strings.render(parts, 1, 0)][0] != 0.0            # a first violin among others: to the left
    alone = dict(parts, strings={'Violino I': parts['strings']['Violino I']}, parts={})
    (only,) = strings.render(alone, 1, 0)
    assert only[1].pan == 0.0


def test_a_saved_part_is_named_only_for_what_plays_it(tmp_path):
    """The voices' words and the mix are not part of a string part's sound, so changing them keeps its name (a remix
    reuses it); its own notes are, so changing them doesn't."""
    import copy
    from chorale import strings
    parts = score(tmp_path)
    names = lambda folder: sorted(p.name for p in (folder / 'strings').glob('*.npy'))
    strings.render(parts, 1, 0, 1.0, keep=tmp_path / 'a')
    sung = copy.deepcopy(parts)
    sung['parts'] = {'Alto': [[69, 1.0, 'in', 'in', 2, 0, 1]]}
    sung['line_starts'] = {'Alto': [0]}
    strings.render(sung, 1, 0, 1.0, keep=tmp_path / 'b', accompanying=True)
    assert names(tmp_path / 'a') == names(tmp_path / 'b')
    key = next(iter(parts['strings']))
    played = copy.deepcopy(parts)
    played['strings'][key]['notes'] = played['strings'][key]['notes'][:-1]
    strings.render(played, 1, 0, 1.0, keep=tmp_path / 'c')
    changed = set(names(tmp_path / 'c')) ^ set(names(tmp_path / 'a'))
    assert len(changed) == 2 and all(n.startswith(key.lower().replace(' ', '-') + '-') for n in changed)
