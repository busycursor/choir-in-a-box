"""A score nobody sings: its instruments are played, a continuo realized from what they sound, and nothing sung."""
import json

import numpy as np

from chorale import audience, pipeline, realize


def instrumental(tmp_path, upbeat=False):
    from music21 import stream, note, meter, tempo
    s = stream.Score()
    lines = (('Violino I', [76, 74, 72, 71]), ('Viola', [67, 65, 64, 62]), ('Violoncello', [48, 50, 52, 43]),
             ('Continuo', [48, 50, 52, 43]))
    for name, midis in lines:
        p = stream.Part(); p.partName = name
        if upbeat:
            m0 = stream.Measure(number=0); m0.paddingLeft = 3.0
            m0.insert(0, meter.TimeSignature('4/4')); m0.insert(0, note.Note(midis[0], quarterLength=1)); p.append(m0)
        for k in range(2):
            m = stream.Measure(number=k + 1)
            if k == 0 and not upbeat:
                m.insert(0, meter.TimeSignature('4/4'))
            m.insert(0, note.Note(midis[2 * k], quarterLength=2)); m.insert(2, note.Note(midis[2 * k + 1], quarterLength=2))
            p.append(m)
        s.insert(0, p)
    s.parts[0].measure(0 if upbeat else 1).insert(0, tempo.MetronomeMark(number=60))
    path = tmp_path / 's.musicxml'; s.write('musicxml', fp=str(path))
    return pipeline.build_parts(path, tmp_path / 'parts.json', literal=True)


def test_a_score_nobody_sings_has_its_players_and_no_voices(tmp_path):
    parts = instrumental(tmp_path)
    assert parts['sung'] == [] and parts['parts'] == {}
    assert {k: v['instrument'] for k, v in parts['strings'].items()} == {
        'Violino I': 'violin', 'Viola': 'viola', 'Violoncello': 'cello'}
    assert parts['continuo'] == 'Continuo' and parts['written'] == {}
    assert parts['pickup_q'] == 0.0
    # the whole piece, as long as its instruments play: 8 s as written, and a little longer for the slowing into
    # its last note that players take without being told
    assert len(parts['phrases']) == 1 and parts['phrases'][0][0] == 0.0 and 8.0 < parts['phrases'][0][1] < 9.5


def test_an_upbeat_is_known_by_its_length(tmp_path):
    assert instrumental(tmp_path, upbeat=True)['pickup_q'] == 1.0


def test_its_continuo_is_heard_in_what_the_players_sound_each_half_bar(tmp_path):
    parts = instrumental(tmp_path)
    chords = realize.chords_from_voices(parts)
    assert [(c.start_q, c.end_q, c.bass) for c in chords] == [(0.0, 2.0, 48), (2.0, 4.0, 50), (4.0, 6.0, 52), (6.0, 8.0, 43)]
    assert chords[0].pcs == frozenset({0, 4, 7}) and chords[0].melody == 76      # C, E, G under the violin's E
    assert chords[-1].cadence and not chords[0].cadence


def test_with_an_upbeat_the_half_bars_are_counted_from_the_first_bar_line(tmp_path):
    chords = realize.chords_from_voices(instrumental(tmp_path, upbeat=True))
    # (the upbeat and the first half bar sound the same chord: one chord, to the half bar's end at 3)
    assert [(c.start_q, c.end_q) for c in chords][:3] == [(0.0, 3.0), (3.0, 5.0), (5.0, 7.0)]


def test_an_audience_asked_for_no_applause_gives_none():
    rng = np.random.default_rng(0)
    assert audience.reaction(1.0, False, 'none', rng) == []
    assert audience.reaction(0.1, True, 'none', rng) == []
    assert audience.reaction(1.0, False, 'applause', rng) != []


def test_an_instrumental_render_records_what_a_sung_one_does_and_sings_nothing(tmp_path, monkeypatch):
    from chorale import __main__ as cli
    from chorale.sing_parts import LEAD_IN
    parts = instrumental(tmp_path)
    monkeypatch.setattr(pipeline, 'sing', lambda *a, **k: (_ for _ in ()).throw(AssertionError('nothing is sung')))
    out = tmp_path / 'render'
    cli.played_only(out, parts, 'piece', tmp_path / 's.musicxml', parts['bpm'], {'accompaniment': 'harpsichord'})
    assert json.loads((out / 'parts.json').read_text())['lead_in'] == LEAD_IN
    render = json.loads((out / 'render.json').read_text())
    assert render['voices'] == {} and render['choir'] == 'none'
    plan = json.loads((out / 'plan.json').read_text())
    assert plan['choir'] == [] and plan['accompanist'] == [] and plan['accompanist_skill'] == 1.0


def test_where_the_bass_rests_the_continuo_rests(tmp_path):
    parts = instrumental(tmp_path)
    # the bass plays one beat of the first half bar and stops; comes in on the second beat of the next
    parts['events']['Continuo'] = [[0.0, 1.0, 48], [3.0, 1.0, 50], [4.0, 2.0, 52], [6.0, 2.0, 43]]
    chords = realize.chords_from_voices(parts)
    assert [(c.start_q, c.end_q, c.bass) for c in chords][:2] == [(0.0, 1.0, 48), (3.0, 4.0, 50)]



def test_players_alone_as_poor_as_can_be_fall_apart_for_good_partway_and_fine_ones_do_not(tmp_path):
    from chorale import __main__ as cli
    parts = instrumental(tmp_path)
    fall = lambda opt: json.loads((cli.played_only(tmp_path / 'r', parts, 'piece', tmp_path / 's.musicxml', parts['bpm'], opt)
                                   or tmp_path / 'r' / 'plan.json').read_text())['choir']
    assert fall({'skill': '1.0'}) == [] and fall({'strings-skill': '0.5'}) == []
    (c,) = fall({'skill': '0'})
    assert c['final'] and 0.4 * 8.0 <= c['fall'] - 0.8 <= 0.6 * 8.0          # 40 to 60% of the way through


def test_no_two_players_give_up_at_the_same_moment():
    from chorale import string_player
    played = [string_player.Played(t, t + 0.1, 60, None, None, True, 1, []) for t in np.arange(0.0, 10.0, 0.01)]
    falls = [{'fall': 2.0, 'final': True, 'cues': []}]
    last = {who: string_player.through(played, falls, 0.0, 1.0, 0.45, who)[-1].start for who in ('Violino I 0', 'Viola 0', 'Cello 0')}
    assert len({round(t, 3) for t in last.values()}) == 3 and all(2.0 <= t <= 4.0 for t in last.values())
