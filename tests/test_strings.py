import numpy as np

from chorale import pipeline, sampler, strings


def score(tmp_path, voices=(('Soprano', 72, 'G'), ('Alto', 67, 'G'), ('Tenore', 64, 'G'), ('Basso', 48, 'F')),
          instruments=(('Violino I', 76), ('Vilino II', 72), ('Viola', 64), ('Contrabasso e Organo', 48)), words=None,
          slur=None):
    """Voices with words over string parts, every part marked as a piano (as some exports do). slur=(i, j): the
    first string part's notes i..j under a slur."""
    from music21 import stream, note, meter, instrument, clef, tempo, expressions, spanner
    s = stream.Score()
    for name, midi, sign in voices:
        p = stream.Part(); p.partName = name; p.insert(0, instrument.Piano())
        p.append(clef.TrebleClef() if sign == 'G' else clef.BassClef()); p.append(meter.TimeSignature('4/4'))
        n = note.Note(midi, quarterLength=4); n.lyric = 'A'; p.append(n)
        s.insert(0, p)
    for name, midi in instruments:
        p = stream.Part(); p.partName = name; p.insert(0, instrument.Piano()); p.append(meter.TimeSignature('4/4'))
        if words:
            p.insert(0, expressions.TextExpression(words))
        notes = [note.Note(midi, quarterLength=2), note.Note(midi, quarterLength=2)]
        for n in notes: p.append(n)
        if slur and name == instruments[0][0]:
            p.insert(0, spanner.Slur(notes[slur[0]:slur[1] + 1]))
        s.insert(0, p)
    s.parts[0].insert(0, tempo.MetronomeMark(number=60))
    path = tmp_path / 's.musicxml'; s.write('musicxml', fp=str(path))
    return pipeline.build_parts(path, tmp_path / 'parts.json', literal=True)


def test_string_parts_are_known_by_name_not_by_the_piano_the_file_marks(tmp_path):
    parts = score(tmp_path)
    assert {k: v['instrument'] for k, v in parts['strings'].items()} == {
        'Violino I': 'violin', 'Vilino II': 'violin', 'Viola': 'viola', 'Contrabasso e Organo': 'bass'}
    assert parts['written'] == {}   # not a keyboard part to play as written


def test_the_bass_shared_with_the_organ_is_the_continuo(tmp_path):
    assert score(tmp_path)['continuo'] == 'Contrabasso e Organo'


def test_voices_named_in_italian_are_sung_and_a_treble_clef_tenor_an_octave_down(tmp_path):
    parts = score(tmp_path)
    assert parts['sung'] == ['Soprano', 'Alto', 'Tenor', 'Bass']
    assert [n[0] for n in parts['parts']['Tenor'] if n[0]][0] == 52   # written E4, sung E3


def test_the_double_bass_sounds_an_octave_below_its_line_and_sotto_voce_is_quiet(tmp_path):
    from chorale import string_player
    parts = score(tmp_path, words='sotto voce')
    assert {n.midi for n in string_player.perform(parts, 'Contrabasso e Organo', 0, 1, 1.0, 0)} == {36}
    hushed = string_player.perform(parts, 'Violino I', 0, 1, 1.0, 0)
    (tmp_path / 'plain').mkdir()
    plain = string_player.perform(score(tmp_path / 'plain'), 'Violino I', 0, 1, 1.0, 0)
    assert max(float(x.level.max()) for x in hushed) < min(float(np.median(x.level)) for x in plain)


def test_one_to_a_part_takes_the_solo_recordings_and_more_the_sections():
    assert strings.samples_for('violin', 1) == 'violin' and strings.samples_for('violin', 3) == 'violins'
    assert strings.samples_for('viola', 1) == 'violas'   # the library's violas are a section only


def test_a_note_longer_than_its_recording_is_held_by_looping_it():
    x = np.ones((int(3 * sampler.SR), 2), dtype=np.float32)
    held = sampler.sustained(x, int(10 * sampler.SR))
    assert len(held) >= 10 * sampler.SR
    assert np.abs(held - 1).max() < 1e-6   # a steady recording stays steady through the joins


def test_a_string_parts_slurs_are_kept(tmp_path):
    parts = score(tmp_path, slur=(0, 1))
    assert parts['strings']['Violino I']['slurs'] == [[0.0, 2.0]]
    assert parts['strings']['Viola']['slurs'] == []


def sine_sample(monkeypatch, hz=440.0, seconds=3.0):
    """The guide strings' samples replaced by a steady A4 sine (no sample files in tests)."""
    t = np.arange(int(seconds * sampler.SR)) / sampler.SR
    x = np.stack([np.sin(2 * np.pi * hz * t)] * 2, 1).astype(np.float32)
    monkeypatch.setattr(sampler, '_map', lambda inst: [{'file': 'a4', 'midi': 69, 'release': False, 'layer': 1}])
    monkeypatch.setattr(sampler, '_load', lambda inst, name: x)


def played(cents, level, seconds=1.0, midi=69, events=()):
    from chorale.string_player import Played, CURVE_HZ
    n = int(seconds * CURVE_HZ)
    return Played(0.1, 0.1 + seconds, midi, np.full(n, float(cents)) if np.isscalar(cents) else cents,
                  np.full(n, float(level)) if np.isscalar(level) else level, True, 2, list(events))


def pitch_of(x, a, b):
    seg = x[int(a * sampler.SR):int(b * sampler.SR), 0]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    return np.fft.rfftfreq(len(seg), 1 / sampler.SR)[spec.argmax()]


def test_the_pitch_curve_bends_the_note(monkeypatch):
    sine_sample(monkeypatch)
    flat = sampler.play_curves([played(0, 0.55)], 'violin')
    up = sampler.play_curves([played(100, 0.55)], 'violin')
    cents = 1200 * np.log2(pitch_of(up, 0.3, 0.9) / pitch_of(flat, 0.3, 0.9))
    assert abs(cents - 100) < 10


def test_the_level_curve_shapes_the_note(monkeypatch):
    sine_sample(monkeypatch)
    x = sampler.play_curves([played(0, np.linspace(0.2, 0.9, 100))], 'violin')
    rms = lambda a, b: np.sqrt((x[int(a * sampler.SR):int(b * sampler.SR)] ** 2).mean())
    assert rms(0.8, 1.0) > 2 * rms(0.2, 0.4)


def test_a_dropped_bow_stops_the_note(monkeypatch):
    sine_sample(monkeypatch)
    plain = sampler.play_curves([played(0, 0.55)], 'violin')
    drop = sampler.play_curves([played(0, 0.55, events=[('drop', 0.5)])], 'violin', seed=1)
    late = lambda x: np.abs(np.pad(x, ((0, sampler.SR * 2), (0, 0)))[int(0.9 * sampler.SR):int(1.1 * sampler.SR)]).max()
    assert late(drop) < 0.5 * late(plain)   # the note stopped where the bow fell


def test_a_part_with_no_notes_adds_nothing(tmp_path):
    parts = score(tmp_path)
    parts['strings']['Viola']['notes'] = []
    assert len(strings.render(parts, 1, 0)) == 3


def test_each_part_can_have_its_own_skill():
    assert strings.skills('0.9,Viola=0.2', ['Violino I', 'Viola']) == {'Violino I': 0.9, 'Viola': 0.2}
    assert strings.skills('0.5', ['Violino I', 'Viola']) == {'Violino I': 0.5, 'Viola': 0.5}
    assert strings.skills('viola=0.2', ['Violino I', 'Viola']) == {'Violino I': 1.0, 'Viola': 0.2}   # unnamed parts: fine


def test_a_part_name_that_isnt_in_the_score_is_an_error():
    import pytest
    with pytest.raises(ValueError, match='Violino III'):
        strings.skills('Violino III=0.2', ['Violino I', 'Viola'])


def test_a_note_longer_than_its_recording_never_drops_into_its_release(monkeypatch):
    sr = sampler.SR
    t = np.arange(int(5 * sr)) / sr
    steady = np.where(t < 3, 1.0, np.exp(-(t - 3) * 4))   # 3 s held, then the recording's release
    x = np.stack([steady * np.sin(2 * np.pi * 440 * t)] * 2, 1).astype(np.float32)
    held = sampler.sustained(x, int(12 * sr))
    env = np.sqrt(np.convolve(held[:, 0] ** 2, np.ones(2400) / 2400, 'same'))
    assert env[int(0.5 * sr):int(11 * sr)].min() > 0.5 * np.median(env[int(0.5 * sr):int(3 * sr)])


def test_the_soft_and_loud_recordings_meet_without_a_jump(monkeypatch):
    sr = sampler.SR
    t = np.arange(int(3 * sr)) / sr
    loud = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, 1).astype(np.float32)
    soft = loud * 10 ** (-15 / 20)   # the library's soft take, 15 dB down
    monkeypatch.setattr(sampler, '_map', lambda inst: [{'file': 'soft', 'midi': 69, 'release': False, 'layer': 1},
                                                       {'file': 'loud', 'midi': 69, 'release': False, 'layer': 2}])
    monkeypatch.setattr(sampler, '_load', lambda inst, name: soft if name == 'soft' else loud)
    rms = lambda lv: np.sqrt((sampler.play_curves([played(0, lv)], 'violin')[int(0.3 * sr):int(0.9 * sr)] ** 2).mean())
    assert abs(20 * np.log10(rms(0.51) / rms(0.49))) < 2.0


def test_a_slurred_note_comes_in_without_an_attack_and_the_note_before_hands_over(monkeypatch):
    from chorale.string_player import Played, CURVE_HZ
    sr = sampler.SR
    t = np.arange(int(3.0 * sr)) / sr
    tone = np.sin(2 * np.pi * 440 * t) * np.minimum(1, t / 0.3)   # a recording with a slow attack
    x = np.stack([tone] * 2, 1).astype(np.float32)
    monkeypatch.setattr(sampler, '_map', lambda inst: [{'file': 'a4', 'midi': 69, 'release': False, 'layer': 1}])
    monkeypatch.setattr(sampler, '_load', lambda inst, name: x)
    n = int(0.5 * CURVE_HZ)
    note = lambda start, midi, legato: Played(start, start + 0.5, midi, np.zeros(n), np.full(n, 0.55), True, 2, [],
                                               legato=legato)
    out = sampler.play_curves([note(0.1, 69, False), note(0.6, 71, True)], 'violin')
    rms = lambda a, b: np.sqrt((out[int(a * sr):int(b * sr), 0] ** 2).mean())
    assert rms(0.6, 0.65) > 0.8 * rms(0.8, 1.0)                 # no attack: the slur goes straight on
    assert pitch_of(out, 0.68, 1.0) > 480                       # and only the new note sounds after the handover
    seg = out[int(0.68 * sr):int(1.0 * sr), 0]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); hz = np.fft.rfftfreq(len(seg), 1 / sr)
    assert spec[np.abs(hz - 440).argmin()] < 0.05 * spec.max()   # the note before has stopped, not rung on


def test_a_note_inside_a_slur_is_marked_legato(tmp_path):
    from chorale import string_player as sp
    from tests.test_string_player import slurred
    p = sp.perform(slurred(tmp_path, [(76, 1), (74, 1), (72, 1), (71, 1)], 2, 60), 'Violino I', 0, 1, 1.0, 0)
    assert [x.legato for x in p] == [False, True, False, True]


def test_every_slur_is_where_the_score_writes_it(tmp_path):
    from tests.test_string_player import slurred
    parts = slurred(tmp_path, [(76, 0.25)] * 48, 4, 100)   # three bars of sixteenths, slurred in fours
    assert [a for a, b in parts['strings']['Violino I']['slurs']] == [float(q) for q in range(12)]


def test_a_repeated_bar_repeats_its_slurs(tmp_path):
    from music21 import stream, note, meter, tempo, spanner, bar
    from chorale import pipeline
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'
    vn = stream.Part(); vn.partName = 'Violino I'
    for k in range(2):
        m = stream.Measure(number=k + 1)
        n = note.Note(72, quarterLength=4); n.lyric = 'A'
        m.append(n)
        if k == 0:
            m.insert(0, meter.TimeSignature('4/4')); m.insert(0, tempo.MetronomeMark(number=100))
        sop.append(m)
        v = stream.Measure(number=k + 1)
        if k == 0:
            v.insert(0, meter.TimeSignature('4/4'))
        xs = [note.Note(76, quarterLength=1) for _ in range(4)]
        for x in xs:
            v.append(x)
        if k == 1:
            v.insert(0, spanner.Slur(xs[:2]))
            v.leftBarline = bar.Repeat(direction='start'); v.rightBarline = bar.Repeat(direction='end')
            m.leftBarline = bar.Repeat(direction='start'); m.rightBarline = bar.Repeat(direction='end')
        vn.append(v)
    s.insert(0, sop); s.insert(0, vn); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    parts = pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', literal=True)
    assert parts['strings']['Violino I']['slurs'] == [[4.0, 5.0], [8.0, 9.0]]


def test_a_finger_change_inside_a_note_is_its_own_recording_not_a_squeal(monkeypatch):
    # a note whose last moment is two octaves up (a finger down early): that moment comes from a recording at that
    # pitch, not the note's own read four times as fast
    from chorale.string_player import Played, CURVE_HZ
    sr = sampler.SR
    t = np.arange(int(3.0 * sr)) / sr
    a4 = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, 1).astype(np.float32)
    a6 = np.stack([np.sin(2 * np.pi * 1760 * t) * (t > 0)] * 2, 1).astype(np.float32)
    monkeypatch.setattr(sampler, '_map', lambda inst: [{'file': 'a4', 'midi': 69, 'release': False, 'layer': 1},
                                                       {'file': 'a6', 'midi': 93, 'release': False, 'layer': 1}])
    read = []
    monkeypatch.setattr(sampler, '_load', lambda inst, name: read.append(name) or (a4 if name == 'a4' else a6))
    n = int(0.5 * CURVE_HZ)
    cents = np.zeros(n); cents[-3:] = 2400
    sampler.play_curves([Played(0.1, 0.6, 69, cents, np.full(n, 0.55), True, 2, [])], 'violin')
    assert 'a6' in read


def test_a_bowed_note_starts_where_its_recordings_tone_has_come_up(monkeypatch):
    from chorale.string_player import Played, CURVE_HZ
    sr = sampler.SR
    t = np.arange(int(3.0 * sr)) / sr
    slow = np.stack([np.sin(2 * np.pi * 440 * t) * np.minimum(1, t / 0.4)] * 2, 1).astype(np.float32)
    monkeypatch.setattr(sampler, '_map', lambda inst: [{'file': 'slow', 'midi': 69, 'release': False, 'layer': 1}])
    monkeypatch.setattr(sampler, '_load', lambda inst, name: slow)
    sampler.attack_end.cache_clear(); sampler._held_level.cache_clear()
    n = int(0.5 * CURVE_HZ)
    out = sampler.play_curves([Played(0.1, 0.6, 69, np.zeros(n), np.full(n, 0.55), True, 2, [])], 'violin')
    rms = lambda a, b: np.sqrt((out[int(a * sr):int(b * sr), 0] ** 2).mean())
    assert rms(0.12, 0.17) > 0.6 * rms(0.4, 0.55)   # up within the bow's bite, not half a second of fade-in


def test_a_crunch_opens_the_note_with_a_real_bow_grab_then_the_tone(monkeypatch):
    from chorale.string_player import Played, CURVE_HZ
    sine_sample(monkeypatch)
    sampler._held_level.cache_clear(); sampler.attack_end.cache_clear()
    n = int(1.0 * CURVE_HZ)
    note = lambda ev, fault: Played(0.1, 1.1, 69, np.zeros(n), np.full(n, 0.55), True, 2, ev, fault_s=fault)
    clean = sampler.play_curves([note([], 0.0)], 'violin')
    crunch = sampler.play_curves([note([('scratch', 0.0)], 0.15)], 'violin')
    lag = int(round(sampler.SR / 440))
    def periodic(y, a, b):
        y = y[int(a * sampler.SR):int(b * sampler.SR), 0]
        return float(np.dot(y[:-lag], y[lag:]) / np.sqrt(np.dot(y[:-lag], y[:-lag]) * np.dot(y[lag:], y[lag:])))
    assert periodic(clean, 0.12, 0.25) > 0.9
    assert periodic(crunch, 0.12, 0.25) < 0.6     # the grab, not the tone
    assert periodic(crunch, 0.7, 1.0) > 0.9      # the tone after it


def test_the_neural_renderer_plays_each_part_at_the_mixs_rate(tmp_path, monkeypatch):
    from chorale import strings
    from chorale.string_net import features as F, render as R
    from tests.test_string_player import line
    asked = []
    def fake_play(run, f0, loud, onset, labels, *args, **kw):
        asked.append((len(f0), labels.shape))
        return np.sin(np.arange(int(len(f0) / F.FRAME_HZ * F.SR)) * 0.05).astype(np.float32)
    monkeypatch.setattr(R, 'play', fake_play)
    monkeypatch.setattr(R, 'loudness_of_marks', lambda inst: {'pp': -50.0, 'mf': -42.0, 'ff': -31.0})
    parts = line(tmp_path, [(76, 1), (74, 1), (72, 2)])
    out = strings.render(parts, 1, 0, 1.0, renderer='neural')
    assert len(out) == 1 and out[0][0].shape[1] == 2
    seconds = out[0][0].shape[0] / sampler.SR
    assert 4.0 < seconds < 5.2                                         # the part's four beats and its ring, at the mix's rate
    assert asked[0][1] == (asked[0][0], 6)                             # labels frame by frame


def test_a_part_once_played_is_kept_and_reused_until_something_that_made_it_changes(tmp_path, monkeypatch):
    from chorale import strings
    from tests.test_string_player import line
    (tmp_path / 'score').mkdir()
    parts = line(tmp_path / 'score', [(76, 1), (74, 1), (72, 2)])
    played = []
    real = sampler.play_curves
    monkeypatch.setattr(sampler, 'play_curves', lambda *a, **k: played.append(1) or real(*a, **k))
    first = strings.render(parts, 1, 0, 1.0, keep=tmp_path)
    again = strings.render(parts, 1, 0, 1.0, keep=tmp_path)
    assert len(played) == 1                                   # the second render played nothing
    assert np.array_equal(first[0][0], again[0][0])
    strings.render(parts, 1, 0, 0.5, keep=tmp_path)           # another skill: played afresh
    assert len(played) == 2


def _n(step, octave, voice, slur=None, alter=0, rest=False, dur=1, kind='16th', lyric=None):
    pitch = '<rest/>' if rest else (f'<pitch><step>{step}</step>' + (f'<alter>{alter}</alter>' if alter else '')
                                      + f'<octave>{octave}</octave></pitch>')
    notations = ''.join(f'<slur type="{t}" number="{n}"/>' for t, n in (slur or []))
    return (f'<note>{pitch}<duration>{dur}</duration><voice>{voice}</voice><type>{kind}</type>'
            + (f'<notations>{notations}</notations>' if notations else '')
            + (f'<lyric><text>{lyric}</text></lyric>' if lyric else '') + '</note>')


def test_slurs_between_two_voices_on_one_staff_join_the_notes_they_are_written_on(tmp_path):
    """Bariolage written as two voices (the Chaconne's bars 228-235): each slur starts in one voice and stops in the
    other, and MusicXML pairs a start with its stop by number, in time. Read in file order, the second voice's starts
    take the next bar's stops instead."""
    v1 = (_n('F', 4, 1, [('start', 1)]) + _n('A', 4, 1, [('stop', 1)]) + _n(0, 0, 1, rest=True)
          + _n('A', 4, 1, [('stop', 1)]) + _n(0, 0, 1, rest=True) + _n('A', 4, 1, [('stop', 2)])
          + _n(0, 0, 1, rest=True, dur=2, kind='eighth'))
    v2 = (_n('D', 4, 2) + _n(0, 0, 2, rest=True) + _n('A', 4, 2, [('start', 1)]) + _n(0, 0, 2, rest=True)
          + _n('B', 4, 2, [('start', 2)], alter=-1) + _n(0, 0, 2, rest=True, dur=3, kind='eighth'))
    bar2 = (_n('C', 5, 1, [('start', 1)], dur=2, kind='eighth') + _n('D', 5, 1, dur=2, kind='eighth')
            + _n('E', 5, 1, [('stop', 1)], dur=4, kind='quarter'))
    attrs = '<attributes><divisions>4</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>'
    tempo = '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60</per-minute></metronome></direction-type><sound tempo="60"/></direction>'
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list>
<score-part id="P1"><part-name>Soprano</part-name></score-part>
<score-part id="P2"><part-name>Violino</part-name></score-part></part-list>
<part id="P1"><measure number="1">{attrs}{tempo}{_n('C', 5, 1, dur=8, kind='half', lyric='A')}</measure>
<measure number="2">{_n('C', 5, 1, dur=8, kind='half', lyric='A')}</measure></part>
<part id="P2"><measure number="1">{attrs}{v1}<backup><duration>8</duration></backup>{v2}</measure>
<measure number="2">{bar2}</measure></part></score-partwise>'''
    path = tmp_path / 's.musicxml'; path.write_text(xml)
    parts = pipeline.build_parts(path, tmp_path / 'parts.json', literal=True)
    assert parts['strings']['Violino']['slurs'] == [[0.0, 0.25], [0.5, 0.75], [1.0, 1.25], [2.0, 3.0]]


def test_a_hairpin_is_read_where_the_file_puts_it_in_time_even_inside_a_held_note(tmp_path):
    # Kross's swells on each half-beat of the Chaconne's arpeggio bars sit under held chords: written with <offset>,
    # each is read at its own time, a start paired with the next stop of its number
    from chorale import pipeline
    def wedge(kind, offset):
        return (f'<direction placement="below"><direction-type><wedge type="{kind}" number="1"/></direction-type>'
                f'<offset>{offset}</offset><voice>1</voice></direction>')
    pins = ''.join(wedge(k, o) for k, o in [('crescendo', 0), ('stop', 2), ('diminuendo', 2), ('stop', 4),
                                            ('crescendo', 4), ('stop', 6)])
    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list>
<score-part id="P1"><part-name>Soprano</part-name></score-part><score-part id="P2"><part-name>Violino I</part-name></score-part>
</part-list>
<part id="P1"><measure number="1"><attributes><divisions>4</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60</per-minute></metronome></direction-type><sound tempo="60"/></direction>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><lyric><text>A</text></lyric></note></measure></part>
<part id="P2"><measure number="1"><attributes><divisions>4</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
{pins}<note><pitch><step>A</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice></note></measure></part>
</score-partwise>'''
    (tmp_path / 's.musicxml').write_text(xml)
    parts = pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', literal=True)
    assert parts['marks']['Violino I']['hairpins'] == [[0.0, 0.5, 'cresc'], [0.5, 1.0, 'dim'], [1.0, 1.5, 'cresc']]


def _goodsounds_here():
    from chorale import fault_takes
    return fault_takes.available()


def test_a_fault_take_is_a_real_faulty_note_at_the_notes_pitch():
    import pytest
    from chorale import fault_takes
    if not _goodsounds_here():
        pytest.skip('Good-sounds not installed')
    rng = np.random.default_rng(0)
    for kind, midi in (('scratch', 69), ('squeak', 76), ('bounce', 72), ('bridge', 64), ('unsteady', 67)):
        y = fault_takes.take(kind, 'violin', midi, 0.6, rng)
        assert y is not None and len(y) >= int(0.5 * sampler.SR)
        seg = y[int(0.2 * sampler.SR):int(0.5 * sampler.SR)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        f = np.fft.rfftfreq(len(seg), 1 / sampler.SR)
        hz = 440 * 2 ** ((midi - 69) / 12)
        # the note's partials are there (the fault's noise or wavering on top)
        near = lambda h: spec[(f > h * 0.97) & (f < h * 1.03)].max()
        # clearly over the gaps between them (a crunch fills those gaps with noise for its first 0.4 s; near the
        # bridge the fundamental is weak and the upper partials carry the note: the faults themselves)
        assert max(near(k * hz) for k in (1, 2, 3, 4)) > 2 * np.median(spec[(f > hz * 1.1) & (f < hz * 1.4)]), kind
    assert fault_takes.take('scratch', 'bass', 40, 0.3, rng) is not None     # a double bass borrows the cello's


def test_the_guide_strings_play_every_fault_the_player_makes(monkeypatch):
    import pytest
    if not _goodsounds_here():
        pytest.skip('Good-sounds not installed')
    sine_sample(monkeypatch)
    clean = sampler.play_curves([played(0, 0.6)], 'violin')
    for kind in ('scratch', 'squeak', 'bounce', 'bridge', 'unsteady'):
        p = played(0, 0.6, events=[(kind, 0.0)]); p.fault_s = 0.3
        y = sampler.play_curves([p], 'violin')
        a, b = int(0.1 * sampler.SR), int(0.35 * sampler.SR)
        assert np.abs(y[a:b] - clean[a:b]).max() > 0.01, kind               # heard, where the fault lasts
