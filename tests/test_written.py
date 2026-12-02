from chorale import accompany, pipeline


def score(tmp_path, rh, lh, pedal=None, name='Piano', inst='Piano'):
    """A sung line (so it's a song) over a two-staff keyboard part. rh, lh: [(quarters, midi or [midis], articulation)]."""
    from music21 import stream, note, chord, meter, articulations, expressions, instrument, tempo
    arts = {'staccato': articulations.Staccato, 'accent': articulations.Accent}
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    total = sum(q for q, *_ in rh)
    n = note.Note(72, quarterLength=total); n.lyric = 'Ah'; sop.append(n)
    staves = []
    for staff in (rh, lh):
        p = stream.Part(); p.partName = name; p.insert(0, getattr(instrument, inst)()); p.append(meter.TimeSignature('4/4'))
        for q, m, art in staff:
            x = chord.Chord(m, quarterLength=q) if isinstance(m, list) else note.Note(m, quarterLength=q)
            if art: x.articulations.append(arts[art]())
            p.append(x)
        staves.append(p)
    staves[0].insert(0, tempo.MetronomeMark(number=60))
    if pedal:
        a, b = pedal
        els = [e for e in staves[1].flatten().notes if a <= e.offset < b]
        staves[1].insert(0, expressions.PedalMark(els))
    for p in (sop, *staves): s.insert(0, p)
    path = tmp_path / 's.musicxml'; s.write('musicxml', fp=str(path))
    return pipeline.build_parts(path, tmp_path / 'parts.json', literal=True)


def played(parts):
    """The written part as a pianist plays it, pedal and all (accompany.render's order: hands, then pedal)."""
    pedal = [accompany.clock(parts)(a, b) for a, b in parts.get('pedal', [])] or None
    return sorted(accompany.pedalled(accompany.notes_for(parts, 'piano'), pedal), key=lambda n: (n.start, n.midi))


def test_a_scores_keyboard_part_is_kept_note_for_note_with_its_marks(tmp_path):
    parts = score(tmp_path, [(1, 72, 'staccato'), (1, 74, 'accent'), (2, [72, 76], '')], [(4, 48, '')])
    rh = parts['written']['Piano']
    assert [r[2] for r in rh] == [72, 74, 72, 76]
    assert [r[4] for r in rh] == ['staccato', 'accent', '', '']


def test_staccato_is_short_and_never_pedalled(tmp_path):
    parts = score(tmp_path, [(1, 72, 'staccato')] * 4, [(4, 48, '')])
    for n in [n for n in played(parts) if n.midi == 72]:
        assert n.end - n.start < 0.6   # a quarter at 60 is a second; staccato is under half of it


def test_legato_writing_is_pedalled_to_the_next_bass_note(tmp_path):
    parts = score(tmp_path, [(0.5, m, '') for m in [72, 74, 76, 77, 79, 77, 76, 74]], [(2, 48, ''), (2, 43, '')])
    first = [n for n in played(parts) if n.midi == 72][0]
    assert first.end - first.start > 1.5   # held by the pedal until the bass changes at beat 3


def test_marked_pedal_is_followed_and_nothing_else_is_pedalled(tmp_path):
    rh = [(0.5, m, '') for m in [72, 74, 76, 77, 79, 77, 76, 74]]
    parts = score(tmp_path, rh, [(2, 48, ''), (2, 43, '')], pedal=(2.0, 4.0))
    assert parts['pedal'] == [[2.0, 4.0]]
    notes = played(parts)
    early = [n for n in notes if n.midi == 72][0]
    late = [n for n in notes if n.midi == 79][0]
    assert early.end - early.start < 0.7          # before the pedal: as written
    assert late.end >= max(n.end for n in notes if n.midi == 43) - 0.05   # under it: held to the pedal's lift


def test_an_accent_is_louder(tmp_path):
    parts = score(tmp_path, [(1, 72, ''), (1, 72, 'accent'), (1, 72, ''), (1, 72, '')], [(4, 48, '')])
    v = [n.velocity for n in played(parts) if n.midi == 72]
    assert v[1] > max(v[0], v[2], v[3]) + 0.05


def test_the_tune_is_sung_out_most_over_a_sparse_accompaniment(tmp_path):
    sparse = score(tmp_path, [(1, [60, 72], '')] * 4, [(4, 48, '')])
    v = {n.midi: n.velocity for n in played(sparse)}
    assert v[72] > v[60] * 1.4   # the tune well over the inner note


def test_an_organ_part_is_played_as_written_on_the_organ(tmp_path):
    parts = score(tmp_path, [(1, [64, 67, 72], '')] * 4, [(4, 48, '')], name='Organ', inst='PipeOrgan')
    notes = accompany.notes_for(parts, 'organ')
    assert {n.midi for n in notes} == {64, 67, 72, 48}
    assert any(n.voice == 'pedal' for n in notes)


def test_an_organ_known_by_its_instrument_alone_is_played_as_written(tmp_path):
    # as some editions export it: staves named "MusicXML Part", the instrument an electric organ
    parts = score(tmp_path, [(1, [64, 67, 72], '')] * 4, [(4, 48, '')], name='MusicXML Part', inst='ElectricOrgan')
    assert list(parts['written']) == ['MusicXML Part', 'MusicXML Part 2']   # both staves, neither lost to the other's name
    notes = accompany.notes_for(parts, 'organ')
    assert {n.midi for n in notes} == {64, 67, 72, 48}
    assert any(n.voice == 'pedal' for n in notes)
