import pytest

from chorale import pipeline


@pytest.fixture(scope='module')
def score(tmp_path_factory):
    """Bach's BWV 14.5 from music21's own collection, as a MusicXML file."""
    from music21 import corpus
    path = tmp_path_factory.mktemp('score') / 'bwv14.5.musicxml'
    corpus.parse('bach/bwv14.5').write('musicxml', fp=str(path))
    return path


@pytest.fixture(scope='module')
def parts(score, tmp_path_factory):
    return pipeline.build_parts(score, tmp_path_factory.mktemp('parts') / 'parts.json', bpm=72)


def test_four_german_parts(parts):
    assert parts['lang'] == 'de'                       # told by its lyrics
    assert list(parts['parts']) == ['Soprano', 'Alto', 'Tenor', 'Bass']


def test_every_part_opens_on_the_first_word(parts):
    for notes in parts['parts'].values():
        first = next(n for n in notes if n[2] and n[2] != '<breath>')
        assert first[2].startswith('Wär')


def test_chorale_reading_holds_the_last_note_longest(parts):
    sung = [n for n in parts['parts']['Soprano'] if n[0] is not None]
    beat = 60 / parts['bpm']
    assert sung[-1][1] == pytest.approx(3 * beat, rel=0.02)          # its fermata, whole: no breath taken from it
    assert sung[-1][1] > max(n[1] for n in sung[:-1])


def test_phrases_end_on_the_fermatas(parts):
    assert len(parts['phrases']) == len(parts['timing']['fermatas']) > 1
    for (a, b), (c, _) in zip(parts['phrases'], parts['phrases'][1:]):
        assert a < b < c


def test_literal_sings_it_as_written(score, tmp_path):
    lit = pipeline.build_parts(score, tmp_path / 'lit.json', literal=True)
    assert lit['timing']['fermatas'] == []


def test_stop_ends_everyone_together_on_a_held_chord(score, tmp_path):
    cut = pipeline.build_parts(score, tmp_path / 'cut.json', bpm=72, stop='4.1', literal=True)
    ends = {round(sum(n[1] for n in notes), 3) for notes in cut['parts'].values()}
    assert len(ends) == 1                              # all four parts end at the same moment


def test_a_voice_coming_in_after_another_sings_its_own_words(tmp_path):
    """The Ave verum's "in cruce": the alto comes in two beats after the soprano, with its own words. It sings them
    as written, not a rest until the soprano's next syllable."""
    from music21 import meter, note, stream
    def voice(name, written):
        part = stream.Part(); part.partName = name
        for bar in written:
            m = stream.Measure(); m.append(meter.TimeSignature('4/4')) if not part.getElementsByClass('Measure') else None
            for pitch, beats, word, syl in bar:
                n = note.Rest(quarterLength=beats) if pitch is None else note.Note(pitch, quarterLength=beats)
                if word:
                    n.addLyric(word); n.lyrics[0].syllabic = syl
                m.append(n)
            part.append(m)
        return part
    s = stream.Score()
    s.insert(0, voice('Soprano', [[('D5', 4, 'in', 'single')], [('E5', 4, 'cru', 'begin')], [('D5', 2, 'ce', 'end'), (None, 2, None, None)]]))
    s.insert(0, voice('Alto', [[(None, 4, None, None)], [(None, 2, None, None), ('A4', 2, 'in', 'single')],
                               [('B4', 1, 'cru', 'begin'), ('A4', 1, 'ce', 'end'), (None, 2, None, None)]]))
    path = tmp_path / 'entry.musicxml'
    s.write('musicxml', fp=str(path))
    alto = pipeline.build_parts(path, tmp_path / 'entry.json', bpm=60, literal=True)['parts']['Alto']
    sung = [(n[0], n[2]) for n in alto if n[0] is not None]
    assert sung[0] == (69, 'in')                       # its entry, on its own word
    assert [w for _, w in sung][1:] == ['cruce', 'cruce']


def _violin_ending(tmp_path, bar, name, **kw):
    """A one-violin score of a bar of crotchet As and then `bar` ([(pitch or None, quarters)]), read as the
    command line reads it: the last note's (start, length) in quarters."""
    from music21 import meter, note, stream
    part = stream.Part(); part.partName = 'Violin'
    for k, written in enumerate([[('A4', 1)] * 4, bar]):
        m = stream.Measure()
        if k == 0:
            m.append(meter.TimeSignature('4/4'))
        for pitch, q in written:
            m.append(note.Rest(quarterLength=q) if pitch is None else note.Note(pitch, quarterLength=q))
        part.append(m)
    s = stream.Score(); s.insert(0, part)
    path = tmp_path / f'{name}.musicxml'
    s.write('musicxml', fp=str(path))
    notes = pipeline.build_parts(path, tmp_path / f'{name}.json', bpm=60, **kw)['strings']['Violin']['notes']
    return notes[-1][0], notes[-1][1]


def test_a_pieces_last_note_is_held_into_the_rest_after_it_up_to_a_beat(tmp_path):
    """Players let a piece's last note sound rather than stop it on its written value (the Preludio's closing
    quaver): it takes the rest after it, but no more than a beat of it."""
    quaver_then_rest = [('A4', 1), ('A4', 1), ('A4', 1), ('E5', 0.5), (None, 0.5)]
    start, held = _violin_ending(tmp_path, quaver_then_rest, 'quaver')
    assert start == pytest.approx(7.0) and held == pytest.approx(1.0)               # a crotchet: to the bar's end
    long_rest = [('E5', 0.5), (None, 3.5)]
    assert _violin_ending(tmp_path, long_rest, 'long')[1] == pytest.approx(1.5)      # a beat more, not to the end
    to_the_line = [('A4', 1), ('A4', 1), ('E5', 2)]
    assert _violin_ending(tmp_path, to_the_line, 'line')[1] == pytest.approx(2.0)    # nothing after it: as written
    assert _violin_ending(tmp_path, long_rest, 'literal', literal=True)[1] == pytest.approx(0.5)   # as written


def test_transpose_moves_every_part(score, tmp_path):
    plain = pipeline.build_parts(score, tmp_path / 'a.json', bpm=72, literal=True)
    lower = pipeline.build_parts(score, tmp_path / 'b.json', bpm=72, literal=True, transpose=-2)
    first = lambda p, part: next(n[0] for n in p['parts'][part] if n[0] is not None)
    assert all(first(lower, part) == first(plain, part) - 2 for part in plain['parts'])
