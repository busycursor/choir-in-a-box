from chorale import __main__ as cli


def test_a_score_is_sung_at_its_own_tempo_when_none_is_given(tmp_path, capsys):
    from music21 import stream, note, meter, tempo
    s = stream.Score()
    for name, midi in (('Soprano', 72), ('Alto', 67), ('Tenor', 60), ('Bass', 48)):
        p = stream.Part(); p.partName = name; p.append(meter.TimeSignature('4/4'))
        n = note.Note(midi, quarterLength=4); n.lyric = 'Ah'; p.append(n)
        s.insert(0, p)
    s.parts[0].insert(0, tempo.MetronomeMark(number=69))
    path = tmp_path / 'marked.musicxml'; s.write('musicxml', fp=str(path))
    out = cli.sing(str(path), {'out': str(tmp_path / 'render'), 'choir': 'quartet'}, dry=True)
    import json
    assert json.loads((out / 'parts.json').read_text())['bpm'] == 69
    assert ' 69 bpm' in capsys.readouterr().out
