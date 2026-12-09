"""A trill written as its long note and termination is played as a trill."""
from chorale import trills

LINE = [(0.0, 0.25, 74, 'f', ''), (0.25, 0.25, 76, 'f', ''), (0.5, 0.75, 76, 'f', ''), (1.25, 0.125, 74, 'f', ''),
        (1.375, 0.125, 76, 'f', ''), (1.5, 0.5, 78, 'f', ''), (2.0, 1.0, 83, 'f', '')]


def test_the_figure_is_found_and_only_it():
    assert trills.figures(LINE) == [2]
    plain = [(0.0, 0.75, 76, 'f', ''), (0.75, 0.25, 74, 'f', ''), (1.0, 1.0, 76, 'f', '')]
    assert trills.figures(plain) == []


def test_the_long_note_becomes_the_note_above_and_itself_in_alternation_under_one_bow():
    notes, slurs = trills.played(LINE, [], 92)
    trill = [n for n in notes if 0.5 - 1e-9 <= n[0] < 1.25 - 1e-9]
    assert len(trill) % 2 == 0 and len(trill) >= 4
    assert [n[2] for n in trill[:2]] == [78, 76] and trill[-1][2] == 76          # from the note above, ending on itself
    assert abs(sum(n[1] for n in trill) - 0.75) < 1e-9 and all(n[3] == 'f' for n in trill)
    assert 0.06 < trill[0][1] * 60 / 92 < 0.1                                      # about 75 ms a note
    assert slurs == [[0.5, 1.375]]                                                 # the trill and its termination, one bow
    assert [n for n in notes if n[0] >= 1.25 - 1e-9] == LINE[3:]
