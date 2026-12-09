"""A dynamic marked in most parts reaches the unmarked ones that play with them."""
from chorale import tutti


def _parts():
    # from bar 3 (quarter 8): three accompanying parts marked p in eighths, a bass unmarked in quarters, a solo
    # unmarked in sixteenths
    eighths = [8 + i * 0.5 for i in range(16)]
    onsets = dict(solo=[8 + i * 0.25 for i in range(32)], a=eighths, b=eighths, c=eighths, bass=[8.0, 9.0, 10.0, 11.0, 12.0])
    marks = dict(solo=[[0.0, 'f']], a=[[0.0, 'f'], [8.0, 'p']], b=[[0.0, 'f'], [8.0, 'p']], c=[[0.0, 'f'], [8.5, 'p']], bass=[[0.0, 'f']])
    return marks, onsets


def test_an_unmarked_bass_follows_the_accompaniment_and_the_solo_keeps_its_own():
    marks, onsets = _parts()
    assert tutti.follow(marks, onsets) == {'bass': [[8.0, 'p']]}


def test_a_mark_in_fewer_than_a_third_of_the_parts_stays_theirs():
    marks, onsets = _parts()
    marks['b'] = marks['c'] = [[0.0, 'f']]
    assert tutti.follow(marks, onsets) == {}


def test_a_part_with_its_own_mark_there_or_resting_is_left_alone():
    marks, onsets = _parts()
    marks['bass'] = [[0.0, 'f'], [8.0, 'mf']]
    assert tutti.follow(marks, onsets) == {}
    marks, onsets = _parts()
    onsets['bass'] = [40.0]
    assert tutti.follow(marks, onsets) == {}


def test_a_part_with_clearly_fewer_notes_in_a_bar_accompanies_and_a_tutti_has_no_accompaniment():
    sixteenths = lambda bar: [bar * 4 + i * 0.25 for i in range(16)]
    eighths = lambda bar: [bar * 4 + i * 0.5 for i in range(8)]
    # bar 0: the violin runs, the viola in eighths; bar 1: they change over; bar 2: both run; bar 3: the viola rests
    onsets = dict(violin=sixteenths(0) + eighths(1) + sixteenths(2) + sixteenths(3), viola=eighths(0) + sixteenths(1) + sixteenths(2))
    assert tutti.under(onsets, 4.0, 16.0) == {'violin': [[4.0, 8.0]], 'viola': [[0.0, 4.0]]}


def test_an_unmarked_opening_before_a_first_piano_is_the_forte_the_parts_return_to():
    marks = dict(a=[[16.0, 'p'], [20.0, 'f']], b=[[16.0, 'p'], [20.0, 'f']], c=[[40.0, 'p']])
    assert tutti.opening(marks) == 'f'
    assert tutti.opening(dict(a=[[0.0, 'p'], [8.0, 'f']], b=[[0.0, 'p']])) is None      # marked from the start
    assert tutti.opening(dict(a=[[16.0, 'f']], b=[[16.0, 'f']])) is None
