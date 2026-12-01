import numpy as np

from chorale import console, registration
from chorale.accompany import Note


def test_the_period_comes_from_the_composer_or_their_dates():
    assert registration.style_of({'composer': 'Gabriel Fauré'}) == 'french_romantic'
    assert registration.style_of({'composer': 'J. S. Bach'}) == 'baroque'
    assert registration.style_of({'marks': {'Organ': {'words': [[0, 'someone (1835-1901)']]}}}) == 'french_romantic'


def test_a_hand_is_free_where_its_own_staff_breaks():
    notes = [Note(0, 1, 60, 0.7, 'manual'), Note(1.5, 2.5, 62, 0.7, 'manual'), Note(0, 3, 48, 0.7, 'manual-lh')]
    gaps = registration.hand_gaps(notes, 0.15)
    assert len(gaps) == 1 and 1.0 < gaps[0] < 1.5


def test_the_tune_stays_on_a_held_note_over_a_moving_figure():
    held = Note(0, 2, 72, 0.7, 'manual')
    figure = [Note(t, t + 0.25, m, 0.7, 'manual') for t, m in zip(np.arange(0, 2, 0.25), [60, 64, 67, 64] * 2)]
    assert registration.melody([held] + figure) == [held]


def test_a_stop_change_is_heard_at_the_console():
    sound, wind = console.render([Note(0.5, 1.5, 60, 0.7, 'manual')], [(1.0, 3, 'hand')], None, 3.0)
    near = np.abs(sound[int(0.95 * console.SR):int(1.4 * console.SR)]).max()
    before = np.abs(sound[int(0.2 * console.SR):int(0.45 * console.SR)]).max()
    assert near > 3 * before and wind.shape[0] == sound.shape[0]


def test_sections_begin_where_the_choir_comes_in_and_at_marked_changes():
    parts = {'lead_in': 0.0, 'phrases': [[10.0, 20.0]],
             'parts': {'Bass': [[None, 10.0], [48, 10.0], [None, 15.0], [50, 5.0]]},
             'marks': {'Organ': {'words': [[44.0, 'dolce']]}}}
    starts = registration.section_starts(parts, None, lambda a, b: (a, b))
    assert 0.0 in starts and 10.0 in starts and 35.0 in starts and 44.0 in starts
