"""The instrument as four strings under one bow: the curves the renderer is given, from notes placed on strings,
the same for a player's performance and for a recording's notes."""
import numpy as np

from chorale.string_net import features as F, strings4 as S4

FR = F.FRAME_HZ
at = lambda s: int(round(s * FR))
hz = lambda m: 440 * 2 ** ((m - 69) / 12)


def note(start, end, midi, string, new=True):
    return S4.Note(start, end, string, np.array([hz(midi)]), new)


def test_a_note_is_bowed_on_its_string_and_nowhere_else():
    c = S4.curves([note(0.1, 0.5, 69, 2)], 'violin', at(1.0))
    assert c['bowed'][2, at(0.3)] == 1 and c['bowed'][[0, 1, 3], at(0.3)].sum() == 0
    assert abs(c['pitch'][2, at(0.3)] - 440) < 1 and c['pitch'][1, at(0.3)] == 0


def test_an_open_string_rings_on_until_it_is_played_again():
    # open A, then notes on the E string: the A string sounds on, the bow off it
    c = S4.curves([note(0.0, 0.3, 69, 2), note(0.3, 0.6, 76, 3), note(0.6, 0.9, 78, 3), note(1.2, 1.5, 69, 2)],
                  'violin', at(2.0))
    assert c['ring'][2, at(0.8)] == 1 and c['bowed'][2, at(0.8)] == 0 and abs(c['pitch'][2, at(0.8)] - 440) < 1
    assert c['ring'][2, at(1.3)] == 0 and c['bowed'][2, at(1.3)] == 1     # bowed again: no longer only ringing


def test_a_stopped_string_rings_until_the_hand_moves_away():
    # B4 stopped on the A string (2 semitones up), then notes on the E string near it, then a shift high up
    c = S4.curves([note(0.0, 0.3, 71, 2), note(0.3, 0.6, 77, 3), note(0.6, 0.9, 88, 3)], 'violin', at(1.5))
    assert c['ring'][2, at(0.45)] == 1                                     # the hand still there: the B rings
    assert c['ring'][2, at(0.75)] == 0                                     # the hand has gone up the E string


def test_a_note_starts_as_a_new_stroke_a_finger_change_or_unknown():
    c = S4.curves([note(0.0, 0.3, 69, 2, new=True), note(0.3, 0.6, 71, 2, new=False), note(0.6, 0.9, 72, 2, new=None)],
                  'violin', at(1.0))
    assert c['start'][2, at(0.0)] == S4.NEW_STROKE and c['start'][2, at(0.3)] == S4.FINGER and \
        c['start'][2, at(0.6)] == S4.UNKNOWN and c['start'][2].astype(bool).sum() == 3


def test_a_double_stop_is_one_frame_of_two_bowed_strings():
    c = S4.curves([note(0.0, 0.5, 74, 2), note(0.0, 0.5, 65, 1)], 'violin', at(1.0))
    assert c['bowed'][:, at(0.25)].tolist() == [0, 1, 1, 0]


def test_a_recordings_pitch_track_is_its_bowed_strings_pitch():
    track = np.linspace(440, 450, at(0.4))
    c = S4.curves([S4.Note(0.0, 0.4, 2, track, None)], 'violin', at(1.0))
    assert abs(c['pitch'][2, at(0.2)] - track[at(0.2)]) < 0.5


def test_a_recordings_notes_go_on_the_strings_the_fingering_search_chooses():
    from chorale.string_net import build as B
    onsets, freqs, lengths = [0.0, 0.5, 1.0], [hz(55), hz(69), hz(88)], [0.5, 0.5, 0.5]   # G3, A4, E6
    f0 = np.zeros(at(2.0)); f0[:at(1.5)] = 300.0
    notes = B.urmp_notes(onsets, freqs, lengths, f0, 'violin')
    assert notes[0].string == 0 and notes[2].string == 3 and all(n.new is None for n in notes)


def test_a_single_note_is_one_new_stroke_on_its_labelled_string():
    from chorale.string_net import build as B
    loud = np.concatenate([np.full(10, -90.0), np.full(80, -20.0), np.full(10, -90.0)])
    onset = np.zeros(100); onset[10] = 1
    f0 = np.where(loud > -60, 440.0, 0.0)
    (n,) = B.single_notes(dict(instrument='violin', string='2', technique='ordinario'), f0, loud, onset)
    assert n.string == 2 and n.new is True and abs(n.start - 10 / FR) < 1e-6 and abs(n.end - 90 / FR) < 0.05
    (n,) = B.single_notes(dict(instrument='violin', string='unknown', technique='ordinario'), f0, loud, onset)
    assert n.string in (1, 2)   # A4: the open A, or the D string, as the search places it


def test_a_pitch_tracker_glitch_below_the_open_string_is_the_notes_own_pitch():
    track = np.full(at(0.4), 440.0); track[5] = 220.0                       # an octave-down error on the A string
    c = S4.curves([S4.Note(0.0, 0.4, 2, track, None)], 'violin', at(1.0))
    assert abs(c['pitch'][2, 5] - 440) < 1


def test_a_recordings_overlapping_notes_end_where_the_next_begins():
    from chorale.string_net import build as B
    f0 = np.full(at(2.0), 400.0)
    notes = B.urmp_notes([0.0, 0.5], [hz(76), hz(62)], [0.55, 0.5], f0, 'violin')
    assert notes[0].end <= notes[1].start


def test_a_note_tracked_in_the_wrong_octave_takes_its_written_pitch():
    from chorale.string_net import build as B
    f0 = np.full(at(1.0), hz(57))                                            # A3 tracked for an A4
    (n,) = B.urmp_notes([0.0], [hz(69)], [0.5], f0, 'violin')
    assert abs(np.median(n.f0) - 440) < 1
    loud = np.full(100, -20.0); onset = np.zeros(100); onset[0] = 1
    (n,) = B.single_notes(dict(instrument='violin', string='2', technique='ordinario'), np.full(100, 220.0), loud,
                          onset, midi=69)
    assert abs(np.median(n.f0) - 440) < 1
    vib = np.full(100, 440.0) * 2 ** (0.3 * np.sin(np.arange(100)) / 12)  # vibrato, a third of a semitone: kept
    (n,) = B.single_notes(dict(instrument='violin', string='2', technique='ordinario'), vib, loud, onset, midi=69)
    assert np.allclose(n.f0, vib[:len(n.f0)])


def test_a_ringing_string_holds_the_notes_pitch_not_its_last_tracked_frame():
    track = np.full(at(0.3), 440.0); track[-1] = 300.0                      # the tracker sliding into the next note
    c = S4.curves([S4.Note(0.0, 0.3, 2, track, None), note(0.3, 0.6, 76, 3)], 'violin', at(1.0))
    assert c['ring'][2, at(0.45)] == 1 and abs(c['pitch'][2, at(0.45)] - 440) < 1


def test_a_performance_is_one_instrument_four_strings_and_the_bow(tmp_path):
    import sys
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
    from test_string_player import line
    from chorale import string_player as sp
    parts = line(tmp_path, [(69, 1), (71, 1), ([62, 69], 2)], bpm=60)    # A4, B4, then D4 and A4 together
    played = sp.perform(parts, 'Violino I', 0, 1, 1.0, 0)
    assert all(p.bow_pos is not None and len(p.bow_pos) == len(p.level) for p in played)
    assert all(0 <= p.bow_pos.min() and p.bow_pos.max() <= 1 for p in played)
    lo = min(p.start for p in played)
    for p in played:
        p.start -= lo; p.end -= lo
    c = S4.of_played(played, 'violin', at(5.0))
    chord = next(p for p in played if abs(p.at_q - 2) < 1e-6)
    t = at(chord.start + 0.5)
    assert c['bowed'][:, t].sum() == 2                                       # the double stop: two strings, one frame
    assert c['loud'][t] > -80 and c['down'][t] in (-1, 1) and 0 <= c['bow_pos'][t] <= 1
    assert np.isnan(c['contact'][t]) and np.isnan(c['speed'][t])           # unknown, as training knows them here
    assert c['labels'].shape == (at(5.0), 6)


def test_the_bow_never_holds_more_strings_than_it_can_and_leaves_a_chord_to_roll_the_next(tmp_path):
    import sys
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
    from test_string_player import line
    from chorale import string_player as sp
    parts = line(tmp_path, [([55, 62, 71, 79], 1), ([57, 64, 72, 81], 1), ([55, 62, 71, 79], 2)], bpm=60)
    played = sp.perform(parts, 'Violino I', 0, 1, 1.0, 0)
    lo = min(p.start for p in played)
    for p in played:
        p.start -= lo; p.end -= lo
    c = S4.of_played(played, 'violin', at(6.0))
    n = c['bowed'].sum(0)
    assert n.max() <= 3                                                    # two strings, three as it rolls over
    runs, k = [], 0
    for v in (n == 3):
        k = k + 1 if v else 0
        runs.append(k)
    assert max(runs) <= at(sp.ROLL_OVER_S) + 1                             # only for the roll-over
    assert c['ring'].sum() > 0                                             # the chord left rings on


def _played(events=(), seconds=1.0):
    from chorale import string_player as sp
    n = int(seconds * sp.CURVE_HZ)
    return sp.Played(0.0, seconds, 69, np.zeros(n), np.full(n, 0.5), True, 2, list(events), 0.0)


def test_a_bow_lifted_off_crossing_leaves_the_string_ringing():
    from chorale import sampler
    c = S4.of_played([_played([('gap', 0.0)])], 'violin', at(2.0))
    lifted = at(1.0 * sampler.GAP_KEEP)
    assert c['bowed'][2, lifted - 2] == 1 and c['bowed'][2, lifted + 2] == 0 and c['ring'][2, lifted + 2] == 1


def test_a_dropped_bow_stops_the_note_and_its_thud_is_heard(monkeypatch):
    from chorale.string_net import render as R
    c = S4.of_played([_played([('drop', 0.4)])], 'violin', at(2.0))
    assert c['bowed'][2, at(0.3)] == 1 and c['bowed'][2, at(0.5)] == 0
    monkeypatch.setattr(R, 'play_instrument_mel', lambda *a, **k: np.zeros((128, at(2.0))))
    monkeypatch.setattr(R, 'to_sound', lambda mel: np.zeros(mel.shape[1] * F.HOP, np.float32))
    y = R.play_instrument('any', [_played([('drop', 0.4)])], 'violin')
    assert np.abs(y[:int(0.39 * F.SR)]).max() == 0 and np.abs(y[int(0.4 * F.SR):int(0.6 * F.SR)]).max() > 0


def test_a_ringing_strings_loudness_dies_away_and_the_source_is_left_unsaid():
    from chorale.string_net import render as R
    c = S4.of_played([_played(seconds=0.5)], 'violin', at(2.0))
    end = at(0.5)
    assert c['ring'][2, end + 5] == 1
    rate = R.RING_DB_S['violin']
    assert c['loud'][end - 2] - 6 < c['loud'][end + 5] < c['loud'][end - 2]               # sounding, quieter
    assert abs((c['loud'][end + 5] - c['loud'][end + 15]) - rate * 10 / F.FRAME_HZ) < 1.5  # dying at the ring's rate
    assert (c['labels'][:, 5] == -1).all()                                                 # no source claimed


def test_a_performance_sends_what_training_shows_the_model():
    import dataclasses
    p = _played(seconds=0.5)
    c = S4.of_played([dataclasses.replace(p, contact=0.1, speed=0.3)], 'violin', at(1.0))
    t = at(0.25)
    assert c['labels'][t, 4] == -1                                    # the string label: dropped, as in training
    assert np.isnan(c['contact'][t]) and np.isnan(c['speed'][t])      # known in training only for marked notes
    assert np.isfinite(c['bow_pos'][t]) or p.bow_pos is None
    pont = dataclasses.replace(p, technique='sul_ponticello')
    c = S4.of_played([pont], 'violin', at(1.0))
    assert abs(c['contact'][t] - F.CONTACT['ponticello']) < 1e-6         # as the data marks sul ponticello
