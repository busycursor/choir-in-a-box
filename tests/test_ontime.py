import numpy as np

from chorale import ontime

SR = 24000


def voice(notes):
    """A voice-like line: (seconds, midi) per note, harmonics falling off, phase continuous."""
    f = np.concatenate([np.full(int(s * SR), 440 * 2 ** ((m - 69) / 12)) for s, m in notes])
    ph = 2 * np.pi * np.cumsum(f) / SR
    return sum(0.3 / k * np.sin(k * ph) for k in range(1, 8)).astype(np.float32)


def seg(notes):
    """The SoulX target those notes were asked as: a rest, then one syllable per note, no consonants."""
    durs = [0.5] + [s for s, _ in notes]
    return {'time': [0, int(sum(durs) * 1000)], 'duration': ' '.join(f'{d:.3f}' for d in durs),
            'note_pitch': ' '.join(['0'] + [str(m) for _, m in notes]), 'note_type': ' '.join(['1'] + ['2'] * len(notes)),
            'phoneme': ' '.join(['<SP>'] + ['en_AA1'] * len(notes))}


ASKED = [(0.6, 60), (0.6, 64), (0.6, 67), (0.8, 72)]
# sung: the second note 120 ms late, the third 100 ms early (the same total length)
SUNG = [(0.5, 0), (0.72, 60), (0.38, 64), (0.7, 67), (0.8, 72)]


def sung_audio():
    a = voice([(s, m) for s, m in SUNG if m]); return np.concatenate([np.zeros(int(0.5 * SR), np.float32), a])


def lateness(audio, s):
    return [m - b for m, b in ontime.arrivals(audio, SR, [s])]


def test_arrivals_are_found_where_they_were_sung():
    late = lateness(sung_audio(), seg(ASKED))
    assert len(late) == 4
    assert abs(late[1] - 0.12) < 0.03 and abs(late[2] + 0.10) < 0.03


def test_a_fine_choir_lands_on_the_beat():
    fixed = ontime.ontime(sung_audio(), SR, [seg(ASKED)], skill=1.0)
    assert len(fixed) == len(sung_audio())
    assert all(abs(d) < 0.04 for d in lateness(fixed, seg(ASKED)))   # from 120 and 100 ms off


def test_a_poorer_choir_keeps_some_of_the_drift():
    half = lateness(ontime.ontime(sung_audio(), SR, [seg(ASKED)], skill=0.6), seg(ASKED))
    assert 0.03 < half[1] < 0.11


def test_the_weakest_choirs_are_left_as_sung():
    a = sung_audio()
    assert ontime.ontime(a, SR, [seg(ASKED)], skill=0.2) is a


def test_a_move_that_would_stretch_too_far_is_left_alone():
    pts = ontime.plan([(1.0, 1.4)], 1.0, 1.5)   # 400 ms early with 100 ms to go: far too much squeeze
    assert pts[1] == (1.0, 1.0)


def test_wsola_through_an_unchanged_map_changes_nothing_audible():
    a = sung_audio()
    b = ontime.wsola(a, SR, [(0, 0), (len(a) / SR, len(a) / SR)])
    mid = slice(SR, len(a) - SR)
    assert np.sqrt(np.mean((a[mid] - b[mid]) ** 2)) < 0.01 * np.sqrt(np.mean(a[mid] ** 2)) + 1e-3
