import numpy as np

from chorale import room


def test_a_part_that_sang_nothing_mixes_as_silence():
    sr = room.SR
    t = np.arange(sr * 3) / sr
    voice = 0.3 * np.sin(2 * np.pi * 220 * t)
    seat = room.SECTIONS['Soprano']
    out = room.balanced([(voice, seat, 'Soprano'), (np.zeros(sr * 3), room.SECTIONS['Alto'], 'Alto')])
    assert all(np.isfinite(a).all() for a, _ in out)
    assert not out[1][0].any()
