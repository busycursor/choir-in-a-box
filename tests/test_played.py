import numpy as np

from chorale import finish


def test_a_remix_plays_the_kept_accompaniment_back(tmp_path):
    calls = []
    def render(parts, instrument, seed):
        calls.append(seed)
        return (np.full((4, 2), seed, dtype=np.float32), 'seat', -10.0, 3.0)
    parts = {'bpm': 72, 'parts': {}}
    a = finish.played(tmp_path, render, parts, 'organ', 1)
    b = finish.played(tmp_path, render, parts, 'organ', 1)
    assert calls == [1]                       # played once, then played back
    assert np.array_equal(a[0], b[0]) and a[1:] == b[1:]
    c = finish.played(tmp_path, render, parts, 'organ', 2)
    assert calls == [1, 2] and c[0][0, 0] == 2   # another seed: played again
    assert len(list(tmp_path.glob('accompaniment-*.pkl'))) == 1   # only the latest kept
