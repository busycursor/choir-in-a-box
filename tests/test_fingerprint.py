"""A saved string part is named for what its sound comes from: the notes as played, the code that turns them into
sound (by what it does, not how it is written or where it lives) and the data it reads."""
from pathlib import Path

import numpy as np

from chorale import fingerprint
from chorale.string_player import Played


def _code_of(tmp: Path, name: str, text: str) -> str:
    tmp.mkdir(parents=True, exist_ok=True)
    f = tmp / name
    f.write_text(text)
    return fingerprint.code([f])


def test_comment_does_not_change_code(tmp_path):
    a = _code_of(tmp_path / 'a', 'm.py', 'X = 1\ndef f(y):\n    return y + X\n')
    b = _code_of(tmp_path / 'b', 'm.py', '"""A module."""\n# a comment\nX = 1   # one\n\n\ndef f(y):\n    """Add."""\n'
                 '    return y + X\n')
    assert a == b


def test_import_move_does_not_change_code(tmp_path):
    a = _code_of(tmp_path / 'a', 'm.py', 'from a.b.c import x\nimport a.b.c\n')
    b = _code_of(tmp_path / 'b', 'm.py', 'from d.c import x\nimport d.c\n')
    assert a == b


def test_constant_change_changes_code(tmp_path):
    assert _code_of(tmp_path / 'a', 'm.py', 'X = 1\n') != _code_of(tmp_path / 'b', 'm.py', 'X = 2\n')


def _note(cents0=0.0):
    return Played(start=0.0, end=1.0, midi=69, cents=np.array([cents0, 0.0]), level=np.array([0.5, 0.5]), down=True,
                  string=2, events=[])


def test_played_detects_one_cent():
    assert fingerprint.played([[_note()]]) == fingerprint.played([[_note()]])
    assert fingerprint.played([[_note()]]) != fingerprint.played([[_note(1.0)]])


def test_files_by_name_size_and_small_contents(tmp_path):
    d = tmp_path / 'data'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'map.json').write_text('{"a": 1}')
    first = fingerprint.files([d])
    (d / 'map.json').write_text('{"a": 2}')
    assert fingerprint.files([d]) != first
