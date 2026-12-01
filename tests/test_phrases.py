from chorale.sing_parts import MAX_PHRASE, target


def line(words, secs=MAX_PHRASE / 12, midi=67):   # 18 notes: half again the longest phrase
    return [[midi, secs, w, 'ˈa', 2, 0, 1] for w in words]


def sung(segments):
    return [[w for w in s['text'].split() if w != '<SP>'] for s in segments]


def test_a_long_phrase_splits_where_a_line_of_the_lyric_starts():
    notes = [[None, 1.0, None, None, 1, None, None]] + line([f'a{k}' for k in range(9)]) + line([f'b{k}' for k in range(9)])
    plain = sung(target(notes, 0))
    assert plain[0][-1] != 'a8' and len(plain) == 2           # without line marks: split at the first word past MAX_PHRASE
    marked = sung(target(notes, 0, [10]))                       # row 10: b0, the second line's first word
    assert marked == [[f'a{k}' for k in range(9)], [f'b{k}' for k in range(9)]]


def test_a_line_too_near_the_phrase_start_is_not_where_it_splits():
    notes = [[None, 1.0, None, None, 1, None, None]] + line([f'w{k}' for k in range(18)])
    assert sung(target(notes, 0, [2])) == sung(target(notes, 0))   # w1, a note in: too short a first phrase
