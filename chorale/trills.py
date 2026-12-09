"""Trills a score writes without the sign.

Bach often writes a cadential trill as its long note followed by its termination spelt out: a note of a dotted eighth
or more, then two quick notes (the step below, and the note again) leading up to the next note. A player trills that
long note: the note above and the note itself in quick alternation, beginning on the note above, under one bow with
the termination. Played as the bare long note it sounds like a note waiting for its ornament.
"""
TRILL_NOTE_S = 0.075      # seconds a note of the trill lasts (as the accompanist's cadential trill)
LONG_Q = 0.75             # the trilled note: a dotted eighth or longer
QUICK_Q = 0.13            # the termination's two notes: this short or shorter


def figures(notes):
    """Indices of the long notes that are trills written out: (o, length, midi, ...) rows in order, one line."""
    out = []
    for i in range(len(notes) - 3):
        a, b, c, d = notes[i:i + 4]
        if a[2] is None or b[2] is None or c[2] is None or d[2] is None:
            continue
        if a[1] >= LONG_Q - 1e-6 and b[1] <= QUICK_Q and c[1] <= QUICK_Q and c[2] == a[2] and a[2] - b[2] in (1, 2) \
                and d[2] - a[2] in (1, 2) and abs(a[0] + a[1] - b[0]) < 1e-6:
            out.append(i)
    return out


def played(notes, slurs, bpm):
    """(notes, slurs) with each written-out trill played: its long note as the note above (the note the figure
    leads to) and itself in alternation, an even number of notes so that it ends on itself, one slur over the trill
    and its termination."""
    notes, slurs = list(notes), [list(s) for s in slurs]
    for i in reversed(figures(notes)):
        o, length, midi, *rest = notes[i]
        above = notes[i + 3][2]
        count = max(2, 2 * int(round(length * 60.0 / bpm / TRILL_NOTE_S / 2)))
        each = length / count
        notes[i:i + 1] = [(o + k * each, each, above if k % 2 == 0 else midi, *rest) for k in range(count)]
        slurs.append([o, notes[i + count + 1][0]])
    return notes, sorted(slurs)
