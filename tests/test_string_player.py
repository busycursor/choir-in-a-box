import numpy as np

from chorale import string_player as sp


def test_a_note_can_be_stopped_on_every_string_that_reaches_it():
    assert sorted(sp.stops(69, 'violin')) == [(0, 14), (1, 7), (2, 0)]   # A4: G string high, D string, open A


def test_a_note_below_the_lowest_string_is_played_an_octave_up():
    assert sp.stops(52, 'violin') == sp.stops(64, 'violin')


def test_a_semitone_is_shorter_higher_up_the_string():
    assert sp.finger_mm('violin', 1) > sp.finger_mm('violin', 13) - sp.finger_mm('violin', 12)


def test_a_slur_is_one_stroke_and_separate_notes_alternate():
    s = sp.bow([0, 1, 2, 3], [1, 2, 3, 4], [0.6] * 4, [0, 0, None, None], 'violin', 1.0)
    assert [x.notes for x in s] == [[0, 1], [2], [3]] and [x.down for x in s] == [True, False, True]


def test_a_long_loud_slur_is_held_by_a_fine_player_and_split_by_a_weak_one():
    fine = sp.bow([0, 8], [8, 16], [0.9, 0.9], [0, 0], 'violin', 1.0)
    weak = sp.bow([0, 8], [8, 16], [0.9, 0.9], [0, 0], 'violin', 0.3)
    assert len(fine) == 1 and fine[0].level == 0.9 and fine[0].inner >= 1   # bow changed inside it, unheard
    assert len(weak) == 2


def test_a_downbeat_after_a_rest_is_taken_down_bow():
    s = sp.bow([0, 1, 2, 4], [1, 2, 3, 5], [0.6] * 4, [None] * 4, 'violin', 1.0, downbeats=[True, False, False, True])
    assert [x.down for x in s] == [True, False, True, True]   # the bow retaken in the rest, not left to alternate (up)


def test_a_grace_note_never_divides_by_zero():
    assert sp.bow([0, 0], [0, 1], [0.6, 0.6], [None, None], 'violin', 1.0)


def test_the_bow_needs_more_for_a_slur_slowed_by_a_rall():
    plain = sp.bow([0, 1], [1, 2], [0.9, 0.9], [0, 0], 'violin', 1.0)[0].length_mm
    slowed = sp.bow([0, 1.5], [1.5, 3.2], [0.9, 0.9], [0, 0], 'violin', 1.0)[0].length_mm
    assert slowed > plain


def test_a_scale_in_first_position_needs_no_shift():
    f = sp.finger([67, 69, 71, 72, 74], [None] * 5, 'violin')
    assert max(p for s, p in f) <= 5


def test_a_slur_stays_on_one_string_where_it_can():
    f = sp.finger([76, 77, 79, 81], [0, 0, 0, 0], 'violin')
    assert len({s for s, p in f}) == 1


def line(tmp_path, notes, bpm=60, name='Violino I'):
    """A sung line over one string part: notes [(midi or [midis], quarters)]."""
    from music21 import stream, note, chord, meter, tempo
    from chorale import pipeline
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    n = note.Note(72, quarterLength=sum(q for _, q in notes)); n.lyric = 'A'; sop.append(n)
    p = stream.Part(); p.partName = name; p.append(meter.TimeSignature('4/4'))
    for m, q in notes:
        p.append(note.Rest(quarterLength=q) if m is None else chord.Chord(m, quarterLength=q) if isinstance(m, list)
                 else note.Note(m, quarterLength=q))
    sop.insert(0, tempo.MetronomeMark(number=bpm))
    s.insert(0, sop); s.insert(0, p)
    path = tmp_path / 's.musicxml'; s.write('musicxml', fp=str(path))
    return pipeline.build_parts(path, tmp_path / 'parts.json', literal=True)


def test_a_fine_player_is_in_tune_on_an_easy_line(tmp_path):
    p = sp.perform(line(tmp_path, [(76, 2), (74, 2), (72, 4)]), 'Violino I', 0, 1, 1.0, 0)
    assert all(abs(float(x.cents[len(x.cents) // 2])) < 40 for x in p)


def test_a_weaker_player_is_later_and_less_in_tune_in_the_same_place(tmp_path):
    parts = line(tmp_path, [(69, 1), (93, 1)] * 6, bpm=120)   # A4 to A6 and back: a long shift every note
    fine, weak = (sp.perform(parts, 'Violino I', 0, 1, s, 0) for s in (1.0, 0.3))
    assert sum(abs(float(x.cents[3])) for x in weak) > sum(abs(float(x.cents[3])) for x in fine)
    late = lambda ps: sum(x.start for x in ps)
    assert late(weak) > late(fine)


def test_vibrato_on_a_long_note_and_none_on_a_short_one(tmp_path):
    p = sp.perform(line(tmp_path, [(76, 0.25), (74, 0.25), (72, 4)]), 'Violino I', 0, 1, 1.0, 0)
    import numpy as np
    long = p[-1].cents[30:] - p[-1].cents[30:].mean()
    spec = np.abs(np.fft.rfft(long)); hz = np.fft.rfftfreq(len(long), 1 / sp.CURVE_HZ)
    assert 4.5 <= hz[spec.argmax()] <= 7.5
    assert np.ptp(p[0].cents) < 10


def test_players_of_a_section_differ_a_little_and_the_same_seed_repeats(tmp_path):
    parts = line(tmp_path, [(76, 1), (74, 1), (72, 1), (71, 1)])
    a, b = (sp.perform(parts, 'Violino I', d, 3, 1.0, 0) for d in (0, 1))
    assert any(abs(x.start - y.start) > 1e-4 for x, y in zip(a, b))
    assert all(abs(x.start - y.start) < 0.03 for x, y in zip(a, b))
    again = sp.perform(parts, 'Violino I', 0, 3, 1.0, 0)
    assert [x.start for x in again] == [x.start for x in a] and all((x.cents == y.cents).all() for x, y in zip(again, a))


def test_a_chord_is_divided_across_the_section_and_a_lone_player_takes_the_top(tmp_path):
    parts = line(tmp_path, [([64, 72], 4)])
    assert {sp.perform(parts, 'Violino I', d, 2, 1.0, 0)[0].midi for d in (0, 1)} == {64, 72}
    assert sp.perform(parts, 'Violino I', 0, 1, 1.0, 0)[0].midi == 72


def test_a_very_weak_player_drops_the_bow_and_comes_back(tmp_path):
    parts = line(tmp_path, [(76, 1), (74, 1), (72, 1), (71, 1)] * 8)
    p = sp.perform(parts, 'Violino I', 0, 1, 0.05, 3)
    kinds = [k for x in p for k, _ in x.events]
    assert 'drop' in kinds
    assert p[-1].end > max(x.end for x in p if any(k == 'drop' for k, _ in x.events))   # back in after it


def test_a_weak_player_scratches_and_squeaks_where_a_fine_one_does_not(tmp_path):
    parts = line(tmp_path, [(62, 0.5), (79, 0.5)] * 16, bpm=132)   # fast crossings over a string, no shifts
    count = lambda s: sum(len(x.events) for x in sp.perform(parts, 'Violino I', 0, 1, s, 1))
    assert count(1.0) == 0 and count(0.2) > 0


def written_at(parts, key='Violino I'):
    """Each note's written time, by where it's written (a player may leave notes out)."""
    from chorale.accompany import clock
    at = clock(parts)
    return {round(o, 4): at(o, o)[0] for o, *_ in parts['strings'][key]['notes']}


def off_by(played, written):
    return [x.start - written[round(x.at_q, 4)] for x in played]


def test_a_fine_player_keeps_time_and_a_weak_one_wanders(tmp_path):
    parts = line(tmp_path, [(76, 1), (74, 1), (72, 1), (74, 1)] * 16, bpm=80)
    written = written_at(parts)
    off = lambda s: max(abs(d) for d in off_by(sp.perform(parts, 'Violino I', 0, 1, s, 2), written))
    assert off(1.0) < 0.03
    assert off(0.3) > 2 * off(1.0)


def test_a_section_follows_its_first_player_more_than_the_beat(tmp_path):
    parts = line(tmp_path, [(76, 1), (74, 1), (72, 1), (74, 1)] * 16, bpm=80)
    written = written_at(parts)
    lead, follow = (sp.perform(parts, 'Violino I', n, 3, 0.3, 2) for n in (0, 1))
    led = {round(x.at_q, 4): x.start for x in lead}
    to_lead = sum(abs(f.start - led[round(f.at_q, 4)]) for f in follow if round(f.at_q, 4) in led)
    to_beat = sum(abs(d) for f, d in zip(follow, off_by(follow, written)) if round(f.at_q, 4) in led)
    assert to_lead < to_beat


def test_a_weak_player_can_miscount_a_long_rest_and_find_the_place_again(tmp_path):
    notes = ([(76, 1)] * 4 + [(None, 8)]) * 6 + [(76, 1)] * 8
    parts = line(tmp_path, notes, bpm=80)
    written = written_at(parts)
    beat = 60 / 80
    worst = max(max(abs(d) for d in off_by(sp.perform(parts, 'Violino I', 0, 1, 0.15, s), written)) for s in range(6))
    assert worst > 0.5 * beat                       # somebody came in well off after a rest
    p = sp.perform(parts, 'Violino I', 0, 1, 0.15, 0)
    off = [abs(d) for d in off_by(p, written)]
    assert off[-1] < 0.5 * beat and off[-1] < 0.3 * max(off)   # and is finding the place again by the end


# Fixes from the whole-change review: each reproduces a finding.

def test_a_note_above_the_top_position_is_taken_an_octave_down_not_a_crash(tmp_path):
    assert sp.finger([64], [None], 'bass')
    assert sp.perform(line(tmp_path, [(84, 2)], name='Violoncello'), 'Violoncello', 0, 1, 1.0, 0)[0].midi == 72


def test_a_note_below_the_lowest_string_sounds_an_octave_up(tmp_path):
    assert [x.midi for x in sp.perform(line(tmp_path, [(52, 2), (64, 2)]), 'Violino I', 0, 1, 1.0, 0)] == [64, 64]


def test_a_fine_player_with_time_to_shift_doesnt_slide(tmp_path):
    p = sp.perform(line(tmp_path, [(57, 4), (83, 4)]), 'Violino I', 0, 1, 1.0, 0)
    assert abs(float(p[1].cents[0])) < 50


def test_a_grace_note_is_played_before_its_note_not_instead_of_it(tmp_path):
    from music21 import stream, note, meter, tempo
    from chorale import pipeline
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    n = note.Note(72, quarterLength=4); n.lyric = 'A'; sop.append(n); sop.insert(0, tempo.MetronomeMark(number=60))
    p = stream.Part(); p.partName = 'Violino I'; p.append(meter.TimeSignature('4/4'))
    p.append(note.Note(72, quarterLength=2)); p.append(note.Note(76).getGrace()); p.append(note.Note(74, quarterLength=2))
    s.insert(0, sop); s.insert(0, p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    parts = pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', literal=True)
    played = sp.perform(parts, 'Violino I', 0, 1, 1.0, 0)
    assert [x.midi for x in played] == [72, 76, 74]
    assert played[1].start < played[2].start


def slurred(tmp_path, notes, group, bpm):
    """A violin line of (midi, quarters), slurred in groups of `group` notes (0: separate)."""
    from music21 import stream, note, meter, tempo, spanner
    from chorale import pipeline
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    n = note.Note(72, quarterLength=sum(q for _, q in notes)); n.lyric = 'A'; sop.append(n)
    sop.insert(0, tempo.MetronomeMark(number=bpm))
    p = stream.Part(); p.partName = 'Violino I'; p.append(meter.TimeSignature('4/4'))
    xs = [note.Note(m, quarterLength=q) for m, q in notes]
    for x in xs:
        p.append(x)
    if group:
        for k in range(0, len(xs), group):
            p.insert(0, spanner.Slur(xs[k:k + group]))
    s.insert(0, sop); s.insert(0, p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    return pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', literal=True)


SCALE = [55, 57, 59, 60, 62, 64, 66, 67, 69, 71, 72, 74, 76, 78, 79, 81, 83, 84, 86, 88, 90, 91]


# 1.0 plays anything humanly possible: passagework professionals play cleanly gets no faults, no slides.
def clean(played):
    return not any(x.events for x in played) and all(abs(float(x.cents[0])) < 30 for x in played)


def test_a_fine_player_plays_a_three_octave_scale_in_sixteenths_cleanly(tmp_path):
    run = SCALE + SCALE[-2:0:-1]
    parts = slurred(tmp_path, [(m, 0.25) for m in run] + [(55, 1)], 4, 144)
    assert clean(sp.perform(parts, 'Violino I', 0, 1, 1.0, 0))


def test_a_fine_player_plays_arpeggios_across_the_strings_cleanly(tmp_path):
    arps = [55, 62, 71, 79, 57, 64, 72, 81, 59, 66, 74, 83, 60, 67, 76, 84] * 2
    parts = slurred(tmp_path, [(m, 0.25) for m in arps], 0, 104)
    assert clean(sp.perform(parts, 'Violino I', 0, 1, 1.0, 0))


def test_a_fine_player_plays_leaps_and_a_high_chromatic_run_cleanly(tmp_path):
    leaps = [69, 93, 71, 91, 72, 88, 74, 86, 76, 96, 67, 91, 64, 88, 62, 86]
    chrom = list(range(81, 97)) + list(range(96, 80, -1))
    parts = slurred(tmp_path, [(m, 0.5) for m in leaps] + [(m, 0.25) for m in chrom], 0, 104)
    assert clean(sp.perform(parts, 'Violino I', 0, 1, 1.0, 0))


def test_a_fine_player_plays_leaps_across_the_strings_at_sixteen_notes_a_second_cleanly_and_in_time(tmp_path):
    # F#5 to D7 and back at 16 notes a second: virtuosos play it (a skill-1 player plays anything humanly possible)
    parts = slurred(tmp_path, [(m, 0.125) for m in [78, 98] * 16], 8, 120)
    played = sp.perform(parts, 'Violino I', 0, 1, 1.0, 0)
    from chorale.accompany import clock
    at = clock(parts)
    assert clean(played) and max(abs(x.start - at(x.at_q, x.at_q)[0]) for x in played) < 0.03


def test_a_fine_player_holds_a_long_note_steady_changing_bow_unheard(tmp_path):
    p = sp.perform(line(tmp_path, [(72, 8)]), 'Violino I', 0, 1, 1.0, 0)[0]
    assert not p.events
    body = p.level[50:]
    assert float(np.abs(np.diff(body)).max()) * sp.LEVEL_DB < 0.2   # no step where the bow changes
    assert float(body.max() - body.min()) * sp.LEVEL_DB < 8.0        # a slow swell or fade, never a jump


# The body as a floor: invariants of the output, whatever the skill.
ARPS = [55, 62, 71, 79, 57, 64, 72, 81, 59, 66, 74, 83, 60, 67, 76, 84] * 2


def test_no_bow_changes_faster_than_the_players_arm(tmp_path):
    parts = slurred(tmp_path, [(m, 0.25) for m in ARPS], 0, 104)
    for skill in (1.0, 0.3, 0.1):
        lim = sp.Limits(skill)
        starts = [x.start for x in sp.perform(parts, 'Violino I', 0, 1, skill, 0) if not x.legato]
        jitter = 4 * lim.jitter * (1 + sp.LOAD_NOISE * 4)
        assert min(b - a for a, b in zip(starts, starts[1:])) > lim.bow_s - jitter


def test_a_weak_player_cant_keep_up_with_a_passage_too_fast_for_them(tmp_path):
    parts = slurred(tmp_path, [(m, 0.25) for m in ARPS] + [(55, 4)], 0, 104)
    fine, weak = (sp.perform(parts, 'Violino I', 0, 1, s, 0) for s in (1.0, 0.3))
    assert weak[-1].start - fine[-1].start > 0.5 or len(weak) < len(fine) - 4


def test_lateness_carries_into_the_next_bar(tmp_path):
    # a bar the weak player can't play in time, then a bar that's easy: they start the easy bar late
    parts = slurred(tmp_path, [(m, 0.25) for m in ARPS[:16]] + [(76, 1)] * 4, 0, 104)
    written = written_at(parts)
    p = sp.perform(parts, 'Violino I', 0, 1, 0.3, 0)
    easy = [d for x, d in zip(p, off_by(p, written)) if x.at_q >= 4]
    assert easy[0] > 0.1


def test_a_late_finger_on_a_new_bow_sounds_the_wrong_pitch_first(tmp_path):
    parts = slurred(tmp_path, [(m, 0.25) for m in ARPS], 0, 104)
    weak = sp.perform(parts, 'Violino I', 0, 1, 0.2, 0)
    assert any(abs(float(x.cents[0])) > 90 for x in weak)


def test_a_weak_hands_tuning_holds_across_a_position(tmp_path):
    # a scale in one position, played over and over: the hand's tuning is off the same way the whole time, so a
    # run's average error is far bigger than independent note-by-note errors would leave
    import numpy as np
    parts = slurred(tmp_path, [(m, 0.5) for m in [64, 66, 67, 69] * 8], 0, 200)
    leans, spreads = [], []
    for seed in range(6):
        p = sp.perform(parts, 'Violino I', 0, 1, 0.2, seed)
        errs = np.array([float(np.median(x.cents)) for x in p if x.string == 1])
        errs = errs[np.abs(errs) < 100]   # the tuning, not a finger down early (a smear)
        leans.append(abs(errs.mean())); spreads.append(errs.std() / np.sqrt(len(errs)))
    assert np.mean(leans) > 2 * np.mean(spreads)


def test_a_beginner_doesnt_vibrate(tmp_path):
    import numpy as np
    x = sp.perform(line(tmp_path, [(74, 4)]), 'Violino I', 0, 1, 0.2, 0)[0]
    settled = x.cents[int(0.6 * sp.CURVE_HZ):]
    assert np.ptp(settled) < 5


def test_a_weak_bow_doesnt_sweep_its_level(tmp_path):
    import numpy as np
    x = sp.perform(line(tmp_path, [(74, 4)]), 'Violino I', 0, 1, 0.3, 0)[0]
    body = x.level[int(0.1 * sp.CURVE_HZ):-int(0.1 * sp.CURVE_HZ)]
    # reversals of more than a dB (a weak player's heard bow change is a smaller, short dip)
    smooth = np.convolve(body, np.ones(60) / 60, mode='valid')
    turns, peak, trough, going = 0, smooth[0], smooth[0], 0
    for v in smooth:
        peak, trough = max(peak, v), min(trough, v)
        if going >= 0 and v < peak - 1 / sp.LEVEL_DB:
            turns += going == 1; going, trough = -1, v
        elif going <= 0 and v > trough + 1 / sp.LEVEL_DB:
            turns += going == -1; going, peak = 1, v
    assert turns <= 1   # a swell or fade along the stroke, not a dial turned up and down


def test_the_bigger_the_leap_the_further_a_weak_player_lands_off(tmp_path):
    import numpy as np
    # an octave and a half up the E string and back, against a step up it, same speed, many times
    (tmp_path / 'b').mkdir(); (tmp_path / 's').mkdir()
    big = slurred(tmp_path / 'b', [(m, 0.5) for m in [78, 96] * 12], 0, 100)
    small = slurred(tmp_path / 's', [(m, 0.5) for m in [78, 81] * 12], 0, 100)
    def off(parts, skill=0.1):
        return np.array([abs(float(np.median(x.cents))) for seed in range(4)
                         for x in sp.perform(parts, 'Violino I', 0, 1, skill, seed) if x.midi in (96, 81)])
    assert off(big).mean() > 2.5 * off(small).mean()
    assert (off(big) > 50).mean() > 0.4        # audibly off as often as not
    assert (off(big, 1.0) < 10).all()          # and a fine player lands it


def test_a_weak_player_slows_to_what_their_hands_can_do_not_further(tmp_path):
    # a long fast passage too hard for them, then a held note: they settle at the tempo their hands manage
    parts = slurred(tmp_path, [(m, 0.25) for m in ARPS * 3] + [(76, 4)], 0, 104)
    p = sp.perform(parts, 'Violino I', 0, 1, 0.1, 0)
    gaps = [b.start - a.start for a, b in zip(p, p[1:-1])]
    import numpy as np
    floor = sp.Limits(0.1).bow_s + sp.Limits(0.1).cross_s * 3   # the slowest a bow change and a wide crossing take
    assert np.median(gaps) < 2.5 * floor
    held = p[-1]
    assert held.end - held.start < 4 * (60 / 104) * 3   # the held note is held, not stretched without end


def test_a_fine_players_pitch_never_jumps_inside_a_note(tmp_path):
    # the study's hardest bars: every pitch change is a note change, none is heard inside a note
    import numpy as np
    leaps = [69, 93, 71, 91, 72, 88, 74, 86, 76, 96, 67, 91, 64, 88, 62, 86]
    parts = slurred(tmp_path, [(m, 0.25) for m in ARPS] + [(m, 0.5) for m in leaps], 0, 104)
    for x in sp.perform(parts, 'Violino I', 0, 1, 1.0, 0):
        assert np.abs(np.diff(x.cents)).max() < 15


def test_the_pace_settles_at_what_the_hands_manage(tmp_path):
    # a long chromatic run high up, too hard for a 0.1 player, then a held note
    chrom = list(range(81, 97)) + list(range(96, 80, -1))
    parts = slurred(tmp_path, [(m, 0.25) for m in chrom * 2] + [(88, 4)], 8, 104)
    p = sp.perform(parts, 'Violino I', 0, 1, 0.1, 0)
    gaps = sorted(b.start - a.start for a, b in zip(p, p[1:]))
    assert gaps[-1] < 4 * gaps[len(gaps) // 2]           # no stall far beyond the player's usual note
    assert p[-1].end - p[-1].start < 3 * 4 * 60 / 104     # the held note held at their pace, not without end


def test_a_lone_player_stops_a_double_stop_and_rolls_a_four_note_chord(tmp_path):
    parts = line(tmp_path, [([62, 69], 2), ([55, 62, 71, 79], 2)], bpm=60)   # D4+A4; G3 D4 B4 G5
    p = sp.perform(parts, 'Violino I', 0, 1, 1.0, 0)
    two = [x for x in p if abs(x.at_q - 0) < 1e-6]
    assert sorted(x.midi for x in two) == [62, 69] and len({round(x.start, 3) for x in two}) == 1   # together
    four = sorted([x for x in p if abs(x.at_q - 2) < 1e-6], key=lambda x: x.start)
    assert sorted(x.midi for x in four) == [55, 62, 71, 79]
    top, held = (x for x in four if x.midi in (79, 71))
    pair = [x for x in four if x.midi in (55, 62)]
    assert len({round(x.start, 6) for x in pair}) == 1 and pair[0].start < top.start < pair[0].end   # rolled in, bowed
    assert all(x.end - x.start < 0.3 for x in pair)                                                 # then left
    assert abs(top.start - held.start) < 1e-6 and len({x.string for x in four}) == 4                 # four strings


def test_a_section_still_shares_a_chord_out_and_an_unreachable_stop_is_left_out(tmp_path):
    parts = line(tmp_path, [([64, 72], 4)])
    assert {x.midi for d in (0, 1) for x in sp.perform(parts, 'Violino I', d, 2, 1.0, 0)} == {64, 72}
    wide = line(tmp_path / 'w' if (tmp_path / 'w').mkdir() is None else tmp_path, [([57, 96], 2)])   # A3 under C7
    assert [x.midi for x in sp.perform(wide, 'Violino I', 0, 1, 1.0, 0)] == [96]


# The bow's physics shapes the loudness even when the player aims for one level: a fine player evens it out, not away.
def _mid_level(x):
    n = len(x.level)
    return float(np.median(x.level[n // 4: 3 * n // 4]))


def test_at_one_dynamic_the_lowest_string_sounds_louder_than_the_top_one(tmp_path):
    p = sp.perform(line(tmp_path, [(55, 2), (88, 2)]), 'Violino I', 0, 1, 1.0, 0)   # G3 (G string), E6 (E string)
    g, e = sorted(p, key=lambda x: x.start)
    assert g.string == 0 and e.string == 3
    want = (sp.STRING_DB['violin'][0] - sp.STRING_DB['violin'][3]) / sp.LEVEL_DB
    assert abs((_mid_level(g) - _mid_level(e)) - want) < 0.02


def no_shaping(monkeypatch):
    """The bow's physics alone, without the player's shaping of a stroke or a long note."""
    monkeypatch.setattr(sp, 'STROKE_SWELL_DB', (0.0, 0.0))
    monkeypatch.setattr(sp, 'STROKE_TILT_DB', (0.0, 0.0))
    monkeypatch.setattr(sp, 'NOTE_SWELL_DB', (0.0, 0.0))
    monkeypatch.setattr(sp, 'NOTE_TILT_DB', (0.0, 0.0))


def test_a_fine_players_down_bow_fades_a_little_toward_the_tip_and_an_up_bow_grows(tmp_path, monkeypatch):
    no_shaping(monkeypatch)
    p = sorted(sp.perform(line(tmp_path, [(64, 3), (64, 3)]), 'Violino I', 0, 1, 1.0, 0), key=lambda x: x.start)
    down, up = p
    assert down.down and not up.down
    fall = lambda x: float(np.mean(x.level[20:40]) - np.mean(x.level[-40:-20])) * sp.LEVEL_DB   # dB, start to end
    assert 0.3 < fall(down) < 3.0 and -3.0 < fall(up) < -0.3


def test_separate_short_notes_take_a_faster_bow_and_sound_a_little_louder_than_long_ones(tmp_path, monkeypatch):
    no_shaping(monkeypatch)
    p = sorted(sp.perform(line(tmp_path, [(64, 2), (64, 0.25), (64, 0.25)]), 'Violino I', 0, 1, 1.0, 0),
               key=lambda x: x.start)
    gap = (_mid_level(p[1]) - _mid_level(p[0])) * sp.LEVEL_DB
    assert 0.5 < gap < 4.0


def test_the_physics_is_evened_out_more_by_a_better_player(tmp_path):
    parts = line(tmp_path, [(55, 2), (88, 2)])
    spread = lambda sk: abs(np.subtract(*[_mid_level(x) for x in sorted(sp.perform(parts, 'Violino I', 0, 1, sk, 0),
                                                                           key=lambda x: x.start)]))
    assert spread(1.0) < spread(0.3)


def test_a_fine_players_vibrato_differs_from_note_to_note_and_follows_the_bow(tmp_path):
    p = sorted(sp.perform(line(tmp_path, [(64, 2)] * 6), 'Violino I', 0, 1, 1.0, 0), key=lambda x: x.start)
    def width(x):
        c = x.cents[50:-20] - np.median(x.cents[50:-20])
        return float(np.percentile(np.abs(c), 90))
    w = np.array([width(x) for x in p])
    assert w.std() / w.mean() > 0.1                       # not one dial setting for every note


def marked(tmp_path, notes, dyns, pins=(), slur=None, bpm=60):
    """A violin line of (midi, quarters) with dynamics {note index: mark}, hairpins [(first, last, 'cresc'|'dim')],
    and one slur over notes [a, b]."""
    from music21 import stream, note, meter, tempo, dynamics, spanner
    from chorale import pipeline
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    n = note.Note(72, quarterLength=sum(q for _, q in notes)); n.lyric = 'A'; sop.append(n)
    sop.insert(0, tempo.MetronomeMark(number=bpm))
    p = stream.Part(); p.partName = 'Violino I'; p.append(meter.TimeSignature('4/4'))
    xs = [note.Note(m, quarterLength=q) for m, q in notes]
    at = 0.0
    for i, x in enumerate(xs):
        if i in dyns:
            p.insert(at, dynamics.Dynamic(dyns[i]))
        p.insert(at, x); at += x.quarterLength
    for a, b, kind in pins:
        p.insert(0, (dynamics.Crescendo if kind == 'cresc' else dynamics.Diminuendo)(xs[a], xs[b]))
    if slur:
        p.insert(0, spanner.Slur(xs[slur[0]:slur[1] + 1]))
    s.insert(0, sop); s.insert(0, p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    return pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', literal=True)


def test_a_crescendo_inside_one_slur_rises_through_it(tmp_path):
    parts = marked(tmp_path, [(64, 1)] * 4 + [(64, 2)], {0: 'p', 4: 'f'}, pins=[(0, 3, 'cresc')], slur=(0, 3))
    p = sorted(sp.perform(parts, 'Violino I', 0, 1, 1.0, 0), key=lambda x: x.start)
    rise = (_mid_level(p[3]) - _mid_level(p[0])) * sp.LEVEL_DB
    assert rise > 4.0                                     # one bow, still getting louder


def test_a_new_dynamic_is_reached_through_the_note_before_it_not_switched_on(tmp_path):
    parts = marked(tmp_path, [(64, 2), (64, 2)], {0: 'f', 1: 'p'})
    first, second = sorted(sp.perform(parts, 'Violino I', 0, 1, 1.0, 0), key=lambda x: x.start)
    n = len(first.level)
    fall = (np.mean(first.level[n // 10: n // 4]) - np.mean(first.level[-n // 4: -n // 10])) * sp.LEVEL_DB
    assert fall > 3.0                                     # easing toward the p before it comes
    jump = (first.level[-6] - second.level[6]) * sp.LEVEL_DB
    assert abs(jump) < 6.0                                # no cliff at the change


def test_each_stroke_has_its_own_shape_through_the_bow(tmp_path):
    p = sorted(sp.perform(line(tmp_path, [(64, 1)] * 12), 'Violino I', 0, 1, 1.0, 0), key=lambda x: x.start)
    tilt = [(np.mean(x.level[-30:-15]) - np.mean(x.level[15:30])) * sp.LEVEL_DB for x in p]
    assert np.std(tilt) > 1.0                             # some swell, some fade, as a violinist's strokes do


# "arpeggio": chords written as chords, played as the figure written out before them (Bach's Chaconne, bar 88 on)
def _arp_score():
    model = [(q * 0.125, 0.125, m, 'p', '') for q, m in enumerate([65, 62, 81, 62] * 2)]   # F4 D4 A5 D4, twice
    chord = [(0.0, 1.0, m, 'p', '') for m in (62, 65, 81)]                               # the chord it spells
    chords = [(1.0, 1.0, m, 'p', '') for m in (62, 64, 79)] + [(2.0, 1.0, m, 'p', '') for m in (62, 77)]
    after = [(3.0, 0.5, 74, 'p', ''), (3.5, 0.5, 76, 'p', '')]                            # a single line again
    slurs = [(0.0, 0.125), (0.25, 0.375), (0.5, 0.625), (0.75, 0.875)]
    return model + chord + chords + after, slurs


def test_chords_marked_arpeggio_are_played_as_the_figure_written_before_them():
    notes, slurs = _arp_score()
    out, out_slurs, shape = sp.arpeggios(notes, slurs, [(0.0, 'arpeggio')])
    at = lambda a, b: [m for o, d, m, *_ in sorted(out) if a - 1e-6 <= o < b - 1e-6]
    assert at(0, 1) == [65, 62, 81, 62] * 2                       # the written figure, as written (no chord over it)
    assert at(1, 2) == [64, 62, 79, 62] * 2                       # E4 D4 G5 D4: the same figure on the next chord
    assert at(2, 3) == [62, 62, 77, 62] * 2                       # two notes: the middle one taken by the lower
    assert at(3, 4) == [74, 76]                                   # written out again: played as written
    assert all(d == 0.125 for o, d, *_ in out if 1 <= o < 3)
    assert (1.0, 1.125) in out_slurs and (2.75, 2.875) in out_slurs   # bowed as the figure is: slurred in pairs
    assert shape[1.0] == shape[1.875] != shape[2.0]                  # each chord's figure is one shape of the hand


def test_a_figure_is_played_from_the_chord_held_under_the_fingers():
    # the hand stops the chord, one note to a string on neighbouring strings, and the bow rocks across them:
    # bar 89 (D4 E4 G5): open D, E on the G string, G on the A; bar 102 (D4 Bb4 G5): open D, Bb on the A, G on the E
    assert sp.chord_shape([62, 64, 79], 'violin') == {62: 1, 64: 0, 79: 2}
    assert sp.chord_shape([62, 70, 79], 'violin') == {62: 1, 70: 2, 79: 3}
    m = [64, 62, 79, 62] * 2
    got = sp.finger(m, [i // 2 for i in range(8)], 'violin', [0.13] * 8, strings=[{62: 1, 64: 0, 79: 2}[x] for x in m])
    assert [s for s, _ in got] == [0, 1, 2, 1] * 2


def test_a_double_stop_is_fingered_as_a_chord_not_its_top_alone(tmp_path):
    # G4 under E5: the open E with G4 two strings down can't be bowed together; a violinist takes E5 on the A string
    # over G4 on the D, and holds both. B4 D5 F#5 (Chaconne bar 180): all three stopped, none left out
    p = sp.perform(line(tmp_path, [([67, 76], 2), ([71, 74, 78], 2)]), 'Violino I', 0, 1, 1.0, 0)
    two = sorted((x for x in p if abs(x.at_q) < 1e-6), key=lambda x: x.midi)
    assert [x.midi for x in two] == [67, 76] and two[1].string - two[0].string == 1
    assert len({round(x.start, 4) for x in two}) == 1 and all(x.end - x.start > 1.0 for x in two)
    assert sorted(x.midi for x in p if abs(x.at_q - 2) < 1e-6) == [71, 74, 78]


def test_a_pitch_two_voices_share_is_one_note_of_the_figure():
    # Chaconne bar 204: D4 in two voices under D5 and G5 is a three-note chord, middle D5, not D4 twice
    notes = [(0.0, 1.0, m, 'p', '') for m in (62, 62, 74, 79)] + [(1.0, 0.5, 74, 'p', '')]
    out, _, _ = sp.arpeggios(notes, [], [(0.0, 'arpeggio')])
    assert [m for o, d, m, *_ in sorted(out) if o < 1] == [74, 62, 79, 62] * 2


def test_a_fine_players_long_notes_move_as_solo_violinists_do(tmp_path):
    # the Bach Violin Dataset's violinists (Garner, Ko, Kim, Telmanyi; 931 lone notes of 0.6 s and more, vibrato's
    # own wobble smoothed out): a median 7 dB within a note's middle, an arch that falls 1-2 dB by its end
    p = sorted(sp.perform(line(tmp_path, [(64 + (i % 5), 1.5) for i in range(40)]), 'Violino I', 0, 1, 1.0, 0),
               key=lambda x: x.start)
    def middle(x):
        n = len(x.level); return np.asarray(x.level[int(0.1 * n):int(0.9 * n)]) * sp.LEVEL_DB
    rng = [np.percentile(middle(x), 90) - np.percentile(middle(x), 10) for x in p]
    assert 5.0 < np.median(rng) < 9.5
    shape = np.median([np.interp(np.linspace(0, 1, 15), np.linspace(0, 1, len(middle(x))), middle(x) - middle(x).mean())
                       for x in p], 0)
    assert shape[7] - shape[-1] > 1.5
