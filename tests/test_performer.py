import numpy as np

from chorale import performer
from chorale.accompany import Note


def line(pairs, start=0.0, voice='rh'):
    """(seconds, midi) notes one after another."""
    out, t = [], start
    for secs, m in pairs:
        out.append(Note(t, t + secs, m, 0.7, voice)); t += secs
    return out


EASY = line([(0.5, m) for m in [60, 62, 64, 65, 67, 65, 64, 62] * 2])                       # slow steps
# the right hand leaping two octaves at 32nds while the left is busy with its own running line
HARD = sorted(line([(0.0625, m) for m in [72, 96, 74, 98, 76, 100, 77, 101] * 4], start=10.0)
              + line([(0.083, m) for m in [48, 50, 52, 53, 55, 53, 52, 50] * 3], start=10.0, voice='lh'), key=lambda n: n.start)


def faults(played, written):
    """How many written notes weren't played: no note of that pitch within 30 ms of where it was written."""
    return sum(1 for w in written if not any(p.midi == w.midi and abs(p.start - w.start) < 0.03 for p in played))


def lateness(played, written):
    """Each written note's nearest played note of its pitch, how late."""
    return [min((p.start - w.start for p in played if p.midi == w.midi), key=abs) for w in written]


def test_a_fine_player_plays_what_is_comfortable_exactly():
    assert faults(performer.perform(EASY, 1.0, 0), EASY) == 0


def test_even_a_fine_player_cant_make_leaps_no_hand_can_make_in_time():
    leaps = [n for n in HARD if n.voice == 'rh']
    assert faults(performer.perform(HARD, 1.0, 0), leaps) > 0.25 * len(leaps)   # late, or let go to stay with the beat


def test_faults_land_where_the_music_is_hard():
    for skill in (0.6, 0.3):
        played = performer.perform(EASY + HARD, skill, 1)
        easy, hard = [n for n in played if n.start < 9.5], [n for n in played if n.start >= 9.5]
        assert faults(hard, HARD) / len(HARD) > 3 * max(faults(easy, EASY), 1) / len(EASY)


# middling: the right hand in octave leaps at 16ths, the left walking in eighths
MIDDLING = sorted(line([(0.125, m) for m in [72, 84, 74, 86, 76, 88, 77, 89] * 3])
                  + line([(0.25, m) for m in [48, 50, 52, 53, 55, 53, 52, 50] * 2], voice='lh'), key=lambda n: n.start)


def test_a_weaker_player_fails_more_on_the_same_passage():
    count = [sum(faults(performer.perform(MIDDLING, s, seed), MIDDLING) for seed in range(5)) for s in (1.0, 0.6, 0.3)]
    assert count[0] <= count[1] < count[2]


def test_a_tenth_is_struck_together_a_chord_wider_than_the_hand_is_rolled():
    spread = lambda notes: max(n.start for n in notes) - min(n.start for n in notes)
    tenth = [Note(0, 1, 60, 0.7, 'rh'), Note(0, 1, 76, 0.7, 'rh')]                       # C4 to E5
    assert spread(performer.perform(tenth, 1.0, 0)) < 0.02
    wide = [Note(0, 1, 36, 0.7, 'rh'), Note(0, 1, 55, 0.7, 'rh'), Note(0, 1, 79, 0.7, 'rh'),
            Note(0, 1, 40, 0.7, 'rh'), Note(0, 1, 76, 0.7, 'rh'), Note(0, 1, 43, 0.7, 'rh'),
            Note(0, 1, 72, 0.7, 'rh'), Note(0, 1, 48, 0.7, 'rh'), Note(0, 1, 67, 0.7, 'rh'),
            Note(0, 1, 52, 0.7, 'rh'), Note(0, 1, 64, 0.7, 'rh')]                       # 11 notes over 3+ octaves
    assert spread(performer.perform(wide, 1.0, 0)) > 0.02


def test_notes_never_come_before_the_piece():
    for skill in (1.0, 0.3, 0.05):
        assert min(n.start for n in performer.perform(EASY + HARD, skill, 3)) >= 0


def test_the_feet_play_the_pedal():
    pedal = line([(0.5, m) for m in [36, 43, 38, 41]], voice='pedal')
    played = performer.perform(pedal, 1.0, 0)
    assert [n.voice for n in played] == ['pedal'] * 4 and faults(played, pedal) == 0


def test_the_same_seed_plays_the_same():
    assert performer.perform(EASY + HARD, 0.4, 7) == performer.perform(EASY + HARD, 0.4, 7)


C_MAJOR, E_FLAT = [0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]
STEADY = line([(0.25, m) for m in [60, 62, 64, 65, 67, 65, 64, 62] * 12])   # 24 s of the same easy figure


def wandering(n, seed=0):
    """A line that never repeats itself (so nothing in it becomes familiar): a seeded walk through C major."""
    rng, m, out = np.random.default_rng(seed), 60, []
    for _ in range(n):
        m = int(np.clip(performer.scale_step(m, int(rng.choice([-2, -1, 1, 2])), C_MAJOR), 55, 79)); out.append((0.25, m))
    return line(out)


def test_the_opening_is_played_best_and_a_weak_player_gets_worse():
    music = wandering(96)
    half = music[len(music) // 2].start
    first = second = 0
    for seed in range(6):
        played = performer.perform(music, 0.3, seed, C_MAJOR)
        first += faults([n for n in played if n.start < half], [n for n in music if n.start < half])
        second += faults([n for n in played if n.start >= half], [n for n in music if n.start >= half])
    assert first < second


def test_skill_zero_is_bad_all_the_way_and_nothing_lifts_it():
    assert performer.effective(0.0, 0.0, 1.0) == performer.effective(0.0, 1.0, 0.0) == 0.0
    assert performer.effective(0.5, 0.5, 1.0) > performer.effective(0.5, 0.5, 0.0)   # the bit they know


def test_music_heard_before_in_the_piece_is_familiar():
    chords = [[n] for n in STEADY]
    known = performer.familiarity(chords)
    assert known[0] == 0.0 and known[-10] == 1.0


def test_misreading_follows_the_key():
    rng = np.random.default_rng(0)
    reads = {performer.misread(61, rng, 0.0, C_MAJOR) for _ in range(200)}   # C sharp in C major: read as C or D
    assert reads <= {61, 60, 62} and len(reads) > 1
    rng = np.random.default_rng(0)
    reads = {performer.misread(63, rng, 0.0, E_FLAT) for _ in range(400)}    # E flat in E flat: its flat forgotten, E
    assert reads <= {63, 64} and 64 in reads


def test_a_key_never_sounds_again_faster_than_it_can_be_repeated():
    for skill in (1.0, 0.0):
        played = performer.perform(STEADY + HARD, skill, 5, C_MAJOR)
        last = {}
        for n in sorted(played, key=lambda n: n.start):
            assert n.start - last.get(n.midi, -9) >= performer.MIN_RESTRIKE[0] - 1e-9
            last[n.midi] = n.start


def test_a_player_who_cant_play_it_gives_up_partway():
    rng, piece = np.random.default_rng(1), wandering(400)               # a hundred seconds
    kept = performer.give_up(piece, 0.0, rng)
    assert max(n.start for n in kept) < piece[-1].start - 20         # stops well before the end
    assert performer.give_up(STEADY, 0.5, rng) == STEADY             # a player who can play it doesn't


def test_a_crack_catches_a_key_a_finger_can_reach():
    assert performer.caught(64, 1) == 65 and performer.caught(60, 1) == 62    # E brushes F; C brushes D, not C sharp
    assert performer.caught(61, -1) == 60                                     # off a black key onto the white below


def test_an_arpeggio_in_one_hand_position_doesnt_crack():
    arpeggio = line([(0.25, m) for m in [60, 64, 67, 72, 67, 64] * 16])      # the hand never has to move
    for seed in range(4):
        played = sorted(performer.perform(arpeggio, 0.4, seed, C_MAJOR), key=lambda n: n.start)
        brushed = [b for a, b in zip(played, played[1:]) if b.start - a.start < 0.005 and b.midi != a.midi]
        assert len(brushed) <= 1


def test_a_wrong_key_is_one_a_hand_lands_on_in_c_major_white_keys():
    leaps = line([(0.125, m) for m in [48, 72, 50, 74, 52, 76] * 10])         # too fast for a weak player
    played = performer.perform(leaps, 0.2, 1, C_MAJOR)
    assert all(n.midi % 12 in C_MAJOR for n in played)
