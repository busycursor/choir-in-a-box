"""The Bach Violin Dataset as training data: a score-guided pitch measure on the GPU, note starts found again from
the audio, and each note's string and bowing from the score as the player would choose them."""
import numpy as np

from chorale.string_net import bach as B, features as F, strings4 as S4

SR = F.SR
hz = lambda m: 440 * 2 ** ((m - 69) / 12)


def tone(midi, seconds, cents=0.0):
    t = np.arange(int(seconds * SR)) / SR
    f = hz(midi) * 2 ** (cents / 1200)
    return sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 9)).astype(np.float32)


def test_the_score_guided_tracker_follows_a_notes_pitch_near_where_the_score_puts_it():
    y = np.concatenate([tone(69, 0.6, cents=20), tone(76, 0.6, cents=-30)])
    X = B.spectrum(y)
    T = X.shape[1]
    expected = np.where(np.arange(T) < T // 2, hz(69), hz(76))
    f0 = B.track(X, expected)
    a, b = int(0.3 * F.FRAME_HZ), int(0.9 * F.FRAME_HZ)
    assert abs(1200 * np.log2(f0[a] / hz(69)) - 20) < 12 and abs(1200 * np.log2(f0[b] / hz(76)) + 30) < 12


def test_a_notes_start_is_found_where_its_pitch_takes_over():
    y = np.concatenate([tone(69, 0.5), tone(72, 0.5)])                     # the change at 0.5 s
    X = B.spectrum(y)
    s = B.refine_start(X, hz(69), hz(72), guess=int(0.62 * F.FRAME_HZ))     # the dataset's estimate 120 ms late
    assert abs(s / F.FRAME_HZ - 0.5) < 0.03


def test_the_scores_notes_get_strings_and_bowing_as_the_player_would():
    # a line, a slur over two notes, then a three-note chord: G3 D4 B4 (one note to a string, rolled)
    notes = [(0, 24, 74), (24, 48, 76), (48, 72, 78), (72, 120, 55), (72, 120, 62), (72, 120, 71)]
    lay = B.layout(notes, slurs=[(24, 48)], tpq=24)
    line = [x for x in lay if x['top']]
    assert [x['new'] for x in line] == [True, True, False, True]           # the slurred note: a finger change
    chord = sorted((x for x in lay if x['onset'] == 72), key=lambda x: x['midi'])
    assert [x['string'] for x in chord] == [0, 1, 2]
    assert chord[0]['rolled'] and not chord[2]['rolled']


def test_a_recordings_top_end_is_measured():
    y = np.random.default_rng(0).standard_normal(SR * 2).astype(np.float32)
    spec = np.fft.rfft(y); spec[np.fft.rfftfreq(len(y), 1 / SR) > 12000] = 0   # a lossy encoder's wall at 12 kHz
    low = np.fft.irfft(spec, len(y)).astype(np.float32)
    assert 10000 < B.top_hz(low) < 14000 and B.top_hz(y) > 18000


def test_a_roll_takes_the_bow_from_whatever_it_was_playing():
    import numpy as np
    s4 = [S4.Note(0.0, 1.0, 3, np.full(40, hz(79)), True), S4.Note(0.0, 1.0, 2, np.full(40, hz(71)), True),
          S4.Note(0.8, 1.0, 0, np.full(10, hz(55)), True), S4.Note(0.8, 1.03, 1, np.full(10, hz(62)), True),
          S4.Note(1.0, 2.0, 3, np.full(40, hz(81)), True), S4.Note(1.0, 2.0, 2, np.full(40, hz(72)), True)]
    out = B.leave_for_rolls(s4, rolls=[0.8])
    assert all(n.end <= 0.8 + 1e-9 for n in out[:2])                         # the chord before left at the roll
    held = [S4.Note(0.0, 2.0, 3, np.full(80, hz(78)), True), S4.Note(0.0, 0.5, 2, np.full(20, hz(71)), True),
            S4.Note(0.5, 1.0, 2, np.full(20, hz(69)), True)]                  # a moving voice under a held note
    assert B.leave_for_rolls(held, rolls=[])[0].end == 2.0                     # no roll: nothing cut
    c = S4.curves(out, 'violin', int(2.5 * F.FRAME_HZ))
    assert c['bowed'].sum(0).max() <= 3


def test_a_movement_is_brought_to_the_level_the_other_connected_playing_sits_at():
    import numpy as np
    loud = np.r_[np.full(100, -20.0), np.full(100, -60.0)]
    mel = np.full((128, 200), -2.0, np.float32)
    mel2, loud2, g = B.level_match(mel, loud, target_p95=-33.0)
    assert abs(np.percentile(loud2[loud2 > loud2.max() - 40], 95) + 33.0) < 0.5 and abs(g + 13.0) < 0.5
    assert np.allclose(mel2[:, 0], -2.0 + g * np.log(10) / 20, atol=1e-4)         # the spectrogram moved with it
    assert mel2.min() >= B.MEL_FLOOR - 1e-6                                       # never under the mel's floor


def test_the_place_on_the_bow_runs_frog_to_tip_on_a_down_bow_and_back_on_an_up_bow():
    import numpy as np
    T = 60
    down = np.r_[np.ones(20), -np.ones(20), np.zeros(20)].astype(np.int8)
    start = np.zeros((4, T), np.uint8); start[2, 0] = S4.NEW_STROKE; start[2, 10] = S4.FINGER; start[2, 20] = S4.NEW_STROKE
    pos = B.bow_pos_of(down, start)
    assert pos[0] < 0.1 and pos[19] > 0.9 and pos[10] > pos[5]            # one down-bow over a slurred change
    assert pos[20] > 0.9 and pos[39] < 0.1                                # the up-bow back
    assert np.isnan(pos[45])                                              # no stroke known: unknown


def test_a_movements_tone_balance_is_brought_to_the_reference_smoothly_and_below_its_wall():
    import numpy as np
    from chorale.string_net import train as T
    centres = T.mel_centres()
    ref = np.full(128, -6.0)
    mel = np.full((128, 50), -6.0, np.float32); mel[centres > 4000] += 1.0       # 8.7 dB brighter up top
    out, eq = B.tone_match(mel, ref, top=12000.0)
    lt = lambda m: np.log(np.exp(2 * m).mean(1)) / 2
    mid = (centres > 5000) & (centres < 10000)
    assert np.abs(lt(out)[mid] - ref[mid]).max() < 0.3                           # brought to the reference
    assert np.allclose(out[centres > 12500], mel[centres > 12500])               # untouched above the wall
    below = centres < 12000                                                      # (above the wall: no content)
    assert np.abs(np.diff(eq[below])).max() < 1.0                                # smooth across the bands (dB)
