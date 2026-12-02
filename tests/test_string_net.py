import numpy as np
import torch

from chorale.string_net import features as F


def test_a_frame_of_loudness_for_every_mel_frame():
    x = np.random.default_rng(0).normal(0, 0.1, F.SR * 2)
    pad = (F.N_FFT - F.HOP) // 2
    assert len(F.loudness(x)) == 1 + (len(x) + 2 * pad - F.N_FFT) // F.HOP


def test_an_orchidea_name_gives_its_labels():
    lab = F.orchidea_labels('Strings/Violin+sordina/ordinario/Vn+S-ord-A4-pp-2c-N.wav')
    assert lab['instrument'] == 'violin' and lab['mute'] == 'sordina' and lab['technique'] == 'ordinario'
    assert lab['midi'] == 69 and lab['string'] == '2'   # OrchideaSOL's 2nd from the top, the A string
    assert F.orchidea_labels('Strings/Violoncello/pizzicato_secco/Vc-pizz-sec-C2-mf-4c-N.wav')['technique'] == 'pizzicato'
    assert F.orchidea_labels('Winds/Flute/ordinario/Fl-ord-A4-mf-N-N.wav') is None


def test_a_good_sounds_label_is_its_fault():
    assert F.goodsounds_fault('good-sound') == 'none'
    assert F.goodsounds_fault('bad-attack-pressure') == 'attack-pressure'
    assert F.goodsounds_fault('bad-timbre-errors') == 'timbre-errors'
    assert F.goodsounds_fault('scale-bad-timbre-staccato') == 'timbre'


def test_a_pitch_track_is_silent_where_it_is_unpitched():
    t = np.array([0.0, 0.5, 1.0, 1.5]); hz = np.array([0.0, 440.0, 440.0, 0.0])
    f = F.from_track(t, hz, int(2 * F.FRAME_HZ))
    assert f[0] == 0 and abs(f[int(0.75 * F.FRAME_HZ)] - 440) < 1 and f[-1] == 0


def test_a_single_note_starts_where_it_comes_up():
    loud = np.concatenate([np.full(20, -90.0), np.linspace(-90, -10, 10), np.full(50, -10.0)])
    on = F.single_note_onset(loud)
    assert on.sum() == 1 and 20 <= int(np.argmax(on)) <= 30


def test_the_model_takes_guides_and_unknown_labels():
    from chorale.string_net.model import StringNet, frame_guide, sample
    net = StringNet(width=64, depth=2, heads=4)
    B, T = 2, 40
    g = frame_guide(torch.full((B, T), 440.0), torch.full((B, T), -20.0), torch.zeros(B, T))
    lab = torch.tensor([[0, 0, 0, 0, 0, 0], [-1, -1, -1, -1, -1, -1]])
    assert net(torch.randn(B, T, 128), torch.rand(B), g, lab).shape == (B, T, 128)
    assert sample(net, g, lab, steps=2).shape == (B, T, 128)


def test_a_performance_becomes_frame_curves(monkeypatch):
    from chorale.string_net import render as R
    from chorale.string_player import Played, CURVE_HZ
    monkeypatch.setattr(R, 'loudness_of_marks', lambda inst: {'pp': -40.0, 'mf': -25.0, 'ff': -15.0})
    n = int(0.5 * CURVE_HZ)
    played = [Played(0.0, 0.5, 69, np.zeros(n), np.full(n, 0.55), True, 2, []),
              Played(1.0, 1.5, 81, np.full(n, 10.0), np.full(n, 0.85), False, 3, [])]
    played[1].events, played[1].fault_s = [('scratch', 0.0)], 0.2
    f0, loud, onset, labels = R.curves_of_played(played, 'violin')
    at = lambda s: int(s * F.FRAME_HZ)
    assert abs(f0[at(0.25)] - 440) < 1 and abs(f0[at(1.25)] - 880 * 2 ** (10 / 1200)) < 1
    assert loud[at(0.9)] < loud[at(0.6)] < loud[at(0.45)]     # between them the first note dies away
    assert abs(loud[at(0.25)] + 25) < 0.5 and abs(loud[at(1.25)] + 15) < 0.5
    assert onset[at(0.0)] == 1 and onset[at(1.0)] == 1 and onset.sum() == 2
    assert F.STRINGS[labels[at(0.25), 4]] == '2' and F.STRINGS[labels[at(1.25), 4]] == '3'   # each note's string
    assert F.FAULTS[labels[at(1.1), 3]] == 'attack-pressure' and F.FAULTS[labels[at(1.4), 3]] == 'none'   # its crunch, then not


def test_the_harmonic_template_puts_a_note_where_its_partials_fall():
    from chorale.string_net.model import harmonic_template, mel_basis
    t = harmonic_template(torch.tensor([[440.0, 880.0, 0.0]]), mel_basis())[0]
    assert int(t[1].argmax()) > int(t[0].argmax())   # an octave up, higher bands
    assert float(t[2].max()) == 0.0                   # nothing where nothing is pitched


def test_the_template_moves_smoothly_with_pitch():
    from chorale.string_net.model import harmonic_template, mel_basis
    b = mel_basis()
    t = harmonic_template(torch.tensor([[440.0, 440.0 * 2 ** (10 / 1200), 440.0 * 2 ** (20 / 1200)]]), b)[0]
    d1, d2 = float((t[1] - t[0]).abs().sum()), float((t[2] - t[1]).abs().sum())
    assert d1 > 0 and d2 > 0   # ten cents moves it (rounding to the nearest bin would leave it still)


def test_labels_can_change_from_frame_to_frame():
    from chorale.string_net.model import StringNet, frame_guide
    net = StringNet(width=64, depth=2, heads=4)
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.05)
    T = 20
    g = frame_guide(torch.full((1, T), 440.0), torch.full((1, T), -20.0), torch.zeros(1, T))
    lab = torch.zeros(1, T, 6, dtype=torch.long)
    other = lab.clone(); other[0, 10:, 3] = 2
    x, t = torch.randn(1, T, 128), torch.rand(1)
    a, b = net(x, t, g, lab), net(x, t, g, other)
    assert not torch.allclose(a[0, 15], b[0, 15])


def test_a_training_window_is_the_same_length_in_every_curve_whatever_it_joins():
    from chorale.string_net import train as T
    rng = np.random.default_rng(0)
    def note(frames, string):
        loud = np.r_[np.full(5, -90.0), np.full(frames - 5, -20.0)].astype(np.float32)
        on = np.zeros(frames, dtype=np.float32); on[5] = 1
        lab = F.label_ids(dict(instrument='violin', technique='ordinario', mute='none', fault='none', string=string,
                               source='orchidea'))
        return dict(mel=np.zeros((128, frames), np.float16), f0=np.full(frames, 440.0, np.float32), loud=loud,
                    onset=on, labels=lab, kind='ordinary')
    items = [note(900, '0'), note(40, '1'), note(60, '2')]   # a long note, then notes shorter than it
    w = np.array([0.4, 0.3, 0.3])
    for _ in range(200):
        x = T.window(items, w, rng)
        assert x['mel'].shape == (128, T.FRAMES) and x['labels'].shape == (T.FRAMES, 6)
        assert x['f0'].shape == x['loud'].shape == x['onset'].shape == (T.FRAMES,)


def test_a_long_piece_attends_in_blocks_exactly_as_in_one():
    from chorale.string_net import model as M
    net = M.StringNet(width=64, depth=2, heads=4).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.05)
    T = M.LONG + 300
    g = M.frame_guide(torch.full((1, T), 440.0), torch.full((1, T), -20.0), torch.zeros(1, T))
    x, t, lab = torch.randn(1, T, 128), torch.rand(1), torch.zeros(1, 6, dtype=torch.long)
    with torch.no_grad():
        blocked = net(x, t, g, lab)
        M.LONG, keep = 10 ** 9, M.LONG
        try:
            whole = net(x, t, g, lab)
        finally:
            M.LONG = keep
    assert torch.allclose(blocked, whole, atol=1e-4)


def test_a_note_rings_on_and_dies_away_after_it_ends(monkeypatch):
    from chorale.string_net import render as R
    from chorale.string_player import Played, CURVE_HZ
    monkeypatch.setattr(R, 'loudness_of_marks', lambda inst: {'pp': -40.0, 'mf': -25.0, 'ff': -15.0})
    n = int(0.5 * CURVE_HZ)
    played = [Played(0.0, 0.5, 69, np.zeros(n), np.full(n, 0.55), True, 2, []),
              Played(1.5, 2.0, 71, np.zeros(n), np.full(n, 0.55), False, 2, [])]
    f0, loud, onset, labels = R.curves_of_played(played, 'violin')
    at = lambda s: int(s * F.FRAME_HZ)
    assert -25.0 - 30 < loud[at(0.75)] < -25.0 - 10          # dying away, a quarter second after the bow left
    assert abs(f0[at(0.6)] - 440) < 1                          # still sounding its pitch while it rings
    assert loud[at(1.4)] < -60 and f0[at(1.4)] == 0            # gone before the next note
    assert abs(loud[at(1.75)] + 25) < 0.5                      # the next note untouched


def test_only_the_sounding_stretches_are_played_each_with_a_plain_seed(monkeypatch):
    from chorale.string_net import render as R
    calls = []
    def fake(run, f0, loud, onset, labels, steps, seed, which):
        assert type(seed) is int   # torch's generator takes nothing else
        calls.append(len(f0))
        return np.ones(len(f0) * F.HOP, dtype=np.float32)
    monkeypatch.setattr(R, 'play', fake)
    T = int(20 * F.FRAME_HZ)
    f0 = np.zeros(T, np.float32); f0[100:150] = 440; f0[1500:1520] = 330   # two notes far apart
    loud = np.where(f0 > 0, -20.0, -90.0).astype(np.float32)
    y = R.play_sounding('run', f0, loud, np.zeros(T, np.float32), np.zeros(6, np.int64))
    assert len(calls) == 2 and sum(calls) < T / 3        # two short stretches, not the whole length
    assert len(y) == T * F.HOP and y[800 * F.HOP] == 0    # silent between them
