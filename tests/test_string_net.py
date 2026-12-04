from pathlib import Path

import numpy as np
import pytest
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


def test_a_good_sounds_label_is_its_fault_one_name_whichever_instrument_recorded_it():
    assert F.goodsounds_fault('good-sound') == 'none'
    assert F.goodsounds_fault('bad-attack-pressure') == 'attack-pressure'
    assert F.goodsounds_fault('bad-attack-rebond') == 'attack-rebond'
    # the violin's "errors" and the cello's "stability-errors" are the same faults
    assert F.goodsounds_fault('bad-timbre-errors') == F.goodsounds_fault('bad-timbre-stability-errors') == 'timbre'
    assert F.goodsounds_fault('bad-pitch-errors') == F.goodsounds_fault('bad-pitch-stability-errors') == 'pitch'
    # where the bow is: the violin's "bridge" is the cello's "ponticello"
    assert F.goodsounds_fault('bad-richness-bridge') == F.goodsounds_fault('bad-richness-ponticello') == 'richness-bridge'
    assert F.goodsounds_fault('bad-richness-sultasto') == 'richness-sultasto'
    # a deliberate crescendo, decrescendo, tremolo, uneven loudness or vibrato: the loudness and pitch curves carry it
    for k in ('bad-dynamics-crescendo', 'bad-dynamics-stability-decrescendo', 'bad-dynamics-tremolo',
              'bad-dynamics-errors', 'bad-pitch-vibrato', 'bad-pitch-stability-vibrato'):
        assert F.goodsounds_fault(k) == 'none', k
    # the improvement recordings' coarse classes: pitch and timbre say what's wrong; attack and richness don't
    assert F.goodsounds_fault('bad-pitch') == 'pitch' and F.goodsounds_fault('bad-timbre') == 'timbre'
    assert F.goodsounds_fault('bad-attack') is None and F.goodsounds_fault('bad-richness') is None
    assert F.goodsounds_fault('scale-bad-timbre-staccato') == 'timbre'
    # the list itself keeps its order: the current weights' label embedding is indexed by it
    assert F.FAULTS[:4] == ['none', 'attack', 'attack-pressure', 'attack-rebond']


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
    monkeypatch.setattr(R, 'loudness_top', lambda inst: -10.0)   # this made-up scale's data reaches past its ff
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
    # the string goes unknown: this model learnt a known string only from the close-miked single-note libraries, and
    # renders their bright sound for it (measured on the Chaconne: 11-12 dB more over 4 kHz); see render.NOT_CARRIED
    assert F.STRINGS[labels[at(0.25), 4]] == 'unknown' and F.STRINGS[labels[at(1.25), 4]] == 'unknown'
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


def test_everything_a_performance_holds_is_either_given_to_the_renderer_or_named_as_not():
    """A field or event the player gains can't slip past the renderer unnoticed: each is in CARRIED or NOT_CARRIED."""
    import dataclasses, re
    from pathlib import Path
    from chorale import string_player as sp
    from chorale.string_net import render as R
    fields = {f.name for f in dataclasses.fields(sp.Played)} - {'events'}   # its kinds are named one by one
    events = {'event:' + e for e in re.findall(r"ev\.append\(\('(\w+)'", Path(sp.__file__).read_text())}
    named = set(R.CARRIED) | set(R.NOT_CARRIED)
    assert not set(R.CARRIED) & set(R.NOT_CARRIED)
    assert fields | events == named, (fields | events) ^ named


def test_a_carried_field_changes_what_the_renderer_is_given_and_one_not_carried_does_not():
    """CARRIED and NOT_CARRIED proven by behaviour: each field or event changed on one note, the renderer's inputs
    (the instrument's curves: each string's pitch, bowed, ringing, start; the bow; the labels) change exactly when
    it's carried."""
    import dataclasses
    from chorale import string_player as sp
    from chorale.string_net import render as R
    k = int(0.5 * sp.CURVE_HZ)
    def note(**kw):
        base = dict(start=0.1, end=0.6, midi=69, cents=np.zeros(k), level=np.full(k, 0.5), down=True, string=2,
                    events=[], voice=0, fault_s=0.0)
        base.update(kw)
        return sp.Played(**base)
    from chorale.string_net import strings4 as S4
    def given(p):   # what the four-string renderer is given: the instrument's curves (strings4.of_played)
        return S4.of_played([p, note(start=1.0, end=1.5, midi=71)], 'violin', int(2.0 * F.FRAME_HZ))
    def same(a, b):
        return all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f') for k in a)
    ref = given(note())
    changes = {'start': dict(start=0.2), 'end': dict(end=0.7), 'midi': dict(midi=70), 'cents': dict(cents=np.full(k, 10.0)),
               'level': dict(level=np.full(k, 0.8)), 'string': dict(string=3), 'voice': dict(voice=1),
               'fault_s': dict(events=[('scratch', 0.0)], fault_s=0.2), 'event:scratch': dict(events=[('scratch', 0.0)], fault_s=0.1),
               'event:squeak': dict(events=[('squeak', 0.0)], fault_s=0.1),
               'event:bounce': dict(events=[('bounce', 0.0)], fault_s=0.1),
               'event:bridge': dict(events=[('bridge', 0.0)], fault_s=0.1),
               'event:unsteady': dict(events=[('unsteady', 0.0)], fault_s=0.1),
               'down': dict(down=False), 'legato': dict(legato=True), 'bow_at': dict(bow_at=0.05), 'beyond': dict(beyond=1.0),
               'contact': dict(contact=0.2), 'speed': dict(speed=0.5), 'at_q': dict(at_q=3.0),
               'bow_pos': dict(bow_pos=np.full(k, 0.9)),
               'technique': dict(technique='sul_tasto'), 'mute': dict(mute='sordina'),
               'event:gap': dict(events=[('gap', 0.0)]), 'event:drop': dict(events=[('drop', 0.0)])}
    assert set(changes) == set(R.CARRIED) | set(R.NOT_CARRIED)
    for name, kw in changes.items():
        base = given(note(events=[('scratch', 0.0)], fault_s=0.1)) if name == 'fault_s' else ref
        changed = not same(given(note(**kw)), base)
        assert changed == (name in R.CARRIED), (name, changed)


def test_a_quiet_moment_inside_a_note_stays_sounding(monkeypatch):
    # a bow change or a string ringing before the bow catches can take a note's level under pp: it is quieter, never
    # silence (silence is only between notes)
    from chorale.string_net import render as R
    from chorale.string_player import Played, CURVE_HZ
    monkeypatch.setattr(R, 'loudness_of_marks', lambda inst: {'pp': -40.0, 'mf': -25.0, 'ff': -15.0})
    n = int(0.5 * CURVE_HZ)
    level = np.full(n, 0.3); level[:3] = -0.1
    f0, loud, onset, labels = R.curves_of_played([Played(0.0, 0.5, 69, np.zeros(n), level, True, 2, [])], 'violin')
    at = lambda s: int(s * F.FRAME_HZ)
    assert loud[at(0.0)] > -60 and loud[at(0.0)] < loud[at(0.25)] and f0[at(0.0)] > 0


def test_a_rolled_chord_bows_its_lower_strings_long_enough_to_be_heard_then_the_top_two():
    from types import SimpleNamespace
    from chorale import string_player as sp
    n = int(1.0 * sp.CURVE_HZ)
    top = sp.Played(2.0, 3.0, 77, np.zeros(n), np.full(n, 0.6), True, 3, [], 4.0)   # F5 on the E string
    out = sp.chord_stops([top], {4.0: [58, 65, 69]}, 'violin', SimpleNamespace(skill=1.0))   # Bb3 F4 A4 below it
    held = [p for p in out if p.voice == 1]
    rolled = [p for p in out if p.voice > 1]
    assert held and held[0].start == top.start
    assert rolled and all(p.end - p.start >= 0.08 for p in rolled)          # bowed, not a 65 ms flick
    # the bow rolls over, it doesn't jump: the string next to the top pair still sounding as they arrive; the lowest
    # leaves as they do (a bow on four strings at once is impossible: G+D, then D+A+E for a moment, then A+E)
    upper, lowest = sorted(rolled, key=lambda p: -p.string)
    assert upper.start < top.start < upper.end and lowest.start < top.start and abs(lowest.end - top.start) < 1e-6
    assert len({round(p.start, 4) for p in rolled}) == 1                    # the lower pair together, as one stroke


def test_a_slow_chord_is_broken_more_slowly_than_a_quick_one():
    from types import SimpleNamespace
    from chorale import string_player as sp
    def lower_s(seconds):
        n = int(seconds * sp.CURVE_HZ)
        top = sp.Played(2.0, 2.0 + seconds, 77, np.zeros(n), np.full(n, 0.6), True, 3, [], 4.0)
        out = sp.chord_stops([top], {4.0: [58, 65, 69]}, 'violin', SimpleNamespace(skill=1.0))
        return max(p.end - p.start for p in out if p.voice > 1)
    assert lower_s(1.2) > lower_s(0.3) + 0.08


def test_a_chord_note_the_next_string_cant_give_is_stopped_on_a_lower_one():
    # Bach's bar 89: G5 over E4 and D4. E4 can't be stopped on the A string; a player takes it on the D string and
    # the D4 on the G string, the chord whole, not the top alone
    from types import SimpleNamespace
    from chorale import string_player as sp
    n = int(1.0 * sp.CURVE_HZ)
    top = sp.Played(2.0, 3.0, 79, np.zeros(n), np.full(n, 0.6), True, 3, [], 4.0)   # G5 on the E string
    out = sp.chord_stops([top], {4.0: [62, 64]}, 'violin', SimpleNamespace(skill=1.0))
    assert sorted((p.midi, p.string) for p in out) == [(62, 0), (64, 1)]
    assert all(p.end < top.start + 0.1 for p in out)   # a string between: the bow can't hold it under the top, it's rolled in


def test_a_rolled_chords_lower_strings_are_bowed_at_the_chords_level_not_its_first_instant():
    # the top note starts in its attack (a bow change, the stroke's swell): the strings rolled in before it are the
    # chord's own sound, at its level, not at the attack's dip
    from types import SimpleNamespace
    from chorale import string_player as sp
    n = int(1.0 * sp.CURVE_HZ)
    level = np.full(n, 0.6); level[:int(0.1 * sp.CURVE_HZ)] = 0.2
    top = sp.Played(2.0, 3.0, 77, np.zeros(n), level, True, 3, [], 4.0)
    out = sp.chord_stops([top], {4.0: [58, 65, 69]}, 'violin', SimpleNamespace(skill=1.0))
    rolled = [p for p in out if p.voice > 1]
    assert rolled and all(abs(np.median(p.level) - (0.6 + sp.UNDER_LEVEL)) < 0.05 for p in rolled)


def test_a_note_is_dropped_when_it_sounds_below_its_string_or_off_its_note():
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    loud = np.full(100, -30.0)
    f0 = lambda m: np.full(100, hz(m))
    assert F.note_ok(f0(69), loud, want=69, string_open=62)                       # A4 on the D string
    assert not F.note_ok(f0(60), loud, want=60, string_open=62)                   # C4 can't sound on the D string
    assert not F.note_ok(f0(69.6), loud, want=69, string_open=None)               # 60 cents off its note
    assert F.note_ok(f0(69.6), loud, want=69, string_open=None, off_on_purpose=True)   # played out of tune, labelled so


def test_an_attack_fault_is_labelled_over_the_attack_a_sustained_one_over_the_note():
    loud = np.concatenate([np.full(5, -80.0), np.linspace(-50, -20, 20), np.full(75, -20.0)])
    onset = np.zeros(100); onset[5] = 1
    n = F.attack_frames(loud, onset)
    assert 15 <= n <= 25                                                          # from its start to its full level
    lab = F.frame_labels(dict(instrument='violin', technique='ordinario', mute='none', fault='attack-pressure',
                              string='unknown', source='goodsounds'), loud, onset)
    faults = [F.FAULTS[i] for i in lab[:, 3]]
    assert faults[5] == 'attack-pressure' and faults[5 + n + 5] == 'none' and faults[90] == 'none'
    lab = F.frame_labels(dict(instrument='violin', technique='ordinario', mute='none', fault='timbre',
                              string='unknown', source='goodsounds'), loud, onset)
    assert F.FAULTS[lab[90, 3]] == 'timbre' and lab.shape == (100, 6)


def test_the_cellos_bow_columns_become_contact_and_speed():
    assert F.CONTACT['ponticello'] < F.CONTACT['middle'] < F.CONTACT['tasto']
    assert F.SPEED['slow'] < F.SPEED['medium'] < F.SPEED['fast']


def test_training_windows_carry_labels_frame_by_frame():
    from chorale.string_net import train as T
    lab = np.repeat(F.label_ids(dict(instrument='violin', technique='ordinario', mute='none', fault='none',
                                     string='unknown', source='goodsounds'))[None], 50, axis=0)
    lab[10:15, 3] = F.FAULTS.index('attack-pressure')
    x = dict(mel=np.zeros((128, 50), np.float16), f0=np.zeros(50, np.float32), loud=np.zeros(50, np.float32),
             onset=np.zeros(50, np.float32), labels=lab)
    p = T.piece(x, 8, 10)
    assert p['labels'].shape == (10, 6) and F.FAULTS[p['labels'][2, 3]] == 'attack-pressure' and p['labels'][9, 3] == 0
    assert T.kind_of(lab) == 'fault'
    assert T.kind_of(lab[20:]) == 'ordinary'   # a recording is a fault recording by any of its frames' faults


def test_the_loudest_a_player_asks_is_never_past_the_loudest_the_data_holds(monkeypatch):
    from chorale.string_net import render as R
    monkeypatch.setattr(R, 'loudness_of_marks', lambda inst: {'pp': -50.0, 'mf': -38.0, 'ff': -24.0})
    monkeypatch.setattr(R, 'loudness_top', lambda inst: -22.6)
    db = R.level_to_db(np.array([0.5, 1.0, 1.5, 2.0]), 'bass')
    assert db.max() <= -22.6 + 1e-6 and db[0] < db[1]   # still rising below the top


def test_training_refuses_to_start_while_an_input_is_neither_carried_nor_agreed_impossible(monkeypatch):
    from chorale.string_net import train as T, render as R
    monkeypatch.setattr(T, 'audit_failures', lambda: [])
    monkeypatch.setattr(R, 'NOT_CARRIED', {'at_q': 'bookkeeping', 'legato': 'not yet'})
    with pytest.raises(SystemExit, match='legato'):
        T.gate()
    monkeypatch.setattr(R, 'NOT_CARRIED', {'at_q': 'bookkeeping'})
    T.gate()                                                        # only what's agreed can't be carried: it starts
    monkeypatch.setattr(T, 'audit_failures', lambda: ['pitch: 3 notes off their labels'])
    with pytest.raises(SystemExit, match='pitch'):
        T.gate()                                                    # the data's audit failing stops it too


def test_the_audit_says_what_fails():
    import importlib.util
    spec = importlib.util.spec_from_file_location('audit', Path(__file__).parents[1] / 'scripts/strings/audit_inputs.py')
    audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
    assert callable(audit.failures) and isinstance(audit.failures(quiet=True), list)


def test_a_crunching_attack_lasts_while_it_is_noisy_though_it_is_loud_at_once():
    loud = np.concatenate([np.full(5, -80.0), np.full(95, -20.0)])     # full level from its first frame
    onset = np.zeros(100); onset[5] = 1
    tone = np.full((128, 100), -6.0); tone[::8] = 0.0                   # a few strong partials (log magnitude)
    mel = tone.copy(); mel[:, 5:35] = -1.0                              # noise over every band for 30 frames
    assert F.attack_frames(loud, onset) < 5                             # by its level alone, no attack at all
    assert 25 <= F.attack_frames(loud, onset, mel) <= 35                # by its noise, the crunch's length


def test_a_trial_may_train_with_an_input_awaiting_the_users_decision_named_but_nothing_else(monkeypatch):
    from chorale.string_net import train as T, render as R
    monkeypatch.setattr(T, 'audit_failures', lambda: [])
    monkeypatch.setattr(R, 'NOT_CARRIED', {'at_q': 'bookkeeping', 'contact': 'pending', 'speed': 'pending'})
    monkeypatch.setattr(R, 'CANT_CARRY', {'at_q'})                  # contact and speed undecided, for this test
    with pytest.raises(SystemExit, match='contact'):
        T.gate()                                                    # a full run: refused
    T.gate(pending={'contact', 'speed'})                            # a trial naming both: allowed
    with pytest.raises(SystemExit, match='speed'):
        T.gate(pending={'contact'})                                 # only what it names
