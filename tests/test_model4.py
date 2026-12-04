"""The four-string renderer's inputs: four strings and the bow, frame by frame, into the same network."""
import numpy as np
import torch

from chorale.string_net import features as F, model as M, strings4 as S4


def guide4(T=40):
    c = S4.curves([S4.Note(0.0, 0.2, 2, np.array([440.0]), True), S4.Note(0.0, 0.2, 1, np.array([293.7]), True)],
                  'violin', T)
    return M.frame_guide4(*(torch.tensor(c[k][None].astype(np.float32)) for k in ('pitch', 'bowed', 'ring', 'start')),
                          loud=torch.full((1, T), -30.0), down=torch.zeros(1, T), bow_pos=torch.full((1, T), np.nan),
                          contact=torch.full((1, T), np.nan), speed=torch.full((1, T), np.nan))


def test_the_guide_is_seven_inputs_a_string_and_eight_for_the_bow():
    g = guide4()
    assert g.shape == (1, 40, M.GUIDE4) and M.GUIDE4 == 4 * 7 + 8
    s = lambda string, k: g[0, 5, string * 7 + k]
    assert s(2, 2) == 1 and s(1, 2) == 1 and s(3, 2) == 0                 # bowed: the A and D strings
    assert torch.isfinite(g).all()                                         # unknowns are flags, not NaN
    assert g[0, 5, 28 + 3] == 0 and g[0, 5, 28 + 5] == 0                   # place on the bow, contact: unknown


def test_the_harmonic_template_holds_every_sounding_strings_partials():
    basis = M.mel_basis()
    one = M.harmonic_template(torch.tensor([[[440.0, 0, 0, 0]]]), basis)
    two = M.harmonic_template(torch.tensor([[[440.0, 293.7, 0, 0]]]), basis)
    d = M.harmonic_template(torch.tensor([[[293.7, 0, 0, 0]]]), basis)
    assert (two >= one - 1e-6).all() and (two >= d - 1e-6).all() and (two > one + 0.1).any()


def test_a_four_string_network_runs_and_keeps_what_it_was_built_for():
    net = M.StringNet(width=64, depth=2, heads=2, strings=4)
    g = guide4()
    out = net(torch.zeros(1, 40, 128), torch.zeros(1), g, torch.zeros(1, 40, 6, dtype=torch.long))
    assert out.shape == (1, 40, 128) and net.strings == 4


def test_a_new_run_starts_from_an_old_ones_weights_where_their_shapes_allow():
    from chorale.string_net import train as T
    old, new = M.StringNet(width=64, depth=2, heads=2, strings=1), M.StringNet(width=64, depth=2, heads=2, strings=4)
    taken = T.take_weights(new, old.state_dict())
    assert 'guide1.weight' not in taken and 'blocks.0.qkv.weight' in taken
    assert torch.equal(new.blocks[0].qkv.weight, old.blocks[0].qkv.weight)


def fake_item(T=600, kind='ordinary'):
    c = S4.curves([S4.Note(0.5, 4.0, 2, np.array([440.0]), True)], 'violin', T)
    lab = np.repeat(F.label_ids(dict(instrument='violin', technique='ordinario', mute='none', fault='none',
                                     string='unknown', source='orchidea'))[None], T, axis=0)
    onset = np.zeros(T, np.float32); onset[int(0.5 * F.FRAME_HZ)] = 1
    loud = np.where(c['bowed'].any(0), -30.0, -80.0).astype(np.float32)
    return dict(mel=np.zeros((128, T), np.float16), f0=c['pitch'][2], loud=loud, onset=onset, labels=lab,
                pitch4=c['pitch'], bowed4=c['bowed'], ring4=c['ring'], start4=c['start'],
                contact=np.float32(0.02), speed=np.float32(np.nan), kind=kind)


def test_training_windows_carry_the_instrument_and_the_bow():
    from chorale.string_net import train as T
    items = [fake_item(), fake_item()]
    w = np.array([0.5, 0.5])
    mel, guide, lab = T.batch(items, w, np.zeros(128), np.ones(128), np.random.default_rng(0), strings=4)
    assert guide.shape == (T.BATCH, T.FRAMES, M.GUIDE4) and torch.isfinite(guide).all()
    bowed_a = guide[..., 2 * M.PER_STRING + 2]
    assert bowed_a.sum() > 0                                               # the A string bowed somewhere
    contact_known = guide[..., 4 * M.PER_STRING + 5]
    assert 0 < float(contact_known[bowed_a > 0].mean()) < 1                # known, and now and then dropped


def test_a_four_string_run_plays_a_performance_as_the_instrument(monkeypatch):
    from chorale.string_net import render as R
    from chorale import string_player as sp
    net = M.StringNet(width=32, depth=1, heads=2, strings=4).to(R.device()).eval()   # where playback runs
    monkeypatch.setattr(R, 'model', lambda run, which='ema': (net, np.zeros(128), np.ones(128), 0))
    n = int(0.5 * sp.CURVE_HZ)
    played = [sp.Played(0.1, 0.6, 69, np.zeros(n), np.full(n, 0.5), True, 2, [], 0.0),
              sp.Played(0.1, 0.6, 62, np.zeros(n), np.full(n, 0.5), True, 1, [], 0.0, voice=1)]
    mel = R.play_instrument_mel('fake', played, 'violin', steps=2)
    assert mel.shape[0] == 128 and mel.shape[1] >= int(0.6 * F.FRAME_HZ)


def test_a_run_trained_before_a_label_value_was_added_still_loads():
    old = M.StringNet(width=32, depth=1, heads=2, label_sizes=[4, 10, 3, 13, 5, 3])   # three sources
    new = M.StringNet(width=32, depth=1, heads=2, label_sizes=old.label_sizes)
    new.load_state_dict(old.state_dict())
    out = new(torch.zeros(1, 8, 128), torch.zeros(1), torch.zeros(1, 8, M.GUIDE1), torch.full((1, 8, 6), -1))
    assert out.shape == (1, 8, 128) and len(F.SOURCES) == 4


def test_a_bach_window_carries_the_bows_direction_and_ignores_bands_above_its_wall():
    from chorale.string_net import train as T
    x = fake_item(kind='bach')
    x['labels'][:, 5] = F.SOURCES.index('bach')
    x['down'] = np.ones(600, np.int8)
    x['top_hz'] = np.float32(12000.0)
    assert T.kind_of(x['labels']) == 'bach'
    mel, guide, lab, mask = T.batch([x], np.array([1.0]), np.zeros(128), np.ones(128), np.random.default_rng(0),
                                    strings=4, masks=True)
    bowed = guide[..., 2 * M.PER_STRING + 2] > 0
    d = guide[..., 4 * M.PER_STRING + 1][bowed]
    assert ((d == 1) | (d == 0)).all()                                     # down-bow where known (now and then hidden)
    centres = T.mel_centres()
    assert mask.shape == (T.BATCH, 128) and (mask[:, centres > 12500] == 0).all() and (mask[:, centres < 11000] == 1).all()


def test_the_partials_guide_can_be_leaned_on_at_render():
    net = M.StringNet(width=32, depth=1, heads=2).eval()
    for b in net.blocks:   # the blocks read the template (trained weights do; a fresh one starts at zero)
        torch.nn.init.normal_(b.tmpl.weight, std=0.1)
    torch.nn.init.normal_(net.out.weight, std=0.1)   # and an output (a fresh one starts at zero)
    g = torch.zeros(1, 20, M.GUIDE1); g[..., 0] = -2.0; g[..., 1] = 1.0           # a low note, pitched
    x, t, lab = torch.zeros(1, 20, 128), torch.zeros(1), torch.full((1, 20, 6), -1)
    a, b = net(x, t, g, lab), net(x, t, g, lab, template_gain=2.0)
    assert not torch.allclose(a, b) and torch.allclose(a, net(x, t, g, lab, template_gain=1.0))


def test_four_string_windows_never_name_the_string_and_now_and_then_hide_direction_and_start_kinds():
    from chorale.string_net import train as T
    x = fake_item(kind='bach')
    x['labels'][:, 5] = F.SOURCES.index('bach'); x['labels'][:, 4] = F.STRINGS.index('2')
    x['down'] = np.ones(600, np.int8)
    st = x['start4']; st[st == S4.NEW_STROKE] = S4.FINGER
    rng = np.random.default_rng(0)
    hidden_dir = hidden_start = shown_dir = shown_start = 0
    for _ in range(40):
        mel, guide, lab = T.batch([x], np.array([1.0]), np.zeros(128), np.ones(128), rng, strings=4)
        assert (lab[..., 4] == -1).all()                                          # the channels carry the string
        for w in range(T.BATCH):                                                  # window by window
            bowed = guide[w, :, 2 * M.PER_STRING + 2] > 0
            if bowed.any():
                dirs = guide[w, :, 4 * M.PER_STRING + 1][bowed]
                hidden_dir += int((dirs == 0).all()); shown_dir += int((dirs == 1).all())
            unknown, finger = guide[w, :, 2 * M.PER_STRING + 6].sum(), guide[w, :, 2 * M.PER_STRING + 5].sum()
            hidden_start += int(unknown > 0 and finger == 0); shown_start += int(finger > 0)
    assert hidden_dir > 0 and shown_dir > hidden_dir and hidden_start > 0 and shown_start > hidden_start
