import json

import numpy as np
import soundfile as sf

from chorale import fetch_cantoria, import_cantoria as ic


def crepe(rows):
    """CREPE's csv: time, Hz, confidence, every 10 ms."""
    return '\n'.join(f'{t:.2f},{f:.3f},{c:.2f}' for t, f, c in rows)


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def track(segments, step=0.01):
    """(start, end, midi or None) stretches -> CREPE rows; None is no pitch."""
    rows = []
    for a, b, m in segments:
        for t in np.arange(a, b, step):
            rows.append((t, hz(m) if m else 0.0, 0.9 if m else 0.1))
    return crepe(rows)


def test_contour_drops_unconfident_frames():
    t, midi = ic.contour(crepe([(0.0, hz(60), 0.9), (0.01, hz(62), 0.2), (0.02, 0.0, 0.0)]))
    assert np.allclose(t, [0, 0.01, 0.02])
    assert round(midi[0]) == 60 and np.isnan(midi[1]) and np.isnan(midi[2])


def test_held_splits_a_melisma_but_not_a_flicker():
    t, midi = ic.contour(track([(1.0, 1.4, 64), (1.4, 1.45, 66), (1.45, 1.8, 64), (1.8, 2.2, 62)]))
    assert ic.held(t, midi, 1.0, 2.2) == [(64, 1.0), (62, 1.8)]


def test_held_with_no_pitch_is_a_rest_pitch():
    t, midi = ic.contour(track([(0.0, 1.0, None)]))
    assert ic.held(t, midi, 0.2, 0.8) == [(0, 0.2)]


def test_notes_fill_the_clip_with_rests_and_syllables():
    t, midi = ic.contour(track([(0.0, 0.5, None), (0.5, 1.0, 67), (1.0, 1.5, 65), (1.5, 1.8, None), (1.8, 2.6, 64)]))
    syl = [('la', 0.5), ('da', 1.0), (None, 1.5), ('ma', 1.8), (None, 2.6)]
    ns = ic.notes(syl, (0.2, 2.8), t, midi)
    assert [n[0] for n in ns] == ['<SP>', 'la', 'da', '<SP>', 'ma', '<SP>']
    assert [n[3] for n in ns] == [0, 67, 65, 0, 64, 0]
    assert [n[4] for n in ns] == [1, 2, 2, 1, 2, 1]
    assert abs(sum(n[2] for n in ns) - 2.6) < 1e-9
    assert ns[1][1] == 'en_L-AA1'


def test_every_part_s_syllables_run_forward_inside_its_clip():
    for part, (syl, (start, end)) in ic.SYLLABLES.items():
        onsets = [on for _, on in syl]
        assert onsets == sorted(onsets), part
        assert start < onsets[0] and onsets[-1] < end, part
        assert syl[-1][0] is None, part
        assert [s for s, _ in syl if s] == [s for s, _ in ic.SYLLABLES['S'][0] if s], part   # all sing the same words


def test_convert_writes_a_prompt(tmp_path):
    sr = 44100
    x = np.zeros(int(16 * sr)); tt = np.arange(len(x)) / sr
    x[int(3.3 * sr):int(14.6 * sr)] = 0.2 * np.sin(2 * np.pi * hz(64) * tt[int(3.3 * sr):int(14.6 * sr)])
    sf.write(tmp_path / 'S.wav', x, sr)
    (tmp_path / 'S.csv').write_text(track([(0.0, 3.3, None), (3.3, 14.6, 64), (14.6, 16.0, None)]))
    ic.convert(tmp_path / 'S.wav', tmp_path / 'S.csv', 'S', tmp_path / 'cn-soprano')
    m = json.load(open(tmp_path / 'cn-soprano' / 'prompt.json'))[0]
    audio, rate = sf.read(tmp_path / 'cn-soprano' / 'prompt.wav')
    assert rate == 24000 and abs(len(audio) / rate - 11.9) < 0.01
    assert m['text'].split()[1] == 'Vir' and 'quien' in m['text']
    assert abs(sum(float(d) for d in m['duration'].split()) - 11.9) < 0.01


def test_fetch_takes_only_the_four_singers_of_one_piece():
    root = 'CantoriaDataset_v1.0.0/'
    assert fetch_cantoria.wanted(root + 'Audio/Cantoria_VBP_A.wav')
    assert fetch_cantoria.wanted(root + 'F0_crepe/Cantoria_VBP_B.csv')
    assert not fetch_cantoria.wanted(root + 'Audio/Cantoria_VBP_Mix.wav')
    assert not fetch_cantoria.wanted(root + 'F0_pyin/Cantoria_VBP_A.csv')
    assert not fetch_cantoria.wanted(root + 'Audio/Cantoria_RRC_S.wav')
    assert not fetch_cantoria.wanted('__MACOSX/' + root + 'Audio/._Cantoria_VBP_S.wav')
