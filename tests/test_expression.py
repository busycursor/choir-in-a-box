import numpy as np

from chorale import expression, guide


def shape(dynamics, hairpins=(), words=(), total=32.0):
    marks = {'P': {'dynamics': [list(d) for d in dynamics], 'hairpins': [list(h) for h in hairpins], 'words': [list(w) for w in words]}}
    return expression.Shape(marks, ['P'], total)


def test_each_dynamic_holds_until_the_next():
    s = shape([(0, 'p'), (16, 'f')])
    assert s.level(8) == expression.LEVEL['p'] and s.level(20) == expression.LEVEL['f']


def test_a_crescendo_rises_into_the_dynamic_it_leads_to():
    s = shape([(0, 'p'), (8, 'f')], hairpins=[(0, 8, 'cresc')])
    assert expression.LEVEL['p'] < s.level(4) < expression.LEVEL['f']


def test_subito_is_a_step_the_swell_doesnt_run_into():
    s = shape([(0, 'p'), (8, 'pp')], words=[(0, 'cresc.'), (8, 'subito')])
    assert s.level(7.5) > expression.LEVEL['p']        # rising, not falling into the pp
    assert abs(s.level(8.5) - expression.LEVEL['pp']) < 1e-9


def test_dolce_sits_under_its_dynamic():
    assert shape([(0, 'mf')], words=[(4, 'dolce')]).level(6) < expression.LEVEL['mf']


def test_a_sung_line_is_louder_and_brighter_at_forte():
    sr, t = 24000, 16.0
    parts = {'marks': {'Soprano': {'dynamics': [[0, 'pp'], [8, 'f']], 'hairpins': [], 'words': []}},
             'timing': {'bpm': 60, 'bar_q': 4, 'total_q': t, 'intro_bars': 0, 'rubato': False, 'holds': {}}, 'lead_in': 0.0}
    tone = guide.sing([(0.0, t, 69)], 'Soprano', t)
    out = expression.sung(tone, sr, parts, 'Soprano')
    soft, loud = out[int(2 * sr):int(6 * sr)], out[int(10 * sr):int(14 * sr)]
    assert np.sqrt(np.mean(loud ** 2)) > 2 * np.sqrt(np.mean(soft ** 2))


def test_the_guide_voice_sings_the_note():
    import librosa
    y = guide.sing([(0.0, 2.0, 57)], 'Alto', 2.5).astype(np.float32)
    f0, _, _ = librosa.pyin(y, fmin=100, fmax=600, sr=24000)
    assert abs(np.nanmedian(f0) - 220.0) < 5


def test_a_cresc_or_dim_inside_other_words_still_swells():
    s = shape([(0, 'p'), (16, 'f')], words=[(0, 'poco a poco cresc.')])
    assert expression.LEVEL['p'] < s.level(8) < expression.LEVEL['f']
    d = shape([(0, 'f'), (16, 'p')], words=[(0, 'sempre dim.')])
    assert expression.LEVEL['p'] < d.level(8) < expression.LEVEL['f']
    assert shape([(0, 'f'), (16, 'p')], words=[(0, 'decresc.')]).level(8) < expression.LEVEL['f']   # not a cresc.


def test_sf_accents_its_note_and_the_dynamic_before_it_goes_on():
    s = shape([(0, 'p'), (8, 'sf')])
    assert s.level(9) == expression.LEVEL['p']          # not held at forte after it
    assert s.accent(8) > 0 and s.accent(9) == 0          # the note it's written on, louder
