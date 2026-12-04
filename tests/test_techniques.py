"""Techniques and mutes a score marks, played: pizz./arco, sul pont./sul tasto/col legno/ord., con/senza sord.,
tremolo, harmonics, staccato, accent; each note's technique and mute reaching the renderer."""
import numpy as np

from chorale import string_player as sp
from chorale.string_net import features as F, strings4 as S4


def score(tmp_path, notes, words=(), bpm=60):
    """A sung line over a violin part: notes [(midi, quarters, marks)], marks a set of 'staccato', 'staccatissimo',
    'accent', 'tremolo', 'harmonic'; words [(note index, text)]."""
    from music21 import stream, note, meter, tempo, expressions, articulations
    from chorale import pipeline
    s = stream.Score()
    sop = stream.Part(); sop.partName = 'Soprano'; sop.append(meter.TimeSignature('4/4'))
    n = note.Note(72, quarterLength=sum(q for _, q, _ in notes)); n.lyric = 'A'; sop.append(n)
    sop.insert(0, tempo.MetronomeMark(number=bpm))
    p = stream.Part(); p.partName = 'Violino I'; p.append(meter.TimeSignature('4/4'))
    at, xs = 0.0, []
    for m, q, marks in notes:
        x = note.Note(m, quarterLength=q)
        for k in marks:
            if k == 'tremolo':
                t = expressions.Tremolo(); t.numberOfMarks = 3; x.expressions.append(t)
            else:
                x.articulations.append({'staccato': articulations.Staccato, 'staccatissimo': articulations.Staccatissimo,
                                        'accent': articulations.Accent, 'harmonic': articulations.Harmonic}[k]())
        xs.append((at, x)); at += q
    for i, text in words:
        p.insert(xs[i][0], expressions.TextExpression(text))
    for a, x in xs:
        p.insert(a, x)
    s.insert(0, sop); s.insert(0, p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    return pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', literal=True)


def play(parts):
    return sorted(sp.perform(parts, 'Violino I', 0, 1, 1.0, 0), key=lambda x: x.start)


def test_pizzicato_is_plucked_until_arco():
    p = play(score(__import__('pathlib').Path(__import__('tempfile').mkdtemp()), [(69, 1, ())] * 4,
                   words=[(1, 'pizz.'), (3, 'arco')]))
    assert [x.technique for x in p] == ['ordinario', 'pizzicato', 'pizzicato', 'ordinario']
    pz = p[1]
    fall = (pz.level[5] - pz.level[-5]) * sp.LEVEL_DB / ((len(pz.level) - 10) / sp.CURVE_HZ)
    assert fall > 0.5 * sp.PIZZ_DB_S['violin']                                  # dies away, no sustain
    assert not pz.events                                                        # no bow, no bow faults


def test_words_set_the_technique_and_the_mute(tmp_path):
    p = play(score(tmp_path, [(69, 1, ())] * 5, words=[(0, 'con sord.'), (1, 'sul pont.'), (2, 'ord.'),
                                                       (3, 'sul tasto'), (4, 'senza sord.')]))
    assert [x.technique for x in p] == ['ordinario', 'sul_ponticello', 'ordinario', 'sul_tasto', 'sul_tasto']
    assert [x.mute for x in p] == ['sordina'] * 4 + ['none']


def test_a_tremolo_wavers_at_a_players_rate(tmp_path):
    (x,) = play(score(tmp_path, [(69, 4, ('tremolo',))]))
    assert x.technique == 'tremolo'
    lv = np.asarray(x.level) * sp.LEVEL_DB
    mid = lv[len(lv) // 4: 3 * len(lv) // 4]
    w = mid - np.convolve(mid, np.ones(15) / 15, 'same')
    spec = np.abs(np.fft.rfft(w[8:-8])); fr = np.fft.rfftfreq(len(w) - 16, 1 / sp.CURVE_HZ)
    assert abs(fr[np.argmax(spec * (fr > 4))] - sp.TREMOLO_HZ['violin']) < 1.5
    assert 0.5 * sp.TREMOLO_DB['violin'] < np.percentile(w, 90) - np.percentile(w, 10) < 1.5 * sp.TREMOLO_DB['violin']


def test_staccato_sounds_short_accent_leans_on_the_start_harmonic_without_vibrato(tmp_path):
    p = play(score(tmp_path, [(69, 1, ()), (69, 1, ('staccato',)), (69, 1, ('accent',)), (69, 1, ()),
                              (81, 2, ('harmonic',))]))
    assert (p[1].end - p[1].start) < 0.6 * (p[0].end - p[0].start)
    assert p[2].technique == 'sforzato' and p[2].level[3] > p[3].level[3] + 0.1
    assert p[4].technique == 'harmonic' and np.ptp(p[4].cents[len(p[4].cents) // 3:]) < 5


def test_the_technique_and_mute_reach_the_renderer_and_pizzicato_is_plucked(tmp_path):
    p = play(score(tmp_path, [(69, 1, ()), (69, 1, ())], words=[(0, 'con sord.'), (1, 'pizz.')]))
    lo = p[0].start
    for x in p:
        x.start -= lo; x.end -= lo
    c = S4.of_played(p, 'violin', int(3 * F.FRAME_HZ))
    at = lambda s: int(round(s * F.FRAME_HZ))   # frames as the curves place them
    a, b = at((p[0].start + p[0].end) / 2), at(p[1].start + 0.1)
    assert F.TECHNIQUES[c['labels'][b, 1]] == 'pizzicato' and F.MUTES[c['labels'][a, 2]] == 'sordina'
    s = p[1].string
    assert c['bowed'][s, b] == 0 and c['ring'][s, b] == 1 and c['start'][s, at(p[1].start)] == S4.NEW_STROKE


def _events(parts, skill, seeds=range(6)):
    out = []
    for seed in seeds:
        out += [e for x in sp.perform(parts, 'Violino I', 0, 1, skill, seed) for e, _ in x.events]
    return out


def test_a_weak_players_short_light_strokes_bounce_a_fine_players_dont(tmp_path):
    parts = score(tmp_path, [(69 + (i % 3), 0.25, ()) for i in range(48)], bpm=72)   # separate sixteenths
    assert _events(parts, 0.2).count('bounce') > 0 and _events(parts, 1.0).count('bounce') == 0


def test_a_weak_players_loud_bow_strays_onto_the_bridge_a_fine_players_doesnt(tmp_path):
    parts = score(tmp_path, [(69 + (i % 4), 1, ()) for i in range(24)])
    parts['marks']['Violino I']['dynamics'] = [[0.0, 'ff']]   # played loud: the bow near the bridge
    assert _events(parts, 0.2).count('bridge') > 0 and _events(parts, 1.0).count('bridge') == 0


def test_a_weak_players_long_notes_waver_a_fine_players_hold(tmp_path):
    parts = score(tmp_path, [(69 + (i % 4), 4, ()) for i in range(8)])
    assert _events(parts, 0.1).count('unsteady') > 0 and _events(parts, 1.0).count('unsteady') == 0


def test_each_fault_reaches_the_renderer_as_its_class():
    from chorale.string_net import render as R
    assert R.FAULT_LABEL['bounce'] == 'attack-rebond' and R.FAULT_LABEL['bridge'] == 'richness-bridge' \
        and R.FAULT_LABEL['unsteady'] == 'timbre'
