import json
from pathlib import Path

import pytest

from chorale import pipeline, sing_parts


def song(path, words):
    """A one-part song, a note per word, as MusicXML."""
    from music21 import stream, note
    s = stream.Score(); p = stream.Part(); p.partName = 'Soprano'
    for w in words:
        n = note.Note('E4', quarterLength=1); n.lyric = w; p.append(n)
    s.append(p); s.write('musicxml', fp=str(path))
    return path


@pytest.mark.parametrize('lang, words', [
    ('fr', 'le seigneur est avec nous et dans la nuit pour nous'.split()),
    ('la', 'gloria in excelsis deo et in terra pax dominus tecum amen'.split()),
    ('es', 'el señor es mi pastor y con el en la paz de dios'.split()),
    ('en', 'the lord is my shepherd and I shall not want for thee'.split()),
])
def test_the_lyrics_language_is_told_from_its_words(tmp_path, lang, words):
    parts = pipeline.build_parts(song(tmp_path / 's.musicxml', words), tmp_path / 'parts.json', bpm=72)
    assert parts['lang'] == lang


def test_a_language_can_be_given(tmp_path):
    parts = pipeline.build_parts(song(tmp_path / 's.musicxml', 'hej och tack'.split()), tmp_path / 'parts.json', bpm=72, lang='sv')
    assert parts['lang'] == 'sv'
    sung = [n for n in parts['parts']['Soprano'] if n[2]]
    assert not sung[0][3].startswith('en_')   # espeak-ng's IPA, spelled in English phonemes when sung


@pytest.mark.parametrize('ipa, arpabet', [
    ('bɔ̃ʒˈuʁ', 'en_B-@yue_ong3-ZH-UW1-R'),   # French nasal: a Cantonese -ng syllable
    ('ˈθeɾa', 'en_TH-EY1-R-AA0'),            # Castilian theta
    ('ʎˈama', 'en_L-Y-AA1-M-AA0'),
    ('ˈðɑ', 'en_DH-AA1'),
])
def test_other_languages_ipa_becomes_english_phonemes(ipa, arpabet):
    assert sing_parts.arpabet(ipa) == arpabet


@pytest.mark.parametrize('ipa, arpabet', [
    ('ʃˈœpfɜ', 'en_SH-@yue_toe3-P-F-AH0'),   # Schöpfer: a Cantonese ö between English consonants
    ('ʃˈøːn', 'en_@yue_seon1'),               # schön: Cantonese seon, initial and ending taken in
    ('tˈœçtɜ', 'en_@yue_toe3-SH-T-AH0'),      # Töchter: Cantonese toe takes the t
    ('fˈyːɾ', 'en_F-@zh_yu1-R'),              # für: a Mandarin ü
    ('ɡlˈʏk', 'en_G-@zh_lu:3-K'),             # Glück: Mandarin lü
    ('lˈyn', 'en_@yue_lyun2'),                # lune
])
def test_vowels_english_lacks_are_borrowed_from_soulx_chinese(ipa, arpabet):
    assert sing_parts.arpabet(ipa) == arpabet


def test_a_borrowed_syllable_counts_as_the_syllable_s_vowel():
    assert sing_parts.syllable_phonemes('ʃˈœpfɜ', 0, 2) == 'en_SH-@yue_toe3-P'
    assert sing_parts.syllable_phonemes('ʃˈœpfɜ', 1, 2) == 'en_F-AH0'


def test_every_borrowed_syllable_is_one_soulx_knows():
    phones = Path(sing_parts.ENGINE) / 'soulxsinger/utils/phoneme/phone_set.json'
    if not phones.exists():
        pytest.skip('SoulX not installed')
    known = set(json.load(open(phones)))
    tokens = {t for d in sing_parts.BORROWED.values() for t in d.values()} | set(sing_parts.BARE.values()) | {t for _, t in sing_parts.NASALS}
    assert tokens <= known, tokens - known


def test_a_shared_staff_is_sung_by_its_voices_where_they_rest_without_drifting(tmp_path):
    """SA over resting soprano and alto parts, written in two layers (a held note against moving ones): the
    soprano takes the top line, the alto the bottom, and both parts still end where the score does."""
    from music21 import stream, note, meter
    s = stream.Score()
    def part(name, notes):
        p = stream.Part(); p.partName = name; p.append(meter.TimeSignature('4/4'))
        for x in notes: p.append(x)
        return p
    sop = part('Soprano', [note.Note(72, quarterLength=4, lyric='la'), note.Rest(quarterLength=4)])
    alto = part('Alto', [note.Note(65, quarterLength=4, lyric='la'), note.Rest(quarterLength=4)])
    sa = stream.Part(); sa.partName = 'SA'
    first = stream.Measure(number=1); first.append(meter.TimeSignature('4/4')); first.append(note.Rest(quarterLength=4)); sa.append(first)
    m = stream.Measure(number=2)
    upper, lower = stream.Voice(), stream.Voice()
    upper.append(note.Note(76, quarterLength=4, lyric='ah'))                                   # held
    for k, p in enumerate([60, 62, 64, 65]): lower.append(note.Note(p, quarterLength=1, lyric='ah' if k == 0 else None))  # moving
    m.insert(0, upper); m.insert(0, lower); sa.append(m)
    for p in (sop, alto, sa): s.insert(0, p)
    path = tmp_path / 'sa.musicxml'; s.write('musicxml', fp=str(path))
    parts = pipeline.build_parts(path, tmp_path / 'parts.json', bpm=60, literal=True)
    sung = lambda part: [r[0] for r in parts['parts'][part] if r[0] is not None]
    assert sung('Soprano') == [72, 76]
    assert sung('Alto') == [65, 60, 62, 64, 65]
    lengths = {p: sum(r[1] for r in rows) for p, rows in parts['parts'].items()}
    assert abs(lengths['Soprano'] - lengths['Alto']) < 1e-6
