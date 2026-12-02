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
    ('ˈθeɾa', 'en_TH-EY1-R-AA1'),            # Castilian theta
    ('ʎˈama', 'en_L-Y-AA1-M-AA1'),
    ('ˈðɑ', 'en_DH-AA1'),
])
def test_other_languages_ipa_becomes_english_phonemes(ipa, arpabet):
    assert sing_parts.arpabet(ipa) == arpabet


@pytest.mark.parametrize('ipa, arpabet', [
    ('ʃˈœpfɜ', 'en_SH-@yue_toe3-P-F-AH0'),   # Schöpfer: a Cantonese ö between English consonants
    ('ʃˈøːn', 'en_@yue_seon1'),               # schön: Cantonese seon, initial and ending taken in
    ('tˈœçtɜ', 'en_@yue_toe3-SH-T-AH0'),      # Töchter: Cantonese toe takes the t
    ('fˈyːɾ', 'en_F-@zh_yu1-R'),              # für: a Mandarin ü
    ('ɡlˈʏk', 'en_G-L-@zh_yu1-K'),             # Glück: Mandarin lü
    ('lˈyn', 'en_L-@zh_yun1'),                # lune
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


def test_french_sings_the_mute_e_the_score_gives_a_note(tmp_path):
    from music21 import stream, note
    s = stream.Score(); p = stream.Part(); p.partName = 'Soprano'
    for text, syllabic in [('le', 'single'), ('â', 'begin'), ('me', 'end'), ('lan', 'begin'), ('guis', 'middle'),
                           ('san', 'middle'), ('te', 'end'), ('dans', 'single'), ('la', 'single'), ('nuit', 'single')]:
        n = note.Note('E4', quarterLength=1); n.lyric = text; n.lyrics[0].syllabic = syllabic; p.append(n)
    s.append(p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    parts = pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', bpm=72, lang='fr')
    sung = [sing_parts.syllable_phonemes(n[3], n[5] or 0, n[6] or 1) for n in parts['parts']['Soprano'] if n[0] is not None]
    assert sung[1:3] == ['en_AA1', 'en_M-AH0']                     # â-me
    assert sung[4] == 'en_G-IY1' and sung[6] == 'en_T-AH0'          # lan-guis-san-te: each note its own syllable


def test_a_shared_staffs_words_written_under_one_voice_are_sung_by_both(tmp_path):
    """The SA staff's words written once, under the lower layer: the soprano, reading the upper layer, sings
    them too; and a TB staff with no words at all borrows them, as the edition means."""
    from music21 import stream, note, meter
    s = stream.Score()
    def part(name, notes):
        p = stream.Part(); p.partName = name; p.append(meter.TimeSignature('4/4'))
        for x in notes: p.append(x)
        return p
    voices = {name: part(name, [note.Note(m, quarterLength=4, lyric='la'), note.Rest(quarterLength=4)])
              for name, m in (('Soprano', 72), ('Alto', 65), ('Tenor', 57), ('Bass', 48))}
    words = ['et', 'de', 'tes', 'dons']
    def staff(name, top, bottom, lyrics):
        st = stream.Part(); st.partName = name
        first = stream.Measure(number=1); first.append(meter.TimeSignature('4/4')); first.append(note.Rest(quarterLength=4)); st.append(first)
        m = stream.Measure(number=2); upper, lower = stream.Voice(), stream.Voice()
        for k in range(4):
            upper.append(note.Note(top[k], quarterLength=1))
            lower.append(note.Note(bottom[k], quarterLength=1, lyric=words[k] if lyrics else None))
        m.insert(0, upper); m.insert(0, lower); st.append(m)
        return st
    for p in [*voices.values(), staff('SA', [72, 74, 76, 77], [65, 65, 67, 69], True), staff('TB', [57, 59, 60, 62], [48, 50, 52, 53], False)]:
        s.insert(0, p)
    path = tmp_path / 'satb.musicxml'; s.write('musicxml', fp=str(path))
    parts = pipeline.build_parts(path, tmp_path / 'parts.json', bpm=60, literal=True, lang='fr')
    for name in voices:
        assert [r[2] for r in parts['parts'][name] if r[0] is not None][1:] == words, name


def test_a_sung_vowel_is_full_unless_it_is_a_schwa():
    assert sing_parts.arpabet('nu') == 'en_N-UW1'     # "nous" in a line: unstressed, sung full
    assert sing_parts.arpabet('lə') == 'en_L-AH0'


def test_a_line_is_pronounced_whole_with_its_liaisons(tmp_path):
    parts = pipeline.build_parts(song(tmp_path / 's.musicxml', 'jette sur nous les yeux.'.split()), tmp_path / 'parts.json', bpm=72, lang='fr')
    said = {r[2]: r[3] for r in parts['parts']['Soprano'] if r[2]}
    assert said['yeux'].startswith('z')        # lé-zyeu
    assert not said['les'].endswith('z')


def test_the_french_glide_is_a_w_not_a_vowel_or_nothing():
    assert sing_parts.arpabet('lɥˈi') == 'en_L-W-IY1'               # lui
    assert sing_parts.arpabet('kɔ̃dyˈi').endswith('D-W-IY1')        # conduit: two syllables, not con-du-i
    assert 'W' not in sing_parts.arpabet('syʁ')                     # sur: a vowel, no glide


def test_french_sings_a_mute_e_inside_a_word_too(tmp_path):
    from music21 import stream, note
    s = stream.Score(); p = stream.Part(); p.partName = 'Soprano'
    for text, syllabic in [('main', 'begin'), ('te', 'middle'), ('nant', 'end'), ('peu', 'begin'), ('ple', 'end'),
                           ('dou', 'begin'), ('ce', 'middle'), ('ment', 'end')]:
        n = note.Note('E4', quarterLength=1); n.lyric = text; n.lyrics[0].syllabic = syllabic; p.append(n)
    s.append(p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    parts = pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', bpm=72, lang='fr')
    sung = [sing_parts.syllable_phonemes(n[3], n[5] or 0, n[6] or 1)[3:] for n in parts['parts']['Soprano'] if n[0] is not None]
    assert sung[:3] == ['M-@zh_an1', 'T-AH0', 'N-@zh_ang1']        # main-te-nant: three syllables, the middle one sung
    assert sung[4].endswith('AH0') and sung[6] == 'S-AH0'          # peu-ple, dou-ce-ment


def test_a_cluster_opens_the_syllable_it_leads_into():
    assert [sing_parts.syllable_phonemes('lublˈi', k, 2)[3:] for k in range(2)] == ['L-UW1', 'B-L-IY1']
    assert [sing_parts.syllable_phonemes('kɔ̃dyˈi', k, 2)[3:] for k in range(2)] == ['K-@yue_ong3', 'D-W-IY1']
    assert [sing_parts.syllable_phonemes('ynˈik', k, 2)[3:] for k in range(2)] == ['@zh_yu1', 'N-IY1-K']   # u-nique


def latin(tmp_path, syllables):
    """A one-part song in Latin, a note per syllable: (text, syllabic)."""
    from music21 import stream, note
    s = stream.Score(); p = stream.Part(); p.partName = 'Soprano'
    for text, syllabic in syllables:
        n = note.Note('E4', quarterLength=1); n.lyric = text; n.lyrics[0].syllabic = syllabic; p.append(n)
    s.append(p); s.write('musicxml', fp=str(tmp_path / 's.musicxml'))
    return pipeline.build_parts(tmp_path / 's.musicxml', tmp_path / 'parts.json', bpm=72)


def test_latin_split_into_syllables_is_still_told_as_latin(tmp_path):
    # its syllables alone (vir, gi, ne, per, mi) look like Italian words; joined, the words are Latin
    parts = latin(tmp_path, [('A', 'begin'), ('ve', 'end'), ('ve', 'begin'), ('rum', 'end'), ('cor', 'begin'), ('pus', 'end'),
                             ('na', 'begin'), ('tum', 'end'), ('de', 'single'), ('Ma', 'begin'), ('ri', 'middle'), ('a', 'end'),
                             ('vir', 'begin'), ('gi', 'middle'), ('ne', 'end'), ('per', 'begin'), ('fo', 'middle'), ('ra', 'middle'),
                             ('tum', 'end'), ('et', 'single'), ('mi', 'begin'), ('se', 'middle'), ('re', 'end'), ('no', 'begin'), ('bis', 'end')])
    assert parts['lang'] == 'la'


def test_church_latin_is_sung_as_the_church_sings_it(tmp_path):
    parts = latin(tmp_path, [('A', 'begin'), ('gnus', 'end'), ('De', 'begin'), ('i', 'end'), ('do', 'begin'), ('na', 'end'),
                             ('e', 'begin'), ('is', 'end'), ('re', 'begin'), ('qui', 'middle'), ('em', 'end'), ('cae', 'begin'),
                             ('li', 'end'), ('gra', 'begin'), ('ti', 'middle'), ('a', 'end'), ('mun', 'begin'), ('di', 'end'),
                             ('ve', 'begin'), ('rum', 'end'), ('et', 'single'), ('pec', 'begin'), ('ca', 'middle'), ('ta', 'end')])
    assert parts['lang'] == 'la'
    word = {n[2]: n[3] for n in parts['parts']['Soprano'] if n[2]}
    vowels = lambda w: sum(p[-1:].isdigit() for p in sing_parts.arpabet(word[w])[3:].split('-'))
    assert vowels('Dei') == 2 and vowels('eis') == 2      # de-i, e-is: two syllables, not Italian's glide
    assert vowels('requiem') == 3                          # re-qui-em
    assert 'tʃ' in word['caeli']                           # che-li: ae is e
    assert 'ts' in word['gratia']                          # grat-si-a
    assert word['mundi'].endswith('i') and 'u' in word['verum'] and 'ʊ' not in word['verum']   # pure vowels
