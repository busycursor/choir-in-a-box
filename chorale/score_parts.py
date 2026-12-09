"""A score's sung parts as syllable-level notes for sing_parts.py.

Takes a MusicXML file (plain or compressed), or a page's data file that
carries MusicXML (JSON with a "musicxml" field, and perhaps a playback
"timeline" of bars). Follows repeats and endings (the timeline if there is one,
else music21's expansion). Each sung part sings the words the score gives it; a
part written without words takes the text part's lyrics, line by pass, laid on
it by timing: a held note is re-sung on each new
syllable, notes between syllables carry the syllable on (a melisma), and a
note with no text before it rests. Chord symbols are skipped.

Usage (from the repo root):
  engine/soulx/.venv/bin/python chorale/score_parts.py <score> <parts.json> \\
      [--bpm=72] [--parts=Soprano,Alto,Tenor,Bass] [--text=Soprano] [--lang=de|en|fr|la|...] [--intro=2] [--rubato] [--swing] [--literal]
      [--stop=<bar>.<beat>] [--transpose=<semitones>]
Timing (timing.py): --intro=N leaves N bars of silence first, for an accompaniment
(the first full bars; a pickup comes in on the intro's last beats); --swing
swings the eighths;
--rubato leans into phrase ends and broadens the last two bars. A score with
fermatas is read as a chorale is sung instead (timing.py: slowing into each
fermata, held longer, the last one broadest); --literal sings it as written,
and --rubato reads it as a song. The tempo map
goes into the parts file.
Pronunciations: a <score>.say file next to the score, one "word = ARPAbet" per
line (bass = B EY1 S), overrides the dictionary; the exporter lists every
English word it guessed or that has more than one pronunciation, to check.
Defaults: the bpm in the data (else 72); SATB with the soprano's text if
there's a soprano, else every part that has lyrics; German for a chorale
timeline, else English.

Phrasing: a word that ends a line (punctuation in the lyric) on a held note
gives its last BREATH_S back as a breath, so the singer breathes where a
singer would and the beat doesn't move; sing_parts.py splits phrases there.

Writes {lang, parts: {part: [[midi|null, seconds, word|null, phonemes|null,
type, syllable, syllables]]}}: type 1 rest, 2 a syllable's first note, 3 it
continues; phonemes are SoulX ARPAbet (en_...) for English, espeak-ng IPA for
any other language. A breath is a rest whose word is "<breath>".
"""
import json, os, re, subprocess, sys, unicodedata, zipfile  # noqa: E401
import xml.etree.ElementTree as ET
from music21 import spanner as m21spanner
from music21 import converter, note as m21note, chord as m21chord, harmony, dynamics as m21dynamics, instrument as m21instrument, \
    expressions as m21expressions, tempo as m21tempo, articulations as m21articulations

args = [a for a in sys.argv[1:] if not a.startswith('--')]
opt = {a[2:].split('=')[0]: a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--') and '=' in a}
flags = {a[2:] for a in sys.argv[1:] if a.startswith('--') and '=' not in a}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the project, for chorale.*
from timing import TempoMap
from written_marks import written_slurs, written_wedges
src, out = args[0], args[1]

if src.endswith('.mxl'):  # compressed MusicXML
    data, score = {}, converter.parse(src)
    with zipfile.ZipFile(src) as z:
        inner = ET.fromstring(z.read('META-INF/container.xml')).find('.//{*}rootfile').get('full-path')
        XML = z.read(inner).decode('utf-8')
else:
    raw = open(src, encoding='utf-8').read()
    data = json.loads(raw) if src.endswith('.json') else {'musicxml': raw}
    score = converter.parseData(data['musicxml'], format='musicxml')
    XML = data['musicxml']
TITLE = data.get('title') or (score.metadata.title if score.metadata else None) or os.path.splitext(os.path.basename(src))[0]
COMPOSER = data.get('composer') or (score.metadata.composer if score.metadata else None) or ''
if 'transpose' in opt:  # the whole piece moved, as a choir sings it lower when the top is out of reach
    score = score.transpose(int(opt['transpose']))
# A sung part named in another language (Tenore, Basso, Contralto, Sopran) is that voice
VOICE_NAMES = [(re.compile(r'^\s*(sopranos?|soprani|sopran|cantus|discantus|dessus)\s*$', re.I), 'Soprano'),
               (re.compile(r'^\s*(altos?|alti|alt|contralto|altus)\s*$', re.I), 'Alto'),
               (re.compile(r'^\s*(tenors?|tenore|tenori|ténor|ténors)\s*$', re.I), 'Tenor'),
               (re.compile(r'^\s*(bass|basses|basso|bassi|bassus|basse)\s*$', re.I), 'Bass')]
for p in score.parts:
    if any(isinstance(n, m21note.Note) and n.lyrics for n in p.flatten().notes):
        p.partName = next((voice for pattern, voice in VOICE_NAMES if pattern.match(p.partName or '')), p.partName)
# A tenor part written in plain treble clef sounds an octave below what it shows: the convention for
# tenors, whether or not the edition marks its clef with the little 8
for p in score.parts:
    first = next(iter(p.recurse().getElementsByClass('Clef')), None)
    if p.partName == 'Tenor' and first is not None and first.sign == 'G' and first.line == 2 and not first.octaveChange:
        p.transpose(-12, inPlace=True)
names = [p.partName for p in score.parts]


def repair_slurs(score, xml: str):
    """Slurs paired as MusicXML means them: a start with the next stop of its number, in time. music21 pairs them in
    file order, which goes wrong when a slur crosses from one voice to another on a staff (bariolage written as two
    voices, the Chaconne's bars 228-235: one voice's stops come before the other's starts in the file), and drops a
    start it never sees closed. The pairs are put back on music21's own notes, so repeats copy them as before."""
    written = written_slurs(xml)
    if len(written) != len(score.parts):   # a staff split in two (a keyboard): music21's own slurs stand
        return
    for part, marks in zip(score.parts, written):
        if not marks:
            continue
        measures = list(part.getElementsByClass('Measure'))
        def note_at(i, q, voice, grace):
            if i >= len(measures):
                return None
            here = [n for n in measures[i].recurse().notes
                    if abs(float(n.getOffsetInHierarchy(measures[i])) - q) < 1e-6 and n.duration.isGrace == grace]
            same = [n for n in here if (n.getContextByClass('Voice') is None and voice == '1')
                    or (n.getContextByClass('Voice') is not None and str(n.getContextByClass('Voice').id) == voice)]
            return (same or here or [None])[0]
        ends = {}
        for k, (i, q, voice, grace, sl) in enumerate(marks):
            for kind, number in sl:
                ends.setdefault(number, []).append(((i, q, grace is False, k), kind == 'start', (i, q, voice, grace)))
        pairs = []
        for e in ends.values():
            open_ = None
            for at, starts, where_ in sorted(e, key=lambda x: (x[0], x[1])):   # a stop before a start on one note
                if starts:
                    open_ = (at, where_)
                elif open_ is not None and at[:3] > open_[0][:3]:   # later (a grace before its note)
                    a, b = note_at(*open_[1]), note_at(*where_)
                    if a is not None and b is not None and a is not b:
                        pairs.append((a, b))
                    open_ = None
        for sl in list(part.recurse().getElementsByClass('Slur')):
            part.remove(sl, recurse=True)
        for a, b in pairs:
            part.insert(0, m21spanner.Slur([a, b]))


if XML.lstrip().startswith('<'):
    repair_slurs(score, XML)
# hairpins read from the file in time (a start with the next stop of its number), each anchored on its bar's first
# note so the bar's copies under repeats find it: music21 hangs a hairpin on notes, so one inside a held note is
# moved to the note's start and runs to the note's end
WEDGES = None
if XML.lstrip().startswith('<'):
    _w = written_wedges(XML)
    if len(_w) == len(score.parts):
        WEDGES = {}
        for part, marks in zip(score.parts, _w):
            measures = list(part.getElementsByClass('Measure'))
            def anchor(i):
                n = next(iter(measures[i].recurse().notesAndRests), None) if i < len(measures) else None
                return (n, float(n.getOffsetInHierarchy(measures[i]))) if n is not None else None
            ends = {}
            for i, q, kind, number in sorted(marks, key=lambda m: (m[0], m[1])):   # in time, then as the file has them
                ends.setdefault(number, []).append((i, q, kind))
            pins = []
            for evs in ends.values():
                open_ = None
                for i, q, kind in evs:
                    if kind == 'stop':
                        if open_:
                            pins.append((open_, (i, q))); open_ = None
                    else:
                        if open_:   # an unclosed hairpin ends where the next starts
                            pins.append((open_, (i, q)))
                        open_ = (i, q, kind)
            WEDGES[id(part)] = [(anchor(a[0]), a[1], anchor(b[0]), b[1], a[2]) for a, b in pins]
timeline = data.get('timeline')
ORIGINAL = {}
if not timeline:
    _before = list(score.parts)
    score = score.expandRepeats()
    ORIGINAL = {id(new): old for new, old in zip(score.parts, _before)}   # each part as played, to its part as written
def marked_bpm():
    """The score's own tempo mark, in quarters a minute (what it says, else what it plays at)."""
    mark = next(iter(score.recurse().getElementsByClass(m21tempo.MetronomeMark)), None)
    n = mark and (mark.number or mark.numberSounding)
    return n * mark.referent.quarterLength if n else None
BPM = float(opt.get('bpm') or data.get('bpm') or marked_bpm() or 72)
# Each language's commonest short words (and letters only it uses), to tell the lyrics' language
MARKERS = {
    'de': r"[äöüß]|\b(und|der|die|das|ich|nicht|mich|uns|mit|sein|ist|dein|mein|herr|gott)\b",
    'fr': r"[çœ]|\b(le|les|des|et|est|une|dans|pour|qui|sur|pas|du|au|avec|je|nous|vous|mon|ton|notre|seigneur|dieu)\b",
    'es': r"[ñ¿¡]|\b(el|los|las|y|que|del|en|una|por|con|para|mi|tu|su|señor|dios)\b",
    'it': r"\b(il|gli|che|di|della|del|per|con|non|si|mi|ti|è|signore|dio)\b",
    'la': r"\b(et|est|cum|qui|quae|quod|deus|dei|dominus|domine|sanctus|gloria|pater|nobis|tibi|amen|in excelsis|agnus|dona|pacem|"
          r"requiem|aeternam|kyrie|eleison|christe|ave|verum|corpus|mundi|peccata|libera|eis|cujus|ejus|pro|nostra|nostri)\b",
    'nl': r"\b(het|een|en|van|ik|niet|dat|die|op|met|voor|zijn|heer|god)\b",
    'pt': r"[ãõ]|\b(os|as|não|um|uma|para|com|meu|senhor|deus)\b",
    'sv': r"[å]|\b(och|att|det|som|är|på|för|med|jag|inte|till|herre|gud)\b",
    'en': r"\b(the|and|of|to|is|you|that|it|for|my|with|on|be|thy|thee|lord|god)\b",
}
# espeak-ng voices, where the code isn't one: church Latin is sung as Italian reads it ("pacem" is pa-chem), with
# church Latin's own rules first (church_latin)
ESPEAK = {'la': 'it'}
LATIN_SPELLING = [   # (pattern, Italian spelling), in order, on a lower-cased word
    (r'ae|æ|oe|œ', 'e'),                        # caeli, coelum: che-li, che-lum
    (r'(?<![stx])ti(?=[aeiou])', 'zi'),         # gratia: grat-si-a (hostia, mixtio keep their t)
    (r'x(?=c[ei])', 'cs'),                      # excelsis: ek-shel-sis
    (r'\bmihi\b', 'miki'), (r'\bnihil', 'nikil'),
    (r'\bj|(?<=[aeiou])j', 'i'),                # Jesu, cujus: ye-su, ku-yus
    (r'ei(?=s\b|\b)', 'ehi'),                    # Dei, eis: de-i, e-is (the h keeps Italian from gliding them together)
    (r'y', 'i'), (r'ph', 'f'), (r'th', 't'),
]
def church_latin(text: str) -> str:
    """Latin words spelled so espeak-ng's Italian reads them as church Latin is sung."""
    out = text.lower()
    for pattern, spelled in LATIN_SPELLING:
        out = re.sub(pattern, spelled, out)
    return out
def latin_ipa(ipa: str) -> str:
    """Italian's lax final vowels (mundɪ, verʊm) as church Latin sings them, pure; and an i Italian glides after a
    consonant (rekwjem, pjus) sung as its own syllable, re-qui-em, pi-us (between vowels, e-jus, it stays a glide)."""
    ipa = ipa.replace('ʊ', 'u').replace('ɪ', 'i')
    return re.sub(r'(?<=[^aeiouɛɔːˈˌ\s])j', 'i', ipa)
def sung_words(part):
    """A part's lyric syllables joined back into its words."""
    words, word = [], ''
    for n in part.flatten().notes:
        for l in (n.lyrics[:1] if isinstance(n, m21note.Note) else []):
            word += l.text or ''
            if l.syllabic not in ('begin', 'middle'):
                words.append(word); word = ''
    return words + ([word] if word else [])
def language():
    """The lyrics' language, by which language's common words they use most (a chorale timeline is German)."""
    if timeline: return 'de'
    words = ' '.join(w for p in score.parts for w in sung_words(p)).lower()
    hits = {lang: len(re.findall(pat, words)) for lang, pat in MARKERS.items()}
    best = max(hits, key=lambda k: (hits[k], k == 'en'))
    return best if hits[best] >= max(3, len(words.split()) // 20) else 'en'
LANG = opt.get('lang') or language()
BREATH = 0.5
BREATH_S, BREATH_MIN_BEATS = 0.25, 1.5  # a line-end breath, taken from a held note at least this long

def has_lyrics(part):
    return any(isinstance(n, m21note.Note) and n.lyrics for n in part.flatten().notes)
if 'parts' in opt:
    SUNG = opt['parts'].split(',')
elif 'Soprano' in names:
    SUNG = [n for n in ['Soprano', 'Alto', 'Tenor', 'Bass'] if n in names]
else:
    SUNG = [p.partName for p in score.parts if has_lyrics(p)]
# (a score nobody sings, an instrumental piece, has no text part: its instruments are played, and nothing sung)
TEXT = opt.get('text') or ((SUNG[0] if 'Soprano' not in SUNG else 'Soprano') if SUNG else None)

def score_events(part):
    out = []
    for n in part.flatten().stripTies().notesAndRests:
        if isinstance(n, harmony.ChordSymbol): continue
        if isinstance(n, m21chord.Chord): n = n.notes[-1]
        lyrics = {(l.number or 1): (l.text, l.syllabic) for l in n.lyrics} if isinstance(n, m21note.Note) else {}
        out.append((float(n.offset), float(n.quarterLength), n.pitch.midi if isinstance(n, m21note.Note) else None,
                    lyrics, any(e.classes[0] == 'Fermata' for e in n.expressions)))
    return out

def performed(evs):
    """In playback order: the data's timeline ([play, score, length] per bar),
    each bar's text line chosen by how many times it has been played."""
    if not timeline:
        return [(off, beats, midi, *(lyrics.get(1) or (lyrics[min(lyrics)] if lyrics else (None, None))), ferm)
                for off, beats, midi, lyrics, ferm in evs]
    out, seen = [], {}
    for k, (play, start, length) in enumerate(timeline):
        passes = seen[start] = seen.get(start, 0) + 1
        nxt = timeline[k + 1] if k + 1 < len(timeline) else None
        flows_on = nxt is not None and abs(nxt[1] - (start + length)) < 1e-6
        for off, beats, midi, lyrics, ferm in evs:
            if not (start - 1e-6 <= off < start + length - 1e-6): continue
            if off + beats > start + length + 1e-6 and not flows_on: beats = start + length - off
            text, syl = lyrics.get(passes) or (lyrics[max(lyrics)] if lyrics else (None, None))
            out.append((play + off - start, beats, midi, text, syl, ferm))
    return out

# A staff two voices share (SA, TB, "Women", "Men"): where the voices' own parts rest, a quartet sings it from
# there, the upper voice the chord's top note and the lower its bottom (one note: both sing it), with its words
SHARED_STAVES = [(re.compile(r'^(s\.?\s*a\.?|soprano\s*(and|&|/|\+)?\s*alto|women|ladies|upper voices)$', re.I), ('Soprano', 'Alto')),
                 (re.compile(r'^(t\.?\s*b\.?|tenor\s*(and|&|/|\+)?\s*bass|men|lower voices)$', re.I), ('Tenor', 'Bass'))]
def shared_events(part, top):
    """The upper (top) or lower voice's line through a shared staff, as its singer reads it: at each moment
    the highest (or lowest) note sounding, whichever of the staff's layers it's in, held until that voice's
    next note; with the words written there, or under the note struck with it where it has none."""
    sounding = []   # (start, end, midi, words, fermata); a tied note continues its pitch (ties joined here, not by
                    # stripTies, which on a staff of two layers joins one layer's note to the other's)
    for n in sorted(part.flatten().notes, key=lambda n: float(n.offset)):
        if isinstance(n, harmony.ChordSymbol): continue
        lyrics = {(l.number or 1): (l.text, l.syllabic) for l in n.lyrics}
        a, b = float(n.offset), float(n.offset) + float(n.quarterLength)
        ferm = any(e.classes[0] == 'Fermata' for e in n.expressions)
        for p in n.pitches:
            tied = n.tie is not None and n.tie.type in ('stop', 'continue')
            k = next((i for i, x in enumerate(sounding) if tied and x[2] == p.midi and abs(x[1] - a) < 1e-6), None)
            if k is not None:
                x = sounding[k]; sounding[k] = (x[0], b, x[2], x[3], x[4] or ferm)
            else:
                same = next((i for i, x in enumerate(sounding) if x[0] == a and x[2] == p.midi), None)
                if same is None:
                    sounding.append((a, b, p.midi, lyrics, ferm))
                elif lyrics and not sounding[same][3]:   # the same note in both layers: once, with the words either has
                    sounding[same] = (*sounding[same][:3], lyrics, sounding[same][4])
    onsets = sorted({a for a, *_ in sounding})
    line, held = [], None   # held: the note the voice is on
    for k, t in enumerate(onsets):
        here = [x for x in sounding if x[0] <= t < x[1]]   # everything sounding now, struck now or held
        pick = (max if top else min)(here, key=lambda x: x[2])
        nxt = onsets[k + 1] if k + 1 < len(onsets) else pick[1]
        if pick is held:   # still on the same note while another layer moves: it carries on
            o, b0, *rest = line[-1]
            line[-1] = (o, min(pick[1], nxt) - o, *rest)
            continue
        words = pick[3] if pick[0] == t else {}
        if pick[0] == t and not words:   # the edition writes the staff's words once, under either voice: the note struck with it
            words = next((x[3] for x in here if x[0] == t and x[3]), {})
        line.append((t, min(pick[1], nxt) - t, pick[2], words, pick[4]))
        held = pick
    return line
def fill_rests(own, shared):
    """A voice's own notes, and the shared staff's where it rests; what's left between them, rests."""
    notes = [e for e in own if e[2] is not None]
    free = lambda o, b: not any(x[0] < o + b - 1e-6 and o < x[0] + x[1] - 1e-6 for x in notes)
    notes = sorted(notes + [e for e in shared if e[2] is not None and free(e[0], e[1])], key=lambda e: e[0])
    out, t = [], 0.0
    for e in notes:   # one line: a note that would overlap the one before starts where that one ends
        if e[0] + e[1] <= t + 1e-6: continue
        if e[0] > t + 1e-6: out.append((t, e[0] - t, None, {}, False))
        start = max(e[0], t)
        out.append((start, e[0] + e[1] - start, *e[2:])); t = e[0] + e[1]
    end = max([e[0] + e[1] for e in own] + [t])
    if end > t + 1e-6: out.append((t, end - t, None, {}, False))
    return out
raw = {p.partName: score_events(p) for p in score.parts if p.partName in SUNG}
FROM_SHARED = {}   # voice -> onsets of the notes it reads from a shared staff
for sp in score.parts:
    for pattern, (upper, lower) in SHARED_STAVES:
        if sp.partName and pattern.match(sp.partName.strip()) and sp.partName not in SUNG:
            for voice, top in ((upper, True), (lower, False)):
                if voice in raw:
                    own = {round(e[0], 4) for e in raw[voice] if e[2] is not None}
                    raw[voice] = fill_rests(raw[voice], shared_events(sp, top))
                    FROM_SHARED.setdefault(voice, set()).update(round(e[0], 4) for e in raw[voice] if e[2] is not None and round(e[0], 4) not in own)
def borrow_words(raw):
    """A voice with notes but no words, after a rest or where it reads a shared staff, sings the words of a voice
    singing on the same beats (an edition writes a homophonic passage's words once, as on the SA staff for TB),
    until its own words return."""
    out = {}
    for name, evs in raw.items():
        others = {}
        for other, oevs in raw.items():
            if other == name: continue
            for o, b, m, lyr, f in oevs:
                if m is not None and lyr: others.setdefault(round(o, 4), lyr)
        filled, borrowing = [], False
        for o, b, m, lyr, f in evs:
            if m is None:
                borrowing = True
            elif lyr:
                borrowing = False
            elif (borrowing or round(o, 4) in FROM_SHARED.get(name, ())) and round(o, 4) in others:
                lyr = others[round(o, 4)]
            filled.append((o, b, m, lyr, f))
        out[name] = filled
    return out
raw = borrow_words(raw)
parts = {name: performed(evs) for name, evs in raw.items()}
# Parts nobody sings (a continuo line, an organ part) are kept for the
# accompaniment: their lowest note where they play chords
def bass_events(part):
    out = []
    for n in part.flatten().stripTies().notesAndRests:
        if isinstance(n, harmony.ChordSymbol): continue
        midi = (min(p.midi for p in n.pitches) if isinstance(n, m21chord.Chord) else
                n.pitch.midi if isinstance(n, m21note.Note) else None)
        out.append((float(n.offset), float(n.quarterLength), midi, {}, any(e.classes[0] == 'Fermata' for e in n.expressions)))
    return out
KEYS = {}   # each part's own key: two staves of one instrument share a name ("Organ", "Organ 2")
for p in score.parts:
    name, k = p.partName or 'Part', 2
    while name in KEYS.values(): name, k = f'{p.partName or "Part"} {k}', k + 1
    KEYS[id(p)] = name
INSTRUMENTS = {KEYS[id(p)]: performed(bass_events(p)) for p in score.parts if p.partName not in SUNG and p.partName}
# A string part is known by its name, whatever instrument the file marks it as (an export may mark every part a
# piano): violin, viola, cello or double bass, in the usual languages and abbreviations. The double bass plays
# its written line an octave lower, as it sounds.
STRING_NAMES = [(re.compile(r'violoncell|\bcello|\bvc\b|\bvlc\b', re.I), 'cello'),
                (re.compile(r'contra\s*-?\s*bass|contrabbass|kontrabass|double\s*bass|violone|\bcb\b|\bkb\b', re.I), 'bass'),
                (re.compile(r'\bviolas?\b|bratsche|\bvla\b|\bvle\b', re.I), 'viola'),
                (re.compile(r'vi\w{0,2}lin|violon\b|geige|\bvln?\b|\bvl\.', re.I), 'violin')]   # vi..lin: also an edition's "Vilino"
def string_of(part):
    """'violin', 'viola', 'cello' or 'bass' for a string part (by its name), else None."""
    if part.partName in SUNG or has_lyrics(part):
        return None
    return next((kind for pattern, kind in STRING_NAMES if pattern.search(part.partName or '')), None)
# The continuo's bass: the part named for it (an organ, a continuo, "basso", the bass line shared by the bass
# and the organ), else the lowest string; the organ realizes its figures over it
CONTINUO_NAME = re.compile(r'organ|orgel|orgue|continuo|\bb\.?\s*c\.?\b|basso|\bbass\b', re.I)
CONTINUO = next((KEYS[id(p)] for p in score.parts if p.partName not in SUNG and not has_lyrics(p) and CONTINUO_NAME.search(p.partName or '')),
                next((KEYS[id(p)] for kind in ('bass', 'cello') for p in score.parts if string_of(p) == kind), None))

# A keyboard part the score writes out (an organ or piano accompaniment, both
# staves) is kept note for note, each with the dynamic written over it, for
# the accompaniment to play as written. A keyboard part is one marked as a
# keyboard instrument (music21 files its organs apart from its keyboards, so
# they're named here too) or named like one; an instrument doubling the voices
# (a horn, an oboe) isn't one, and a part with words is sung.
KEYBOARD = re.compile(r'organ|orgue|orgel|piano|klavier|harpsichord|cembalo|clavecin|keyboard|harmonium|accomp', re.I)
def is_keyboard(part):
    inst = part.getInstrument(returnDefault=False)
    return (isinstance(inst, (m21instrument.KeyboardInstrument, m21instrument.Organ)) or bool(KEYBOARD.search(part.partName or ''))) \
        and part.partName not in SUNG and not has_lyrics(part) and string_of(part) is None   # a string part shared with the organ is a continuo
ARTICULATION = [(m21articulations.Staccatissimo, 'staccatissimo'), (m21articulations.Staccato, 'staccato'),
                (m21articulations.Spiccato, 'staccato'), (m21articulations.Tenuto, 'tenuto'),
                (m21articulations.StrongAccent, 'accent'), (m21articulations.Accent, 'accent')]
def articulation(n):
    return next((name for cls, name in ARTICULATION if any(isinstance(a, cls) for a in n.articulations)), '')
def written_events(part):
    """Every note of the part, a chord's each pitch, with the dynamic in force and its articulation; they ride
    in performed()'s text and syllable slots, so a timeline's bars map them like a lyric."""
    marks = sorted((float(d.getOffsetInHierarchy(part)), d.value) for d in part.recurse().getElementsByClass(m21dynamics.Dynamic))
    out = []
    for n in part.flatten().stripTies().notes:
        if isinstance(n, harmony.ChordSymbol): continue
        dyn = next((v for o, v in reversed(marks) if o <= float(n.offset) + 1e-6), 'mf')
        ferm = any(e.classes[0] == 'Fermata' for e in n.expressions)
        for p in n.pitches:
            out.append((float(n.offset), float(n.quarterLength), p.midi, {1: (dyn, articulation(n))}, ferm))
    return sorted(out, key=lambda e: (e[0], e[2]))
# Each part's expression marks, in score quarters: dynamics, hairpins, and the
# words (cresc., dim., subito, dolce, marcato, rall., a tempo), for the
# accompaniment's shape (expression.py) and the tempo's slowings
_COPIES = None
def copies_of(el):
    """Where a note sits in the score as performed: expanding repeats copies every note, and a slur or hairpin
    still names the notes it was written on, so it's found through the copies made from them (one each time the
    passage is played)."""
    global _COPIES
    if _COPIES is None:
        _COPIES = {}
        for n in score.recurse().notesAndRests:
            o = n.derivation.origin
            while o is not None:
                _COPIES.setdefault(id(o), []).append(n)
                o = o.derivation.origin
    try:
        return [float(el.getOffsetInHierarchy(score))]
    except Exception:
        return sorted(float(n.getOffsetInHierarchy(score)) for n in _COPIES.get(id(el), []))
def where(el):
    """An element's score position (the first, if a repeat plays it more than once)."""
    at = copies_of(el)
    return at[0] if at else None
def spans(first, last):
    """Each [start, end] a spanner's first and last notes cover, once for every time the passage is played."""
    a, b = copies_of(first), copies_of(last)
    return [[x, max(x, y)] for x, y in zip(a, b)]
def marks_of(part):
    dyn = [[float(d.getOffsetInHierarchy(score)), d.value] for d in part.recurse().getElementsByClass(m21dynamics.Dynamic)]
    pins = []
    if WEDGES is not None and id(ORIGINAL.get(id(part), part)) in WEDGES:
        for a, qa, b, qb, kind in WEDGES[id(ORIGINAL.get(id(part), part))]:
            if a is None or b is None: continue
            for x, y in zip(copies_of(a[0]), copies_of(b[0])):
                pins.append([x - a[1] + qa, max(x - a[1] + qa, y - b[1] + qb), kind])
    for sp in ([] if WEDGES is not None else part.recurse().getElementsByClass(m21dynamics.DynamicWedge)):
        first, last = sp.getFirst(), sp.getLast()
        if first is None or last is None: continue
        for a, b in spans(first, last):
            pins.append([a, b + float(last.quarterLength), 'cresc' if isinstance(sp, m21dynamics.Crescendo) else 'dim'])
    words = [[float(w.getOffsetInHierarchy(score)), w.content.strip().lower()] for w in part.recurse().getElementsByClass(m21expressions.TextExpression)
             if w.content and w.content.strip()]
    return {'dynamics': sorted(dyn), 'hairpins': sorted(pins), 'words': sorted(words)}
MARKS = {} if timeline else {KEYS[id(p)]: marks_of(p) for p in score.parts}
SLOW_WORDS = {'molto rall': 0.3, 'molto rit': 0.3, 'poco rall': 0.12, 'poco rit': 0.12, 'rall': 0.2, 'rit': 0.2, 'allarg': 0.2}
def slowings(total_q):
    """(start, end, by) for each rall./rit. written anywhere: to the next a tempo or tempo mark, else the end."""
    words = sorted({(q, w) for m in MARKS.values() for q, w in m['words']})
    tempo_at = sorted(float(t.getOffsetInHierarchy(score)) for t in score.recurse().getElementsByClass(m21tempo.MetronomeMark))
    out = []
    for q, w in words:
        by = next((v for k, v in SLOW_WORDS.items() if k in w), None)
        if by is None or any(abs(q - a) < 1e-6 for a, _, _ in out): continue
        ends = [x for x, w2 in words if x > q and 'a tempo' in w2] + [t for t in tempo_at if t > q]
        out.append((q, min(ends, default=total_q), by))
    return out
WRITTEN = {KEYS[id(p)]: performed(written_events(p)) for p in score.parts if is_keyboard(p)}
STRINGS = {KEYS[id(p)]: performed(written_events(p)) for p in score.parts if string_of(p)}
def notations_of(part):
    """A string part's notes marked to be played a particular way: [onset, length, 'tremolo' | 'harmonic'] (a
    tremolo's strokes; a harmonic, its circle, sounding as written)."""
    out = []
    for n in part.flatten().stripTies().notes:
        if any(e.classes[0] == 'Tremolo' for e in n.expressions):
            out.append([float(n.offset), float(n.quarterLength), 'tremolo'])
        elif any(isinstance(a, m21articulations.Harmonic) for a in n.articulations):
            out.append([float(n.offset), float(n.quarterLength), 'harmonic'])
    return out
NOTATIONS = {KEYS[id(p)]: ([] if timeline else notations_of(p)) for p in score.parts if string_of(p)}
STRING_KIND = {KEYS[id(p)]: string_of(p) for p in score.parts if string_of(p)}
def slurs_of(part):
    """A part's slurs, [first note's onset, last note's onset] in quarters: the bow strokes it writes."""
    out = []
    for sl in part.recurse().getElementsByClass('Slur'):
        first, last = sl.getFirst(), sl.getLast()
        if first is not None and last is not None:
            out += spans(first, last)
    return sorted(out)
SLURS = {KEYS[id(p)]: slurs_of(p) for p in score.parts if string_of(p)}
# The keyboard part's pedal marks, [start, end] in quarters: where the score says when to pedal
PEDAL = sorted([a, b + float(sp.getLast().quarterLength)]
               for p in score.parts if is_keyboard(p) for sp in p.recurse().getElementsByClass(m21expressions.PedalMark)
               if sp.getFirst() is not None and sp.getLast() is not None for a, b in spans(sp.getFirst(), sp.getLast()))
# Figured bass where the score encodes it: [quarter offset, figures as written]
FIGURES = [[float(f.getOffsetInHierarchy(score)), f.notation.notationColumn if hasattr(f.notation, 'notationColumn') else str(f.notationString)]
           for f in score.recurse() if 'FiguredBassIndication' in f.classes]

# --stop=<bar>.<beat>: everyone ends together there (bars counted as
# performed, repeats taken), on whatever they're singing at that beat, held as
# a fermata: how a canon that goes round "until the end" is brought to a close
if 'stop' in opt:
    bar, beat = (opt['stop'].split('.') + ['1'])[:2]
    measures = list(score.parts[0].getElementsByClass('Measure'))
    m = measures[int(bar) - 1]
    beat_q = (m.timeSignature or score.parts[0].recurse().getElementsByClass('TimeSignature').first()).beatDuration.quarterLength
    stop_q = float(m.offset) + (int(beat) - 1) * beat_q
    def cut(evs):
        kept = []
        for off, beats, midi, text, syl, ferm in evs:
            if off < stop_q - 1e-6:
                kept.append((off, min(beats, stop_q - off), midi, text, syl, ferm))
            elif abs(off - stop_q) < 1e-6 and midi is not None:
                kept.append((off, beat_q, midi, text, syl, True))   # the last chord, a fermata
        return kept
    parts = {name: cut(evs) for name, evs in parts.items()}
    INSTRUMENTS = {name: cut(evs) for name, evs in INSTRUMENTS.items()}
    WRITTEN = {name: cut(evs) for name, evs in WRITTEN.items()}
    STRINGS = {name: cut(evs) for name, evs in STRINGS.items()}
    SLURS = {name: [sl for sl in sls if sl[0] < stop_q] for name, sls in SLURS.items()}
    FIGURES = [f for f in FIGURES if f[0] <= stop_q + 1e-6]

# Every part's notes in quarters, as performed: what an accompaniment plays from
# (through the tempo map, so it holds and moves with the choir)
EVENTS = {name: [[off, beats, midi] for off, beats, midi, *_ in evs if midi is not None]
          for name, evs in {**parts, **INSTRUMENTS}.items()}
FERMATA_Q = sorted({off for evs in parts.values() for off, beats, midi, *_, ferm in evs if ferm and midi is not None})

# The song's own pronunciations, before any dictionary
SAY = {}
say_file = re.sub(r'\.(json|xml|musicxml|mxl)$', '', src) + '.say'
try:
    for line in open(say_file, encoding='utf-8'):
        if '=' in line and not line.lstrip().startswith('#'):
            w, ph = line.split('=', 1)
            SAY[w.strip().lower()] = 'en_' + '-'.join(ph.split())
except FileNotFoundError:
    pass
to_check = {}  # word -> why it needs an ear

_cmu = _g2p = None
def phonemes(word: str) -> str:
    """English: the song's .say file, then CMUdict, then g2p_en. Any other language: espeak-ng's IPA
    for it (sing_parts.arpabet spells that in English phonemes)."""
    global _cmu, _g2p
    if LANG != 'de' and word.lower() in SAY:
        return SAY[word.lower()]
    if LANG != 'en':
        said = church_latin(word) if LANG == 'la' else word
        r = subprocess.run(['espeak-ng', '-v', ESPEAK.get(LANG, LANG), '-q', '--ipa', said], capture_output=True, text=True).stdout
        r = re.sub(r'\s|\([a-z]{2,3}\)', '', r)   # its "(en)...(fr)" when it switches language for a word it doesn't know
        return latin_ipa(r) if LANG == 'la' else r
    if _cmu is None:
        import nltk
        try: _cmu = nltk.corpus.cmudict.dict()
        except LookupError: nltk.download('cmudict', quiet=True); _cmu = nltk.corpus.cmudict.dict()
    w = word.lower()
    for key in (w, w.rstrip("'") + 'g' if w.endswith("in'") else None):
        if key and key in _cmu:
            prons = _cmu[key]
            # A real homograph (bass, wind, lead): same length, stressed vowels differ
            alts = [p for p in prons[1:] if len(p) == len(prons[0]) and any(
                x != y and x[-1] == '1' and y[-1] == '1' for x, y in zip(prons[0], p))]
            if alts:
                to_check[w] = 'means? ' + ' | '.join(' '.join(p) for p in [prons[0], *alts]) + '  (using the first)'
            return 'en_' + '-'.join(prons[0])
    if _g2p is None:
        from g2p_en import G2p
        _g2p = G2p()
    guess = [p for p in _g2p(w) if re.match(r'^[A-Z]+\d?$', p)]
    to_check[w] = 'guessed: ' + ' '.join(guess)
    return 'en_' + '-'.join(guess)

def line_ipa(texts: list[str]) -> list[str] | None:
    """A line's words' IPA from espeak-ng given the whole line, or None where it can't be dealt back a word each
    (English, which reads words from its dictionary; a word the song's .say file spells; espeak merging or
    splitting words). A liaison consonant espeak hangs on a word ("le-z") starts the next one, as it's sung."""
    if LANG == 'en' or not texts or any(t.lower() in SAY for t in texts):
        return None
    said = ' '.join(church_latin(t) for t in texts) if LANG == 'la' else ' '.join(texts)
    r = subprocess.run(['espeak-ng', '-v', ESPEAK.get(LANG, LANG), '-q', '--ipa', said], capture_output=True, text=True).stdout
    if LANG == 'la':
        r = latin_ipa(r)
    toks = re.sub(r'\([a-z]{2,3}\)', '', r).split()
    counts = [len(t.split()) for t in texts]
    if len(toks) != sum(counts):
        return None
    for i, tok in enumerate(toks):
        m = re.search(r'-([^-ˈˌ]+)$', tok)
        if m and i + 1 < len(toks):
            toks[i], toks[i + 1] = tok[:m.start()], m.group(1) + toks[i + 1]
        toks[i] = toks[i].replace('-', '')
    out, k = [], 0
    for c in counts:
        out.append(''.join(toks[k:k + c])); k += c
    return out

def sung_e(word: str, ipa: str, notes: int, syllables: list[str] | None = None) -> str:
    """French sings a mute e that speech drops, where the music gives it a note: "â-me", "lan-guis-san-te",
    "main-te-nant". espeak's spoken IPA has a vowel too few for the syllables the score sets, so each e is put
    back: inside the word, a syllable spelled consonants + e sings ə after its first consonant; at the end, the
    word's last e."""
    if LANG != 'fr' or notes < 2:
        return ipa
    from sing_parts import arpabet, _vowel_at
    count = lambda x: sum(p[-1:].isdigit() for p in arpabet(x)[3:].split('-'))
    for k, syl in enumerate((syllables or [])[1:-1], 1):   # middle syllables, in order
        if count(ipa) >= notes or not re.fullmatch(r"[^aeiouyàâäéèêëîïôöûùüœæ\W]+e", syl.lower().strip("-' ")):
            continue
        seen, i = 0, 0   # past the vowel of every syllable before this one, then its opening consonant
        while i < len(ipa) and seen < k:
            if _vowel_at(ipa, i):
                seen += 1
                i += 1
                while i < len(ipa) and (unicodedata.combining(ipa[i]) or ipa[i] in 'ː' or _vowel_at(ipa, i)):
                    i += 1
            else:
                i += 1
        while i < len(ipa) and ipa[i] in 'ˈˌ':
            i += 1
        if i < len(ipa):
            ipa = ipa[:i + 1] + 'ə' + ipa[i + 1:]
    if count(ipa) == notes - 1 and re.search(r'(e|es|ent)$', word.lower()):
        ipa += 'ə'
    return ipa

def lyric_of(evs):
    """A part's words: each syllable onset -> word id and which syllable it is,
    and which words end a line of the lyric"""
    word_at, syl_at, words, cur, line_ends, spelled = {}, {}, [], [], set(), []
    def flush():
        if not cur: return
        text = ''.join(t for _, t in cur)
        clean = re.sub(r"[^\wäöüÄÖÜß' ]", '', text).strip()   # an elision ("ble à" on one note) keeps its space: two words
        if re.search(r"[,.;:!?]['\"’”)]*$", text): line_ends.add(len(words))
        words.append((clean, None, len(cur)))
        spelled.append([t for _, t in cur])
        for k, (off, _) in enumerate(cur):
            word_at[off] = len(words) - 1
            syl_at[off] = k
        cur.clear()
    for off, beats, midi, text, syl, ferm in evs:
        if midi is None or text is None: continue
        cur.append((off, text.strip()))
        # a syllable written with its hyphen ("Sau-", "somm-") goes on into the next, whatever it's marked: editions
        # often mark one "single" (a word of its own) or "end"
        if syl in (None, 'single', 'end') and not text.strip().endswith('-'): flush()
    flush()
    # Each line of the lyric pronounced as it's sung, a sentence at a time: its liaisons ("les yeux", lé-zyeu),
    # elisions and words run together; a word on its own where the line can't be dealt back word for word
    start = 0
    for end in sorted(line_ends | {len(words) - 1}):
        span = range(start, end + 1)
        said = line_ipa([words[i][0] for i in span])
        if said is None:
            if LANG != 'en' and len(span) > 1:
                print(f'pronounced word by word (no liaisons): {" ".join(words[i][0] for i in span)}', file=sys.stderr)
            said = [phonemes(words[i][0]) for i in span]
        for i, ipa in zip(span, said):
            words[i] = (words[i][0], sung_e(words[i][0], ipa, words[i][2], spelled[i]), words[i][2])
        start = end + 1
    return words, word_at, syl_at, line_ends, sorted(word_at)

# A chorale lays the text part's words on every part; a cast each sings their own
def first_word(evs):
    return next((off for off, beats, midi, text, *_ in evs if midi is not None and text), None)
# Each part sings its own words where it has them and enters on its own (a canon; a motet whose voices come in one
# after another): laying one part's words on the rest would silence them until that part came in
entries = [first_word(parts[p]) for p in SUNG]
OWN = 'text' not in opt and len(SUNG) > 1 and (
    'Soprano' not in SUNG or (all(e is not None for e in entries) and max(entries) - min(entries) > 1.0))
if TEXT is None:
    words, word_at, syl_at, line_ends, onsets, breaths = [], {}, {}, set(), [], []
else:
    words, word_at, syl_at, line_ends, onsets = lyric_of(parts[TEXT])
    breaths = sorted({off + beats for off, beats, midi, *_, ferm in parts[TEXT] if ferm})
sec = 60 / BPM
ts = score.parts[0].flatten().getElementsByClass('TimeSignature').first()
bar_q = ts.barDuration.quarterLength if ts else 4.0
played_too = [] if SUNG else list(INSTRUMENTS.values())     # with nobody singing, the piece is as long as its instruments play
total_q = max((off + beats for evs in [*parts.values(), *WRITTEN.values(), *played_too] for off, beats, *_ in evs), default=0.0)   # an accompaniment can outlast the voices
# The intro's bars start at the first bar line on or after the first sung note
first_sung = min((off for evs in [*parts.values(), *played_too] for off, _, midi, *_ in evs if midi is not None), default=0.0)
bar_lines = sorted({float(m.offset) for m in score.parts[0].getElementsByClass('Measure')} | {total_q})
entry_q = next(b for b in bar_lines if b >= first_sung - 1e-6)
fermatas = sorted({(off, off + beats) for off, beats, midi, *_, ferm in (parts[TEXT] if TEXT else []) if ferm and midi is not None})
interpret = fermatas and not ({'literal', 'rubato'} & flags)
# A piece that players alone play ends with a slowing into its last note if it writes none: from a bar before the
# last note begins to the end, as a written rall. slows (players take that without being told; the notes stay as
# written). Not where the score's own slowing already reaches the end.
_slow = [] if 'literal' in flags else slowings(total_q)
if not SUNG and played_too and not any(end >= total_q - 1e-6 for _, end, _ in _slow):
    _last = max(off for evs in played_too for off, _, midi, *_ in evs if midi is not None)
    _slow = _slow + [(max(_last - bar_q, 0.0), total_q, SLOW_WORDS['rall'])]
tm = TempoMap(BPM, bar_q, total_q, int(opt.get('intro', 0)), 'rubato' in flags,
              {b: BREATH * sec for b in breaths}, entry_q, 'swing' in flags, fermatas if interpret else None,
              _slow)
# The phrases, in seconds: each runs from its first note (after the breath
# that ends the one before) to the end of its fermata
phrase_ends = [b for _, b in fermatas] or [total_q]
if phrase_ends[-1] < total_q - 1e-6: phrase_ends.append(total_q)
phrases, begin = [], first_sung
for b in phrase_ends:
    phrases.append([round(tm.start(begin), 3), round(tm.end(b), 3)])
    begin = b

result, line_starts = {}, {}
text_lyric = (words, word_at, syl_at, line_ends, onsets)
for pname, evs in parts.items():
    # each part sings the words the score gives it; a part written without words sings the text part's
    own = OWN or any(midi is not None and text for _, _, midi, text, *_ in evs)
    words, word_at, syl_at, line_ends, onsets = lyric_of(evs) if own else text_lyric
    notes, pending, last = [], list(breaths), None  # last: (word id, syllable) being sung
    wid = {}  # row -> word id
    if tm.intro_s: notes.append([None, tm.intro_s, None, None, 1, None, None])  # the accompaniment's intro
    def note(midi, secs, w, k, kind):
        wid[len(notes)] = w
        return [midi, secs, words[w][0], words[w][1], kind, k, words[w][2]]
    for off, beats, midi, *_ in evs:
        while pending and pending[0] <= off + 1e-6:
            notes.append([None, tm.holds[pending[0]], None, None, 1, None, None]); pending.pop(0); last = None
        if midi is None:
            notes.append([None, tm.end(off + beats) - tm.start(off), None, None, 1, None, None]); last = None; continue
        cuts = [off] + [o for o in onsets if off + 1e-6 < o < off + beats - 1e-6] + [off + beats]
        for a, b in zip(cuts, cuts[1:]):
            w = word_at.get(a)
            if w is not None and (w, syl_at[a]) != last:
                last = (w, syl_at[a])
                notes.append(note(midi, tm.end(b) - tm.start(a), w, last[1], 2))
            elif last is not None:
                notes.append(note(midi, tm.end(b) - tm.start(a), last[0], last[1], 3))
            else:
                # No syllable yet after a rest: a part coming in while the text
                # part's next syllable starts takes it early; otherwise it rests
                nxt = next((o for o in onsets if o >= a), None)
                if nxt is not None and nxt < b - 1e-6:
                    last = (word_at[nxt], syl_at[nxt])
                    notes.append(note(midi, tm.end(b) - tm.start(a), last[0], last[1], 2))
                else:
                    notes.append([None, tm.end(b) - tm.start(a), None, None, 1, None, None])
    # The notes that start a line of the lyric (after a word with punctuation): where a long phrase is split
    # for singing (sing_parts.target), as a singer would breathe there
    starts, before = [], None
    for i, row in enumerate(notes):
        if row[0] is None or i not in wid: continue
        if row[4] == 2 and not row[5] and before is not None and before != wid[i] and before in line_ends:
            starts.append(row)
        before = wid[i]
    # Breaths at line ends: the word's last note, held, gives up its tail
    sec_beat = 60 / BPM
    for i in range(len(notes) - 1, -1, -1):
        row = notes[i]
        if row[0] is None or wid[i] not in line_ends: continue
        if i + 1 < len(notes) and wid.get(i + 1) == wid[i]: continue  # not the word's last note
        if row[1] < BREATH_MIN_BEATS * sec_beat: continue
        if i + 1 < len(notes) and notes[i + 1][0] is None: continue  # a rest follows already
        if all(r[0] is None for r in notes[i + 1:]): continue  # the last note: nothing to breathe for
        take = min(BREATH_S, row[1] * 0.3)
        row[1] -= take
        notes.insert(i + 1, [None, take, '<breath>', None, 1, None, None])
    result[pname] = notes
    line_starts[pname] = [k for k, row in enumerate(notes) if any(row is r for r in starts)]
# an upbeat: the length of a first bar shorter than the others (the bars' halves and beats are counted from its end)
PICKUP_Q = bar_lines[1] - bar_lines[0] if len(bar_lines) > 2 and bar_lines[1] - bar_lines[0] < bar_q - 1e-6 else 0.0
# a dynamic most of the string parts take together reaches the parts that play with them unmarked (tutti.py): added to
# their marks, and to the dynamic each of their notes carries
if MARKS and len(STRINGS) > 1:
    from chorale import tutti
    _first = tutti.opening({n: MARKS[n]['dynamics'] for n in STRINGS if n in MARKS})
    if _first:                      # an unmarked opening, at the loud dynamic the parts return to
        for _n in STRINGS:
            if _n in MARKS and not (MARKS[_n]['dynamics'] and MARKS[_n]['dynamics'][0][0] < 1e-6):
                MARKS[_n]['dynamics'] = [[0.0, _first]] + MARKS[_n]['dynamics']
    _added = tutti.follow({n: MARKS[n]['dynamics'] for n in STRINGS if n in MARKS},
                          {n: [e[0] for e in evs if e[2] is not None] for n, evs in STRINGS.items()}, bar_q)
    for _n in STRINGS:
        if _n not in MARKS: continue
        MARKS[_n]['dynamics'] = sorted(MARKS[_n]['dynamics'] + _added.get(_n, []))
        _now = MARKS[_n]['dynamics']
        STRINGS[_n] = [(e[0], e[1], e[2], next((v for o, v in reversed(_now) if o <= e[0] + 1e-6), e[3]), *e[4:]) if e[2] is not None else e
                       for e in STRINGS[_n]]
# where each string part accompanies, so that it plays under whoever has the line (tutti.under). Off: it guesses who
# has the line from who has the most notes, which in real music is often the accompaniment, and it lowered parts for a
# third to over half of a movement on that guess. The score's own dynamics say who is under.
PLAYS_UNDER = False
UNDER = {}
if PLAYS_UNDER and len(STRINGS) > 1:
    from chorale import tutti as _tutti
    UNDER = _tutti.under({n: [e[0] for e in evs if e[2] is not None] for n, evs in STRINGS.items()}, bar_q)
# a trill written as its long note and termination is played as a trill (trills.py)
if STRINGS and not timeline:
    from chorale import trills
    for _n in STRINGS:
        STRINGS[_n], SLURS[_n] = trills.played(STRINGS[_n], SLURS[_n], BPM)
# A piece's last note, held into the rest after it, up to a beat: players let the end sound rather than stop it on
# the written value (the Preludio's closing quaver: Telmányi holds it about 1.0 s, Colbentson about 0.45 s, against
# 0.25 s written)
LAST_HELD_Q = 1.0
if 'literal' not in flags:
    for _n, _evs in STRINGS.items():
        _k = max((i for i, e in enumerate(_evs) if e[2] is not None), default=None)
        if _k is not None:
            _e = _evs[_k]
            _evs[_k] = (_e[0], max(_e[1], min(_e[1] + LAST_HELD_Q, total_q - _e[0])), *_e[2:])
json.dump({'title': TITLE, 'composer': COMPOSER, 'bpm': BPM, 'lang': LANG, 'timing': tm.to_json(), 'pickup_q': PICKUP_Q, 'phrases': phrases, 'line_starts': line_starts,
           'sung': SUNG, 'events': EVENTS, 'written': {n: [[o, b, m, d, a or ''] for o, b, m, d, a, *_ in evs if m is not None] for n, evs in WRITTEN.items()}, 'marks': MARKS,
           'pedal': PEDAL, 'figures': FIGURES, 'fermatas_q': FERMATA_Q, 'continuo': CONTINUO,
           'strings': {n: {'instrument': STRING_KIND[n], 'notes': [[o, b, m, d, a or ''] for o, b, m, d, a, *_ in evs if m is not None],
                           'slurs': SLURS[n], 'notations': NOTATIONS[n], 'under': UNDER.get(n, [])}
                       for n, evs in STRINGS.items()},
           'parts': result},
          open(out, 'w'), ensure_ascii=False, indent=1)
print(out, LANG, f'{BPM:g} bpm', {p: len(n) for p, n in result.items()}, len(words), 'words')
if to_check:
    print(f'Check these (fix in {os.path.basename(say_file)}):')
    for w, why in sorted(to_check.items()): print(f'  {w}: {why}')
