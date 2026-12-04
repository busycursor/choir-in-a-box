"""An edition's performance marks carried onto a score whose notes are right: the notes come from the base score
(the Bach Violin Dataset's MusicXML, its slurs all correct), the dynamics, hairpins and expression words from an
edited edition read by optical music recognition (Audiveris's MusicXML, one file per page or part of a page).

Recognition gets notes wrong (a missed clef or key moves every pitch after it), so marks aren't placed by bar
number: both scores' notes are lined up by staff position (step and octave, the accidental left out), and a mark
goes to the base note its recognised note lined up with. A bar whose notes mostly didn't line up gives no marks.
Several editions combine by passage: the first is the plan, a later one fills only stretches the first leaves
unmarked, so two editors' readings are never mixed inside one passage.

  engine/soulx/.venv/bin/python scripts/strings/edition_marks.py BASE.xml OUT.musicxml REPORT.json \\
      EDITION_A_PAGE1.mxl EDITION_A_PAGE2.mxl ... -- EDITION_B_PAGE1.mxl ...
"""
import copy, json, re, sys, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

STEPS = 'CDEFGAB'
WORDS = ('cresc', 'decresc', 'dim', 'poco a poco', 'sempre', 'dolce', 'espress', 'sotto voce', 'marcato', 'sostenuto',
         'subito', 'piano', 'forte', 'calando', 'smorz', 'morendo', 'a tempo', 'rit', 'rall', 'largamente', 'tranquillo')
DYNAMICS = ('pppp', 'ppp', 'pp', 'p', 'mp', 'mf', 'f', 'ff', 'fff', 'sf', 'sfz', 'fp', 'rfz', 'fz')
MIN_MATCH = 0.5          # of a bar's notes lined up, for its marks to be taken
PAGES = Path(__file__).resolve().parents[2] / 'engine/scratch/editions/omr'   # the page images
WORK = Path(__file__).resolve().parents[2] / 'engine/scratch/editions'
MANUAL = None
PASSAGE_BARS = 8         # an edition fills only passages this long the plan leaves without a dynamic or hairpin


def xml_of(path: Path) -> str:
    if path.suffix == '.mxl':
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.endswith('.xml') and not n.startswith('META'))
        return z.read(name).decode('utf-8')
    return path.read_text()


def word_kept(text: str) -> str | None:
    t = ' '.join(text.lower().split())
    return t if any(w in t for w in WORDS) and len(t) < 40 else None


def events(xml):
    """Each note (bar, quarters, step, octave, element) in reading order, and each mark (kind, value, the index of
    the note it sits on): a direction belongs to the next note at or after it, an articulation to its own note."""
    root = ET.fromstring(xml) if isinstance(xml, str) else xml
    part = root.find('part')
    notes, marks = [], []
    divisions = 1
    pending = []
    for b, measure in enumerate(part.findall('measure')):
        t = last = 0.0
        for el in measure:
            if el.tag == 'attributes' and el.find('divisions') is not None:
                divisions = int(el.find('divisions').text)
            elif el.tag == 'backup':
                t -= int(el.find('duration').text) / divisions
            elif el.tag == 'forward':
                t += int(el.find('duration').text) / divisions
            elif el.tag == 'direction':
                for dt in el.findall('direction-type'):
                    for d in dt.findall('dynamics'):
                        for v in d:
                            if v.tag in DYNAMICS:
                                pending.append(('dynamic', v.tag))
                    for w in dt.findall('wedge'):
                        kind = w.get('type')
                        pending.append(('wedge', {'crescendo': 'cresc', 'diminuendo': 'dim'}.get(kind, kind)))
                    for w in dt.findall('words'):
                        kept = word_kept(w.text or '')
                        if kept:
                            pending.append(('words', kept))
            elif el.tag == 'note':
                dur = int(el.find('duration').text) / divisions if el.find('duration') is not None else 0.0
                chord = el.find('chord') is not None
                at = last if chord else t
                p = el.find('pitch')
                if p is not None:
                    notes.append((b, at, p.find('step').text, int(p.find('octave').text), el))
                    for kind, value in pending:
                        marks.append((kind, value, len(notes) - 1))
                    pending = []
                    n = el.find('notations')
                    if n is not None:
                        for a in n.iter():
                            if a.tag in ('accent', 'strong-accent', 'staccato', 'tenuto', 'fermata', 'up-bow',
                                         'down-bow', 'arpeggiate'):
                                marks.append(('articulation', a.tag, len(notes) - 1))
                if not chord and el.find('grace') is None:
                    last = at
                    t += dur
    return notes, marks


def ordered(notes):
    """Reading order: bar, then time, then high to low (a chord read from the top, as the base's top line)."""
    return sorted(range(len(notes)), key=lambda i: (notes[i][0], round(notes[i][1], 3),
                                                   -(notes[i][3] * 7 + STEPS.index(notes[i][2]))))


def align(a: list, b: list, band: int = 600):
    """Needleman-Wunsch on staff positions, within a band around the diagonal: pairs (i, j) lined up exactly."""
    n, m = len(a), len(b)
    GAP = -1.0
    score = np.full((n + 1, m + 1), -1e9)
    move = np.zeros((n + 1, m + 1), dtype=np.int8)
    score[0, :band + 1] = GAP * np.arange(min(m, band) + 1)
    score[:band + 1, 0] = GAP * np.arange(min(n, band) + 1)
    for i in range(1, n + 1):
        centre = int(i * m / max(n, 1))
        lo, hi = max(1, centre - band), min(m, centre + band)
        js = np.arange(lo, hi + 1)
        bj = np.array([b[j - 1] for j in js])
        same = (bj == a[i - 1])
        # the step from the note before, too: a misread clef moves every note of a line by the same amount, so
        # its notes still line up by the steps between them
        step_a = a[i - 1] - a[i - 2] if i > 1 else 0
        step_b = np.array([b[j - 1] - b[j - 2] if j > 1 else 0 for j in js])
        stepped = (step_b == step_a) & ~same
        sub = score[i - 1, js - 1] + np.where(same, 2.0, np.where(stepped, 1.5, -1.0))
        up = score[i - 1, js] + GAP
        best = np.maximum(sub, up)
        mv = np.where(sub >= up, 0, 1).astype(np.int8)
        row = score[i]
        # the left move runs along the row
        for k, j in enumerate(js):
            left = row[j - 1] + GAP
            if left > best[k]:
                row[j] = left; move[i, j] = 2
            else:
                row[j] = best[k]; move[i, j] = mv[k]
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        mv = move[i, j]
        if mv == 0:
            if a[i - 1] == b[j - 1] or (i > 1 and j > 1 and a[i - 1] - a[i - 2] == b[j - 1] - b[j - 2]):
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


VOCAB = ('cresc.', 'dim.', 'decresc.', 'poco a poco cresc.', 'poco a poco dim.', 'sempre cresc.', 'sempre dim.',
         'sempre pp', 'sempre p', 'sempre f', 'sempre ff', 'dolce', 'espress.', 'sostenuto', 'marcato', 'sotto voce',
         'piano', 'forte', 'calando', 'smorzando', 'morendo', 'a tempo', 'rit.', 'rall.', 'largamente', 'tranquillo',
         'sempre forte e largamente', 'sempre staccato', 'p dolce', 'f sempre cresc.')
OCR = Path(__file__).resolve().parents[2] / 'engine/tools/ocr_words'
STRIP, STRIP_STEP = 240, 160   # px of the 300 dpi page each OCR strip covers, and how far apart they start


def page_bars(omr: Path):
    """Each bar Audiveris found on the page, in reading order: (staff top y, staff bottom y, left x, right x)."""
    z = zipfile.ZipFile(omr)
    sheet = ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith('.xml') and 'sheet#' in n)))
    out = []
    for system in sheet.iter('system'):
        staff = next(system.iter('staff'), None)
        lines = staff.find('lines') if staff is not None else None
        stacks = [st for st in system.iter('stack') if st.get('left')]
        if lines is None or not stacks:
            continue
        ys = [float(pt.get('y')) for ln in lines.findall('line') for pt in ln.findall('point')]
        for st in stacks:
            out.append((min(ys), max(ys), float(st.get('left')), float(st.get('right'))))
    return out


def page_words(image: Path, work: Path):
    """Expression words on a page image (Apple Vision, in overlapping upscaled strips, where small italics read):
    (text matched to VOCAB, x, y) in the page's pixels."""
    import difflib, subprocess
    from PIL import Image
    im = Image.open(image).convert('L')
    W, H = im.size
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, y in enumerate(range(0, H - STRIP // 2, STRIP_STEP)):
        q = work / f'{image.stem}-{k:02d}-{y}.png'
        im.crop((0, y, W, min(H, y + STRIP))).resize((W * 2, STRIP * 2), Image.LANCZOS).save(q)
        paths.append(q)
    found = json.loads(subprocess.run([str(OCR)] + [str(q) for q in paths], capture_output=True, check=True).stdout)
    out = []
    for r in found:
        t = ' '.join(r['text'].lower().replace('-', ' ').split()).strip(' .')
        if r['confidence'] < 0.5 or len(t) < 3:
            continue
        best = difflib.get_close_matches(t, [v.strip('.') for v in VOCAB], n=1, cutoff=0.7)
        if not best:
            continue
        y0 = int(Path(r['image']).stem.split('-')[-1])
        x, y = (r['x'] + r['w'] / 2) / 2, y0 + (r['y'] + r['h'] / 2) / 2
        word = next(v for v in VOCAB if v.strip('.') == best[0])
        if not any(w == word and abs(x - a) < 60 and abs(y - b) < 60 for w, a, b in out):   # strips overlap
            out.append((word, x, y))
    return out


def place_words(words, bars, bar0: int, notes):
    """Each word on the recognised note it's printed nearest: the bar whose staff is nearest it vertically and
    spans it horizontally, at the note nearest its place across that bar."""
    out = []
    for word, x, y in words:
        cand = [k for k, (top, bot, l, r) in enumerate(bars) if l - 20 <= x <= r + 20]
        if not cand:
            continue
        k = min(cand, key=lambda k: abs((bars[k][0] + bars[k][1]) / 2 - y))
        top, bot, l, r = bars[k]
        frac = (x - l) / max(r - l, 1)
        here = [i for i, n in enumerate(notes) if n[0] == bar0 + k]
        if not here:
            continue
        span = max(notes[i][1] for i in here) + 1e-6
        i = min(here, key=lambda i: abs(notes[i][1] / span - frac))
        out.append(('words', word, i))
    return out


def edition_marks(base_notes, base_order, pages: list[Path]):
    """One edition's marks on the base's notes: {base note index: [(kind, value)]}, and each base bar's share of
    notes lined up."""
    notes, marks = [], []
    for page in pages:   # a page: its image, its Audiveris book (.omr), and the MusicXML files exported from it
        bar0 = (notes[-1][0] + 1) if notes else 0
        page_bar0 = bar0
        for mxl in sorted(page.parent.glob(page.stem + '*.mxl')):
            n0 = len(notes)
            ns, ms = events(xml_of(mxl))
            b0 = (notes[-1][0] + 1) if notes else 0
            notes += [(b0 + b, at, s, o, el) for b, at, s, o, el in ns]
            marks += [(k, v, n0 + i) for k, v, i in ms if k != 'words']   # words come from Vision, not Tesseract
        image = PAGES / (page.stem + '.png')
        if image.exists():
            marks += place_words(page_words(image, WORK / 'strips'), page_bars(page), page_bar0, notes)
    order = ordered(notes)
    pos = lambda x: x[3] * 7 + STEPS.index(x[2])
    a = [pos(notes[i]) for i in order]
    b = [pos(base_notes[j]) for j in base_order]
    pairs = align(a, b)
    to_base = {order[i]: base_order[j] for i, j in pairs}
    bars = max(n[0] for n in base_notes) + 1
    have, matched = np.zeros(bars), np.zeros(bars)
    for j in base_order:
        have[base_notes[j][0]] += 1
    for j in to_base.values():
        matched[base_notes[j][0]] += 1
    share = matched / np.maximum(have, 1)
    out = {}
    for kind, value, i in marks:
        # a mark on a note that didn't line up goes to the next one that did, in reading order
        k = order.index(i)
        while k < len(order) and order[k] not in to_base:
            k += 1
        if k == len(order):
            continue
        j = to_base[order[k]]
        if share[base_notes[j][0]] >= MIN_MATCH:
            out.setdefault(j, []).append((kind, value))
    return out, share


def combine(per_edition, base_notes, bars):
    """The first edition is the plan; a later one fills passages of PASSAGE_BARS with no dynamic or hairpin in it."""
    shaping = lambda m: [x for x in m if x[0] in ('dynamic', 'wedge', 'words')]
    out = {j: list(v) for j, v in per_edition[0].items()}
    marked = np.zeros(bars, bool)
    for j, v in out.items():
        if shaping(v):
            marked[base_notes[j][0]] = True
    for other in per_edition[1:]:
        for start in range(0, bars, PASSAGE_BARS):
            span = range(start, min(bars, start + PASSAGE_BARS))
            if any(marked[b] for b in span):
                continue
            for j, v in other.items():
                if base_notes[j][0] in span and shaping(v):
                    out.setdefault(j, []).extend(shaping(v))
    return out


def write(root, base_notes, marks: dict, keep=('dynamic', 'wedge', 'words')) -> str:
    """The base score (the tree its notes were read from) with the marks put in: a direction just before its note
    (so it sits at the note's time)."""
    part = root.find('part')
    measures = part.findall('measure')
    # a hairpin whose end wasn't read (no stop by the next bar) has no known length: left out, not run on to
    # whatever hairpin comes next
    order = [(j, k) for j in sorted(marks, key=lambda j: (base_notes[j][0], base_notes[j][1]))
             for k, (kind, _) in enumerate(marks[j]) if kind == 'wedge']
    drop = set()
    for n, (j, k) in enumerate(order):
        value = marks[j][k][1]
        value = value[0] if isinstance(value, tuple) else value
        if value not in ('cresc', 'dim'):
            continue
        nxt = order[n + 1] if n + 1 < len(order) else None
        v2 = marks[nxt[0]][nxt[1]][1] if nxt else None
        v2 = v2[0] if isinstance(v2, tuple) else v2
        if nxt is None or v2 != 'stop' or base_notes[nxt[0]][0] > base_notes[j][0] + 1:
            drop.add((j, k))
            if nxt is not None and v2 == 'stop':
                drop.add(nxt)
    marks = {j: [m for k, m in enumerate(ms) if (j, k) not in drop] for j, ms in marks.items()}
    open_wedge = None
    divisions = int(float(root.find('.//attributes/divisions').text))
    for j in sorted(marks, key=lambda j: (base_notes[j][0], base_notes[j][1])):
        el = base_notes[j][4]
        measure = measures[base_notes[j][0]]
        idx = list(measure).index(el)
        # a chord's note sits on its first note's time: the direction goes before the chord's first note
        while idx > 0 and list(measure)[idx].find('chord') is not None:
            idx -= 1
        voice = el.find('voice').text if el.find('voice') is not None else '1'
        for kind, value in marks[j]:
            if kind not in keep:
                continue
            d = ET.Element('direction', placement='below')
            dt = ET.SubElement(d, 'direction-type')
            if kind == 'dynamic':
                ET.SubElement(ET.SubElement(dt, 'dynamics'), value)
            elif kind == 'words':
                ET.SubElement(dt, 'words').text = value
            elif kind == 'wedge':
                value, off = value if isinstance(value, tuple) else (value, 0.0)
                if off > 1e-6:   # <offset> after the note's start, in the score's divisions
                    ET.SubElement(d, 'offset').text = str(int(round(off * divisions)))
                if value in ('cresc', 'dim'):
                    if open_wedge:   # an unclosed hairpin ends where the next starts
                        stop = ET.Element('direction'); ET.SubElement(ET.SubElement(stop, 'direction-type'), 'wedge', type='stop', number='1')
                        ET.SubElement(stop, 'voice').text = voice
                        measure.insert(idx, stop); idx += 1
                    ET.SubElement(dt, 'wedge', type={'cresc': 'crescendo', 'dim': 'diminuendo'}[value], number='1')
                    open_wedge = True
                elif value == 'stop':
                    if not open_wedge:
                        continue
                    ET.SubElement(dt, 'wedge', type='stop', number='1')
                    open_wedge = False
                else:
                    continue
            ET.SubElement(d, 'voice').text = voice
            measure.insert(idx, d)
            idx += 1
    return ET.tostring(root, encoding='unicode')


def manual_marks(path: Path, base_notes):
    """Marks read off an edition by eye (bar beat kind value [end_bar end_beat]): {base note index: [(kind, value)]},
    and the bars they cover. Each goes on the bar's first note at or after its beat."""
    by_bar = {}
    for j, n in enumerate(base_notes):
        by_bar.setdefault(n[0], []).append(j)
    def note_at(bar, beat):
        js = sorted(by_bar.get(bar, []), key=lambda j: base_notes[j][1])
        return next((j for j in js if base_notes[j][1] >= beat - 0.05), js[-1] if js else None)
    def note_before(bar, beat):   # a hairpin's end goes at its own time: on the note sounding then, offset into it
        js = sorted(by_bar.get(bar, []), key=lambda j: base_notes[j][1])
        before = [j for j in js if base_notes[j][1] <= beat + 0.05]
        j = before[-1] if before else (js[0] if js else None)
        return j, (max(0.0, beat - base_notes[j][1]) if j is not None else 0.0)
    out, bars = {}, set()
    for line in path.read_text().splitlines():
        f = line.split('#')[0].split()
        if not f:
            continue
        bar, beat, kind = int(f[0]), float(f[1]), f[2]
        bars.add(bar)
        value = ' '.join(f[3:]) if kind == 'words' else f[3]
        if kind == 'wedge':   # hairpins at their own times, inside a held note if that's where they're written
            j, off = note_before(bar, beat)
            k, off_k = note_before(int(f[4]), float(f[5]))
            if j is None or k is None:
                continue
            out.setdefault(j, []).append(('wedge', (value, off)))
            out.setdefault(k, []).append(('wedge', ('stop', off_k)))
            continue
        j = note_at(bar, beat)
        if j is None:
            continue
        out.setdefault(j, []).append((kind, value))
    return out, set(range(min(bars), max(bars) + 1))   # every bar of the stretch read, marked or not


def main(argv):
    base_path, out_path, report_path = map(Path, argv[:3])
    global MANUAL
    rest = argv[3:]
    if rest and rest[0].startswith('manual='):
        MANUAL = Path(rest.pop(0).split('=', 1)[1])
    groups, cur = [], []
    for a in rest:
        if a == '--':
            groups.append(cur); cur = []
        else:
            cur.append(Path(a))
    groups.append(cur)
    base_root = ET.fromstring(base_path.read_text())
    base_notes, _ = events(base_root)
    base_order = ordered(base_notes)
    bars = max(n[0] for n in base_notes) + 1
    per, report = [], {'editions': []}
    for pages in groups:
        m, share = edition_marks(base_notes, base_order, pages)
        per.append(m)
        counts = {}
        for v in m.values():
            for kind, _ in v:
                counts[kind] = counts.get(kind, 0) + 1
        report['editions'].append({'pages': [p.name for p in pages], 'marks': counts,
                                   'bars_lined_up': int((share >= MIN_MATCH).sum()), 'bars': bars,
                                   'share_by_bar': [round(float(x), 2) for x in share],
                                   'by_bar': {str(base_notes[j][0]): [list(x) for x in v]
                                              for j, v in sorted(m.items(), key=lambda kv: base_notes[kv[0]][:2])}})
    combined = combine(per, base_notes, bars)
    if MANUAL:   # marks read by eye replace recognition's in the bars they cover; recognised words (placed by
        # their page position, which a split bar can move a bar out) are left out everywhere
        manual, covered = manual_marks(MANUAL, base_notes)
        combined = {j: [x for x in v if x[0] in ('dynamic', 'wedge')] for j, v in combined.items()
                    if base_notes[j][0] not in covered}
        for j, v in manual.items():
            combined.setdefault(j, []).extend(v)
    out_path.write_text(write(base_root, base_notes, combined))
    report['combined'] = {str(base_notes[j][0]): [list(x) for x in v if x[0] in ('dynamic', 'wedge', 'words')]
                          for j, v in sorted(combined.items(), key=lambda kv: base_notes[kv[0]][:2])}
    Path(report_path).write_text(json.dumps(report, indent=1))
    for e in report['editions']:
        print(e['pages'][0].split('-')[0], e['marks'], f"bars lined up {e['bars_lined_up']} of {e['bars']}")


if __name__ == '__main__':
    main(sys.argv[1:])
