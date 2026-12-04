"""Each bar of an edition's page image labelled with the bar of the base score it is, from Audiveris's layout (the
bar's place on the page) and the note alignment (which base bar its notes lined up with): pages to read an
edition's marks off by eye, bar by bar.
  engine/soulx/.venv/bin/python scripts/strings/label_bars.py BASE.xml OUT_DIR PAGE.omr ...
"""
import collections, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).parent))
import edition_marks as E

base_path, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pages = [Path(p) for p in sys.argv[3:]]
base, _ = E.events(E.ET.fromstring(base_path.read_text())); border = E.ordered(base)
notes, where = [], []
for page in pages:
    for mxl in sorted(page.parent.glob(page.stem + '*.mxl')):
        ns, _ = E.events(E.xml_of(mxl)); b0 = (notes[-1][0] + 1) if notes else 0
        notes += [(b0 + b, at, s, o, el) for b, at, s, o, el in ns]
    where.append(len(notes))
order = E.ordered(notes)
pos = lambda x: x[3] * 7 + E.STEPS.index(x[2])
to_base = {order[i]: border[j] for i, j in E.align([pos(notes[i]) for i in order], [pos(base[j]) for j in border])}
votes = collections.defaultdict(collections.Counter)
for i, j in to_base.items():
    votes[notes[i][0]][base[j][0]] += 1
font = ImageFont.load_default(size=44)
bar0 = 0
for page in pages:
    bars = E.page_bars(page)
    im = Image.open(E.PAGES / (page.stem + '.png')).convert('RGB')
    d = ImageDraw.Draw(im)
    for k, (top, bot, l, r) in enumerate(bars):
        v = votes.get(bar0 + k)
        label = str(v.most_common(1)[0][0]) if v else '?'
        d.line([(l, top - 70), (l, bot + 40)], fill=(220, 0, 0), width=3)
        d.text((l + 8, top - 75), label, fill=(220, 0, 0), font=font)
    im.save(out / (page.stem + '-bars.png'))
    bar0 += len(bars)
    print(page.stem, [str(votes[k].most_common(1)[0][0]) if votes.get(k) else '?' for k in range(bar0 - len(bars), bar0)])
