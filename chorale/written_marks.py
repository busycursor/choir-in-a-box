"""The marks a MusicXML file writes as start and stop pairs, read in time as the file means them (music21 pairs them
in file order): slurs and hairpins. Shared by the score reader and the training data's builders."""
import xml.etree.ElementTree as ET


def written_slurs(xml: str):
    """Each part's slurs as the file writes them: [(measure index, quarters into it, voice, midi pitches or None for
    a grace, [(type, number)])] for every note carrying a slur mark."""
    root = ET.fromstring(xml.encode('utf-8'))
    parts = []
    for part in root.iter('part'):
        marks, div = [], 1
        for i, meas in enumerate(part.iter('measure')):
            t = last = 0
            for el in meas:
                if el.tag == 'attributes' and el.find('divisions') is not None:
                    div = int(float(el.find('divisions').text))
                elif el.tag == 'backup':
                    t -= int(float(el.find('duration').text))
                elif el.tag == 'forward':
                    t += int(float(el.find('duration').text))
                elif el.tag == 'note':
                    grace = el.find('grace') is not None
                    at = last if el.find('chord') is not None else t
                    if el.find('chord') is None and not grace:
                        t += int(float(el.findtext('duration', '0')))
                    last = at
                    sl = [(x.get('type'), x.get('number', '1')) for x in el.iter('slur') if x.get('type') in ('start', 'stop')]
                    if sl and el.find('rest') is None:
                        marks.append((i, at / div, el.findtext('voice', '1'), grace, sl))
        parts.append(marks)
    return parts


def written_wedges(xml: str):
    """Each part's hairpins as the file writes them, in time: [(measure index, quarters into it, kind, number)] for
    every wedge mark, kind 'cresc', 'dim' or 'stop', at its direction's place plus its <offset>."""
    root = ET.fromstring(xml.encode('utf-8'))
    parts = []
    for part in root.iter('part'):
        marks, div = [], 1
        for i, meas in enumerate(part.iter('measure')):
            t = last = 0
            for el in meas:
                if el.tag == 'attributes' and el.find('divisions') is not None:
                    div = int(float(el.find('divisions').text))
                elif el.tag == 'backup':
                    t -= int(float(el.find('duration').text))
                elif el.tag == 'forward':
                    t += int(float(el.find('duration').text))
                elif el.tag == 'note':
                    if el.find('chord') is None and el.find('grace') is None:
                        t += int(float(el.findtext('duration', '0')))
                elif el.tag == 'direction':
                    at = t + int(float(el.findtext('offset', '0') or 0))
                    for w in el.iter('wedge'):
                        kind = {'crescendo': 'cresc', 'diminuendo': 'dim', 'stop': 'stop'}.get(w.get('type'))
                        if kind:
                            marks.append((i, at / div, kind, w.get('number', '1')))
        parts.append(marks)
    return parts
