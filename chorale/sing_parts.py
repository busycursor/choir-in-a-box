"""Sing parts (from score_parts.py) with SoulX-Singer, one voice prompt per
part. English arrives as ARPAbet. Other languages have no phonemes of their own in
SoulX, so each syllable is spelled in English ARPAbet from espeak-ng's
IPA for its language (stress kept): the closest sounds a careful English speaker would use. Each syllable is pinned to the
note it starts on, and each part is rendered as phrases split at its rests and
breaths (score_parts.py's line ends; a word every 12s only if a line runs on
that long), each placed at its exact time, so nothing drifts and SoulX never
gets a long silence to fill.

Usage (from the repo root):
  engine/soulx/.venv/bin/python chorale/sing_parts.py <parts.json> <out dir> Part=<prompt dir>[:shift] ... [--steps=128]
A prompt dir holds prompt.wav + prompt.json (see prompt.py); shift moves that
part's notes by semitones (0 = as written). Writes <out dir>/<part>.wav and,
for several parts, <out dir>/mix.wav. --steps sets SoulX's refinement steps
(midpoint steps, soulx_render.py; 128 unless given; fewer for a quick draft); --cfg how strongly it follows
the prompt and the score (its config says 3; higher holds the voice and the
notes closer, at the risk of a harsher sound). --ghost=0 and --cons-lead=0
turn off the running start and the consonants-before-the-beat, to try a hard
line several ways. --skill=N (choir skill, choir_skill.py; 1 the default),
--seed=N and --plan=<plan.json> (ensemble.py: where the choir collapses):
each singer's own faults, all sung. Below 0.6 every singer is sung twice: a
first take (<name>-take.wav) for its natural pitch curve, then that curve
with the faults drawn in, sung again in SoulX's melody mode.
"""
import json, os, sys
import numpy as np, soundfile as sf

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'engine', 'soulx')  # the SoulX checkout, venv and model

# IPA (espeak-ng's, any language) -> ARPAbet, longest match first; every vowel stressed (sung full) but the schwa, ˌ secondary.
# A sound English lacks takes the nearest English one; marks it doesn't know (length, nasal tilde) are skipped.
VOWELS = [('aɪ', 'AY'), ('aʊ', 'AW'), ('ɔʏ', 'OY'), ('ɔø', 'OY'), ('ɔy', 'OY'),
          ('aː', 'AA'), ('a', 'AA'), ('ɛː', 'EH'), ('ɛ', 'EH'), ('eː', 'EY'), ('e', 'EY'),
          ('iː', 'IY'), ('i', 'IY'), ('ɪ', 'IH'), ('oː', 'OW'), ('o', 'OW'), ('ɔ', 'AO'),
          ('uː', 'UW'), ('u', 'UW'), ('ʊ', 'UH'), ('øː', 'EY'), ('ø', 'EY'), ('œ', 'EH'),
          ('yː', 'IY'), ('y', 'IY'), ('ʏ', 'IH'), ('ə', 'AH'), ('ɐ', 'AH'), ('ɜ', 'AH'),
          ('ɑ', 'AA'), ('ɒ', 'AA'), ('æ', 'AE'), ('ʌ', 'AH'), ('ɤ', 'AH'), ('ɘ', 'AH'), ('ɞ', 'AH'),
          ('ɨ', 'IH'), ('ʉ', 'UW'), ('ɯ', 'UW'), ('ɵ', 'OW')]
CONS = [('tʃ', 'CH'), ('dʒ', 'JH'), ('ts', 'T S'), ('pf', 'P F'), ('ç', 'SH'), ('x', 'HH'),
        ('ʁ', 'R'), ('ɾ', 'R'), ('r', 'R'), ('ʀ', 'R'), ('ŋ', 'NG'), ('ʃ', 'SH'), ('ʒ', 'ZH'),
        ('b', 'B'), ('d', 'D'), ('ɡ', 'G'), ('g', 'G'), ('p', 'P'), ('t', 'T'), ('k', 'K'),
        ('f', 'F'), ('v', 'V'), ('s', 'S'), ('z', 'Z'), ('h', 'HH'), ('j', 'Y'),
        ('l', 'L'), ('m', 'M'), ('n', 'N'), ('w', 'W'), ('ɥ', 'W'), ('ʔ', ''),   # ɥ (lui, nuit): a rounded glide, W
        ('dz', 'D Z'), ('ɕ', 'SH'), ('ʑ', 'ZH'), ('ʂ', 'SH'), ('ʐ', 'ZH'), ('θ', 'TH'), ('ð', 'DH'), ('β', 'V'),
        ('ɣ', 'G'), ('χ', 'HH'), ('ħ', 'HH'), ('ɦ', 'HH'), ('ɲ', 'N Y'), ('ʎ', 'L Y'), ('ɫ', 'L'), ('ɭ', 'L'),
        ('ɹ', 'R'), ('ɻ', 'R'), ('ʋ', 'V'), ('ɳ', 'N'), ('ɖ', 'D'), ('ʈ', 'T'), ('c', 'K'), ('ɟ', 'G'), ('q', 'K')]

# Vowels English lacks, borrowed from SoulX's own Chinese syllables (written @token; soulx_render.py
# reads them). ü is Mandarin yu (yun before n), its consonants English around it. Cantonese has ö (oe,
# eo) only in syllables with an initial: a syllable whose initial is the consonant before the vowel, or
# whose ending the one after, takes those in too, so "schön" is Cantonese seon. Their tone doesn't matter: the note sets the pitch. By ear, a
# Cantonese ö beats any English stand-in (eh: "Shepfer"; er: "Sherpfer").
BORROW_VOWELS = [('øː', 'oe'), ('ø', 'oe'), ('œ', 'oe'), ('yː', 'yu'), ('y', 'yu'), ('ʏ', 'yu')]
NASALS = [('ɑ̃', 'zh_ang1'), ('ɔ̃', 'yue_ong3'), ('ɛ̃', 'zh_an1'), ('œ̃', 'zh_en1')]   # French: the nearest -ng/-n syllable
INITIAL = {'S': 's', 'SH': 's', 'Z': 'z', 'ZH': 's', 'T': 't', 'D': 'd', 'K': 'k', 'G': 'g', 'L': 'l', 'N': 'n',
           'HH': 'h', 'Y': 'j', 'CH': 'c', 'JH': 'z'}   # ARPAbet -> Cantonese (jyutping) initial
BORROWED = {   # (vowel, ending) -> {initial: token}; ending '' is an open syllable
    ('oe', 'N'): {'c': 'yue_ceon1', 'd': 'yue_deon1', 'j': 'yue_jeon6', 'l': 'yue_leon2', 's': 'yue_seon1', 't': 'yue_teon1', 'z': 'yue_zeon1'},
    ('oe', 'T'): {'c': 'yue_ceot1', 'l': 'yue_leot2', 'n': 'yue_neot6', 's': 'yue_seot1'},
    ('oe', 'K'): {'c': 'yue_coek3', 'd': 'yue_doek3', 'g': 'yue_goek3', 'j': 'yue_joek3', 'k': 'yue_koek3', 'l': 'yue_loek2', 's': 'yue_soek3', 'z': 'yue_zoek3'},
    ('oe', 'NG'): {'c': 'yue_coeng1', 'g': 'yue_goeng1', 'h': 'yue_hoeng1', 'j': 'yue_joeng1', 'k': 'yue_koeng5', 'l': 'yue_loeng5', 'n': 'yue_noeng2', 's': 'yue_soeng1', 'z': 'yue_zoeng1'},
    ('oe', ''): {'t': 'yue_toe3'},
    ('yu', 'N'): {'c': 'yue_cyun1', 'd': 'yue_dyun1', 'g': 'yue_gyun1', 'h': 'yue_hyun1', 'j': 'yue_jyun1', 'k': 'yue_kyun4', 'l': 'yue_lyun2', 'n': 'yue_nyun5', 's': 'yue_syun1', 't': 'yue_tyun4', 'z': 'yue_zyun1'},
    ('yu', 'T'): {'c': 'yue_cyut3', 'd': 'yue_dyut3', 'h': 'yue_hyut3', 'j': 'yue_jyut2', 'k': 'yue_kyut3', 'l': 'yue_lyut3', 's': 'yue_syut3', 't': 'yue_tyut3', 'z': 'yue_zyut3'},
    ('yu', ''): {'c': 'yue_cyu3', 'j': 'yue_jyu1', 's': 'yue_syu1', 'z': 'yue_zyu1', 'l': 'zh_lu:3', 'n': 'zh_nu:3'},
}
BARE = {('oe', ''): 'yue_toe3', ('yu', ''): 'zh_yu1', ('yu', 'N'): 'zh_yun1'}   # with no matching initial
# Vowels with a syllable of their own to borrow (Mandarin yu, yun) keep the consonant before them English, sung as a
# consonant, not hidden inside a whole borrowed syllable: "sur" as Cantonese syu lost its S on a repeated note (by ear,
# S then yu brought it back). ö has no such syllable (every Cantonese one has an initial), so it borrows whole
OWN_VOWEL = {'yu'}

def _cons_at(ipa: str, i: int) -> tuple[str | None, int]:
    """The consonant (ARPAbet) starting at i, and its IPA length; None if there's none."""
    for src, dst in CONS:
        if dst and ipa.startswith(src, i):
            return dst, len(src)
    return None, 0

def _vowel_at(ipa: str, i: int) -> bool:
    return any(ipa.startswith(src, i) for src, _ in VOWELS + BORROW_VOWELS)

def _borrow(kind: str, out: list, ipa: str, j: int) -> tuple[str, int]:
    """The borrowed syllable for vowel kind, with the consonant before it (popped from out) and the
    one after it (if it closes the syllable) taken in where a syllable has them; and how far to skip."""
    j += ipa[j:j + 1] == 'ː'
    coda, k = _cons_at(ipa, j)
    after = j + k + (ipa[j + k:j + k + 1] in ('ˈ', 'ˌ'))   # past a stress mark: "u-nique" (ynˈik), the n opens the next
    closes = coda in ('N', 'T', 'K', 'NG') and not _vowel_at(ipa, after)
    initial = INITIAL.get(out[-1]) if out and not out[-1][-1:].isdigit() and kind not in OWN_VOWEL else None
    for ending in ((coda, '') if closes else ('',)):
        token = BORROWED.get((kind, ending), {}).get(initial)
        if token:
            out.pop()
            return '@' + token, j + (k if ending else 0)
    token = BARE.get((kind, coda if closes else ''))
    if token:
        return '@' + token, j + (k if closes else 0)
    return '@' + BARE[(kind, '')], j

def arpabet(ipa: str) -> str:
    out, i, stress = [], 0, None
    while i < len(ipa):
        c = ipa[i]
        if c == 'ˈ': stress = '1'; i += 1; continue
        if c == 'ˌ': stress = '2'; i += 1; continue
        if c == 'y' and _vowel_at(ipa, i + 1 + (ipa[i + 1:i + 2] in ('ˈ', 'ˌ'))):   # u before a vowel is the glide ɥ
            out.append('W'); i += 1; continue                                     # ("conduit": espeak writes dyˈi)
        nasal = next(((src, tok) for src, tok in NASALS if ipa.startswith(src, i)), None)
        if nasal:
            out.append('@' + nasal[1]); stress = None; i += len(nasal[0]); continue
        borrow = next(((src, kind) for src, kind in BORROW_VOWELS if ipa.startswith(src, i)), None)
        if borrow:
            token, i = _borrow(borrow[1], out, ipa, i + len(borrow[0])); out.append(token); stress = None; continue
        for src, dst in VOWELS:
            if ipa.startswith(src, i):
                # a sung vowel is sung full, stressed or not (English speech's unstressed vowels shrink, and a line said
                # as a whole leaves its small words unstressed: "sur", "nous" were swallowed); the schwa alone is weak
                out.append(dst + ('0' if dst == 'AH' else (stress or '1'))); stress = None; i += len(src); break
        else:
            for src, dst in CONS:
                if ipa.startswith(src, i):
                    out += dst.split(); i += len(src); break
            else:
                i += 1
    return 'en_' + '-'.join(out)

PAD = 0.15        # silence after each phrase
RUN_UP = 0.7      # silence before each phrase: SoulX sometimes bursts in the first frames it generates
                  # (the hand-over from the voice prompt), so the singing starts well after them. At 0.4
                  # the burst (up to 280 ms long) ran into an opening consonant sung 200 ms early, and
                  # no gate could keep the K of "Claude" without a beep from the alto and tenor
SPLIT_REST = 0.4  # a rest at least this long ends a phrase
PICKUP, PICKUP_HEAD = 0.4, 0.5  # a segment opening on a note shorter than PICKUP gets up to PICKUP_HEAD of lead-in
GHOST = 0.3  # ...in which it sings a muted copy of that note first
CONS_S, MAX_LEAD = 0.05, 0.12  # each opening consonant starts this much before its note, at most MAX_LEAD
LEAD_IN = 0.8  # the score starts this far into the audio, so a part opening on the first beat gets its lead-in too
OLD_LEAD_IN = 0.5  # what it was before renders recorded theirs in parts.json


def lead_in(parts: dict) -> float:
    """Where a render's score starts in its audio: what it was sung with."""
    return parts.get('lead_in', OLD_LEAD_IN)
MAX_PHRASE = 15.0  # (by ear: a 13.4 s phrase sang whole as well as a short one) a longer phrase splits, pinned there too (a seam: a last resort): where a line of the lyric starts,
MIN_PHRASE = 4.0   # at least this far in, or at the next word

OBSTRUENT, LIQUID, GLIDE = {'P', 'B', 'T', 'D', 'K', 'G', 'F', 'V'}, {'L', 'R'}, {'W', 'Y'}

def syllable_phonemes(ipa: str, k: int, n: int) -> str:
    """Syllable k of n of a word, as SoulX phonemes: the word's ARPAbet dealt out
    one vowel per syllable, the last consonant between two vowels starting the
    next, two where they make an onset ("bl", "dw"); a word whose vowel count differs has its vowels spread evenly."""
    phs = (ipa if ipa.startswith('en_') else arpabet(ipa))[3:].split('-')  # English arrives as ARPAbet already
    if n <= 1: return 'en_' + '-'.join(phs)
    vi = [i for i, p in enumerate(phs) if p[-1].isdigit()]
    if len(vi) != n:
        vi = [vi[round(j * (len(vi) - 1) / (n - 1))] for j in range(n)] if vi else list(range(n))
    def onset(j):   # where syllable j starts: the consonant before its vowel, and one more where the two make an
        k = vi[j]   # onset a syllable can open with (a stop or f/v before l/r, any consonant before a glide):
        if k - vi[j - 1] > 1:                                                    # lou-bli, con-dwi, re-swa
            k -= 1
            if k - 1 > vi[j - 1] and ((phs[k - 1] in OBSTRUENT and phs[k] in LIQUID) or (phs[k] in GLIDE and not phs[k - 1][-1:].isdigit())):
                k -= 1
        return k
    cuts = [0] + [onset(j) for j in range(1, n)] + [len(phs)]
    part = phs[cuts[k]:cuts[k + 1]] or phs[vi[min(k, len(vi) - 1)]:vi[min(k, len(vi) - 1)] + 1]
    return 'en_' + '-'.join(part)

def target(notes, shift, line_starts=()):
    """The part as phrases split at its rests, each a segment pinned to its own
    start time: SoulX places every segment exactly, so timing can't drift
    across the piece and it never gets a long silence to fill."""
    # A phrase can't begin before the audio does: one opening at 0:00 had its
    # start clamped there, which put the whole first phrase 150 ms late
    segments, phrase, t, start = [], [], LEAD_IN, None
    head = RUN_UP  # lead-in of the phrase being built
    def close(tail=PAD):
        nonlocal head, start
        if not phrase: return
        # Consonants before the beat: a syllable's opening consonants start a
        # little before its note, taken from the end of the note (or rest)
        # before, so the vowel lands on the beat. Pinned at the note's start,
        # they pushed the vowel late ("it has" came out "it-hzzz", a beat behind)
        for i, (text, ph, secs, pitch, kind) in enumerate(phrase):
            if kind != 2: continue
            cons = 0
            for p in ph[3:].split('-'):
                if p[-1:].isdigit() or p == '<SP>': break
                cons += 1
            if not cons: continue
            if i == 0:
                lead_s = min(CONS_S * cons, MAX_LEAD, max(0.0, head - 0.05))
                head -= lead_s; start -= lead_s
            else:
                prev = phrase[i - 1]
                lead_s = min(CONS_S * cons, MAX_LEAD, prev[2] * (1.0 if prev[0] == '<SP>' else 0.4))
                phrase[i - 1] = (*prev[:2], prev[2] - lead_s, *prev[3:])
            phrase[i] = (text, ph, secs + lead_s, pitch, kind)
        lead = [('<SP>', '<SP>', head, 0, 1)]
        # A phrase opening cold on a quick pickup gets a running start: a muted
        # copy of its first syllable sung first (the runner cuts it), so the
        # voice and pitch are already going when the real note comes
        ghost = GHOST > 0 and phrase[0][2] < PICKUP and head >= GHOST + 0.1
        if ghost:
            text, ph, _, pitch, _ = phrase[0]
            lead = [('<SP>', '<SP>', head - GHOST, 0, 1), (text, ph, GHOST, pitch, 2)]
        rows = lead + phrase + ([('<SP>', '<SP>', tail, 0, 1)] if tail else [])
        begin = max(0.0, start - head)
        sung = sum(r[2] for r in phrase)
        segments.append({'index': f'phrase_{len(segments)}', 'language': 'English',
                         'time': [int(round(begin * 1000)), int(round((begin + sum(r[2] for r in rows)) * 1000))],
                         'content': [int(round(start * 1000)), int(round((start + sung) * 1000))],  # the notes, without padding
                         'duration': ' '.join(f'{r[2]:.3f}' for r in rows), 'text': ' '.join(r[0] for r in rows),
                         'phoneme': ' '.join(r[1] for r in rows), 'note_pitch': ' '.join(str(int(r[3])) for r in rows),
                         'note_type': ' '.join(str(r[4]) for r in rows), **({'ghost': True} if ghost else {})})
        phrase.clear()
    # Rests next to each other (a bar line splits one) count as one
    merged, new_line = [], []
    for k, row in enumerate(notes):
        if row[0] is None and merged and merged[-1][0] is None and '<breath>' not in (row[2], merged[-1][2]):
            merged[-1] = [None, merged[-1][1] + row[1], None, None, 1, None, None]
        else:
            merged.append(list(row)); new_line.append(k in line_starts)
    lines = []   # (index in phrase, time) of each line of the lyric that starts within the phrase being built
    for i, (midi, secs, word, ipa, kind, syl, nsyl) in enumerate(merged):
        if midi is None:
            if word == '<breath>' or secs >= SPLIT_REST:
                close()
                # A segment opening on a quick pickup gets more of the rest as its
                # lead-in: with only PAD, SoulX swallows or mis-pitches the short note
                nxt = merged[i + 1] if i + 1 < len(merged) else None
                head = PICKUP_HEAD if nxt and nxt[0] is not None and nxt[1] < PICKUP else RUN_UP  # may reach back into the phrase before: the runner mixes the overlap
            elif phrase: phrase.append(('<SP>', '<SP>', secs, 0, 1))
        else:
            if phrase and kind == 2 and not syl and t - start >= MAX_PHRASE:  # only at a word's start
                # Split where the text breaks (a line of the lyric starting, where a singer breathes), the last
                # one far enough in; with none, here. Padded like a rest split: the runner mixes the overlap
                at = next(((k, lt) for k, lt in reversed(lines) if lt - start >= MIN_PHRASE), None)
                tail = phrase[at[0]:] if at else []
                del phrase[len(phrase) - len(tail):]
                close()
                head = RUN_UP
                if tail:
                    phrase.extend(tail); start = at[1]
                    lines = [(k - at[0], lt) for k, lt in lines if k > at[0]]
                else:
                    lines = []
            if not phrase:
                start = t
                lines = []
                if kind == 3: kind = 2  # a phrase can't open mid-word
            elif new_line[i]:
                lines.append((len(phrase), t))
            # each syllable its own sounds, pinned to the note Bach put it on
            text = word if (nsyl or 1) <= 1 else f'{word}{syl + 1}'
            phrase.append((text, syllable_phonemes(ipa, syl or 0, nsyl or 1), secs, midi + shift, kind))
        t += secs
    close()
    return segments

JITTER_MS = 20  # each further singer in a section starts each phrase up to this much early or late

def jittered(segments, part, k):
    """Singer k's copy of a section's phrases: the first singer as written, each
    other one moved by a seeded ±JITTER_MS per phrase, as section singers
    never land exactly together."""
    if k == 0: return segments
    rng = np.random.default_rng([ord(c) for c in part] + [k])  # seeded: a re-render is identical
    out = []
    for seg in segments:
        d = int(rng.uniform(-JITTER_MS, JITTER_MS))
        d = max(d, -seg['time'][0])
        seg = {**seg, 'time': [seg['time'][0] + d, seg['time'][1] + d]}
        if 'content' in seg: seg['content'] = [seg['content'][0] + d, seg['content'][1] + d]
        out.append(seg)
    return out

def section(wavs):
    """Several singers' takes of one part, summed and brought back to a single
    singer's loudness, so a section and a soloist balance alike."""
    n = max(len(w) for w in wavs)
    total = sum(np.pad(w, (0, n - len(w))) for w in wavs)
    rms = lambda x: np.sqrt(np.mean(x ** 2)) or 1e-9
    return total * (np.mean([rms(w) for w in wavs]) / rms(total))

if __name__ == '__main__':
    steps = next((int(a.split('=')[1]) for a in sys.argv[3:] if a.startswith('--steps=')), None)
    cfg = next((float(a.split('=')[1]) for a in sys.argv[3:] if a.startswith('--cfg=')), None)
    tries = next((int(a.split('=')[1]) for a in sys.argv[3:] if a.startswith('--tries=')), None)
    skill = next((float(a.split('=')[1]) for a in sys.argv[3:] if a.startswith('--skill=')), 1.0)
    seed = next((int(a.split('=')[1]) for a in sys.argv[3:] if a.startswith('--seed=')), 0)
    plan = next((a.split('=', 1)[1] for a in sys.argv[3:] if a.startswith('--plan=')), None)
    # Switches for trying a hard line several ways: --ghost=0 (no running
    # start), --cons-lead=0 (consonants on the beat, as before)
    for a in sys.argv[3:]:
        if a.startswith('--ghost='): GHOST = float(a.split('=')[1])
        if a.startswith('--cons-lead='): CONS_S = float(a.split('=')[1])
    parts_json, out_dir, specs = sys.argv[1], sys.argv[2], [a for a in sys.argv[3:] if not a.startswith('--')]
    data = json.load(open(parts_json))
    if data.get('lead_in') != LEAD_IN:   # the mix reads it back, so a remix lines up with what was sung
        data['lead_in'] = LEAD_IN
        json.dump(data, open(parts_json, 'w'), ensure_ascii=False)
    out_dir = os.path.abspath(out_dir)
    import choir_skill  # (this folder: run as a script)
    scale = choir_skill.scale_of(data['parts'])
    falls = json.load(open(plan))['choir'] if plan else []
    beat = 60 / data['bpm']
    twice = skill < choir_skill.COMPETENT  # pitch faults: a first take, then sung again to a curve
    log = [f'  choir: {line}' for line in choir_skill.describe(falls)]
    os.makedirs(out_dir, exist_ok=True)
    jobs, outs = [], []
    for spec in specs:  # Part=<prompt dir>[:shift], or a section: Part=<dir>[:shift],<dir>[:shift],...
        part, rest = spec.split('=')
        singers = []
        for k, one in enumerate(rest.split(',')):
            prompt, shift = (one.split(':') + ['0'])[:2]
            prompt = os.path.abspath(prompt)
            name = part.lower() if k == 0 and ',' not in rest else f'{part.lower()}-{k + 1}'
            t = os.path.join(out_dir, f'{name}-target.json')
            mine = choir_skill.singer_seed(seed, name)
            said = []
            sung = jittered(choir_skill.mangle(target(data['parts'][part], int(shift), data.get('line_starts', {}).get(part, ())), skill, mine, scale), part, k)
            sung = choir_skill.timing(sung, skill, mine, part, falls, beat, said)
            log += [f'  choir: {name}: {line}' for line in said]
            json.dump(sung, open(t, 'w'), ensure_ascii=False)
            out = os.path.join(out_dir, f'{name}.wav')
            if not sung:  # sang nothing at all
                sf.write(out, np.zeros(24000), 24000)
            else:
                jobs.append({'prompt_wav': os.path.join(prompt, 'prompt.wav'), 'prompt_meta': os.path.join(prompt, 'prompt.json'),
                             'target_meta': t, 'out': os.path.join(out_dir, f'{name}-take.wav') if twice else out, 'name': name,
                             'final': out, 'skill': skill, **({'n_steps': steps} if steps else {}), **({'cfg': cfg} if cfg else {}), **({'tries': tries} if tries else {}),
                             **({'section': part} if ',' in rest else {})})
            singers.append(out)
        outs.append((part, os.path.join(out_dir, f'{part.lower()}.wav'), singers))
    def run(jobs, name):
        jobs_path = os.path.join(out_dir, name)
        json.dump(jobs, open(jobs_path, 'w'))
        # One run for every part: our runner (soulx_render.py) mixes segments rather than pasting them, with
        # the model kept loaded between runs (soulx_link.py). It prints each part as it lands, and any slip sung again
        import soulx_link  # (this folder: run as a script)
        soulx_link.run(jobs_path)
    if jobs:
        run(jobs, 'jobs.json')
    if twice and jobs:  # the second pass: each take's own pitch curve, with the faults drawn in
        again = []
        for job in jobs:
            take, sr = sf.read(job['out'])
            said = []
            curves = choir_skill.with_faults(json.load(open(job['target_meta'])), take, sr, skill,
                                             choir_skill.singer_seed(seed, job['name']), said)
            log += [f'  choir: {job["name"]}: {line}' for line in said]
            t = os.path.join(out_dir, f'{job["name"]}-sung.json')
            json.dump(curves, open(t, 'w'), ensure_ascii=False)
            if curves:
                again.append({**job, 'target_meta': t, 'out': job['final']})
            else:
                sf.write(job['final'], np.zeros(sr), sr)
        run(again, 'jobs-again.json')
    for line in log:
        print(line)
    if log:
        open(os.path.join(out_dir, 'choir.log'), 'w').write('\n'.join(log) + '\n')
    mixed = None
    for part, out, singers in outs:
        if len(singers) > 1:
            takes = [sf.read(w) for w in singers]
            sr = takes[0][1]
            sf.write(out, section([w for w, _ in takes]), sr)
        wav, sr = sf.read(out)
        print(part, f'{len(wav) / sr:.1f}s')
        if mixed is None: mixed = wav
        else:
            n = max(len(mixed), len(wav))
            mixed = np.pad(mixed, (0, n - len(mixed))) + np.pad(wav, (0, n - len(wav)))
    if len(outs) > 1:
        sf.write(os.path.join(out_dir, 'mix.wav'), mixed / max(1e-6, np.abs(mixed).max()) * 0.9, sr)
