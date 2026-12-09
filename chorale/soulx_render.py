"""Our SoulX-Singer runner: the model loaded once for every part, and each
part's segments mixed rather than pasted. SoulX's own CLI writes each
segment over the one before, so a segment starting a little early cuts the
last note of the one before it off; here each segment fades in and out over
a few milliseconds and overlapping audio adds. A phrase given a running start
(sing_parts.py: a muted copy of a quick first note) is cut back to its real
first note the same way. Where a phrase was split
mid-line, the next one starting before this one's padding ends, the two
hand over in one 20 ms crossfade ending where the next one's first sound
starts: one singer, so the two takes never sound together.
Every other phrase is silent until just before its first consonant. At the
hand-over from the voice prompt, SoulX sometimes jumps the gun and starts the
first sound at once, ignoring the silence it was given (f8's alto sang a faint
"v" of "Wär'" there, then a gap, then the phrase on time). sing_parts.py
leaves RUN_UP of silence before each phrase so that early start lands well
clear of the singing, and this drops it.

SoulX's spectrogram is integrated from noise in fixed steps; its own sampler
takes Euler steps, which overshoot under guidance and are heard as a fast
flutter, little dropouts, on every held note. This runs the same sampler with
midpoint steps (midpoint_sampler), STEPS of them unless a job says otherwise.
Each phrase sung from the score then has its notes moved onto their beats
(ontime.py), as tightly as the job's choir "skill" (1 unless given) asks.

Run through soulx_link.py, with the engine as the working directory:
  python soulx_render.py <jobs.json>
  python soulx_render.py --serve <socket> <idle seconds>   (the model kept loaded between runs)
jobs.json: [{"prompt_wav", "prompt_meta", "target_meta", "out", "n_steps"?, "cfg"?, "seed"?, "gate"?, "tries"?, "skill"?}, ...]
("seed" offsets every phrase's seed; "gate": false leaves the lead-in as sung, to listen to;
"tries": 1 keeps the first take even if it slips; "section": the part, for a singer in
a section, who sits out a phrase that still slips rather than singing it wrong, unless the
whole section would: then one of them keeps their third take)
"""
import json, sys
import numpy as np
import soundfile as sf
import torch
from cli.inference import build_model
from soulxsinger.utils.file_utils import load_config
from soulxsinger.utils.data_processor import DataProcessor
from soulxsinger.models.modules import flow_matching
import pitchcheck  # next to this script
from flow_sampler import midpoint_sampler
from ontime import ontime

flow_matching.FlowMatchingTransformer.reverse_diffusion = midpoint_sampler


class Borrowing(dict):
    """SoulX's phoneme ids, also reading a Chinese syllable written into an English
    note as @token (sing_parts.arpabet: vowels English lacks)."""
    def __missing__(self, key):
        if key.startswith('en_@'):
            return self[key[4:]]
        raise KeyError(key)

FADE_S = 0.02
TRIES = 3          # sings of a phrase before an octave slip is kept
HANDOVER_S = 0.02  # a phrase split mid-line hands over to the next in this long, ending as its first sound starts:
                   # one singer, so the two takes never sound together
ONSET_S = (0.08, 0.02)  # a running start is cut, fading in over this window before the first note
# Any other phrase: silent until 240 ms before its first consonant, faded in by 220 ms before.
# SoulX sings an opening stop well ahead of where it's placed: the K of "Claude" came
# 210 ms early, and a gate at 40 ms left "aud" (Whisper: "What is AI"; at 240, "God is AI")
LEAD_GATE_S = (0.24, 0.22)
CLICK_S = 0.05  # ...but never before this far into the phrase's audio, past the hand-over click (its first 15 ms there)
STEPS = 128   # midpoint steps: 256 is only slightly better, by ear
CONFIG = 'soulxsinger/config/soulxsinger.yaml'
MODEL = 'pretrained_models/SoulX-Singer/model.pt'
PHONESET = 'soulxsinger/utils/phoneme/phone_set.json'

def load():
    """SoulX on the GPU, with what reads its input: (model, processor, config)."""
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    config = load_config(CONFIG)
    model = build_model(model_path=MODEL, config=config, device=device)
    processor = DataProcessor(hop_size=config.audio.hop_size, sample_rate=config.audio.sample_rate, phoneset_path=PHONESET, device=device)
    processor.phone2idx = Borrowing(processor.phone2idx)
    return model, processor, config


def main(jobs_path, loaded=None):
    jobs = json.load(open(jobs_path))
    model, processor, config = loaded or load()
    sr = config.audio.sample_rate
    fade = int(FADE_S * sr)
    held = {}   # (section, phrase) -> [(out file, start sample, audio)]: left out, in case the whole section left it out
    for job in jobs:
        prompt = processor.process(json.load(open(job['prompt_meta']))[0], job['prompt_wav'])
        segments = json.load(open(job['target_meta']))
        merged = np.zeros(int(max(s['time'][1] for s in segments) / 1000 * sr) + sr, dtype=np.float32)
        for i, seg in enumerate(segments):
            start = int(seg['time'][0] / 1000 * sr)
            for attempt in range(job.get('tries', TRIES)):  # a phrase with a note an octave off is sung again (pitchcheck.py)
                torch.manual_seed(job.get('seed', 0) + 1000 * i + attempt)  # seeded, so a re-render is identical
                with torch.no_grad():
                    audio = model.infer({'prompt': prompt, 'target': processor.process(json.loads(json.dumps(seg)), None)},  # it rewrites what it's given
                                        auto_shift=False, pitch_shift=0, n_steps=job.get('n_steps', STEPS),
                                        cfg=job.get('cfg', config.infer.cfg), control='melody' if 'f0' in seg else 'score', use_fp16=False)
                audio = audio.squeeze().cpu().numpy().astype(np.float32)
                off = [] if 'f0' in seg else pitchcheck.slips(audio, sr, seg)   # sung to a pitch curve: it goes where it's told
                if not off: break
                last = attempt + 1 == job.get('tries', TRIES)
                # every take the check turns down is kept, to hear: the check can be wrong (a tracker's octave)
                heard = job['out'][:-4] + f'-phrase{i}-take{attempt + 1}.wav'
                sf.write(heard, audio, sr)
                print(f'{job["out"]} phrase {i}: {", ".join(off)}' + ('; again' if not last else
                      ('; left out (the section carries it)' if job.get('section') else '; kept')) + f' ({heard})', flush=True)
            if 'f0' not in seg:   # its notes onto their beats (a curve already sets them)
                audio = ontime(audio, sr, [{**seg, 'time': [0, seg['time'][1] - seg['time'][0]]}], job.get('skill', 1.0))
            n = min(len(audio), len(merged) - start)
            audio = audio[:n]
            ramp = np.linspace(0, 1, min(fade, n // 2), dtype=np.float32)
            audio[:len(ramp)] *= ramp
            audio[n - len(ramp):] *= ramp[::-1]
            if 'content' in seg:
                prev, nxt = (segments[i - 1] if i else None), (segments[i + 1] if i + 1 < len(segments) else None)
                split = bool(prev and prev['time'][1] > seg['time'][0])   # split from the phrase before
                joined = split or seg.get('ghost')                        # ...or a running start to cut
                if joined or job.get('gate', True):
                    gate = (HANDOVER_S, 0.0) if split else ONSET_S if joined else LEAD_GATE_S
                    a = int((seg['content'][0] / 1000 - gate[0]) * sr) - start
                    b = int((seg['content'][0] / 1000 - gate[1]) * sr) - start
                    if not joined:
                        a, b = max(a, int(CLICK_S * sr)), max(b, int(CLICK_S * sr))
                    a, b = max(0, a), max(0, min(n, b))
                    audio[:a] = 0
                    audio[a:b] *= np.linspace(0, 1, b - a, dtype=np.float32)
                if nxt and nxt['time'][0] < seg['time'][1]:  # split from the phrase after: gone as it comes in
                    b = max(0, min(n, int(nxt['content'][0] / 1000 * sr) - start))
                    a = max(0, b - int(HANDOVER_S * sr))
                    audio[a:b] *= np.linspace(1, 0, b - a, dtype=np.float32)
                    audio[b:] = 0
            if off and job.get('section'):   # a section singer who can't get it right sits this phrase out
                held.setdefault((job['section'], i), []).append((job['out'], start, audio))
                continue
            merged[start:start + n] += audio
        end = len(merged)
        while end > 0 and abs(merged[end - 1]) < 1e-5: end -= 1
        sf.write(job['out'], merged[:end], sr)
        print(job['out'], f'{end / sr:.1f}s', flush=True)
    # A phrase the whole section left out would leave the part silent: one
    # singer's third take goes back in instead, as a soloist's would
    singers = {}
    for job in jobs:
        if job.get('section'):
            singers[job['section']] = singers.get(job['section'], 0) + 1
    for (section, i), takes in held.items():
        if len(takes) < singers[section]:
            continue
        out, start, audio = takes[0]
        merged, _ = sf.read(out, dtype='float32')
        if len(merged) < start + len(audio):
            merged = np.pad(merged, (0, start + len(audio) - len(merged)))
        merged[start:start + len(audio)] += audio
        sf.write(out, merged, sr)
        print(f'{out} phrase {i}: the whole section left it out; kept this third take', flush=True)

def serve(path, idle_s):
    """The model loaded once, singing each jobs file sent to the socket at path (soulx_link.py), with what it
    prints sent back; gone after idle_s seconds with nothing to sing, so it doesn't hold the GPU's memory."""
    import contextlib, os, socket, traceback
    loaded = load()
    if os.path.exists(path): os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path); server.listen(1); server.settimeout(idle_s)
    print('ready', flush=True)
    try:
        while True:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                break
            # a render stopped while its job is being sung leaves nobody to send the end to: that job ends there,
            # and the server goes on to the next one (it used to fall over, taking the next render's job with it)
            try:
                with conn, conn.makefile('r') as rd, conn.makefile('w') as wr:
                    asked = rd.readline().strip()
                    if asked == '\x00quit':   # a server for newer code has started
                        break
                    try:
                        with contextlib.redirect_stdout(wr):
                            main(asked, loaded)
                        wr.write('\x00done\n')
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except Exception:
                        wr.write(traceback.format_exc() + '\x00failed\n')
                    wr.flush()
            except (BrokenPipeError, ConnectionResetError):
                print('the render that asked has gone; its job ends here', file=sys.__stderr__, flush=True)
    finally:
        server.close()
        if os.path.exists(path): os.unlink(path)

if __name__ == '__main__':
    if sys.argv[1] == '--serve':
        serve(sys.argv[2], float(sys.argv[3]))
    else:
        main(sys.argv[1])
