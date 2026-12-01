"""Singing a jobs file (soulx_render.py) with SoulX kept loaded between runs.

Loading SoulX's 700M-parameter model costs every run the same wait before it
sings a note. The first run starts the runner as a server (soulx_render.py
--serve) on a socket in engine/, and it stays loaded for later runs until
IDLE_S passes with nothing to sing, then exits and gives the GPU's memory
back. The socket's name carries a hash of the runner's code, so a server
started before the code changed is told to quit and a new one starts. If the
server can't start, the jobs run as a one-off process, as before.
"""
import hashlib, os, socket, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT / 'engine' / 'soulx'                # the SoulX checkout, venv and model
PYTHON = ENGINE / '.venv' / 'bin' / 'python'
RUNNER = HERE / 'soulx_render.py'
CODE = ['soulx_render.py', 'flow_sampler.py', 'ontime.py', 'pitchcheck.py']   # what the server runs, loaded once
IDLE_S = 900          # seconds with nothing to sing before the server exits
START_S = 600         # how long to wait for a new server to load the model
QUIT, DONE, FAILED = '\x00quit', '\x00done', '\x00failed'


def _env():
    return {**os.environ, 'PYTHONPATH': str(ENGINE), 'PYTORCH_ENABLE_MPS_FALLBACK': '1'}


def socket_path() -> Path:
    h = hashlib.sha256(b''.join((HERE / f).read_bytes() for f in CODE)).hexdigest()[:10]
    return ROOT / 'engine' / f'soulx-{h}.sock'


def _connect(path: Path):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(str(path))
        return s
    except OSError:
        s.close()
        return None


def _retire_others(mine: Path) -> None:
    """Servers left from older code: told to quit, so two models don't sit in memory."""
    for old in (ROOT / 'engine').glob('soulx-*.sock'):
        if old == mine: continue
        s = _connect(old)
        if s is None:
            old.unlink(missing_ok=True)
            continue
        with s:
            s.sendall((QUIT + '\n').encode())


def _start(path: Path):
    log = open(ROOT / 'engine' / 'soulx-server.log', 'a')
    proc = subprocess.Popen([str(PYTHON), str(RUNNER), '--serve', str(path), str(IDLE_S)], cwd=ENGINE, env=_env(),
                            stdout=log, stderr=log, start_new_session=True)   # its own session: it outlives this run
    waited = 0.0
    while waited < START_S:
        s = _connect(path)
        if s is not None:
            return s
        if proc.poll() is not None:
            return None
        time.sleep(0.5); waited += 0.5
    return None


def run(jobs_path) -> None:
    """Sing a jobs file: through the loaded server, or a one-off process if there is none to be had. What the
    runner prints (each part as it lands, any slip sung again) comes out here."""
    path = socket_path()
    s = _connect(path)
    if s is None:
        _retire_others(path)
        s = _start(path)
    if s is None:
        subprocess.run([str(PYTHON), str(RUNNER), str(jobs_path)], cwd=ENGINE, env=_env(), check=True, stderr=subprocess.DEVNULL)
        return
    with s, s.makefile('r') as rd:
        s.sendall((str(Path(jobs_path).resolve()) + '\n').encode())
        for line in rd:
            if line.startswith(DONE): return
            if line.startswith(FAILED): raise RuntimeError(f'SoulX failed on {jobs_path} (above)')
            print(line, end='', flush=True)
    raise RuntimeError(f'SoulX server closed while singing {jobs_path}')


if __name__ == '__main__':
    run(sys.argv[1])
