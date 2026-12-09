"""Plugins: folders in plugins/ (each a folder or a link to one) that add to what choir-in-a-box can do.

A plugin's folder holds chorale_plugin.py. Its folder is put on the path, so it can import its own packages, and
what it gives is found by name:

- string_renderers() -> {name: renderer}: more ways to hear the string parts, chosen with --strings-renderer=<name>.
  A renderer (StringRenderer) plays the kinds of instrument it says it plays; any other part in the score is heard
  through the guide strings.

plugins/ is not part of the repository: with nothing in it, choir-in-a-box is as it is.
"""
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Protocol

PLUGINS = Path(__file__).resolve().parent.parent / 'plugins'

# a string renderer's job: (part key, which player of the part, the player's notes (string_player.Played), the
# part's kind of instrument, which of the renderer's instruments of that kind: 0 the first)
Job = tuple[str, int, list, str, int]


class StringRenderer(Protocol):
    own_levels: bool    # it makes the loudness differences of strings and bowing itself (string_player.perform's own_levels)

    def plays(self, kind: str) -> bool:
        """Whether it plays this kind of instrument ('violin', 'viola', 'cello', 'bass')."""

    def prepare(self, jobs: list[Job]) -> dict[tuple[str, int], str]:
        """Readies every job to be played, and gives for each what its sound depends on besides its notes (its
        code, its data, any state it keeps): a part is played again only when that or its notes change."""

    def render(self, jobs: list[Job], seed: int) -> dict[tuple[str, int], 'np.ndarray']:
        """Every job's sound, stereo at the mix's rate (sampler.SR), as the instrument gives it (not normalised)."""

    def gain(self, kind: str, nth: int, desk: int, accompanying: bool) -> float:
        """The gain on the nth part of a kind (0 the first; `desk` its first player's instrument) in the mix, and
        whether the strings accompany a choir. Not part of the saved sound: changing it remixes."""


def _load(folder: Path):
    entry = folder / 'chorale_plugin.py'
    if not entry.exists():
        return None
    if str(folder.resolve()) not in sys.path:
        sys.path.append(str(folder.resolve()))
    try:
        spec = importlib.util.spec_from_file_location(f'chorale_plugin_{folder.name.replace("-", "_")}', entry)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as e:
        raise RuntimeError(f'plugin {folder.name} ({folder}): {type(e).__name__}: {e}') from e
    return module


@lru_cache(maxsize=4)
def string_renderers(folder: Path | None = None) -> dict[str, StringRenderer]:
    """Every string renderer the plugins in `folder` (plugins/) give, by name."""
    folder = PLUGINS if folder is None else folder
    out = {}
    if not folder.is_dir():
        return out
    for each in sorted(p for p in folder.iterdir() if p.is_dir()):
        module = _load(each)
        if module is not None and hasattr(module, 'string_renderers'):
            out.update(module.string_renderers())
    return out
