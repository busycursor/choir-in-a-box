"""String renderers from plugins: a folder in plugins/ that gives string_renderers() adds its renderers to
--strings-renderer. With none installed, the strings are the guide strings, as always."""
from pathlib import Path

import numpy as np
import pytest

from chorale import plugins, strings
from tests.test_strings import score

FIXTURES = Path(__file__).resolve().parent / 'fixtures'


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(plugins, 'PLUGINS', FIXTURES / 'plugins')
    plugins.string_renderers.cache_clear()
    yield
    plugins.string_renderers.cache_clear()


def test_no_plugins_folder():
    assert plugins.string_renderers(FIXTURES / 'no-such-folder') == {}


def test_fake_plugin_found():
    assert 'sine' in plugins.string_renderers(FIXTURES / 'plugins')


def test_broken_plugin_named():
    with pytest.raises(RuntimeError) as e:
        plugins.string_renderers(FIXTURES / 'plugins-broken')
    assert 'broken' in str(e.value) and 'boom' in str(e.value)


def test_unknown_renderer_stops(tmp_path, fake):
    with pytest.raises(SystemExit) as e:
        strings.renderer_of('nope')
    assert 'no string renderer called nope' in str(e.value) and 'guide' in str(e.value) and 'sine' in str(e.value)
    with pytest.raises(SystemExit):
        strings.render(score(tmp_path), 1, 0, 1.0, renderer='nope')


def test_unplayed_kind_falls_back(tmp_path, fake):
    parts = score(tmp_path)
    by_guide = strings.render(parts, 1, 0, 1.0, renderer='guide')
    by_sine = strings.render(parts, 1, 0, 1.0, renderer='sine')
    kinds = [p['instrument'] for p in parts['strings'].values()]
    for kind, g, s in zip(kinds, by_guide, by_sine):
        if kind != 'violin':
            assert np.array_equal(g[0], s[0]) and g[1] == s[1] and g[2] == s[2]


def test_fake_renderer_levels(tmp_path, fake):
    parts = score(tmp_path)
    kinds = [p['instrument'] for p in parts['strings'].values()]
    alone = strings.render(parts, 1, 0, 1.0, renderer='sine', accompanying=False)
    under = strings.render(parts, 1, 0, 1.0, renderer='sine', accompanying=True)
    for kind, a, u in zip(kinds, alone, under):
        if kind == 'violin':
            # the renderer's parts brought up together, the loudest to a part's usual peak; its gain kept between them
            assert np.isclose(np.abs(u[0]).max(), 0.9) and np.isclose(np.abs(a[0]).max(), 0.9)


def test_saved_part_reused_and_named_for_its_sound(tmp_path, fake):
    parts = score(tmp_path)
    strings.render(parts, 1, 0, 1.0, renderer='sine', keep=tmp_path)
    saved = sorted(p.name for p in (tmp_path / 'strings').glob('*.npy'))
    strings.render(parts, 1, 0, 1.0, renderer='sine', keep=tmp_path, accompanying=True)   # a remix: nothing new
    assert sorted(p.name for p in (tmp_path / 'strings').glob('*.npy')) == saved
    strings.render(parts, 1, 1, 1.0, renderer='sine', keep=tmp_path)   # another seed plays the guide parts again
    assert len(list((tmp_path / 'strings').glob('*.npy'))) > len(saved)
