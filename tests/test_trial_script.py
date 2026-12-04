"""The trial script names only checks it defines (a check lost in an edit fails here, not at the end of a run)."""
import ast
from pathlib import Path


def test_every_check_the_trial_runs_is_defined():
    tree = ast.parse((Path(__file__).parents[1] / 'scripts/strings/trial.py').read_text())
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id.startswith(('check_', 'label_', 'own_'))}
    assert used <= defined, used - defined
