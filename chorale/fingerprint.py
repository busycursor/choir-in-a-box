"""Names for what a saved sound was made from, so it is reused exactly as long as it would come out the same.

code(): the code by what it does. Comments, docstrings and layout are left out, and an import is known by the last part
of its module's name, so code moved between packages or reformatted keeps its name and any change to what it does
gives a new one. played(): every value of every note a player plays. files(): data by name and size, and by contents
where it is small enough to read each time.
"""
import ast
import dataclasses
import hashlib
from pathlib import Path

import numpy as np

SMALL = 1 << 20     # data files up to this size are known by their contents too, not only their size


class _Plain(ast.NodeTransformer):
    """A module as what it does: docstrings dropped, imported modules by their last name."""

    def _undoc(self, node):
        self.generic_visit(node)
        body = getattr(node, 'body', None)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
        return node

    visit_Module = visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _undoc

    def visit_ImportFrom(self, node):
        if node.module:
            node.module = node.module.rsplit('.', 1)[-1]
        node.level = 0
        return node

    def visit_Import(self, node):
        for a in node.names:
            if a.asname is None:
                a.asname = a.name.rsplit('.', 1)[-1]   # `import a.b.c` binds `a`; known as what it is, c
            a.name = a.name.rsplit('.', 1)[-1]
        return node


def code(files: list[Path]) -> str:
    """The code in these files by what it does (in the order given)."""
    h = hashlib.sha1()
    for f in files:
        tree = _Plain().visit(ast.parse(Path(f).read_text()))
        h.update(ast.dump(tree, include_attributes=False).encode())
    return h.hexdigest()


def _value(v) -> bytes:
    if isinstance(v, np.ndarray):
        return f'{v.dtype}{v.shape}'.encode() + np.ascontiguousarray(v).tobytes()
    if isinstance(v, (list, tuple)):
        return b'[' + b','.join(_value(x) for x in v) + b']'
    return repr(v).encode()


def played(each: list) -> str:
    """Every note each player plays (lists of string_player.Played), every field."""
    h = hashlib.sha1()
    for notes in each:
        h.update(b'player')
        for p in notes:
            for f in dataclasses.fields(p):
                h.update(f.name.encode() + b'=' + _value(getattr(p, f.name)) + b';')
    return h.hexdigest()


def files(paths: list[Path], contents: bool = True) -> str:
    """Data files (and folders, every file in them) by name and size, and small ones by their contents (unless
    `contents` is False: a large set of files known by name and size alone)."""
    h = hashlib.sha1()
    for root in paths:
        root = Path(root)
        if not root.exists():
            h.update(f"{root.name}|missing".encode())
            continue
        for f in sorted([root] if root.is_file() else (p for p in root.rglob('*') if p.is_file())):
            size = f.stat().st_size
            h.update(f'{f.relative_to(root.parent)}|{size}'.encode())
            if contents and size <= SMALL:
                h.update(f.read_bytes())
    return h.hexdigest()


def functions(fns: list) -> str:
    """These functions' code by what it does (as code())."""
    import inspect
    import textwrap
    h = hashlib.sha1()
    for fn in fns:
        tree = _Plain().visit(ast.parse(textwrap.dedent(inspect.getsource(fn))))
        h.update(ast.dump(tree, include_attributes=False).encode())
    return h.hexdigest()
