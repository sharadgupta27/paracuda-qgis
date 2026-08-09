"""
sync_backend.py
===============
Copy the canonical, toolkit-agnostic backend packages from the PARACUDA-NG
desktop checkout into the self-contained ``paracuda_ng/`` QGIS plugin folder, so
the plugin can be installed on its own (QGIS copies the plugin folder into the
user profile).

This repository holds only the QGIS plugin; the desktop tool lives in its own
checkout alongside it.  The source therefore defaults to the sibling
``../paracuda-ng`` directory (the older ``../paracuda-ng-desktop`` and
``../paracuda`` names are still accepted), and can be overridden either with
the ``PARACUDA_DESKTOP`` environment variable or as the first command-line
argument.

The plugin reuses the desktop tool's backend logic **unchanged** - only the GUI
is rewritten in Qt.  Running this script refreshes the vendored copies so the
two never drift.

One thing IS rewritten on the way in: import style.  The desktop tree is a flat
checkout and imports its backend absolutely (``from utils.lazy_imports import
...``).  Inside a QGIS plugin that would put generic top-level names -
``utils``, ``models``, ``preprocessing``, ``validation`` - into the interpreter
that every other plugin shares, where they collide.  So every backend import is
converted to a relative one (``from ..utils.lazy_imports import ...``) as the
files are copied.  Do not remove this step: a plain copy silently reintroduces
the collision.

Usage (from the repo root):
    python tools/sync_backend.py
    python tools/sync_backend.py /path/to/paracuda-ng
"""
from __future__ import annotations

import os
import re
import shutil
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_DIR = os.path.join(REPO_ROOT, "paracuda_ng")

# The desktop checkout that owns the canonical backend.  Sibling by default.
# The trailing names are the historical ones and are still accepted, so an older
# checkout keeps building without arguments.
_SIBLING_NAMES = ["paracuda-ng", "paracuda-ng-desktop", "paracuda"]
DEFAULT_SOURCE = os.path.join(os.path.dirname(REPO_ROOT), _SIBLING_NAMES[0])


def _default_source() -> str:
    """First sibling folder that actually exists, else the preferred name."""
    parent = os.path.dirname(REPO_ROOT)
    for name in _SIBLING_NAMES:
        candidate = os.path.join(parent, name)
        if os.path.isdir(candidate):
            return candidate
    return DEFAULT_SOURCE


def resolve_source(argv=None) -> str:
    """Return the desktop checkout to vendor from (argv > env var > sibling)."""
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        return os.path.abspath(argv[0])
    env = os.environ.get("PARACUDA_DESKTOP")
    if env:
        return os.path.abspath(env)
    return _default_source()


# Packages/modules that are pure backend (no Tkinter GUI at import time) and are
# reused verbatim by the Qt plugin.
PACKAGES = ["preprocessing", "models", "validation", "utils"]
# Modules/files copied verbatim from the desktop checkout (LICENSE is bundled so
# the installed plugin carries the same MIT terms as the project).
MODULES = ["paracuda_theme.py", "LICENSE"]

_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")

# Top-level names the desktop tree imports absolutely and the plugin must not.
_VENDORED = PACKAGES + ["paracuda_theme"]
_IMPORT_RE = re.compile(
    r"^(?P<indent>[ \t]*)from[ \t]+(?P<top>%s)(?P<rest>(?:\.[A-Za-z_]\w*)*)[ \t]+import[ \t]"
    % "|".join(_VENDORED),
    re.M,
)


def _to_relative(text: str, own_pkg: str | None) -> tuple[str, int]:
    """Rewrite absolute backend imports as relative ones.

    ``own_pkg`` is the vendored package the file lives in (``"utils"`` for
    ``paracuda_ng/utils/foo.py``), or None for a module sitting directly in
    ``paracuda_ng/``.
    """
    count = 0

    def repl(m):
        nonlocal count
        count += 1
        top, rest, indent = m.group("top"), m.group("rest"), m.group("indent")
        if own_pkg is None:            # paracuda_ng/<module>.py -> siblings are one dot
            return f"{indent}from .{top}{rest} import "
        if top == own_pkg:             # same package -> drop the package name
            sub = rest.lstrip(".")
            return f"{indent}from .{sub} import " if sub else f"{indent}from . import "
        return f"{indent}from ..{top}{rest} import "

    return _IMPORT_RE.sub(repl, text), count


def _rewrite_tree(root: str, own_pkg: str | None) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            path = os.path.join(dirpath, fname)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            out, n = _to_relative(src, own_pkg)
            if n:
                with open(path, "w", encoding="utf-8", newline="") as fh:
                    fh.write(out)
                total += n
    return total


def _sync_package(source_root: str, name: str) -> None:
    src = os.path.join(source_root, name)
    dst = os.path.join(PLUGIN_DIR, name)
    if not os.path.isdir(src):
        print(f"  ! skip (missing): {name}")
        return
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=_IGNORE)
    n = _rewrite_tree(dst, own_pkg=name)
    print(f"  package  {name}/  ({n} imports made relative)")


def _sync_module(source_root: str, name: str) -> None:
    src = os.path.join(source_root, name)
    dst = os.path.join(PLUGIN_DIR, name)
    if not os.path.isfile(src):
        print(f"  ! skip (missing): {name}")
        return
    shutil.copy2(src, dst)
    n = 0
    if name.endswith(".py"):
        with open(dst, encoding="utf-8") as fh:
            src_text = fh.read()
        out, n = _to_relative(src_text, own_pkg=None)
        if n:
            with open(dst, "w", encoding="utf-8", newline="") as fh:
                fh.write(out)
    print(f"  module   {name}" + (f"  ({n} imports made relative)" if n else ""))


def main(source_root: str | None = None) -> int:
    source_root = source_root or resolve_source()
    if not os.path.isdir(source_root):
        print(f"! desktop checkout not found: {source_root}")
        print("  Pass it explicitly:  python tools/sync_backend.py <path-to-paracuda>")
        print("  or set PARACUDA_DESKTOP to the desktop checkout.")
        return 1
    os.makedirs(PLUGIN_DIR, exist_ok=True)
    print(f"Syncing backend from {source_root}")
    print(f"                  -> {PLUGIN_DIR}")
    for pkg in PACKAGES:
        _sync_package(source_root, pkg)
    for mod in MODULES:
        _sync_module(source_root, mod)
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
