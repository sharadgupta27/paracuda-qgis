"""
make_zip.py
===========
Build the installable PARACUDA-NG QGIS-plugin ZIP.

Steps:
  1. refresh the vendored backend (``sync_backend``) so the plugin folder is
     self-contained and up to date;
  2. zip the ``paracuda_ng/`` folder (with a top-level ``paracuda_ng/`` prefix, as
     QGIS's "Install from ZIP" requires), excluding caches.

Output: ``dist/paracuda_ng.zip``

The backend is vendored from the PARACUDA-NG desktop checkout, which lives in its
own repository alongside this one (``../paracuda-ng`` by default, with the older
``../paracuda-ng-desktop`` and ``../paracuda`` names still accepted).  Pass a
different path as the first argument, or set ``PARACUDA_DESKTOP``.  Skip the
refresh entirely with ``--no-sync`` when ``paracuda_ng/`` is already up to date.

Usage (from the repo root):
    python tools/make_zip.py
    python tools/make_zip.py /path/to/paracuda-ng
    python tools/make_zip.py --no-sync
"""
from __future__ import annotations

import os
import sys
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLUGIN_DIR = os.path.join(REPO_ROOT, "paracuda_ng")
DIST_DIR = os.path.join(REPO_ROOT, "dist")
ZIP_PATH = os.path.join(DIST_DIR, "paracuda_ng.zip")

_EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints"}
_EXCLUDE_EXT = {".pyc", ".pyo"}


def _refresh_backend(source_root=None) -> int:
    sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
    import sync_backend
    return sync_backend.main(source_root or sync_backend.resolve_source([]))


def main() -> int:
    if not os.path.isdir(PLUGIN_DIR):
        print(f"! plugin folder not found: {PLUGIN_DIR}")
        return 1

    args = [a for a in sys.argv[1:] if a != "--no-sync"]
    if "--no-sync" in sys.argv[1:]:
        print("Skipping backend refresh (--no-sync).")
    else:
        print("Refreshing vendored backend…")
        if _refresh_backend(args[0] if args else None) != 0:
            print("! backend refresh failed - aborting so a stale plugin is "
                  "not shipped.  Use --no-sync if paracuda_ng/ is already current.")
            return 1

    os.makedirs(DIST_DIR, exist_ok=True)
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)

    n = 0
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(PLUGIN_DIR):
            dirs[:] = [d for d in dirs if d not in _EXCLUDE_DIRS]
            for fname in files:
                if os.path.splitext(fname)[1] in _EXCLUDE_EXT:
                    continue
                abspath = os.path.join(root, fname)
                # arcname keeps the top-level "paracuda_ng/" prefix QGIS expects.
                arcname = os.path.relpath(abspath, REPO_ROOT)
                zf.write(abspath, arcname)
                n += 1
    print(f"Wrote {ZIP_PATH}  ({n} files)")
    print("Install in QGIS via Plugins > Manage and Install Plugins > "
          "Install from ZIP.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
