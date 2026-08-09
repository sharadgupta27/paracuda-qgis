"""
parallel.py
===========
Keep PARACUDA-NG's scikit-learn / joblib parallelism from spawning worker
PROCESSES.  Inside a running QGIS, ``sys.executable`` is the QGIS binary, so
loky/multiprocessing "workers" relaunch QGIS itself - opening many QGIS windows
and misreading loky's bootstrap command line as a data source, plus SRS-database
("vw_srs already exists") clashes.

Two safeguards:
  * :func:`threaded_joblib` - a context manager that forces joblib's *threading*
    backend for all nested Parallel/n_jobs work (no subprocesses at all).
  * :func:`redirect_child_executable` - defensively points any child process at
    the bundled ``python.exe`` instead of the QGIS binary, in case some path
    still requests a process backend.

:func:`python_executable` is the shared answer to "which interpreter can I
actually drive with ``-m``?", and is used by the dependency installer too.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import sys
import sysconfig


@contextlib.contextmanager
def threaded_joblib(n_jobs: int):
    """Force joblib's threading backend within the block (best-effort).

    Only the *setup* is guarded - exceptions raised inside the ``with`` block must
    propagate normally (a bare ``except``/re-``yield`` here would make the manager
    yield twice and raise "generator didn't stop after throw()", masking the real
    error).
    """
    backend = None
    try:
        import joblib
        backend = joblib.parallel_backend("threading", n_jobs=max(1, int(n_jobs)))
    except Exception:
        backend = None
    if backend is None:
        yield
    else:
        with backend:
            yield


def _is_python(path: str) -> bool:
    return os.path.basename(path).lower().startswith("python")


def python_executable():
    """Return a real Python interpreter, or ``None`` if none can be found.

    Inside QGIS ``sys.executable`` is the QGIS binary (``qgis-bin.exe`` on
    Windows, ``qgis`` on Linux), which cannot be driven with ``-m`` - handing it
    a ``-m pip install`` just relaunches QGIS.  The interpreter that is actually
    running this code sits next to it, or under ``sys.base_prefix``.

    ``None`` is returned rather than falling back to ``sys.executable`` so that
    callers report an honest failure instead of silently spawning QGIS.
    """
    exe = sys.executable or ""
    if exe and _is_python(exe):
        return exe

    names = ("python.exe", "pythonw.exe") if os.name == "nt" else ("python3", "python")
    roots = []
    if exe:
        roots.append(os.path.dirname(exe))
    try:  # where this interpreter's scripts/binaries live
        roots.append(sysconfig.get_path("scripts"))
    except Exception:
        pass
    base = getattr(sys, "base_prefix", "") or ""
    if base:
        roots += [base, os.path.join(base, "bin"), os.path.join(base, "Scripts")]

    for root in roots:
        for name in names:
            candidate = os.path.join(root, name)
            if os.path.isfile(candidate):
                return candidate

    found = shutil.which("python3") or shutil.which("python")
    return found if found and _is_python(found) else None


def redirect_child_executable() -> None:
    """If running under the QGIS binary, make child processes use python.exe."""
    if _is_python(sys.executable or ""):
        return  # already a plain Python interpreter
    candidate = python_executable()
    if not candidate:
        return
    try:
        import multiprocessing
        multiprocessing.set_executable(candidate)
    except Exception:
        pass
    try:  # loky keeps its own notion of the executable
        from joblib.externals.loky.backend import context as _loky_ctx
        _loky_ctx.set_executable(candidate)
    except Exception:
        pass
