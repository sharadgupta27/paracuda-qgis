"""
dependencies.py
===============
PARACUDA-NG drives scikit-learn / XGBoost / Optuna and (for imagery) rasterio +
spectral.  QGIS ships numpy/pandas/scipy/matplotlib/GDAL but NOT these, so the
plugin checks for them and can pip-install the missing ones into QGIS's own
Python on demand.

``CORE`` packages are required for any model training; ``OPTIONAL`` unlock
specific features (Optuna tuning, the XGBoost model, image prediction).

The install runs against :func:`~.parallel.python_executable`, NOT
``sys.executable``: inside QGIS the latter is the QGIS binary, and
``qgis-bin.exe -m pip install`` merely relaunches QGIS without installing
anything.
"""
from __future__ import annotations

import importlib
import subprocess  # nosec B404 - fixed pip argv below, never a shell

from qgis.PyQt.QtCore import QThread, pyqtSignal

from .parallel import python_executable

# (import name, pip name, what it enables)
CORE = [
    ("sklearn", "scikit-learn", "model training"),
    ("joblib", "joblib", "model save/load"),
    # Every results export and every .xlsx the Data step reads goes through
    # pandas' openpyxl engine, so this is required, not optional.
    ("openpyxl", "openpyxl", "reading and writing .xlsx files"),
]
OPTIONAL = [
    ("optuna", "optuna", "hyperparameter tuning"),
    ("xgboost", "xgboost", "the XGBoost model"),
    ("rasterio", "rasterio", "image prediction I/O"),
    ("spectral", "spectral", "ENVI image support"),
    # Hardened XML parser for workbook internals.  Without it the converter's
    # fast .xlsx reader stands down and pandas reads the file instead, so this
    # buys speed, not capability.
    ("defusedxml", "defusedxml", "the fast .xlsx reader"),
]


def _have(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def missing(group) -> list:
    """Return [(import, pip, desc), ...] not currently importable."""
    return [entry for entry in group if not _have(entry[0])]


def missing_core() -> list:
    return missing(CORE)


def missing_all() -> list:
    return missing(CORE) + missing(OPTIONAL)


def pip_names(entries) -> list:
    return [e[1] for e in entries]


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


class InstallWorker(QThread):
    """Runs ``pip install --user`` for *pip_pkgs*, streaming output as log lines."""

    logged = pyqtSignal(str)
    finished_ok = pyqtSignal(bool)   # True when pip returned 0

    def __init__(self, pip_pkgs, parent=None):
        super().__init__(parent)
        self.pip_pkgs = list(pip_pkgs)

    def run(self):
        if not self.pip_pkgs:
            self.finished_ok.emit(True)
            return
        python = python_executable()
        if not python:
            self.logged.emit(
                "✖ Could not locate the Python interpreter behind QGIS, so the "
                "packages cannot be installed automatically.")
            self.logged.emit(
                "  Install them yourself from the OSGeo4W Shell (Windows) or a "
                "terminal (Linux/macOS):")
            self.logged.emit(
                "      python -m pip install --user --prefer-binary "
                + " ".join(self.pip_pkgs))
            self.finished_ok.emit(False)
            return
        # --prefer-binary: take a slightly older release that ships a wheel
        # rather than compile the newest one from source, which would need a C
        # compiler QGIS users are not expected to have.
        cmd = [python, "-m", "pip", "install", "--user", "--prefer-binary",
               *self.pip_pkgs]
        self.logged.emit("Installing: " + " ".join(self.pip_pkgs))
        self.logged.emit("(" + " ".join(cmd) + ")")
        try:
            # nosec B603 - cmd is the resolved interpreter plus pip arguments
            # built from string literals and self.pip_pkgs, which is the
            # module's own hardcoded package list; no shell, no user input.
            proc = subprocess.Popen(  # nosec B603
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, creationflags=_no_window())
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    self.logged.emit(line)
            proc.wait()
            ok = proc.returncode == 0
            self.logged.emit("✔ Dependencies installed." if ok
                             else f"✖ pip exited with code {proc.returncode}.")
            self.finished_ok.emit(ok)
        except Exception as e:  # noqa: BLE001
            self.logged.emit(f"✖ Installation failed: {e}")
            self.finished_ok.emit(False)
