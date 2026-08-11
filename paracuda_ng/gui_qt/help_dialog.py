"""
help_dialog.py
==============
Help Assistant, About and What's New dialogs - the Qt port of
``gui/menu_help_mixin``.  The searchable knowledge base is the vendored
``utils.help_assistant.HelpAssistant`` (content reused unchanged); only the UI is
rebuilt in Qt.
"""
from __future__ import annotations

import contextlib
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QSplitter, QLineEdit, QListWidget,
    QPlainTextEdit, QTextBrowser, QLabel, QPushButton,
)

def _plugin_version(default="1.0.0"):
    """Read the version from metadata.txt - the plugin's single source of truth.

    QGIS itself reads the version from that file, so hardcoding a second copy
    here only creates something that can silently drift out of step with it.
    """
    import configparser
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "metadata.txt")
    try:
        parser = configparser.ConfigParser()
        parser.read(path, encoding="utf-8")
        return parser["general"].get("version", default) or default
    except Exception:  # noqa: BLE001 - the About box must never fail to open
        return default


VERSION = _plugin_version()


class HelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("PARACUDA-NG - Help Assistant")
        self.resize(880, 620)
        from ..utils.help_assistant import HelpAssistant
        self.assistant = HelpAssistant()

        v = QVBoxLayout(self)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Ask:"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("e.g. How do I predict unknown samples?")
        self.search.returnPressed.connect(self._on_search)
        srow.addWidget(self.search, 1)
        btn = QPushButton("Search")
        btn.setProperty("variant", "primary")
        btn.clicked.connect(self._on_search)
        srow.addWidget(btn)
        v.addLayout(srow)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.topics = QListWidget()
        with contextlib.suppress(Exception):
            for t in self.assistant.get_all_topics():
                self.topics.addItem(t)
        self.topics.itemClicked.connect(
            lambda it: self._show(self.assistant.find_best_match(it.text())))
        split.addWidget(self.topics)
        # A rich-text view, not plain text: the topics are written with bold
        # headings, bulleted lists and indented continuation lines, and shown
        # as plain text all of that arrived as literal ** and ` characters with
        # no indentation to hold a wrapped line in place.
        self.view = QTextBrowser()
        self.view.setReadOnly(True)
        self.view.setOpenExternalLinks(True)
        split.addWidget(self.view)
        split.setSizes([260, 620])
        v.addWidget(split, 1)

        try:
            self._show(self.assistant._get_default_help())
        except Exception:
            self._show("Help unavailable.")

    def _on_search(self):
        q = self.search.text().strip()
        if q:
            self._show(self.assistant.find_best_match(q))

    def _show(self, text):
        from ..utils.help_assistant import help_blocks_to_html
        self.view.setHtml(help_blocks_to_html(text or ""))


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About PARACUDA-NG")
        self.resize(460, 360)
        v = QVBoxLayout(self)
        title = QLabel("PARACUDA-NG")
        title.setObjectName("Title")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(title)
        subtitle = QLabel("PARAmetric CUbe Data Analysis, Next Generation")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(subtitle)
        ver = QLabel(f"Version {VERSION}  ·  QGIS plugin")
        ver.setObjectName("Muted")
        ver.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(ver)
        body = QPlainTextEdit()
        body.setReadOnly(True)
        body.setPlainText(
            "PARACUDA-NG is a spectral machine-learning tool for spectroscopy and\n"
            "multispectral / hyperspectral remote sensing, integrated into QGIS.\n\n"
            "Load spectral data, resample/preprocess spectra, build and validate\n"
            "regression models (PLS-R, SVM, Random Forest, XGBoost and more), then\n"
            "apply a trained model to a QGIS raster layer and add the prediction\n"
            "back as a new layer.\n\n"
            "Author: Sharad Kumar Gupta\n"
            "License: MIT")
        v.addWidget(body, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        v.addWidget(close)


WHATS_NEW = [
    ("PARACUDA-NG 3.0 - now a native QGIS plugin", [
        "The full 7-step PARACUDA-NG workflow rebuilt in Qt as a dockable QGIS panel.",
        "Apply-to-image reads a loaded QGIS raster layer and writes the prediction "
        "back as a new layer.",
        "One-click installer for the Python packages QGIS doesn't ship "
        "(scikit-learn, xgboost, optuna, rasterio, spectral).",
        "Training runs on a background thread so QGIS stays responsive, with a "
        "threading backend that never spawns extra QGIS processes.",
        "All five themes, the live Model-Development-Flow diagram, and the "
        "reflectance-spectra preview carried over.",
    ]),
]


class WhatsNewDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("What's New - PARACUDA-NG")
        self.resize(620, 480)
        v = QVBoxLayout(self)
        head = QLabel("What's New")
        head.setObjectName("Title")
        v.addWidget(head)
        sub = QLabel("Changes in this release")
        sub.setObjectName("Muted")
        v.addWidget(sub)
        body = QPlainTextEdit()
        body.setReadOnly(True)
        lines = []
        for heading, bullets in WHATS_NEW:
            lines.append(heading)
            lines.append("=" * len(heading))
            lines.extend(f"  • {b}" for b in bullets)
            lines.append("")
        body.setPlainText("\n".join(lines))
        v.addWidget(body, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        v.addWidget(close)
