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

def _plugin_version(default="2.0.0"):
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


# Developers, in display order: (name, e-mail).
DEVELOPERS = [
    ("Sharad Kumar Gupta", "sharadgupta27@gmail.com"),
    ("Jonti Evan Shepherd", "jontis@mail.tau.ac.il"),
]


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About PARACUDA-NG")
        self.resize(480, 420)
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
            "Developers: " + " & ".join(name for name, _mail in DEVELOPERS) + "\n"
            "License: MIT")
        v.addWidget(body, 1)
        contact = QLabel(
            "<b>Contact:</b><br>" + "<br>".join(
                f"{name}, <a href='mailto:{mail}'>{mail}</a>" for name, mail in DEVELOPERS))
        contact.setTextFormat(Qt.TextFormat.RichText)
        contact.setOpenExternalLinks(True)
        contact.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        v.addWidget(contact)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        v.addWidget(close)


WHATS_NEW = [
    ("2.0.0 - Uncertainty Analysis", [
        "Step ⑤ Validate: tick 'Estimate prediction uncertainty', choose the confidence "
        "level and interval methods (each explained in one line) and optionally the lab "
        "error and instrument noise. 'How does this work?' explains it in plain language.",
        "Training, cross-validation and test predictions get ranges that are checked "
        "(PICP, width, PIT, quantile coverage, CRPS) and reported with bias, RMSEP, "
        "SEP, RPIQ and Lin's concordance in the workbook, PDF report and Visualization tab.",
        "Step ⑦ Apply: 'Add prediction intervals' (tabular) and 'Create uncertainty "
        "maps' (image, added to QGIS as a layer) give new data an expected range per "
        "sample / pixel with an out-of-domain flag. Model Management shows whether the "
        "model carries an uncertainty model.",
        "Optional 'SOC Stock' group: stock (Mg C/ha) with GUM + Monte Carlo uncertainty.",
    ]),
    ("2.0.0 - Tooltips", [
        "Hover over any button, checkbox, drop-down or field for a short explanation.",
    ]),
    ("2.0.0 - Corrected methods (results can change)", [
        "Continuum Removal divides by the upper convex hull, and linear Baseline "
        "Correction subtracts the lower convex hull. Models saved with 1.x keep "
        "their original transform when loaded.",
        "PLS-R never fits more components than the spectra support (their numerical "
        "rank); the default count is 32, capped at the number of bands.",
        "Optimize Components chooses by cross-validation on the training set; "
        "Leave-One-Out reports pooled RMSE and R²; a failed CV shows no result "
        "instead of 0.",
        "The integrity tests use shuffled folds, so a file sorted by site or value "
        "no longer looks like 'no signal'.",
        "A warning appears when an image or table is on a different scale from the "
        "training spectra (for example 0-10000 instead of 0-1).",
        "The desktop tool, the Python package and this plugin give bit-identical "
        "results on the same data and settings.",
    ]),
    ("1.0.0 - now a native QGIS plugin", [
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
