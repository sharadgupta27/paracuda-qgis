"""
distribution_dialog.py
======================
Qt port of the desktop Data Distribution viewer.

The statistics, the verdicts and the figure all come from the shared
``utils.data_distribution`` backend, so the QGIS panel, the Tkinter desktop tool
and the PyPI package show byte-identical numbers - only the widget toolkit
differs here.

Its purpose is to let a user judge a dataset *before* committing to conversion or
training: a strongly skewed, near-constant or mostly-missing property is a data
problem that no preprocessing or model choice will repair.

One property is plotted at a time, chosen from the drop-down: drawing every
property into a single sheet produced a grid of thumbnails too small to read,
and left no room for the diagnostics (Q-Q, ECDF) that actually name *how* a
distribution departs from normal.
"""
from __future__ import annotations

from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTabWidget,
    QPlainTextEdit, QWidget, QComboBox, QFileDialog, QMessageBox,
)

from .mpl_canvas import FigureView

_VERDICT = {
    "ok": ("%s looks usable.", "#1a9850"),
    "warn": ("%s needs a look - see Statistics & Findings.", "#b8860b"),
    "problem": ("%s has a serious distribution problem - fix the data before "
                "training.", "#d73027"),
}

_MARKS = {"ok": "✓", "warn": "!", "problem": "!!"}


class DistributionDialog(QDialog):
    """Per-property histogram, boxplot, Q-Q, ECDF and findings."""

    def __init__(self, df, columns=None, wavelength_cols=None, palette=None,
                 parent=None, subtitle=None):
        super().__init__(parent)
        self.setWindowTitle("Data Distribution")
        self.resize(1060, 800)

        from ..utils.data_distribution import summarize_distribution

        self._df = df
        self._columns = list(columns or [])
        self._wl_cols = wavelength_cols
        self._palette = palette
        self._fig = None
        self._column = None

        v = QVBoxLayout(self)

        title = QLabel("Distribution of the target properties")
        title.setObjectName("Title")
        v.addWidget(title)
        hint = QLabel(subtitle or
                      "Check for skew, outliers and missing values BEFORE "
                      "training. A strongly skewed or near-constant property is "
                      "a data problem, not a modelling one.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        v.addWidget(hint)

        # Statistics for every property up front - they are cheap, and they let
        # the picker flag the bad ones without the user stepping through each.
        self._summaries = summarize_distribution(df, self._columns, wavelength_cols)

        picker = QHBoxLayout()
        picker.addWidget(QLabel("Property:"))
        self.combo = QComboBox()
        self._choice_to_col = {}
        for s in self._summaries:
            label = f"{_MARKS.get(s['severity'], '')} {s['column']}".strip()
            self._choice_to_col[label] = s["column"]
            self.combo.addItem(label)
        self.combo.currentTextChanged.connect(self._show_property)
        picker.addWidget(self.combo)
        counts = {k: sum(1 for s in self._summaries if s["severity"] == k)
                  for k in ("ok", "warn", "problem")}
        tally = QLabel(f"{len(self._summaries)} properties  -  {counts['ok']} ok, "
                       f"{counts['warn']} to check, {counts['problem']} problem")
        tally.setObjectName("Muted")
        picker.addWidget(tally)
        picker.addStretch(1)
        v.addLayout(picker)

        tabs = QTabWidget()
        plot_tab = QWidget()
        pl = QVBoxLayout(plot_tab)
        pl.setContentsMargins(0, 0, 0, 0)
        self.view = FigureView(toolbar=True)
        pl.addWidget(self.view)
        tabs.addTab(plot_tab, "Plots")

        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        # Monospace keeps the aligned statistics readable.
        font = self.report.font()
        font.setFamily("Consolas")
        self.report.setFont(font)
        tabs.addTab(self.report, "Statistics & Findings")
        v.addWidget(tabs, 1)

        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        v.addWidget(self.verdict)

        row = QHBoxLayout()
        save_plot = QPushButton("Save This Plot (300 DPI)")
        save_plot.clicked.connect(self._save_plot)
        row.addWidget(save_plot)
        save_all = QPushButton("Save All Properties")
        save_all.clicked.connect(self._save_all_plots)
        row.addWidget(save_all)
        save_stats = QPushButton("Save Statistics")
        save_stats.clicked.connect(self._save_stats)
        row.addWidget(save_stats)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setProperty("variant", "primary")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        v.addLayout(row)

        self._show_property(self.combo.currentText())

    # ------------------------------------------------------------------ views
    def _show_property(self, choice):
        from ..utils.data_distribution import (create_property_figure,
                                             property_report_text)

        column = self._choice_to_col.get(choice)
        if column is None or column == self._column:
            return
        self._column = column
        self._fig, summary = create_property_figure(
            self._df, column, wavelength_cols=self._wl_cols,
            palette=self._palette)
        self.view.set_figure(self._fig)
        self.report.setPlainText(property_report_text(summary))
        text, colour = _VERDICT[summary["severity"]]
        self.verdict.setText(text % column)
        self.verdict.setStyleSheet(f"color: {colour}; font-weight: bold;")

    # ------------------------------------------------------------------ saves
    def _save_plot(self):
        path, _ = QFileDialog.getSaveFileName(
            self, f"Save the {self._column} plot as",
            f"{self._column}_distribution.png",
            "PNG image (*.png);;PDF (*.pdf)")
        if not path:
            return
        self._fig.savefig(path, dpi=300, bbox_inches="tight")
        QMessageBox.information(self, "Saved", f"Plot saved to:\n{path}")

    def _save_all_plots(self):
        """One overview sheet with every property, for a report appendix."""
        from ..utils.data_distribution import create_distribution_figure

        path, _ = QFileDialog.getSaveFileName(
            self, "Save an overview of all properties as", "distribution.png",
            "PNG image (*.png);;PDF (*.pdf)")
        if not path:
            return
        fig, _summaries = create_distribution_figure(
            self._df, self._columns, wavelength_cols=self._wl_cols,
            palette=self._palette, max_cols=len(self._columns))
        fig.savefig(path, dpi=300, bbox_inches="tight")
        QMessageBox.information(self, "Saved", f"Overview saved to:\n{path}")

    def _save_stats(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save distribution statistics as", "distribution.xlsx",
            "Excel workbook (*.xlsx);;Text file (*.txt)")
        if not path:
            return
        from ..utils.data_distribution import distribution_report_text
        if path.lower().endswith(".txt"):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(distribution_report_text(self._summaries))
        else:
            import pandas as pd
            rows = []
            for s in self._summaries:
                row = {k: v for k, v in s.items() if k != "findings"}
                row["findings"] = " | ".join(s["findings"])
                rows.append(row)
            pd.DataFrame(rows).to_excel(path, index=False)
        QMessageBox.information(self, "Saved", f"Statistics saved to:\n{path}")


def show_distribution(df, columns=None, wavelength_cols=None, palette=None,
                      parent=None, subtitle=None):
    """Open the dialog, or explain why there is nothing to show."""
    from ..utils.data_distribution import suggest_numeric_columns

    if df is None or getattr(df, "empty", True):
        QMessageBox.warning(parent, "No data", "Load a dataset first.")
        return None
    cols = list(columns) if columns else suggest_numeric_columns(df, wavelength_cols)
    if not cols:
        QMessageBox.information(
            parent, "Data Distribution",
            "No numeric property columns were found to summarise.\n\n"
            "Wavelength columns are excluded on purpose - this view is about "
            "the properties you want to predict.")
        return None
    dlg = DistributionDialog(df, cols, wavelength_cols, palette, parent, subtitle)
    dlg.exec()
    return dlg
