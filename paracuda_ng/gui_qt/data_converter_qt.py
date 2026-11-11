"""
data_converter_qt.py
====================
The Data Converter - a Qt port of the standalone PARACUDA-NG Data Converter
(``utils/data_converter.py``).  It auto-detects an arbitrary instrument layout
(row-wise or transposed/column-wise), lets the user confirm the orientation /
name column / wavelength unit, converts to the PARACUDA-NG
``Names | Prop1…PropN | WL1…WLM`` format and exports it.

The layout deliberately mirrors the desktop converter step for step - the same
banner, the same three tabs (Load Data / Configure / Preview & Export), the same
cards inside each, the same Back/Next bar and the same status line - so the two
front ends are recognisably the same tool.  All detection/conversion is the
vendored backend (``detect_orientation`` / ``detect_wavelength_columns`` /
``detect_name_column`` / ``detect_property_columns`` / ``convert_to_paracuda`` /
``load_file``); only the widget toolkit differs.
"""
from __future__ import annotations

import contextlib
import os

import pandas as pd

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QRadioButton, QTabWidget, QTableWidget, QTableWidgetItem,
    QTextEdit, QVBoxLayout, QWidget,
)

from ..utils.data_converter import (
    detect_orientation, detect_wavelength_columns, detect_name_column,
    detect_property_columns, convert_to_paracuda, get_sheet_names,
    _is_wavelength_value, _is_micrometer_series, _wavelength_mask,
)
from . import theme_qt
from .worker import load_dataframe_async

# Tab captions, matching the desktop converter's notebook.
_TABS = ("  Step 1 · Load Data  ",
         "  Step 2 · Configure  ",
         "  Step 3 · Preview & Export  ")

# Next-button caption per tab, as in the desktop nav bar.
_NEXT_TEXT = ("Next: Configure  →", "Next: Preview Output  →", "  Export File  ")


class DataConverterDialog(QDialog):
    """Three-tab converter wizard - the Qt twin of ``ParacudaConverter``."""

    def __init__(self, parent=None, palette=None):
        super().__init__(parent)
        self.setWindowTitle("PARACUDA-NG Data Converter")
        self.resize(1040, 780)
        self.setMinimumSize(820, 600)

        # A QDialog is a top-level window, so it does not inherit the panel's
        # stylesheet - apply the theme here or the cards, tabs and buttons fall
        # back to the raw Qt look and stop matching the desktop converter.
        self._pal = palette or theme_qt.get_palette()
        with contextlib.suppress(Exception):  # noqa: BLE001 - styling must never block the tool
            self.setStyleSheet(theme_qt.build_qss(self._pal))

        self.df = None
        self.df2 = None
        self.out_df = None
        self.path = None
        self.path2 = None
        self._wl_unit = "auto"
        self._wl_cols_detected = []
        self._name_col_detected = None
        self._prop_cols_detected = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._build_header(root)

        self.tabs = QTabWidget()
        for widget, caption in zip(
                (self._build_tab1(), self._build_tab2(), self._build_tab3()),
                _TABS):
            self.tabs.addTab(widget, caption)
        root.addWidget(self.tabs, 1)

        self._build_nav(root)
        self._build_statusbar(root)
        # Connected only once the nav buttons exist: adding the first tab emits
        # currentChanged, which would otherwise reach _update_nav before
        # _build_nav had created the buttons it touches.
        self.tabs.currentChanged.connect(self._update_nav)
        self._update_nav(0)

    # ------------------------------------------------------------------ chrome
    def _c(self, key, default):
        return (self._pal or {}).get(key, default)

    def _build_header(self, root):
        """Navy banner with an accent stripe, title, subtitle and version tag."""
        bnr = self._c("BNR", "#1B3A6B")
        bar = QFrame()
        bar.setFixedHeight(62)
        bar.setStyleSheet(f"background-color: {bnr};")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 18, 0)
        lay.setSpacing(0)

        stripe = QFrame()
        stripe.setFixedWidth(6)
        stripe.setStyleSheet("background-color: #3B82F6;")
        lay.addWidget(stripe)

        text = QVBoxLayout()
        text.setContentsMargins(18, 8, 0, 8)
        text.setSpacing(0)
        title = QLabel("PARACUDA-NG  Data Converter")
        title.setStyleSheet(
            "color: #FFFFFF; font-size: 15pt; font-weight: bold; background: transparent;")
        text.addWidget(title)
        sub = QLabel("Convert spectral / soil data files to PARACUDA-NG format")
        sub.setStyleSheet(
            "color: #93B4D8; font-size: 9pt; background: transparent;")
        text.addWidget(sub)
        lay.addLayout(text, 1)

        from .help_dialog import VERSION
        ver = QLabel(f"v{VERSION}")
        ver.setStyleSheet("color: #93B4D8; font-size: 9pt; background: transparent;")
        lay.addWidget(ver, 0, Qt.AlignmentFlag.AlignVCenter)

        root.addWidget(bar)

    def _build_nav(self, root):
        """Shared bottom navigation bar with Back / Next buttons."""
        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {self._c('LINE', '#C8D8EE')};")
        root.addWidget(line)

        bar = QFrame()
        bar.setStyleSheet(f"background-color: {self._c('CARD', '#FFFFFF')};")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(18, 10, 18, 10)
        self.btn_back = QPushButton("← Back")
        self.btn_back.clicked.connect(self._go_back)
        lay.addWidget(self.btn_back)
        lay.addStretch(1)
        self.btn_next = QPushButton(_NEXT_TEXT[0])
        self.btn_next.setProperty("variant", "primary")
        self.btn_next.clicked.connect(self._go_next)
        lay.addWidget(self.btn_next)
        root.addWidget(bar)

    def _build_statusbar(self, root):
        bar = QFrame()
        bar.setFixedHeight(24)
        bar.setStyleSheet("background-color: #E4EDF8;")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        tick = QFrame()
        tick.setFixedWidth(4)
        tick.setStyleSheet(f"background-color: {self._c('PRI', '#1A56DB')};")
        lay.addWidget(tick)
        self.lbl_status = QLabel("Ready - open a spectral file to begin.")
        self.lbl_status.setStyleSheet(
            f"color: {self._c('MUT', '#6B7280')}; font-size: 9pt; "
            f"background: transparent; padding-left: 8px;")
        lay.addWidget(self.lbl_status, 1)
        root.addWidget(bar)

    def _set_status(self, msg):
        self.lbl_status.setText(msg)

    # ------------------------------------------------------------------ badges
    def _make_badge(self, label, value):
        badge = QLabel(f"  {label}: <b>{value}</b>  ")
        badge.setTextFormat(Qt.TextFormat.RichText)
        badge.setStyleSheet(
            f"background-color: {self._c('THDR', '#DDE8F5')}; "
            f"color: {self._c('INF', '#1E40AF')}; font-size: 9pt; padding: 2px;")
        return badge

    def _refresh_badges(self, layout, pairs):
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for label, value in pairs:
            layout.addWidget(self._make_badge(label, value))
        layout.addStretch(1)

    # ================================================================== tab 1
    def _build_tab1(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(16, 16, 16, 16)

        # ---- Primary file card ----
        box = QGroupBox(" Spectral / Data File ")
        g = QGridLayout(box)
        self.ed_path = QLineEdit()
        self.ed_path.setReadOnly(True)
        g.addWidget(self.ed_path, 0, 0, 1, 2)
        b_browse = QPushButton("Browse…")
        b_browse.clicked.connect(self._browse_file1)
        g.addWidget(b_browse, 0, 2)
        g.addWidget(QLabel("Sheet:"), 1, 0)
        self.combo_sheet = QComboBox()
        self.combo_sheet.setMinimumWidth(260)
        self.combo_sheet.currentTextChanged.connect(self._on_sheet_change)
        g.addWidget(self.combo_sheet, 1, 1)
        g.setColumnStretch(1, 1)
        v.addWidget(box)

        # ---- Merge card ----
        merge = QGroupBox(" Optional: Merge Soil-Properties File ")
        mg = QGridLayout(merge)
        self.chk_merge = QCheckBox("Enable merge with a separate properties file")
        mg.addWidget(self.chk_merge, 0, 0, 1, 3)
        self.merge_inner = QWidget()
        ig = QGridLayout(self.merge_inner)
        ig.setContentsMargins(0, 0, 0, 0)
        self.ed_path2 = QLineEdit()
        self.ed_path2.setReadOnly(True)
        ig.addWidget(self.ed_path2, 0, 0, 1, 2)
        b_browse2 = QPushButton("Browse…")
        b_browse2.clicked.connect(self._browse_file2)
        ig.addWidget(b_browse2, 0, 2)
        ig.addWidget(QLabel("Sheet:"), 1, 0)
        self.combo_sheet2 = QComboBox()
        self.combo_sheet2.setMinimumWidth(260)
        ig.addWidget(self.combo_sheet2, 1, 1)
        ig.setColumnStretch(1, 1)
        mg.addWidget(self.merge_inner, 1, 0, 1, 3)
        self.merge_inner.setVisible(False)
        # Connected after merge_inner exists, so the slot can never run before
        # the widget it shows/hides has been created.
        self.chk_merge.toggled.connect(self._toggle_merge)
        v.addWidget(merge)

        # ---- Load button + distribution + stats badges ----
        row = QHBoxLayout()
        b_load = QPushButton("Load & Preview")
        b_load.clicked.connect(self._load_and_preview)
        row.addWidget(b_load)
        # Inspecting the distribution here can save the whole conversion: a
        # property that is badly skewed or near-constant is not worth carrying
        # forward, and the user finds that out before doing any more work.
        self.b_distribution = QPushButton("Show Data Distribution")
        self.b_distribution.setEnabled(False)
        self.b_distribution.clicked.connect(self._show_distribution)
        row.addWidget(self.b_distribution)
        self.load_badges = QHBoxLayout()
        self.load_badges.setSpacing(6)
        row.addLayout(self.load_badges, 1)
        v.addLayout(row)

        # ---- Preview card ----
        prev = QGroupBox(" Data Preview (first 8 rows) ")
        pv = QVBoxLayout(prev)
        self.tbl_preview = self._make_table()
        pv.addWidget(self.tbl_preview)
        v.addWidget(prev, 1)
        return page

    # ================================================================== tab 2
    def _build_tab2(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(16, 16, 16, 16)

        # ---- Detection notes card ----
        notes = QGroupBox(" Auto-Detection Notes ")
        ng = QVBoxLayout(notes)
        self.txt_notes = QTextEdit()
        self.txt_notes.setReadOnly(True)
        self.txt_notes.setFixedHeight(104)
        self.txt_notes.setObjectName("Field")
        ng.addWidget(self.txt_notes)
        v.addWidget(notes)

        # ---- Settings card ----
        cfg = QGroupBox(" Conversion Settings ")
        g = QGridLayout(cfg)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        g.addWidget(QLabel("Orientation:"), 0, 0)
        self.combo_orient = QComboBox()
        self.combo_orient.addItems(["auto", "row-wise", "col-wise"])
        g.addWidget(self.combo_orient, 0, 1)

        g.addWidget(QLabel("Sample-name column:"), 1, 0)
        self.combo_name = QComboBox()
        self.combo_name.setMinimumWidth(260)
        g.addWidget(self.combo_name, 1, 1)

        g.addWidget(QLabel("Wavelength range:"), 2, 0)
        rng = QHBoxLayout()
        self.combo_wl_start = QComboBox()
        self.combo_wl_start.setEditable(True)
        self.combo_wl_start.setMinimumWidth(96)
        self.combo_wl_end = QComboBox()
        self.combo_wl_end.setEditable(True)
        self.combo_wl_end.setMinimumWidth(96)
        rng.addWidget(self.combo_wl_start)
        rng.addWidget(QLabel(" to "))
        rng.addWidget(self.combo_wl_end)
        rng.addStretch(1)
        g.addLayout(rng, 2, 1)

        b_detect = QPushButton("Run Auto-Detect")
        b_detect.clicked.connect(self._run_autodetect)
        g.addWidget(b_detect, 3, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
        g.setColumnStretch(1, 1)
        v.addWidget(cfg)

        # ---- Property columns card ----
        props = QGroupBox(" Property Columns  (Ctrl+click = multi-select) ")
        pg = QVBoxLayout(props)
        self.list_props = QListWidget()
        self.list_props.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        pg.addWidget(self.list_props, 1)
        prow = QHBoxLayout()
        b_all = QPushButton("Select All")
        b_all.setProperty("variant", "ghost")
        b_all.clicked.connect(self.list_props.selectAll)
        b_none = QPushButton("Select None")
        b_none.setProperty("variant", "ghost")
        b_none.clicked.connect(self.list_props.clearSelection)
        prow.addWidget(b_all)
        prow.addWidget(b_none)
        prow.addStretch(1)
        pg.addLayout(prow)
        v.addWidget(props, 1)
        return page

    # ================================================================== tab 3
    def _build_tab3(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(16, 16, 16, 16)

        out = QGroupBox(" Converted Output Preview ")
        og = QVBoxLayout(out)
        self.tbl_output = self._make_table()
        og.addWidget(self.tbl_output)
        v.addWidget(out, 1)

        self.out_badges = QHBoxLayout()
        self.out_badges.setSpacing(6)
        v.addLayout(self.out_badges)

        exp = QGroupBox(" Export Settings ")
        g = QGridLayout(exp)
        g.addWidget(QLabel("Save to:"), 0, 0)
        self.ed_out = QLineEdit()
        g.addWidget(self.ed_out, 0, 1)
        b_out = QPushButton("Browse…")
        b_out.clicked.connect(self._browse_out)
        g.addWidget(b_out, 0, 2)

        g.addWidget(QLabel("Format:"), 1, 0)
        fmt = QHBoxLayout()
        self.radio_xlsx = QRadioButton("Excel (.xlsx)")
        self.radio_xlsx.setChecked(True)
        self.radio_csv = QRadioButton("CSV (.csv)")
        self._fmt_group = QButtonGroup(self)
        self._fmt_group.addButton(self.radio_xlsx)
        self._fmt_group.addButton(self.radio_csv)
        fmt.addWidget(self.radio_xlsx)
        fmt.addSpacing(20)
        fmt.addWidget(self.radio_csv)
        fmt.addStretch(1)
        g.addLayout(fmt, 1, 1, 1, 2)
        g.setColumnStretch(1, 1)
        v.addWidget(exp)
        return page

    # ------------------------------------------------------------------ tables
    @staticmethod
    def _make_table():
        tbl = QTableWidget()
        tbl.setAlternatingRowColors(True)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive)
        return tbl

    @staticmethod
    def _fill_table(tbl, df, max_cols=20):
        """Populate a table from ``df``, mirroring the desktop's 20-column cap."""
        tbl.clear()
        total = len(df.columns)
        view = df
        extra = None
        if total > max_cols:
            view = df.iloc[:, :max_cols]
            extra = f"… (+{total - max_cols} more)"
        cols = [str(c) for c in view.columns] + ([extra] if extra else [])
        tbl.setColumnCount(len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.setRowCount(len(view))
        for r in range(len(view)):
            for c in range(len(view.columns)):
                item = QTableWidgetItem(str(view.iat[r, c]))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(r, c, item)
            if extra:
                tbl.setItem(r, len(view.columns), QTableWidgetItem("…"))
        tbl.resizeColumnsToContents()

    # ------------------------------------------------------------------- notes
    def _insert_note(self, text):
        """Append a note, coloured by content (as the desktop's tags do)."""
        low = text.lower()
        if "warning" in low:
            colour = self._c("WRN", "#B45309")
        elif "error" in low:
            colour = self._c("ERR", "#B91C1C")
        elif low.startswith("info") or "info:" in low:
            colour = self._c("INF", "#1E40AF")
        elif "detected" in low or "found" in low or "layout" in low:
            colour = self._c("OK", "#15803D")
        elif "---" in text:
            colour = self._c("MUT", "#6B7280")
        else:
            colour = self._c("TXT", "#374151")
        safe = (text.replace("&", "&amp;").replace("<", "&lt;")
                    .replace(">", "&gt;"))
        self.txt_notes.append(f'<span style="color:{colour};">{safe}</span>')

    # ==================================================================== nav
    def _update_nav(self, idx):
        self.btn_back.setEnabled(idx > 0)
        self.btn_next.setText(_NEXT_TEXT[min(idx, len(_NEXT_TEXT) - 1)])

    def _go_back(self):
        idx = self.tabs.currentIndex()
        if idx > 0:
            self.tabs.setCurrentIndex(idx - 1)

    def _go_next(self):
        idx = self.tabs.currentIndex()
        if idx == 0:
            # Loading is asynchronous, so the tab advance happens in the
            # completion callback rather than here.
            self._load_and_preview(advance=True)
        elif idx == 1:
            self._apply_and_goto_tab3()
        else:
            self._export()

    # =================================================================== load
    def _browse_file1(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select spectral / data file",
            filter="Spreadsheets (*.xlsx *.xls *.xlsm *.ods *.csv);;All files (*.*)")
        if not path:
            return
        self.path = path
        self.ed_path.setText(path)
        self.combo_sheet.blockSignals(True)
        self.combo_sheet.clear()
        with contextlib.suppress(Exception):  # noqa: BLE001 - an unreadable sheet list is not fatal
            self.combo_sheet.addItems([str(s) for s in get_sheet_names(path)])
        self.combo_sheet.blockSignals(False)

    def _browse_file2(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select properties file",
            filter="Spreadsheets (*.xlsx *.xls *.xlsm *.ods *.csv);;All files (*.*)")
        if not path:
            return
        self.path2 = path
        self.ed_path2.setText(path)
        self.combo_sheet2.clear()
        with contextlib.suppress(Exception):  # noqa: BLE001
            self.combo_sheet2.addItems([str(s) for s in get_sheet_names(path)])

    def _toggle_merge(self, on):
        self.merge_inner.setVisible(bool(on))

    def _on_sheet_change(self, *_):
        if self.df is not None and self.path:
            self._load_and_preview()

    def _load_and_preview(self, advance=False):
        """Read the file off the UI thread, then fill the preview and detect."""
        if not self.path:
            QMessageBox.warning(self, "No file", "Please select a file first.")
            return
        self._set_status("Loading file…")
        sheet = self.combo_sheet.currentText() or None

        def after_main(df):
            self.df = df
            if self.chk_merge.isChecked() and self.path2:
                self._loader2 = load_dataframe_async(
                    self, self.path2, after_merge,
                    sheet=self.combo_sheet2.currentText() or None,
                    on_fail=merge_failed)
            else:
                self.df2 = None
                finish()

        def after_merge(df2):
            self.df2 = df2
            finish()

        def merge_failed(msg):
            self.df2 = None
            QMessageBox.warning(self, "Merge file warning", msg)
            finish()

        def finish():
            self._fill_table(self.tbl_preview, self.df.head(8))
            rows, cols = self.df.shape
            bands = len(detect_wavelength_columns(self.df))
            self._refresh_badges(self.load_badges,
                                 [("Rows", rows), ("Columns", cols),
                                  ("Spectral bands detected", bands)])
            self._run_autodetect()
            self.b_distribution.setEnabled(True)
            self._set_status("Loaded: %s  (%d rows × %d columns)"
                             % (os.path.basename(self.path), rows, cols))
            if advance:
                self.tabs.setCurrentIndex(1)

        def failed(msg):
            QMessageBox.critical(self, "Load error", msg)
            self._set_status("Load failed.")

        self._loader = load_dataframe_async(self, self.path, after_main,
                                            sheet=sheet, on_fail=failed)

    # =============================================================== configure
    def _ask_wl_unit(self, min_wl, max_wl):
        """Ask whether transposed wavelengths are micrometres or nanometres."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Wavelength Units")
        v = QVBoxLayout(dlg)
        head = QLabel("Confirm Wavelength Units")
        head.setObjectName("Title")
        v.addWidget(head)
        v.addWidget(QLabel(
            "Values like %.4g – %.4g were detected in the wavelength column.\n"
            "Please confirm the units so PARACUDA-NG can apply the correct nm "
            "conversion." % (min_wl, max_wl)))
        choices = [
            ("Micrometres (µm)  →  will be converted to nm", "um"),
            ("Nanometres (nm)  →  no unit conversion applied", "nm"),
            ("Auto-detect (use heuristic)", "auto"),
        ]
        buttons = []
        for label, value in choices:
            rb = QRadioButton(label)
            rb.setProperty("unit", value)
            v.addWidget(rb)
            buttons.append(rb)
        buttons[0].setChecked(True)
        row = QHBoxLayout()
        row.addStretch(1)
        ok = QPushButton("OK")
        ok.setProperty("variant", "primary")
        ok.clicked.connect(dlg.accept)
        row.addWidget(ok)
        v.addLayout(row)
        dlg.exec()
        for rb in buttons:
            if rb.isChecked():
                self._wl_unit = rb.property("unit")
                break

    def _run_autodetect(self):
        if self.df is None:
            QMessageBox.information(self, "No data", "Load a file first (Step 1).")
            return
        df = self.df
        pref = self.combo_orient.currentText()
        if pref == "auto":
            orientation, wl_cols, notes = detect_orientation(df)
        else:
            orientation = pref
            wl_cols = detect_wavelength_columns(df) if orientation == "row-wise" else []
            notes = ["Orientation manually set to '%s'." % orientation]

        self._wl_cols_detected = wl_cols
        self._name_col_detected = detect_name_column(df, wl_cols)

        if orientation == "col-wise":
            # In a transposed file the property names are the string values of
            # the first column - the rows that are not wavelengths.
            idx_col = df.columns[0]
            wl_mask = _wavelength_mask(df[idx_col])
            self._prop_cols_detected = [
                v for v, is_wl in zip(df[idx_col], wl_mask)
                if pd.notna(v) and str(v).strip() and not is_wl]
        else:
            self._prop_cols_detected = detect_property_columns(
                df, wl_cols, self._name_col_detected)

        # Confirm µm vs nm once, for a transposed file with sub-30 values.
        if orientation == "col-wise" and self._wl_unit == "auto":
            col_vals = pd.to_numeric(df[df.columns[0]], errors="coerce").dropna()
            if _is_micrometer_series(col_vals):
                self._ask_wl_unit(float(col_vals.min()), float(col_vals.max()))

        self.combo_orient.blockSignals(True)
        self.combo_orient.setCurrentText(orientation)
        self.combo_orient.blockSignals(False)

        self.txt_notes.clear()
        for note in notes:
            self._insert_note("* " + note)

        non_wl = [str(c) for c in df.columns if c not in wl_cols]
        self.combo_name.clear()
        self.combo_name.addItems(non_wl)
        name = str(self._name_col_detected) if self._name_col_detected else ""
        if name in non_wl:
            self.combo_name.setCurrentText(name)

        wl_numeric = []
        for c in wl_cols:
            with contextlib.suppress((ValueError, TypeError)):
                wl_numeric.append(float(str(c)))
        if wl_numeric:
            wl_strs = [str(int(v)) if v == int(v) else str(v)
                       for v in sorted(wl_numeric)]
            for combo, value in ((self.combo_wl_start, wl_strs[0]),
                                 (self.combo_wl_end, wl_strs[-1])):
                combo.clear()
                combo.addItems(wl_strs)
                combo.setCurrentText(value)

        self.list_props.clear()
        for col in self._prop_cols_detected:
            self.list_props.addItem(QListWidgetItem(str(col)))
        self.list_props.selectAll()

    def _selected_properties(self):
        return [i.text() for i in self.list_props.selectedItems()]

    # ================================================================= convert
    def _apply_and_goto_tab3(self):
        if self.df is None:
            QMessageBox.information(self, "No data", "Load a file first (Step 1).")
            return
        self._set_status("Converting…")
        df = self.df.copy()

        try:
            start = self.combo_wl_start.currentText()
            end = self.combo_wl_end.currentText()
            wl_start = float(start) if start else None
            wl_end = float(end) if end else None
        except ValueError:
            wl_start = wl_end = None

        wl_cols = list(self._wl_cols_detected)
        if wl_start is not None and wl_end is not None:
            def in_range(c):
                try:
                    return wl_start <= float(str(c)) <= wl_end
                except (ValueError, TypeError):
                    return True
            wl_cols = [c for c in wl_cols if in_range(c)]

        orientation = self.combo_orient.currentText()
        if orientation == "auto":
            orientation = detect_orientation(df)[0]
        name_col = self.combo_name.currentText() or self._name_col_detected

        try:
            out_df, warnings = convert_to_paracuda(
                df, orientation, wl_cols, name_col, self._selected_properties(),
                wl_unit=self._wl_unit)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Convert error", str(e))
            self._set_status("Conversion failed.")
            return

        if self.chk_merge.isChecked() and self.df2 is not None:
            try:
                df2 = self.df2.copy()
                wl2 = detect_wavelength_columns(df2)
                nc2 = detect_name_column(df2, wl2)
                if nc2:
                    df2 = df2.rename(columns={nc2: "Names"})
                    merge_props = [c for c in df2.columns
                                   if c != "Names" and c not in wl2]
                    out_df = out_df.merge(df2[["Names"] + merge_props],
                                          on="Names", how="left")
                    warnings.append(
                        "INFO: Merged %d property column(s) from second file: %s"
                        % (len(merge_props),
                           ", ".join(str(p) for p in merge_props[:6])))
            except Exception as exc:  # noqa: BLE001
                warnings.append("WARNING: Merge failed: %s" % exc)

        self.out_df = out_df
        if warnings:
            self._insert_note("--- Conversion messages ---")
            for w in warnings:
                self._insert_note(w)

        self._fill_table(self.tbl_output, out_df.head(10))
        n_samples = len(out_df)
        n_wl = len(detect_wavelength_columns(out_df))
        n_props = max(len(out_df.columns) - n_wl - 1, 0)
        self._refresh_badges(self.out_badges,
                             [("Samples", n_samples),
                              ("Property columns", n_props),
                              ("Spectral bands", n_wl)])

        if self.path and not self.ed_out.text().strip():
            base, _ = os.path.splitext(self.path)
            self.ed_out.setText(base + "_paracuda.xlsx")

        self._set_status(
            "Conversion complete - %d samples, %d spectral bands, %d properties."
            % (n_samples, n_wl, n_props))
        self.tabs.setCurrentIndex(2)

    # ================================================================== export
    def _browse_out(self):
        xlsx = self.radio_xlsx.isChecked()
        path, _ = QFileDialog.getSaveFileName(
            self, "Save converted file",
            self.ed_out.text() or ("converted.xlsx" if xlsx else "converted.csv"),
            "Excel files (*.xlsx)" if xlsx else "CSV files (*.csv)")
        if path:
            self.ed_out.setText(path)

    def _export(self):
        if self.out_df is None:
            QMessageBox.information(self, "Nothing to export",
                                    "Run conversion first (Step 2 → Next).")
            return
        path = self.ed_out.text().strip()
        if not path:
            QMessageBox.warning(self, "No path",
                                "Please specify an output file path.")
            return
        self._set_status("Saving…")
        try:
            if self.radio_xlsx.isChecked():
                self.out_df.to_excel(path, index=False)
            else:
                self.out_df.to_csv(path, index=False)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Export error", str(e))
            self._set_status("Export failed.")
            return
        self._set_status("Saved: %s  (%d rows × %d columns)"
                         % (os.path.basename(path), len(self.out_df),
                            len(self.out_df.columns)))
        QMessageBox.information(
            self, "Exported",
            "Saved %d rows × %d columns to:\n%s"
            % (len(self.out_df), len(self.out_df.columns), path))

    # ============================================================ distribution
    def _show_distribution(self):
        """Inspect the property distributions of the loaded (pre-conversion) file."""
        if self.df is None:
            QMessageBox.warning(self, "No data", "Load a file first.")
            return
        from .distribution_dialog import show_distribution

        df = self.df
        wl_cols = [str(c) for c in detect_wavelength_columns(df)]
        # In a transposed file the *rows* are the variables, so summarise the
        # transpose instead - a per-column view would be meaningless there.
        try:
            orientation = detect_orientation(df)[0]
        except Exception:  # noqa: BLE001
            orientation = "row-wise"
        if orientation == "col-wise":
            with contextlib.suppress(Exception):  # noqa: BLE001
                idx = df.columns[0]
                is_wl_row = pd.Series(_wavelength_mask(df[idx]), index=df.index)
                props = df[~is_wl_row].set_index(idx).T
                df = props.apply(pd.to_numeric, errors="coerce")
                wl_cols = []

        show_distribution(
            df, wavelength_cols=wl_cols, palette=self._pal, parent=self,
            subtitle=("Check these before converting. Strong skew, almost no "
                      "spread, or many missing values are data problems that no "
                      "amount of preprocessing or model tuning will fix."))
