"""
main_panel.py
=============
The PARACUDA-NG dock panel - the Qt re-implementation of the PARACUDA-NG main
window (``gui/layout_mixin.create_gui``).

Layout (mirrors the desktop tool):

    +--------------------------------------------------------------+
    | menu bar: File | Tools | View (Theme) | Help                 |
    +----------------------------+---------------------------------+
    | PARACUDA-NG   <clock>        |  [Data View][Status&Log][Viz]   |
    | [1 Data][2 Config]...[7]   |                                 |
    |   wizard step pages        |    display / plots              |
    |  [< Back]      [Next >]    |                                 |
    | Model Development Flow     |    progress bar                 |
    +----------------------------+---------------------------------+

Long-running analysis and the per-step controls are added in later phases; this
module owns the shell, theming, menu, clock and the shared state object.
"""
from __future__ import annotations

import contextlib
import os
import socket
from datetime import datetime

from qgis.PyQt.QtCore import Qt, QTimer
from qgis.PyQt.QtGui import QAction, QActionGroup
from qgis.PyQt.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSplitter, QTabWidget, QPlainTextEdit, QProgressBar, QScrollArea,
    QSizePolicy, QComboBox, QLineEdit, QRadioButton, QButtonGroup,
)

from .mpl_canvas import FigureView
from .flow_chart import FlowChart

try:
    from qgis.gui import QgsDockWidget
    _DockBase = QgsDockWidget
except Exception:  # pragma: no cover - allows headless import without qgis.gui
    from qgis.PyQt.QtWidgets import QDockWidget as _DockBase

from . import theme_qt
from .wizard import WizardSteps

WIZARD_TITLES = [
    "① Data", "② Configuration", "③ Preprocess", "④ Model",
    "⑤ Validate", "⑥ Execution", "⑦ Apply",
]


class ParacudaPanel(_DockBase):
    """Dockable PARACUDA-NG panel."""

    def __init__(self, iface=None, parent=None):
        super().__init__("PARACUDA-NG", parent)
        self.iface = iface
        self.setObjectName("ParacudaPanel")

        # Active palette (kept for matplotlib figures / flow chart, like the
        # desktop tool's self._palette).
        self.theme_name = theme_qt.load_theme_name()

        # Inner QMainWindow lets the dock carry a native menu bar.
        self._inner = QMainWindow()
        self._inner.setWindowFlags(Qt.WindowType.Widget)
        self.setWidget(self._inner)

        self._init_state()
        self._build_menu()
        self._build_body()

        self._palette = theme_qt.apply_theme(self._inner, self.theme_name)

        # Live clock (desktop tool's update_datetime).
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._tick_clock)
        self._clock.start(1000)
        self._tick_clock()

        self.setMinimumWidth(760)

        # Hover help for every control (shared texts: utils/tooltips.py).
        from . import tooltips_qt
        tooltips_qt.install(self)
        # A caption that sits in another container than its control.
        from ..utils.tooltips import TIPS
        self.wizard.combo_binning.setToolTip(tooltips_qt._rich(TIPS["Binning"]))

        # First-run: auto-install any missing Python dependencies (deferred so the
        # panel is visible first). Runs once - once installed there's nothing to do.
        QTimer.singleShot(1200, self._maybe_bootstrap_deps)

    def _maybe_bootstrap_deps(self):
        """On first launch, install the ML packages QGIS doesn't ship, with no
        prompt - the plugin is non-functional without them."""
        try:
            from . import dependencies
            if dependencies.missing_core():
                self.show_status_tab()
                self.append_status(
                    "First run detected - installing the Python packages PARACUDA-NG "
                    "needs (scikit-learn, joblib, optuna, xgboost, rasterio, spectral). "
                    "This happens once and may take a few minutes…")
                self.install_dependencies()
        except Exception as e:  # noqa: BLE001
            self.append_status(f"Dependency bootstrap skipped: {e}")

    # ------------------------------------------------------------------ state
    def _init_state(self):
        """Shared data/model state (mirrors the attributes the desktop tool kept
        on ``Paracuda``)."""
        self.ds = None                      # controller.ParsedDataset | None
        self.selected_properties = []
        self.selected_models = []
        self.custom_fwhm_table = None
        self.srf_table = None
        self.exclude_ranges = []
        self.trained_model = None
        self.compositional_model = None
        self.save_state = None              # bundle from a finished run (Save Model)
        self.bundle = None                  # predict.ModelBundle (trained or loaded)
        self.model_basename = None
        # image / tabular prediction state
        self.image_data = None
        self.image_meta = None
        self.image_wavelengths = None
        self.image_fwhms = None
        self.image_path = None
        self.image_interleave = None
        self.tabular_df = None
        self.tabular_wl_nm = None
        self.tabular_wl_cols = None
        self.tabular_file_path = None
        self.predicted_image = None
        self.colormap = "viridis"
        self.apply_ui = None
        self.analysis_plots = {}            # name -> matplotlib Figure
        self._spectra_seed = 42

    def load_bundle_dict(self, data: dict):
        """Wrap a desktop-format model_data dict as the active predict bundle."""
        from .predict import ModelBundle
        self.bundle = ModelBundle(data)
        self.save_state = data
        self.trained_model = data.get('model')

    # ------------------------------------------------------------------ menu
    def _build_menu(self):
        mb = self._inner.menuBar()

        m_tools = mb.addMenu("&Tools")
        m_tools.addAction("Install Python dependencies…", self.install_dependencies)
        m_tools.addSeparator()
        m_tools.addAction("Data Converter…", self.open_data_converter)

        m_view = mb.addMenu("&View")
        m_theme = m_view.addMenu("Theme")
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        for name in theme_qt.list_palettes():
            act = QAction(name, self, checkable=True)
            act.setChecked(name == self.theme_name)
            act.triggered.connect(lambda _c, n=name: self._set_theme(n))
            self._theme_group.addAction(act)
            m_theme.addAction(act)

        m_help = mb.addMenu("&Help")
        m_help.addAction("Help Assistant…", self.open_help)
        m_help.addAction("What's New…", self.open_whats_new)
        m_help.addSeparator()
        m_help.addAction("About PARACUDA-NG…", self.open_about)

    def _set_theme(self, name):
        self.theme_name = name
        theme_qt.save_theme_name(name)
        self._palette = theme_qt.apply_theme(self._inner, name)
        # Let sub-widgets that draw with the palette (flow chart, plots) refresh.
        if hasattr(self, "wizard") and hasattr(self.wizard, "on_theme_changed"):
            self.wizard.on_theme_changed(self._palette)
        if hasattr(self, "flow"):
            self.refresh_flow()

    # ------------------------------------------------------------------ body
    def _build_body(self):
        central = QWidget()
        self._inner.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        left = self._build_left_panel()
        right = self._build_right_panel()
        left.setMinimumWidth(430)
        right.setMinimumWidth(360)
        splitter.addWidget(left)
        splitter.addWidget(right)
        # Both panels keep a stable share; neither may collapse, and content in the
        # right tabs (e.g. the reflectance-options row) can't shove the divider.
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([620, 720])
        self._splitter = splitter

    def _build_left_panel(self):
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(2, 2, 2, 2)

        # Title + clock header
        self._title = QLabel("PARACUDA-NG")
        self._title.setObjectName("Title")
        self._title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(self._title)
        self._clock_label = QLabel("")
        self._clock_label.setObjectName("Muted")
        self._clock_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        v.addWidget(self._clock_label)

        # Wizard notebook (one scrollable page per step)
        self.wizard_nb = QTabWidget()
        self.wizard = WizardSteps(self)   # builds & owns the step pages
        for title, page in zip(WIZARD_TITLES, self.wizard.pages):
            self.wizard_nb.addTab(self._scroll_wrap(page), title)
        self.wizard_nb.currentChanged.connect(self._on_step_changed)
        v.addWidget(self.wizard_nb, 3)

        # Back / Next navigation
        nav = QHBoxLayout()
        self._back_btn = QPushButton("◀ Back")
        self._back_btn.setProperty("variant", "ghost")
        self._back_btn.clicked.connect(lambda: self._step(-1))
        self._next_btn = QPushButton("Next ▶")
        self._next_btn.setProperty("variant", "ghost")
        self._next_btn.clicked.connect(lambda: self._step(1))
        nav.addWidget(self._back_btn)
        nav.addStretch(1)
        nav.addWidget(self._next_btn)
        v.addLayout(nav)

        # Model Development Flow - live, embedded pipeline diagram.
        self._flow_holder = QWidget()
        self._flow_holder.setObjectName("Card")
        fh = QVBoxLayout(self._flow_holder)
        fh.setContentsMargins(4, 4, 4, 4)
        flow_bar = QHBoxLayout()
        flow_lbl = QLabel("Model Development Flow")
        flow_lbl.setObjectName("StepHead")
        flow_bar.addWidget(flow_lbl)
        flow_bar.addStretch(1)
        b_ref = QPushButton("🔄 Refresh")
        b_ref.setProperty("variant", "ghost")
        b_ref.clicked.connect(self.refresh_flow)
        b_big = QPushButton("🔍 Enlarge")
        b_big.setProperty("variant", "ghost")
        b_big.clicked.connect(self.enlarge_flow)
        b_save = QPushButton("💾 Save")
        b_save.setProperty("variant", "ghost")
        b_save.clicked.connect(self.save_flow)
        for b in (b_ref, b_big, b_save):
            flow_bar.addWidget(b)
        fh.addLayout(flow_bar)
        self.flow = FlowChart(self)
        self.flow_view = FigureView(toolbar=False)
        self.flow_view.setMinimumHeight(120)
        fh.addWidget(self.flow_view, 1)
        v.addWidget(self._flow_holder, 1)

        # Debounced live refresh + signal wiring.
        self._flow_timer = QTimer(self)
        self._flow_timer.setSingleShot(True)
        self._flow_timer.setInterval(300)
        self._flow_timer.timeout.connect(self._do_refresh_flow)
        self._wire_flow_signals()

        self._on_step_changed(0)
        self.refresh_flow()
        return panel

    def _build_right_panel(self):
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(2, 2, 2, 2)

        self.display_nb = QTabWidget()
        v.addWidget(self.display_nb, 1)

        # Tab 1: Data View
        self.data_view = QPlainTextEdit()
        self.data_view.setObjectName("DataView")
        self.data_view.setReadOnly(True)
        self.data_view.setPlainText(self._WELCOME)
        self.display_nb.addTab(self.data_view, "📊 Data View")

        # Tab 2: Status & Log
        self.status_view = QPlainTextEdit()
        self.status_view.setObjectName("Console")
        self.status_view.setReadOnly(True)
        self.status_view.setPlainText("System ready. Waiting for input...")
        # "&&" renders a literal ampersand (a lone "&" is a Qt mnemonic marker).
        self.display_nb.addTab(self.status_view, "📝 Status && Log")

        # Tab 3: Visualization
        self.viz_tab = QWidget()
        vv = QVBoxLayout(self.viz_tab)

        # Plot selector row
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("Select Model/Image:"))
        self.viz_combo = QComboBox()
        self.viz_combo.setMinimumWidth(320)
        self.viz_combo.currentTextChanged.connect(self.show_plot)
        sel_row.addWidget(self.viz_combo, 1)
        vv.addLayout(sel_row)

        # Reflectance-spectra view options (visible only for that plot)
        self.spectra_opts = QWidget()
        so = QHBoxLayout(self.spectra_opts)
        so.setContentsMargins(0, 0, 0, 0)
        so.addWidget(QLabel("Spectra to show:"))
        self.spectra_count = QLineEdit("10")
        self.spectra_count.setFixedWidth(48)
        so.addWidget(self.spectra_count)
        self.spectra_mode_random = QRadioButton("Random (all samples)")
        self.spectra_mode_random.setChecked(True)
        self.spectra_mode_range = QRadioButton("Within sample range")
        self._spectra_mode_group = QButtonGroup(self)
        self._spectra_mode_group.addButton(self.spectra_mode_random)
        self._spectra_mode_group.addButton(self.spectra_mode_range)
        so.addWidget(self.spectra_mode_random)
        so.addWidget(self.spectra_mode_range)
        so.addWidget(QLabel("From:"))
        self.spectra_from = QLineEdit("1")
        self.spectra_from.setFixedWidth(48)
        self.spectra_from.setEnabled(False)
        so.addWidget(self.spectra_from)
        so.addWidget(QLabel("To:"))
        self.spectra_to = QLineEdit("")
        self.spectra_to.setFixedWidth(48)
        self.spectra_to.setEnabled(False)
        so.addWidget(self.spectra_to)
        self._spectra_range_hint = QLabel("")
        self._spectra_range_hint.setObjectName("Hint")
        so.addWidget(self._spectra_range_hint)
        so.addStretch(1)
        self.btn_update_spectra = QPushButton("Update Plot")
        self.btn_update_spectra.setProperty("variant", "ghost")
        so.addWidget(self.btn_update_spectra)
        # House the (wide) options row in a horizontal scroller so it never forces
        # the right panel's minimum width up and shoves the splitter divider.
        self._spectra_opts_host = QScrollArea()
        self._spectra_opts_host.setWidgetResizable(True)
        self._spectra_opts_host.setWidget(self.spectra_opts)
        self._spectra_opts_host.setFixedHeight(48)
        self._spectra_opts_host.setMinimumWidth(60)
        self._spectra_opts_host.setFrameShape(QScrollArea.Shape.NoFrame)
        self._spectra_opts_host.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._spectra_opts_host.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        vv.addWidget(self._spectra_opts_host)
        self._spectra_opts_host.hide()

        def _sync_range_state():
            on = self.spectra_mode_range.isChecked()
            self.spectra_from.setEnabled(on)
            self.spectra_to.setEnabled(on)
        self.spectra_mode_random.toggled.connect(lambda _c: _sync_range_state())
        self.btn_update_spectra.clicked.connect(self._on_update_spectra)

        # Figure display
        self.figure_view = FigureView(toolbar=True)
        vv.addWidget(self.figure_view, 1)
        self.display_nb.addTab(self.viz_tab, "📈 Visualization")

        # Progress bar (bottom)
        row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        row.addWidget(self.progress, 1)
        v.addLayout(row)
        return panel

    # -------------------------------------------------------------- helpers
    def _scroll_wrap(self, widget):
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(widget)
        sa.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        return sa

    # ------------------------------------------------------------ flow chart
    def _wire_flow_signals(self):
        """Connect the config widgets so the flow diagram tracks the wizard live."""
        wiz = self.wizard
        # stage id -> widgets whose change marks that stage "engaged"
        mapping = {
            "3a": [wiz.combo_domain, wiz.ed_min_wave, wiz.ed_max_wave],
            "3b": [wiz.ed_exclude],
            "4": [wiz.combo_resample, wiz.combo_method, wiz.combo_sensor,
                  wiz.ed_spacing, wiz.combo_binning, wiz.ed_bin_size],
            "5": [wiz.combo_preprocess, wiz.chk_find_best, wiz.combo_missing],
            "6": [wiz.combo_model, wiz.radio_batch, wiz.chk_auto_select,
                  wiz.chk_tune, wiz.ed_tune_trials],
            "7": [wiz.ed_test_size, wiz.combo_cv, wiz.combo_cores],
        }
        for stage, widgets in mapping.items():
            for w in widgets:
                self._connect_change(w, stage)

    def _connect_change(self, widget, stage):
        def slot(*_):
            self.flow.touched.add(stage)
            self.refresh_flow()
        for sig_name in ("currentTextChanged", "textChanged", "toggled"):
            sig = getattr(widget, sig_name, None)
            if sig is not None:
                with contextlib.suppress(Exception):
                    sig.connect(slot)
                    break

    def refresh_flow(self):
        if hasattr(self, "_flow_timer"):
            self._flow_timer.start()

    def _do_refresh_flow(self):
        try:
            w = max(self.flow_view.width(), 360)
            fig = self.flow.build_figure(compact=True,
                                         figsize=(w / 96.0, 1.7), dpi=96)
            self.flow_view.set_figure(fig)
        except Exception as e:  # noqa: BLE001
            self.append_status(f"Flow chart error: {e}")

    def enlarge_flow(self):
        from qgis.PyQt.QtWidgets import (QDialog, QVBoxLayout as _V,
                                         QPushButton as _B, QScrollArea)
        dlg = QDialog(self)
        dlg.setWindowTitle("Model Development Flow")
        dlg.resize(620, 900)
        lay = _V(dlg)
        # Natural figure size (figsize=None) keeps text proportional; a scroll
        # area handles a tall diagram instead of squashing it.
        fig = self.flow.build_figure(dpi=110)
        w, h = fig.get_size_inches()
        view = FigureView(toolbar=True, fill=False)
        view.set_figure(fig)
        if view.canvas is not None:
            view.canvas.setMinimumSize(int(w * 110), int(h * 110))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(view)
        lay.addWidget(scroll, 1)
        b = _B("💾 Save 300 DPI")
        b.clicked.connect(self.save_flow)
        lay.addWidget(b)
        dlg.exec()

    def save_flow(self):
        from qgis.PyQt.QtWidgets import QFileDialog, QMessageBox
        path, _ = QFileDialog.getSaveFileName(
            self, "Save process-flow chart (300 DPI)", "paracuda_model_flow.png",
            "PNG image (*.png);;PDF document (*.pdf);;SVG vector (*.svg)")
        if not path:
            return
        try:
            fig = self.flow.build_figure(dpi=300)
            fig.savefig(path, dpi=300, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            self.append_status(f"Saved process-flow chart: {path}")
            QMessageBox.information(self, "Saved",
                                    f"Process-flow chart saved at 300 DPI:\n"
                                    f"{os.path.basename(path)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save Error", str(e))

    def _on_step_changed(self, idx):
        self._back_btn.setEnabled(idx > 0)
        self._next_btn.setEnabled(idx < self.wizard_nb.count() - 1)
        if hasattr(self, "flow"):
            self.refresh_flow()

    def _step(self, delta):
        idx = self.wizard_nb.currentIndex()
        nxt = min(max(idx + delta, 0), self.wizard_nb.count() - 1)
        self.wizard_nb.setCurrentIndex(nxt)

    def _tick_clock(self):
        now = datetime.now().strftime("%d-%b-%Y %H:%M:%S")
        self._clock_label.setText(f"{now} | {socket.gethostname()}")

    # -------------------------------------------------------- public helpers
    def append_status(self, message: str):
        self.status_view.appendPlainText(message.rstrip("\n"))

    def set_data_view(self, text: str):
        self.data_view.setPlainText(text)

    def show_status_tab(self):
        self.display_nb.setCurrentWidget(self.status_view)

    def set_progress(self, value: int, message: str = ""):
        self.progress.setValue(int(value))
        if message:
            self.progress.setFormat(f"{message}  %p%")
        else:
            self.progress.setFormat("%p%")

    def store_plot(self, name: str, fig, show: bool = True):
        """Cache a matplotlib figure and list it in the Visualization selector."""
        self.analysis_plots[name] = fig
        self.viz_combo.blockSignals(True)
        if self.viz_combo.findText(name) < 0:
            self.viz_combo.addItem(name)
        self.viz_combo.blockSignals(False)
        if show:
            self.display_nb.setCurrentWidget(self.viz_tab)
            self.viz_combo.setCurrentText(name)
            self.show_plot(name)
        elif self.figure_view.canvas is None:
            # First stored figure while signals were blocked during addItem -
            # render it so the Visualization tab isn't blank until re-selected.
            self.viz_combo.setCurrentText(name)
            self.show_plot(name)

    def show_plot(self, name: str):
        fig = self.analysis_plots.get(name)
        self.figure_view.set_figure(fig)
        # The spectra options row is only meaningful for the reflectance plot.
        self._spectra_opts_host.setVisible(name == "Reflectance Spectra")

    def clear_plots(self):
        self.analysis_plots.clear()
        self.viz_combo.blockSignals(True)
        self.viz_combo.clear()
        self.viz_combo.blockSignals(False)
        self.figure_view.clear()

    _WELCOME = (
        "Welcome to PARACUDA-NG!\n\n"
        "To get started:\n"
        "1. Load an Excel file (Data step → Load Excel)\n"
        "2. Select properties\n"
        "3. Configure model settings\n"
        "4. Run analysis\n\n"
        "Loaded data will be displayed here."
    )

    def reset_all(self):
        """Clear every piece of loaded data / model / plot / view state, returning
        the panel to a fresh just-opened condition (widget objects are preserved)."""
        # --- data / configuration state ---
        self.ds = None
        self.selected_properties = []
        self.selected_models = []
        self.custom_fwhm_table = None
        self.srf_table = None
        self.exclude_ranges = []
        # --- model state ---
        self.trained_model = None
        self.compositional_model = None
        self.save_state = None
        self.bundle = None
        self.model_basename = None
        # --- image / tabular prediction state ---
        self.image_data = None
        self.image_meta = None
        self.image_wavelengths = None
        self.image_fwhms = None
        self.image_path = None
        self.image_interleave = None
        self.tabular_df = None
        self.tabular_wl_nm = None
        self.tabular_wl_cols = None
        self.tabular_file_path = None
        self.predicted_image = None
        self.colormap = "viridis"
        self._spectra_seed = 42
        # --- plots / views ---
        self.clear_plots()
        self._spectra_opts_host.hide()
        self.data_view.setPlainText(self._WELCOME)
        self.status_view.setPlainText("System ready. Waiting for input...")
        self.set_progress(0, "")
        self.display_nb.setCurrentWidget(self.data_view)
        # --- flow chart ---
        if hasattr(self, "flow"):
            self.flow.touched = set()
            self.refresh_flow()

    # -- reflectance spectra "Update Plot" (desktop refresh_reflectance_plot) --
    def _on_update_spectra(self):
        if self.ds is None or not self.ds.wavelengths:
            self.append_status("Load a dataset with spectral columns first.")
            return
        import numpy as np
        from . import controller
        self._spectra_seed = int(np.random.SeedSequence().generate_state(1)[0])
        n_samples, row_pool, note = self._spectra_selection()
        fig, n_rows = controller.build_reflectance_figure(
            self.ds, n_samples=n_samples, row_pool=row_pool,
            seed=self._spectra_seed, note=note)
        self._spectra_range_hint.setText(f"(1–{n_rows} available)")
        if not self.spectra_to.text():
            self.spectra_to.setText(str(n_rows))
        if fig is not None:
            self.store_plot("Reflectance Spectra", fig)

    def _spectra_selection(self):
        """Resolve the spectra controls to (n_samples, row_pool, note)."""
        import numpy as np
        n_rows = len(self.ds.df) if self.ds is not None and self.ds.df is not None else 1

        def _int(text, default):
            try:
                return int(float(text))
            except (TypeError, ValueError):
                return default

        n_samples = max(1, min(_int(self.spectra_count.text(), 10), n_rows))
        if not self.spectra_mode_range.isChecked():
            return n_samples, None, f"{n_samples} random of {n_rows} samples"
        lo = min(max(_int(self.spectra_from.text(), 1), 1), n_rows)
        hi = min(max(_int(self.spectra_to.text(), n_rows), 1), n_rows)
        if lo > hi:
            lo, hi = hi, lo
        pool = np.arange(lo - 1, hi)
        n_samples = min(n_samples, pool.size)
        return n_samples, pool, f"{n_samples} of samples {lo}-{hi}"

    # -------------------------------------------------------- dependencies
    def check_dependencies(self, prompt: bool = True) -> bool:
        """Return True if the CORE ML packages are importable.  When *prompt* and
        any are missing, offer to install them."""
        from . import dependencies
        miss = dependencies.missing_core()
        if not miss:
            return True
        if prompt:
            names = ", ".join(p for _i, p, _d in miss)
            from qgis.PyQt.QtWidgets import QMessageBox
            resp = QMessageBox.question(
                self, "Install dependencies",
                "PARACUDA-NG needs these Python packages that QGIS doesn't ship:\n\n"
                f"  {names}\n\n"
                "Install them now into QGIS's Python (pip --user)?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if resp == QMessageBox.StandardButton.Yes:
                self.install_dependencies()
        return False

    def install_dependencies(self):
        """Install any missing CORE + OPTIONAL packages, streaming pip to the log."""
        from . import dependencies
        miss = dependencies.missing_all()
        if not miss:
            self.append_status("All PARACUDA-NG dependencies are already installed ✓")
            return
        self.show_status_tab()
        self.append_status("Installing missing Python dependencies… this may take "
                           "a few minutes.")
        self._dep_worker = dependencies.InstallWorker(
            dependencies.pip_names(miss), parent=self)
        self._dep_worker.logged.connect(self.append_status)
        self._dep_worker.finished_ok.connect(
            lambda ok: self.append_status(
                "✔ Restart QGIS if any package was upgraded." if ok
                else "✖ Some dependencies failed to install - see the log above."))
        self._dep_worker.start()

    # --------------------------------------------------------- menu dialogs
    def open_help(self):
        from .help_dialog import HelpDialog
        HelpDialog(self).exec()

    def open_about(self):
        from .help_dialog import AboutDialog
        AboutDialog(self).exec()

    def open_whats_new(self):
        from .help_dialog import WhatsNewDialog
        WhatsNewDialog(self).exec()

    def open_randomize(self):
        from qgis.PyQt.QtWidgets import QMessageBox
        if self.ds is None:
            QMessageBox.warning(self, "Warning", "Please load a dataset first.")
            return
        from .tools_dialogs import RandomizeDialog
        RandomizeDialog(self).exec()

    def open_harmonize(self):
        from .tools_dialogs import HarmonizeDialog
        HarmonizeDialog(self).exec()

    def open_data_converter(self):
        from qgis.PyQt.QtWidgets import QMessageBox
        try:
            from .data_converter_qt import DataConverterDialog
        except Exception:
            QMessageBox.information(
                self, "Data Converter",
                "The Qt Data Converter is not available in this build yet.")
            return
        # Pass the active palette so the converter's banner, status bar and
        # badges follow the user's Theme choice, as the desktop converter does.
        DataConverterDialog(self, palette=getattr(self, '_palette', None)).exec()

    def _noop(self, *args):
        self.append_status("(not yet implemented in this build)")
