"""
wizard.py
=========
The seven wizard step pages - the Qt re-implementation of the control groups in
``gui/layout_mixin.create_gui`` plus the data handlers from
``gui/data_io_mixin`` / ``gui/layout_mixin``.

Phase 2 fully implements steps ① Data, ② Configuration and ③ Preprocess and
wires them to the vendored backend via :mod:`controller`.  Steps ④-⑦ are
scaffolded and filled in over Phases 3-4.
"""
from __future__ import annotations

import contextlib
import copy
import multiprocessing

from qgis.PyQt.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QLabel,
    QGroupBox, QPushButton, QComboBox, QLineEdit, QCheckBox, QRadioButton,
    QButtonGroup, QFrame, QFileDialog, QMessageBox,
)

from ..preprocessing.data_processing import (
    SENSOR_OPTIONS, RESAMPLE_METHODS, MISSING_DATA_METHODS,
    TARGET_OUTLIER_METHODS,
    noisy_edge_ranges, water_absorption_ranges, merge_exclude_ranges,
    format_exclude_ranges,
    parse_exclude_ranges, load_fwhm_csv, load_srf_csv,
)
from . import controller
from .dialogs import PropertySelectionDialog, MultiSelectDialog
from .model_config import MODEL_PARAMS, MODEL_NAMES
from ..models.model_training import default_pls_components
from .worker import load_dataframe_async

_FWHM_METHODS = {"Gaussian SRF", "Empirical SRF", "Band Averaging"}
# Sourced from the shared backend so the Qt panel, the desktop tool and the
# PyPI package always offer exactly the same preprocessing methods.
from ..preprocessing.data_processing import PREPROCESS_METHODS  # noqa: E402
# Uncertainty-analysis catalogue (pure-Python constants; the heavy numerics are
# imported by the engine on the worker thread).
from ..validation.uncertainty import (  # noqa: E402
    DEFAULT_SETTINGS as UNC_DEFAULTS, METHODS as UNC_METHODS,
    METHOD_ORDER as UNC_METHOD_ORDER, SHORT_NAMES as UNC_SHORT,
    CONFIDENCE_LEVELS as UNC_LEVELS, normalize_settings as unc_normalize_settings,
    METHOD_HELP as UNC_METHOD_HELP, UNCERTAINTY_HELP as UNC_HELP_TEXT,
)


def _hsep():
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setFrameShadow(QFrame.Shadow.Sunken)
    return line


def _hint(text):
    lbl = QLabel(text)
    lbl.setObjectName("Hint")
    lbl.setWordWrap(True)
    return lbl


class WizardSteps:
    """Owns the seven step page widgets (``self.pages``)."""

    def __init__(self, panel):
        self.panel = panel
        self.worker = None
        self.pages = [
            self._build_data(),
            self._build_configuration(),
            self._build_preprocess(),
            self._build_model(),
            self._build_validate(),
            self._build_execution(),
            self._build_apply(),
        ]
        # Initialise dependent widget states.
        self._sync_resampling()
        self.on_preprocess_change()
        self._sync_target_outlier()
        self.on_model_change()
        self.on_cv_change()
        self.on_mode_change()
        self._sync_uncertainty()
        self._set_data_dependent_enabled(False)

    # ================================================================= step 1
    def _build_data(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)

        # Data group
        box = QGroupBox("Data")
        bv = QVBoxLayout(box)
        row = QHBoxLayout()
        self.btn_load = QPushButton("📁 Load Excel")
        self.btn_load.setProperty("variant", "primary")
        self.btn_load.clicked.connect(self.load_excel)
        self.btn_check = QPushButton("📊 Check Data")
        self.btn_check.clicked.connect(self.check_data)
        row.addWidget(self.btn_load)
        row.addWidget(self.btn_check)
        bv.addLayout(row)
        # Distribution inspection, available as soon as data is loaded: a badly
        # skewed or near-constant property cannot be modelled well whatever is
        # chosen downstream, so it is worth seeing before configuring anything.
        self.btn_distribution = QPushButton("📈 Show Data Distribution")
        self.btn_distribution.setEnabled(False)
        self.btn_distribution.clicked.connect(self.show_data_distribution)
        bv.addWidget(self.btn_distribution)
        self.chk_export_stats = QCheckBox("Export Statistics")
        bv.addWidget(self.chk_export_stats)
        v.addWidget(box)

        # Property selection group
        pbox = QGroupBox("Property Selection")
        pv = QVBoxLayout(pbox)
        self.btn_select_props = QPushButton("Select Properties")
        self.btn_select_props.clicked.connect(self.select_properties)
        pv.addWidget(self.btn_select_props)
        self.lbl_selected = QLabel("No properties selected")
        self.lbl_selected.setObjectName("Muted")
        self.lbl_selected.setWordWrap(True)
        pv.addWidget(self.lbl_selected)

        comp_row = QHBoxLayout()
        comp_row.addWidget(QLabel("Compositional (log-ratio):"))
        self.combo_comp = QComboBox()
        self.combo_comp.addItems(["None", "CLR", "ALR", "ILR"])
        comp_row.addWidget(self.combo_comp)
        comp_row.addStretch(1)
        pv.addLayout(comp_row)
        pv.addWidget(_hint(
            "Use for parts that sum to 100% (sand/silt/clay). Select the parts "
            "above, then Run - predictions will sum to 100%."))
        v.addWidget(pbox)
        v.addStretch(1)
        return page

    # ================================================================= step 2
    def _build_configuration(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)
        box = QGroupBox("Spectral Configuration")
        bv = QVBoxLayout(box)

        # ① Spectral domain
        head1 = QLabel("① Spectral domain")
        head1.setObjectName("StepHead")
        bv.addWidget(head1)
        drow = QHBoxLayout()
        drow.addWidget(QLabel("Domain:"))
        self.combo_domain = QComboBox()
        self.combo_domain.addItems([
            "VSWIR (350–2500 nm)", "VSWIR+LWIR (350–14000 nm)",
            "LWIR (7500–14000 nm)"])
        self.combo_domain.currentTextChanged.connect(self.on_domain_change)
        drow.addWidget(self.combo_domain, 1)
        bv.addLayout(drow)
        urow = QHBoxLayout()
        urow.addWidget(QLabel("Wavelength unit:"))
        self.lbl_unit = QLabel("nm")
        self.lbl_unit.setObjectName("StepHead")
        urow.addWidget(self.lbl_unit)
        urow.addStretch(1)
        bv.addLayout(urow)
        self.lbl_lwir = _hint("ⓘ LWIR measures emissivity, not reflectance.")
        self.lbl_lwir.hide()
        bv.addWidget(self.lbl_lwir)

        # ② Wavelength range
        head2 = QLabel("② Wavelength range")
        head2.setObjectName("StepHead")
        bv.addWidget(head2)
        wrow = QHBoxLayout()
        self.lbl_min = QLabel("Min Wave (nm):")
        self.ed_min_wave = QLineEdit()
        self.ed_min_wave.setFixedWidth(90)
        self.lbl_max = QLabel("Max Wave (nm):")
        self.ed_max_wave = QLineEdit()
        self.ed_max_wave.setFixedWidth(90)
        wrow.addWidget(self.lbl_min)
        wrow.addWidget(self.ed_min_wave)
        wrow.addWidget(self.lbl_max)
        wrow.addWidget(self.ed_max_wave)
        wrow.addStretch(1)
        bv.addLayout(wrow)

        # ②b Exclude ranges
        head2b = QLabel("②b Exclude ranges (optional)")
        head2b.setObjectName("StepHead")
        bv.addWidget(head2b)
        erow = QHBoxLayout()
        erow.addWidget(QLabel("Omit (nm):"))
        self.ed_exclude = QLineEdit()
        erow.addWidget(self.ed_exclude, 1)
        bv.addLayout(erow)
        ebtn = QHBoxLayout()
        b_h2o = QPushButton("+ H₂O bands")
        b_h2o.setProperty("variant", "ghost")
        b_h2o.clicked.connect(self._append_water_bands)
        b_edge = QPushButton("+ Noisy edges")
        b_edge.setProperty("variant", "ghost")
        b_edge.clicked.connect(self._append_noisy_edges)
        b_clear = QPushButton("Clear")
        b_clear.setProperty("variant", "ghost")
        b_clear.clicked.connect(lambda: self.ed_exclude.setText(""))
        ebtn.addWidget(b_h2o)
        ebtn.addWidget(b_edge)
        ebtn.addWidget(b_clear)
        ebtn.addStretch(1)
        bv.addLayout(ebtn)
        # Says what the presets will actually insert for the selected domain -
        # the noisy-edge numbers are sensor-specific, so they change with it.
        self.lbl_exclude_hint = _hint(
            "e.g. 1350-1450, 1800-1960  (comma-separated lo-hi pairs)")
        bv.addWidget(self.lbl_exclude_hint)
        self._refresh_exclude_hint()

        # ③ Resampling
        head3 = QLabel("③ Resampling")
        head3.setObjectName("StepHead")
        bv.addWidget(head3)
        rrow = QHBoxLayout()
        rrow.addWidget(QLabel("Resample bands:"))
        self.combo_resample = QComboBox()
        self.combo_resample.addItems(["No", "Yes"])
        self.combo_resample.currentTextChanged.connect(self._sync_resampling)
        rrow.addWidget(self.combo_resample)
        self.lbl_binning_status = QLabel("")
        self.lbl_binning_status.setObjectName("StepHead")
        rrow.addWidget(self.lbl_binning_status)
        rrow.addStretch(1)
        bv.addLayout(rrow)

        # Resampling options (revealed on Yes)
        self.frame_resample = QWidget()
        rv = QGridLayout(self.frame_resample)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.addWidget(QLabel("Target sensor:"), 0, 0)
        self.combo_sensor = QComboBox()
        self.combo_sensor.addItems(SENSOR_OPTIONS)
        self.combo_sensor.currentTextChanged.connect(self._sync_resampling)
        rv.addWidget(self.combo_sensor, 0, 1)
        self.lbl_sensor_hint = _hint("")
        rv.addWidget(self.lbl_sensor_hint, 0, 2)

        rv.addWidget(QLabel("Method:"), 1, 0)
        self.combo_method = QComboBox()
        self.combo_method.addItems(RESAMPLE_METHODS)
        self.combo_method.currentTextChanged.connect(self._sync_resampling)
        rv.addWidget(self.combo_method, 1, 1, 1, 2)

        # FWHM / SRF upload block
        self.frame_fwhm = QWidget()
        fwv = QVBoxLayout(self.frame_fwhm)
        fwv.setContentsMargins(0, 0, 0, 0)
        f1 = QHBoxLayout()
        self.btn_fwhm = QPushButton("📄 Load FWHM CSV")
        self.btn_fwhm.setProperty("variant", "ghost")
        self.btn_fwhm.clicked.connect(self.load_fwhm)
        self.lbl_fwhm_status = _hint("using spacing as FWHM")
        f1.addWidget(self.btn_fwhm)
        f1.addWidget(self.lbl_fwhm_status)
        f1.addStretch(1)
        fwv.addLayout(f1)
        self.row_srf = QWidget()
        f2 = QHBoxLayout(self.row_srf)
        f2.setContentsMargins(0, 0, 0, 0)
        self.btn_srf = QPushButton("📄 Load SRF CSV")
        self.btn_srf.setProperty("variant", "ghost")
        self.btn_srf.clicked.connect(self.load_srf)
        self.lbl_srf_status = _hint("no curve → Gaussian fallback")
        f2.addWidget(self.btn_srf)
        f2.addWidget(self.lbl_srf_status)
        f2.addStretch(1)
        fwv.addWidget(self.row_srf)
        rv.addWidget(self.frame_fwhm, 2, 0, 1, 3)

        rv.addWidget(QLabel("Spacing (nm):"), 3, 0)
        self.ed_spacing = QLineEdit("10")
        self.ed_spacing.setFixedWidth(70)
        self.ed_spacing.textChanged.connect(self._sync_resampling)
        rv.addWidget(self.ed_spacing, 3, 1)
        rv.addWidget(_hint("(Custom grid only)"), 3, 2)

        rv.addWidget(QLabel("Binning:"), 4, 0)
        brow = QWidget()
        bh = QHBoxLayout(brow)
        bh.setContentsMargins(0, 0, 0, 0)
        self.combo_binning = QComboBox()
        self.combo_binning.addItems(["No", "Yes"])
        self.combo_binning.currentTextChanged.connect(self._sync_resampling)
        bh.addWidget(self.combo_binning)
        bh.addWidget(QLabel("Bin size:"))
        self.ed_bin_size = QLineEdit("30")
        self.ed_bin_size.setFixedWidth(60)
        self.ed_bin_size.textChanged.connect(self._sync_resampling)
        bh.addWidget(self.ed_bin_size)
        self.lbl_bin_hint = _hint("")
        bh.addWidget(self.lbl_bin_hint)
        bh.addStretch(1)
        rv.addWidget(brow, 4, 1, 1, 2)

        bv.addWidget(self.frame_resample)
        v.addWidget(box)
        v.addStretch(1)
        return page

    # ================================================================= step 3
    def _build_preprocess(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)
        box = QGroupBox("Preprocessing")
        bv = QVBoxLayout(box)

        bv.addWidget(QLabel("Method:"))
        self.combo_preprocess = QComboBox()
        self.combo_preprocess.addItems(PREPROCESS_METHODS)
        self.combo_preprocess.currentTextChanged.connect(self.on_preprocess_change)
        bv.addWidget(self.combo_preprocess)

        # Dynamic per-method params
        self.frame_pp_params = QWidget()
        self._pp_layout = QFormLayout(self.frame_pp_params)
        self._pp_layout.setContentsMargins(0, 4, 0, 4)
        bv.addWidget(self.frame_pp_params)

        self.chk_find_best = QCheckBox("Find Best Preprocessing")
        self.chk_find_best.setEnabled(False)
        self.chk_find_best.toggled.connect(self._sync_find_best)
        bv.addWidget(self.chk_find_best)

        bv.addWidget(QLabel("Missing data:"))
        self.combo_missing = QComboBox()
        self.combo_missing.addItems(MISSING_DATA_METHODS)
        bv.addWidget(self.combo_missing)

        bv.addWidget(_hsep())
        self.chk_target_outlier = QCheckBox("Target Variable Outlier Removal")
        self.chk_target_outlier.toggled.connect(self._sync_target_outlier)
        bv.addWidget(self.chk_target_outlier)
        torow = QHBoxLayout()
        torow.addWidget(QLabel("Method:"))
        self.combo_to_method = QComboBox()
        self.combo_to_method.addItems(TARGET_OUTLIER_METHODS)
        torow.addWidget(self.combo_to_method)
        torow.addWidget(QLabel("Threshold:"))
        self.ed_to_threshold = QLineEdit("2.5")
        self.ed_to_threshold.setFixedWidth(60)
        torow.addWidget(self.ed_to_threshold)
        torow.addStretch(1)
        bv.addLayout(torow)
        bv.addWidget(_hint(
            "Removes samples whose selected property value is an outlier "
            "(z-score: std-devs from mean; IQR: Tukey-fence multiplier)."))

        v.addWidget(box)
        v.addStretch(1)
        return page

    # ================================================================= step 4
    def _build_model(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)
        box = QGroupBox("Model Selection")
        bv = QVBoxLayout(box)

        bv.addWidget(QLabel("Mode:"))
        mrow = QHBoxLayout()
        self.radio_single = QRadioButton("Single")
        self.radio_single.setChecked(True)
        self.radio_batch = QRadioButton("Batch")
        self._mode_group = QButtonGroup(self.panel)
        self._mode_group.addButton(self.radio_single)
        self._mode_group.addButton(self.radio_batch)
        self.radio_single.toggled.connect(lambda _c: self.on_mode_change())
        mrow.addWidget(self.radio_single)
        mrow.addWidget(self.radio_batch)
        mrow.addStretch(1)
        bv.addLayout(mrow)

        # Batch-only controls
        self.chk_auto_select = QCheckBox("Auto-Select Best")
        bv.addWidget(self.chk_auto_select)
        self.btn_select_models = QPushButton("Select Algorithms")
        self.btn_select_models.clicked.connect(self.select_algorithms)
        bv.addWidget(self.btn_select_models)
        self.lbl_selected_models = QLabel("No algorithms selected")
        self.lbl_selected_models.setObjectName("Muted")
        self.lbl_selected_models.setWordWrap(True)
        bv.addWidget(self.lbl_selected_models)

        bv.addWidget(_hsep())

        # Single-mode model chooser + dynamic params
        bv.addWidget(QLabel("Select Algorithm:"))
        self.combo_model = QComboBox()
        self.combo_model.addItems(MODEL_NAMES)
        self.combo_model.currentTextChanged.connect(self.on_model_change)
        bv.addWidget(self.combo_model)

        self.frame_model_params = QWidget()
        self._mp_layout = QGridLayout(self.frame_model_params)
        self._mp_layout.setContentsMargins(0, 4, 0, 4)
        # Real breathing room between a label and its field, and between the
        # two label/field pairs on a row.
        self._mp_layout.setHorizontalSpacing(10)
        self._mp_layout.setVerticalSpacing(6)
        bv.addWidget(self.frame_model_params)
        self._model_param_widgets = {}

        self.chk_optimize_components = QCheckBox("Optimize Components")
        bv.addWidget(self.chk_optimize_components)

        # Hyperparameter tuning - below the parameter grid on purpose: those are
        # the manual values, and tuning is what overrides them.
        bv.addWidget(_hsep())
        self.chk_tune = QCheckBox("⚙ Tune Hyperparameters (Optuna)")
        self.chk_tune.toggled.connect(self._sync_tune)
        bv.addWidget(self.chk_tune)
        trow = QHBoxLayout()
        trow.addWidget(QLabel("Trials:"))
        self.ed_tune_trials = QLineEdit("30")
        self.ed_tune_trials.setFixedWidth(56)
        trow.addWidget(self.ed_tune_trials)
        trow.addWidget(QLabel("CV folds:"))
        self.ed_tune_cv = QLineEdit("3")
        self.ed_tune_cv.setFixedWidth(56)
        trow.addWidget(self.ed_tune_cv)
        trow.addStretch(1)
        bv.addLayout(trow)

        v.addWidget(box)
        v.addStretch(1)
        return page

    # ================================================================= step 5
    def _build_validate(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)

        box = QGroupBox("Validation")
        bv = QVBoxLayout(box)
        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Test Size:"))
        self.ed_test_size = QLineEdit("0.2")
        self.ed_test_size.setFixedWidth(60)
        r1.addWidget(self.ed_test_size)
        r1.addWidget(QLabel("CV Method:"))
        self.combo_cv = QComboBox()
        self.combo_cv.addItems(["None", "K-Fold", "Leave-One-Out", "Leave-P-Out"])
        self.combo_cv.currentTextChanged.connect(self.on_cv_change)
        r1.addWidget(self.combo_cv)
        r1.addStretch(1)
        bv.addLayout(r1)
        self.frame_cv_params = QWidget()
        self._cv_layout = QHBoxLayout(self.frame_cv_params)
        self._cv_layout.setContentsMargins(0, 2, 0, 2)
        bv.addWidget(self.frame_cv_params)
        v.addWidget(box)

        v.addWidget(self._build_uncertainty_box())

        rbox = QGroupBox("Resource Allocation")
        rv = QVBoxLayout(rbox)
        rv.addWidget(QLabel("CPU Cores:"))
        self.combo_cores = QComboBox()
        self.combo_cores.addItems([str(i) for i in range(1, multiprocessing.cpu_count() + 1)])
        rv.addWidget(self.combo_cores)
        v.addWidget(rbox)
        v.addStretch(1)
        return page

    def _build_uncertainty_box(self):
        """Uncertainty Analysis group: what to estimate when the model is trained."""
        def caption(text):
            lbl = QLabel(text)
            lbl.setObjectName("Hint")
            lbl.setWordWrap(True)
            return lbl

        def section(text):
            lbl = QLabel(text)
            lbl.setStyleSheet("font-weight: bold; color: #0066cc;")
            return lbl

        ubox = QGroupBox("Uncertainty Analysis")
        uv = QVBoxLayout(ubox)
        top = QHBoxLayout()
        self.chk_unc = QCheckBox("Estimate prediction uncertainty")
        self.chk_unc.setChecked(UNC_DEFAULTS['enabled'])
        self.chk_unc.toggled.connect(self._sync_uncertainty)
        top.addWidget(self.chk_unc)
        top.addStretch(1)
        btn_help = QPushButton("ⓘ How does this work?")
        btn_help.clicked.connect(self.show_uncertainty_help)
        top.addWidget(btn_help)
        uv.addLayout(top)
        uv.addWidget(caption(
            "Gives every prediction a range that should contain the true value. When "
            "you Run, the ranges are checked on the training, cross-validation and "
            "test sets; the result is saved with the model so step 7 (Apply) can add "
            "ranges to new data and images."))

        self.unc_body = QWidget()
        bv = QVBoxLayout(self.unc_body)
        bv.setContentsMargins(0, 2, 0, 0)

        lvl = QHBoxLayout()
        lvl.addWidget(QLabel("Confidence level:"))
        self.combo_unc_level = QComboBox()
        self.combo_unc_level.addItems(UNC_LEVELS)
        self.combo_unc_level.setCurrentText(f"{UNC_DEFAULTS['level']:.2f}")
        lvl.addWidget(self.combo_unc_level)
        lvl.addStretch(1)
        bv.addLayout(lvl)
        bv.addWidget(caption("0.95 = the true value is inside its range 95 times in 100."))

        bv.addWidget(section("Interval methods (choose one or more)"))
        self.chk_unc_methods = {}
        for key in UNC_METHOD_ORDER:
            row = QHBoxLayout()
            cb = QCheckBox(UNC_METHODS[key])
            cb.setChecked(key in UNC_DEFAULTS['methods'])
            cb.toggled.connect(self._sync_uncertainty)
            self.chk_unc_methods[key] = cb
            row.addWidget(cb)
            row.addStretch(1)
            if key == 'bootstrap':
                row.addWidget(QLabel("Bootstrap refits:"))
                self.ed_unc_nboot = QLineEdit(str(UNC_DEFAULTS['n_boot']))
                self.ed_unc_nboot.setFixedWidth(56)
                row.addWidget(self.ed_unc_nboot)
            bv.addLayout(row)
            cap = caption(UNC_METHOD_HELP[key][0])
            cap.setContentsMargins(22, 0, 0, 2)
            bv.addWidget(cap)

        bv.addWidget(section("Known error sources (optional)"))
        g = QGridLayout()
        g.setColumnStretch(2, 1)
        g.addWidget(QLabel("Lab (reference) error σ:"), 0, 0)
        self.ed_unc_sigma_ref = QLineEdit("")
        self.ed_unc_sigma_ref.setPlaceholderText("blank = unknown")
        self.ed_unc_sigma_ref.setFixedWidth(110)
        g.addWidget(self.ed_unc_sigma_ref, 0, 1)
        g.addWidget(QLabel("Instrument noise σ:"), 1, 0)
        self.combo_unc_sigma_x = QComboBox()
        self.combo_unc_sigma_x.setEditable(True)
        self.combo_unc_sigma_x.addItems(["Auto", "0"])
        self.combo_unc_sigma_x.setFixedWidth(110)
        g.addWidget(self.combo_unc_sigma_x, 1, 1)
        g.addWidget(QLabel("Noise draws:"), 2, 0)
        self.ed_unc_mc = QLineEdit(str(UNC_DEFAULTS['mc_draws']))
        self.ed_unc_mc.setFixedWidth(110)
        g.addWidget(self.ed_unc_mc, 2, 1)
        bv.addLayout(g)
        bv.addWidget(caption("Lab error is in the property's units. Instrument noise is in "
                             "reflectance units and used by Faber-Kowalski; 'Auto' "
                             "estimates it from dense hyperspectral data."))
        bv.addWidget(caption("Output: 'Unc_…' sheets in the results workbook, extra pages "
                             "in the PDF report and figures in the Visualization tab."))
        uv.addWidget(self.unc_body)
        return ubox

    def _sync_uncertainty(self, *_):
        on = self.chk_unc.isChecked()
        self.unc_body.setEnabled(on)
        self.ed_unc_nboot.setEnabled(on and self.chk_unc_methods['bootstrap'].isChecked())
        fk = on and self.chk_unc_methods['fk'].isChecked()
        self.combo_unc_sigma_x.setEnabled(fk)
        self.ed_unc_mc.setEnabled(fk)
        if hasattr(self.panel, "flow"):
            with contextlib.suppress(Exception):
                self.panel.refresh_flow()

    def show_uncertainty_help(self):
        """Plain-language explanation of the uncertainty analysis."""
        from qgis.PyQt.QtWidgets import QDialog, QPlainTextEdit
        dlg = QDialog(self.panel)
        dlg.setWindowTitle("Uncertainty Analysis - how it works")
        dlg.resize(760, 640)
        lay = QVBoxLayout(dlg)
        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        body = UNC_HELP_TEXT + "\nTHE FIVE METHODS\n"
        for key in UNC_METHOD_ORDER:
            body += f"\n{UNC_METHODS[key]}\n  {UNC_METHOD_HELP[key][1]}\n"
        txt.setPlainText(body)
        lay.addWidget(txt)
        close = QPushButton("Close")
        close.clicked.connect(dlg.accept)
        lay.addWidget(close)
        dlg.exec()

    def uncertainty_settings(self):
        """Validated settings dict for ``validation.uncertainty`` (training)."""
        raw = {
            'enabled': self.chk_unc.isChecked(),
            'methods': [k for k, cb in self.chk_unc_methods.items() if cb.isChecked()],
            'level': self.combo_unc_level.currentText(),
            'n_boot': self.ed_unc_nboot.text(),
            'sigma_ref': self.ed_unc_sigma_ref.text(),
            'sigma_x': self.combo_unc_sigma_x.currentText(),
            'mc_draws': self.ed_unc_mc.text(),
        }
        return unc_normalize_settings(raw)

    def uncertainty_flow_text(self):
        if not self.chk_unc.isChecked():
            return "Uncertainty: off"
        keys = [k for k, cb in self.chk_unc_methods.items() if cb.isChecked()]
        return ("Uncertainty: " + ", ".join(UNC_SHORT[k] for k in keys)) if keys \
            else "Uncertainty: no method"

    def _reset_uncertainty(self):
        self.chk_unc.setChecked(UNC_DEFAULTS['enabled'])
        for k, cb in self.chk_unc_methods.items():
            cb.setChecked(k in UNC_DEFAULTS['methods'])
        self.combo_unc_level.setCurrentText(f"{UNC_DEFAULTS['level']:.2f}")
        self.ed_unc_nboot.setText(str(UNC_DEFAULTS['n_boot']))
        self.ed_unc_sigma_ref.clear()
        self.combo_unc_sigma_x.setCurrentText("Auto")
        self.ed_unc_mc.setText(str(UNC_DEFAULTS['mc_draws']))
        self._sync_uncertainty()

    # ================================================================= step 6
    def _build_execution(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)

        box = QGroupBox("Analysis")
        bv = QVBoxLayout(box)
        row = QHBoxLayout()
        self.btn_run = QPushButton("▶ Run")
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.clicked.connect(self.run_analysis)
        self.btn_batch = QPushButton("⚡ Batch")
        self.btn_batch.clicked.connect(self.run_batch)
        self.btn_batch.setEnabled(False)
        self.btn_reset = QPushButton("🔄 Reset")
        self.btn_reset.clicked.connect(self.reset)
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_batch)
        row.addWidget(self.btn_reset)
        bv.addLayout(row)
        v.addWidget(box)

        tbox = QGroupBox("Data Tools")
        tv = QHBoxLayout(tbox)
        b_rand = QPushButton("🎲 Check Spectral Integrity")
        b_rand.setToolTip("Label-permutation test + spectral-mixing integrity check")
        b_rand.clicked.connect(self.panel.open_randomize)
        b_harm = QPushButton("🔬 Spectral Harmonization")
        b_harm.setToolTip("Cross-sensor spectral transfer function (compute + apply)")
        b_harm.clicked.connect(self.panel.open_harmonize)
        tv.addWidget(b_rand)
        tv.addWidget(b_harm)
        v.addWidget(tbox)
        v.addStretch(1)
        return page

    # ================================================================= step 7
    def _build_apply(self):
        from .apply_ui import ApplyUI
        self.panel.apply_ui = ApplyUI(self.panel)
        return self.panel.apply_ui.build()

    # ------------------------------------------------------------- placeholder
    @staticmethod
    def _placeholder(title, note):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)
        box = QGroupBox(title)
        bv = QVBoxLayout(box)
        lbl = QLabel(note)
        lbl.setObjectName("Muted")
        lbl.setWordWrap(True)
        bv.addWidget(lbl)
        v.addWidget(box)
        v.addStretch(1)
        return page

    # =================================================== data-step handlers
    def load_excel(self):
        panel = self.panel
        path, _ = QFileDialog.getOpenFileName(
            panel, "Load spectral data",
            filter="Data files (*.xlsx *.xls *.csv);;All files (*.*)")
        if not path:
            return

        # Read off the UI thread behind a progress dialog: a large spectral
        # workbook takes tens of seconds, and reading it inline froze the whole
        # QGIS panel for the duration.
        def on_fail(msg):
            QMessageBox.critical(panel, "Error", f"Failed to load file: {msg}")
            panel.append_status(f"Error loading file: {msg}")

        def on_ok(df):
            try:
                ds = controller.parse_dataset(df, path)
            except Exception as e:  # noqa: BLE001
                on_fail(str(e))
                return
            self._apply_loaded_dataset(ds, path)

        self._loader = load_dataframe_async(
            panel, path, on_ok, reader=controller.read_dataframe, on_fail=on_fail)

    def _params_table(self):
        """This panel's copy of MODEL_PARAMS (data-dependent defaults live here)."""
        tbl = getattr(self, '_model_params', None)
        if tbl is None:
            tbl = self._model_params = copy.deepcopy(MODEL_PARAMS)
        return tbl

    def _apply_loaded_dataset(self, ds, path):
        """Wire a freshly parsed dataset into the panel (runs on the UI thread)."""
        panel = self.panel
        panel.ds = ds
        panel.selected_properties = []
        # Default PLS-R component count: the table default capped at the band
        # count (shared rule - the desktop tool does the same on load).
        n_comp = str(default_pls_components(len(ds.wavelengths)))
        self._params_table()["PLS-R"]["params"]["n_components"]["default"] = n_comp
        w = getattr(self, '_model_param_widgets', {}).get("n_components")
        if w is not None and w[1] != "combobox":
            w[0].setText(n_comp)
        panel.clear_plots()

        panel.append_status(f"Loaded file: {ds.input_filename}")
        panel.append_status(
            f"Found {len(ds.wavelengths)} wavelengths and "
            f"{len(ds.soil_properties)} properties")
        panel.append_status(controller.format_missing_data_line(ds.missing_summary))
        panel.append_status("=" * 50)
        panel.set_data_view(controller.data_view_text(ds))

        # Reflect detected unit / domain into the Configuration step.
        self.lbl_unit.setText(ds.wavelength_unit)
        self.lbl_min.setText(f"Min Wave ({ds.wavelength_unit}):")
        self.lbl_max.setText(f"Max Wave ({ds.wavelength_unit}):")
        label = controller.DOMAIN_LABELS.get(ds.spectral_domain,
                                             "VSWIR (350–2500 nm)")
        self.combo_domain.blockSignals(True)
        self.combo_domain.setCurrentText(label)
        self.combo_domain.blockSignals(False)
        self.on_domain_change()  # sets min/max + LWIR note from the data

        self._set_data_dependent_enabled(True)
        self.lbl_selected.setText("No properties selected")
        panel.refresh_flow()

        # Reflectance preview.
        n_samples, row_pool, note = panel._spectra_selection()
        fig, n_rows = controller.build_reflectance_figure(
            ds, n_samples=n_samples, row_pool=row_pool,
            seed=panel._spectra_seed, note=note)
        if fig is not None:
            panel._spectra_range_hint.setText(f"(1–{n_rows} available)")
            panel.spectra_to.setText(str(n_rows))
            panel.store_plot("Reflectance Spectra", fig, show=False)

    def check_data(self):
        panel = self.panel
        if panel.ds is None:
            QMessageBox.warning(panel, "Warning", "Please load a data file first")
            return
        QMessageBox.information(panel, "Data Info",
                                controller.check_info_text(panel.ds))
        if self.chk_export_stats.isChecked():
            panel.append_status(controller.statistics_text(panel.ds))
            panel.show_status_tab()

    def select_properties(self):
        panel = self.panel
        if panel.ds is None:
            QMessageBox.warning(panel, "Warning", "Please load a data file first")
            return
        dlg = PropertySelectionDialog(panel.ds.soil_properties,
                                      preselected=panel.selected_properties,
                                      parent=panel)
        if dlg.exec():
            sel = dlg.selected()
            if not sel:
                return
            panel.selected_properties = sel
            self.lbl_selected.setText("Selected: " + ", ".join(sel))
            panel.append_status(f"Selected properties: {', '.join(sel)}")
            panel.append_status("=" * 50)
            self.chk_find_best.setEnabled(True)
            panel.refresh_flow()

    # ============================================ configuration-step handlers
    def current_domain(self):
        """The spectral domain currently chosen in ①, as a plain key."""
        sel = self.combo_domain.currentText()
        if "VSWIR+LWIR" in sel:
            return "VSWIR+LWIR"
        if "LWIR" in sel:
            return "LWIR"
        return "VSWIR"

    def on_domain_change(self):
        panel = self.panel
        domain = self.current_domain()
        if domain == "VSWIR+LWIR":
            dmin, dmax = 350.0, 14000.0
        elif domain == "LWIR":
            dmin, dmax = 7500.0, 14000.0
        else:
            dmin, dmax = 350.0, 2500.0
        if panel.ds is not None and panel.ds.wavelengths:
            in_domain = [w for w in (float(x) for x in panel.ds.wavelengths)
                         if dmin <= w <= dmax]
            if in_domain:
                self.ed_min_wave.setText(f"{min(in_domain):g}")
                self.ed_max_wave.setText(f"{max(in_domain):g}")
            else:
                self.ed_min_wave.setText("")
                self.ed_max_wave.setText("")
        else:
            self.ed_min_wave.setText("")
            self.ed_max_wave.setText("")
        self.lbl_lwir.setVisible(domain in ("LWIR", "VSWIR+LWIR"))
        # The noisy-edge / water-band presets are domain-specific.
        self._refresh_exclude_hint()

    def _append_exclude(self, ranges):
        """Merge a preset into the Omit field instead of appending to it.

        Appending let a second press stack a literal duplicate
        ("1350-1450, 1800-1960, 1350-1450, ...").  Merging fuses overlapping
        ranges, so the field always shows the minimal set in effect and
        pressing a preset twice is a no-op.
        """
        merged = merge_exclude_ranges(self.ed_exclude.text(), ranges)
        self.ed_exclude.setText(format_exclude_ranges(merged))

    def _append_water_bands(self):
        """Insert the atmospheric water-vapour bands for the selected domain."""
        ranges = water_absorption_ranges(self.current_domain())
        if not ranges:
            QMessageBox.information(
                self.panel, "No water bands in this domain",
                "Atmospheric water-vapour absorption (1350-1450 and "
                "1800-1960 nm) lies in the VSWIR.\n\nThe current domain is "
                "LWIR only, so there is nothing for this preset to exclude.")
            return
        self._append_exclude(ranges)

    def _append_noisy_edges(self):
        """Insert the noisy detector edges for the selected spectral domain.

        The edges belong to the instrument, not to the software: a VSWIR
        spectroradiometer rolls off at 350-400 / 2450-2500 nm, an LWIR
        instrument at the MCT limits instead.
        """
        self._append_exclude(noisy_edge_ranges(self.current_domain()))

    def _refresh_exclude_hint(self):
        """Show which ranges the two preset buttons will insert right now."""
        if not hasattr(self, "lbl_exclude_hint"):
            return
        domain = self.current_domain()
        edges = format_exclude_ranges(noisy_edge_ranges(domain)) or "n/a"
        water = format_exclude_ranges(water_absorption_ranges(domain)) or "n/a"
        self.lbl_exclude_hint.setText(
            f"{domain} presets - H₂O: {water}   noisy edges: {edges}")

    def load_fwhm(self):
        panel = self.panel
        path, _ = QFileDialog.getOpenFileName(
            panel, "Load FWHM CSV (columns: centre_nm, fwhm_nm)",
            filter="CSV files (*.csv);;All files (*.*)")
        if not path:
            return
        try:
            panel.custom_fwhm_table = load_fwhm_csv(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(panel, "FWHM CSV Error", str(e))
            return
        n = len(panel.custom_fwhm_table[0])
        panel.append_status(f"Loaded custom FWHM: {n} bands")
        self._sync_resampling()

    def load_srf(self):
        panel = self.panel
        path, _ = QFileDialog.getOpenFileName(
            panel, "Load SRF CSV (columns: center, wavelength, response)",
            filter="CSV files (*.csv);;All files (*.*)")
        if not path:
            return
        try:
            panel.srf_table = load_srf_csv(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(panel, "SRF CSV Error", str(e))
            return
        n = len(panel.srf_table)
        panel.append_status(f"Loaded empirical SRF: {n} band curves")
        self.lbl_srf_status.setText(f"SRF: {n} curves loaded")

    def _sync_resampling(self, *_):
        panel = self.panel
        on = self.combo_resample.currentText() == "Yes"
        sensor = self.combo_sensor.currentText()
        method = self.combo_method.currentText()
        needs_fwhm = method in _FWHM_METHODS
        self.frame_resample.setVisible(on)

        use_spacing = on and sensor == "Custom"
        self.ed_spacing.setEnabled(use_spacing)
        if sensor == "Custom":
            self.lbl_sensor_hint.setText(f"uniform {self.ed_spacing.text()} nm grid")
        else:
            self.lbl_sensor_hint.setText(f"{sensor} band centres")

        show_fwhm = on and sensor == "Custom" and needs_fwhm
        self.frame_fwhm.setVisible(show_fwhm)
        self.row_srf.setVisible(method == "Empirical SRF")

        if panel.custom_fwhm_table is not None:
            n = len(panel.custom_fwhm_table[0])
            self.lbl_fwhm_status.setText(f"FWHM: {n} custom bands loaded")
        else:
            self.lbl_fwhm_status.setText("using spacing as FWHM")

        binning_on = self.combo_binning.currentText() == "Yes"
        self.ed_bin_size.setEnabled(binning_on)
        self.lbl_bin_hint.setText(
            f"keep 1 of every {self.ed_bin_size.text()} bands" if binning_on else "")
        self.lbl_binning_status.setText(
            f"⤵ Binning ON (1/{self.ed_bin_size.text()})" if binning_on else "")

    # ============================================ preprocess-step handlers
    def on_preprocess_change(self, *_):
        # Clear the dynamic params form.
        while self._pp_layout.rowCount():
            self._pp_layout.removeRow(0)
        method = self.combo_preprocess.currentText()
        if method == "Smoothing":
            self.ed_smooth_window = QLineEdit("11")
            self.ed_smooth_poly = QLineEdit("2")
            self._pp_layout.addRow("Window Length:", self.ed_smooth_window)
            self._pp_layout.addRow("Poly Order:", self.ed_smooth_poly)
        elif method == "Spectral Outlier Removal":
            self.combo_outlier_method = QComboBox()
            self.combo_outlier_method.addItems(["zscore", "iqr"])
            self.ed_outlier_threshold = QLineEdit("3.0")
            self._pp_layout.addRow("Method:", self.combo_outlier_method)
            self._pp_layout.addRow("Threshold:", self.ed_outlier_threshold)
        elif method == "Baseline Correction":
            self.combo_baseline_method = QComboBox()
            self.combo_baseline_method.addItems(["linear", "polynomial"])
            self.ed_baseline_degree = QLineEdit("3")
            self._pp_layout.addRow("Method:", self.combo_baseline_method)
            self._pp_layout.addRow("Degree (poly):", self.ed_baseline_degree)

    def _sync_find_best(self, *_):
        # Disable the method dropdown while the search chooses it automatically.
        self.combo_preprocess.setEnabled(not self.chk_find_best.isChecked())

    def _sync_target_outlier(self, *_):
        on = self.chk_target_outlier.isChecked()
        self.combo_to_method.setEnabled(on)
        self.ed_to_threshold.setEnabled(on)

    def _current_preprocess_kwargs(self):
        m = self.combo_preprocess.currentText()
        k = {}
        with contextlib.suppress((ValueError, AttributeError)):
            if m == "Smoothing":
                k['window_length'] = int(self.ed_smooth_window.text())
                k['polyorder'] = int(self.ed_smooth_poly.text())
            elif m == "Spectral Outlier Removal":
                k['outlier_method'] = self.combo_outlier_method.currentText()
                k['threshold'] = float(self.ed_outlier_threshold.text())
            elif m == "Baseline Correction":
                k['baseline_method'] = self.combo_baseline_method.currentText()
                k['degree'] = int(self.ed_baseline_degree.text())
        return k

    # ============================================ model-step handlers
    def on_model_change(self, *_):
        # Clear the params grid.
        while self._mp_layout.count():
            item = self._mp_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._model_param_widgets = {}
        model = self.combo_model.currentText()
        params = self._params_table().get(model, {}).get("params", {})
        row = col = 0
        for pname, pinfo in params.items():
            lbl = QLabel(pinfo.get("label", pname))
            if pinfo.get("help"):
                lbl.setToolTip(pinfo["help"])
            self._mp_layout.addWidget(lbl, row, col * 2)
            if pinfo["type"] == "combobox":
                w = QComboBox()
                w.addItems([str(x) for x in pinfo.get("values", [])])
                w.setCurrentText(str(pinfo.get("default", "")))
            else:
                w = QLineEdit(str(pinfo.get("default", "")))
                # A minimum rather than a fixed width, so the two pairs share
                # the panel evenly instead of leaving a ragged gap on the right.
                w.setMinimumWidth(80)
            if pinfo.get("help"):
                w.setToolTip(pinfo["help"])
            self._mp_layout.addWidget(w, row, col * 2 + 1)
            self._model_param_widgets[pname] = (w, pinfo["type"])
            col += 1
            if col >= 2:
                col = 0
                row += 1
        # Labels stay at their natural width; the fields take the slack.
        for c in range(2):
            self._mp_layout.setColumnStretch(c * 2, 0)
            self._mp_layout.setColumnStretch(c * 2 + 1, 1)
        # Optimize Components only meaningful for PLS-R.
        self._sync_optimize_components()

    def _sync_optimize_components(self):
        """Enable 'Optimize Components' only when PLS-R is the effective model -
        the single-mode dropdown selection, or one of the batch-mode algorithms."""
        if self.radio_batch.isChecked():
            has_pls = "PLS-R" in (self.panel.selected_models or [])
        else:
            has_pls = self.combo_model.currentText() == "PLS-R"
        self.chk_optimize_components.setVisible(has_pls)
        self.chk_optimize_components.setEnabled(has_pls)
        if not has_pls:
            self.chk_optimize_components.setChecked(False)

    def read_model_param_values(self):
        out = {}
        for pname, (w, wtype) in self._model_param_widgets.items():
            out[pname] = w.currentText() if wtype == "combobox" else w.text()
        return out

    def on_mode_change(self, *_):
        batch = self.radio_batch.isChecked()
        self.chk_auto_select.setEnabled(batch)
        self.btn_select_models.setEnabled(batch)
        self.combo_model.setEnabled(not batch)
        self.frame_model_params.setEnabled(not batch)
        if hasattr(self, "btn_run"):
            self.btn_run.setEnabled(not batch)
            self.btn_batch.setEnabled(batch)
        if not batch:
            self.chk_auto_select.setChecked(False)
        self._sync_optimize_components()

    def select_algorithms(self):
        dlg = MultiSelectDialog(
            MODEL_NAMES, preselected=self.panel.selected_models, parent=self.panel,
            title="Select Models", header="Select one or more models to run:")
        if dlg.exec():
            sel = dlg.selected()
            if sel:
                self.panel.selected_models = sel
                self.lbl_selected_models.setText("Selected: " + ", ".join(sel))
                self.panel.append_status(f"Selected models: {', '.join(sel)}")
                self._sync_optimize_components()

    def _sync_tune(self, *_):
        on = self.chk_tune.isChecked()
        self.ed_tune_trials.setEnabled(on)
        self.ed_tune_cv.setEnabled(on)

    # ============================================ validate-step handlers
    def on_cv_change(self, *_):
        while self._cv_layout.count():
            item = self._cv_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        strat = self.combo_cv.currentText()
        if strat == "K-Fold":
            self._cv_layout.addWidget(QLabel("K (folds):"))
            self.ed_k_folds = QLineEdit("5")
            self.ed_k_folds.setFixedWidth(56)
            self._cv_layout.addWidget(self.ed_k_folds)
            self._cv_layout.addWidget(QLabel("Shuffle:"))
            self.combo_shuffle = QComboBox()
            self.combo_shuffle.addItems(["True", "False"])
            self._cv_layout.addWidget(self.combo_shuffle)
        elif strat == "Leave-P-Out":
            self._cv_layout.addWidget(QLabel("P (samples):"))
            self.ed_p_out = QLineEdit("2")
            self.ed_p_out.setFixedWidth(56)
            self._cv_layout.addWidget(self.ed_p_out)
        elif strat == "Leave-One-Out":
            self._cv_layout.addWidget(QLabel("(No parameters required)"))
        self._cv_layout.addStretch(1)

    def _cv_params(self):
        strat = self.combo_cv.currentText()
        if strat == "K-Fold":
            return {'k_folds': int(self.ed_k_folds.text()),
                    'shuffle': self.combo_shuffle.currentText().lower() == 'true'}
        if strat == "Leave-P-Out":
            return {'p_out': int(self.ed_p_out.text())}
        return {}

    # ============================================ execution-step handlers
    def _validate_ready(self):
        panel = self.panel
        if not panel.check_dependencies(prompt=True):
            return False
        if panel.ds is None:
            QMessageBox.warning(panel, "Warning", "Please load a data file first")
            return False
        if not panel.selected_properties:
            QMessageBox.warning(panel, "Warning", "Please select a property first")
            return False
        try:
            ts = float(self.ed_test_size.text())
            if not 0 < ts < 1:
                raise ValueError
        except ValueError:
            QMessageBox.critical(panel, "Error", "Test size must be between 0 and 1")
            return False
        return True

    def _build_context(self):
        from .engine import RunContext
        panel = self.panel
        ds = panel.ds
        ctx = RunContext()
        ctx.df = ds.df
        ctx.wavelengths = ds.wavelengths
        ctx.input_filename = ds.input_filename
        ctx.selected_properties = list(panel.selected_properties)
        ctx.selected_property = panel.selected_properties[0] if panel.selected_properties else None
        ctx.custom_fwhm_table = panel.custom_fwhm_table
        ctx.srf_table = panel.srf_table
        ctx.reflectance_fig = panel.analysis_plots.get("Reflectance Spectra")

        ctx.test_size = float(self.ed_test_size.text())
        ctx.n_cores = int(self.combo_cores.currentText())
        ctx.min_wave = self.ed_min_wave.text()
        ctx.max_wave = self.ed_max_wave.text()
        ctx.resampling = self.combo_resample.currentText()
        ctx.spacing = self.ed_spacing.text()
        ctx.sensor = self.combo_sensor.currentText()
        ctx.resample_method_raw = self.combo_method.currentText()
        ctx.exclude_ranges = parse_exclude_ranges(self.ed_exclude.text())
        ctx.apply_binning = self.combo_binning.currentText() == "Yes"
        try:
            ctx.bin_size = max(1, int(float(self.ed_bin_size.text())))
        except ValueError:
            ctx.bin_size = 30

        ctx.preprocess = self.combo_preprocess.currentText()
        ctx.preprocess_kwargs = self._current_preprocess_kwargs()
        ctx.missing_data = self.combo_missing.currentText()
        ctx.target_outlier_on = self.chk_target_outlier.isChecked()
        ctx.target_outlier_method = self.combo_to_method.currentText()
        try:
            ctx.target_outlier_threshold = float(self.ed_to_threshold.text())
        except ValueError:
            ctx.target_outlier_threshold = 2.5

        ctx.optimize_components = self.chk_optimize_components.isChecked()
        ctx.tune = self.chk_tune.isChecked()
        try:
            ctx.tune_trials = int(float(self.ed_tune_trials.text()))
            ctx.tune_cv = int(float(self.ed_tune_cv.text()))
        except ValueError:
            ctx.tune_trials, ctx.tune_cv = 30, 3

        ctx.cv_strategy = self.combo_cv.currentText()
        ctx.cv_params = self._cv_params()
        ctx.uncertainty = self.uncertainty_settings()
        ctx.export_stats = self.chk_export_stats.isChecked()

        ctx.model_type = self.combo_model.currentText()
        ctx.model_param_values = self.read_model_param_values()
        ctx.model_params_config = self._params_table()
        ctx.batch_mode = self.radio_batch.isChecked()
        ctx.selected_models = list(panel.selected_models)
        ctx.auto_select_best = self.chk_auto_select.isChecked()
        ctx.find_best = self.chk_find_best.isChecked()
        ctx.comp_transform = self.combo_comp.currentText()
        return ctx

    def run_analysis(self):
        if not self._validate_ready():
            return
        panel = self.panel
        # Compositional (log-ratio) modelling takes priority when a transform is
        # chosen with 2+ parts selected.
        if self.combo_comp.currentText() != "None" and len(panel.selected_properties) >= 2:
            ctx = self._build_context()
            safe = "-".join(p.replace(' ', '') for p in panel.selected_properties)[:40]
            default = (f"{ctx.input_filename}_composition_"
                       f"{ctx.comp_transform}_{safe}.xlsx")
            path, _ = QFileDialog.getSaveFileName(
                panel, "Save compositional results", default, "Excel files (*.xlsx)")
            if not path:
                return
            self._start_worker(ctx, "compositional", path)
            return
        # Multiple properties (or batch mode) route through the batch engine.
        if self.radio_batch.isChecked() or len(panel.selected_properties) > 1:
            self.run_batch()
            return
        ctx = self._build_context()
        default = f"{ctx.input_filename}_{ctx.selected_property}_{ctx.model_type}.xlsx"
        path, _ = QFileDialog.getSaveFileName(
            panel, "Save results", default, "Excel files (*.xlsx)")
        if not path:
            return
        self._start_worker(ctx, "single", path)

    def run_batch(self):
        if not self._validate_ready():
            return
        panel = self.panel
        if self.radio_batch.isChecked() and not panel.selected_models:
            QMessageBox.warning(panel, "Warning",
                                "Please select algorithms for batch processing")
            return
        ctx = self._build_context()
        folder = QFileDialog.getExistingDirectory(panel, "Select folder to save results")
        if not folder:
            return
        self._start_worker(ctx, "batch", folder)

    def _start_worker(self, ctx, mode, output):
        from .worker import AnalysisWorker
        panel = self.panel
        panel.show_status_tab()
        panel.append_status(f"\n▶ Starting {mode} analysis…")
        self.btn_run.setEnabled(False)
        self.btn_batch.setEnabled(False)
        self.worker = AnalysisWorker(ctx, mode, output, parent=panel)
        self.worker.progressed.connect(panel.set_progress)
        self.worker.logged.connect(panel.append_status)
        self.worker.plotted.connect(lambda name, fig: panel.store_plot(name, fig))
        self.worker.finished_ok.connect(self._on_worker_done)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _on_worker_done(self, save_state):
        panel = self.panel
        panel.save_state = save_state
        if save_state is not None:
            panel.trained_model = save_state.get('model')
            panel.load_bundle_dict(save_state)   # make it predict-ready
            panel.append_status("✔ Analysis complete. Model is ready to save (Apply step).")
            if hasattr(panel, "apply_ui") and panel.apply_ui is not None:
                panel.apply_ui.on_model_available()
        else:
            panel.append_status("✔ Analysis complete.")
        panel.refresh_flow()
        self.on_mode_change()   # restore Run/Batch button states

    def _on_worker_failed(self, msg):
        panel = self.panel
        panel.append_status(f"✖ Analysis failed: {msg}")
        QMessageBox.critical(panel, "Analysis failed", msg.splitlines()[0])
        self.on_mode_change()

    def reset(self):
        """Return the whole tool to its first-launch state - every control back to
        its default, all loaded data / model / plot / view state cleared (mirrors
        the desktop ``reset_gui``)."""
        panel = self.panel

        # ── Step ① Data ────────────────────────────────────────────────
        self.chk_export_stats.setChecked(False)
        self.combo_comp.setCurrentText("None")

        # ── Step ② Spectral configuration ──────────────────────────────
        self.combo_domain.setCurrentIndex(0)          # VSWIR
        self.ed_min_wave.clear()
        self.ed_max_wave.clear()
        self.ed_exclude.clear()
        self.combo_resample.setCurrentText("No")
        self.combo_sensor.setCurrentText("Custom")
        self.combo_method.setCurrentText("Linear Interpolation")
        self.ed_spacing.setText("10")
        self.combo_binning.setCurrentText("No")
        self.ed_bin_size.setText("30")

        # ── Step ③ Preprocessing ───────────────────────────────────────
        self.combo_preprocess.setCurrentText("No Preprocessing")
        self.chk_find_best.setChecked(False)
        self.combo_missing.setCurrentIndex(0)
        self.chk_target_outlier.setChecked(False)
        self.combo_to_method.setCurrentIndex(0)
        self.ed_to_threshold.setText("2.5")

        # ── Step ④ Model selection ─────────────────────────────────────
        self.radio_single.setChecked(True)
        self.chk_auto_select.setChecked(False)
        self.combo_model.setCurrentText("PLS-R")
        self.chk_tune.setChecked(False)
        self.ed_tune_trials.setText("30")
        self.ed_tune_cv.setText("3")
        self.chk_optimize_components.setChecked(False)

        # ── Step ⑤ Validation / resources ──────────────────────────────
        self.ed_test_size.setText("0.2")
        self.combo_cv.setCurrentText("None")
        self.combo_cores.setCurrentText("1")
        self._reset_uncertainty()

        # ── Selection labels ───────────────────────────────────────────
        self.lbl_selected.setText("No properties selected")
        self.lbl_selected_models.setText("No algorithms selected")

        # ── Step ⑦ Apply (tabular / image) ─────────────────────────────
        au = panel.apply_ui
        if au is not None:
            au.chk_tabular.setChecked(False)
            au.chk_export_tab.setChecked(False)
            au.chk_image.setChecked(False)
            au.chk_add_to_qgis.setChecked(True)
            au.chk_mask_bg.setChecked(True)
            au.chk_export_cube.setChecked(False)
            au.combo_cmap.setCurrentText("viridis")
            au._last_out_path = None
            au.reset_uncertainty()

        # ── Reflectance-spectra view controls ──────────────────────────
        panel.spectra_count.setText("10")
        panel.spectra_mode_random.setChecked(True)
        panel.spectra_from.setText("1")
        panel.spectra_to.setText("")
        panel._spectra_range_hint.setText("")

        # ── Re-sync dependent widget states via the normal handlers ────
        self.on_domain_change()
        self._sync_resampling()
        self.on_preprocess_change()
        self._sync_find_best()
        self._sync_target_outlier()
        self.on_mode_change()
        self.on_model_change()
        self.on_cv_change()
        if au is not None:
            au.on_model_available()

        # ── Clear ALL loaded data / model / plot / view state ──────────
        # (also resets the status & data views and fades the flow chart)
        panel.reset_all()
        panel.append_status("Reset complete.")

    # ---------------------------------------------------------------- helpers
    def _set_data_dependent_enabled(self, enabled):
        for w in (self.btn_check, self.btn_select_props, self.btn_distribution):
            w.setEnabled(enabled)

    def show_data_distribution(self):
        """Open the Data Distribution viewer for the loaded dataset."""
        panel = self.panel
        if panel.ds is None:
            QMessageBox.warning(panel, "Warning", "Please load a data file first")
            return
        from .distribution_dialog import show_distribution

        ds = panel.ds
        wl_cols = [str(w) for w in (ds.wavelengths or [])]
        # Prefer what the user selected; otherwise offer every candidate column.
        columns = list(panel.selected_properties) if panel.selected_properties else None
        show_distribution(ds.df, columns=columns, wavelength_cols=wl_cols,
                          palette=getattr(panel, "_palette", None), parent=panel)

    def on_theme_changed(self, palette):
        # Palette-driven repaint hook (flow chart / plots handled in later phases).
        pass
