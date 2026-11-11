"""
tools_dialogs.py
================
The Tools-menu dialogs - Check Spectral Integrity and Spectral Harmonization
(transfer function) - a faithful Qt port of the desktop tool's
``gui/dialogs_mixin`` (``show_data_randomization`` + ``show_spectral_harmonization``).

They reproduce the desktop behaviour feature-for-feature: the Label Permutation
Test and the Spectral Mixing Integrity check (with the R² bar chart, the
"mixing applied" view, and the before→after label map), plus the full two-tab
Harmonization workflow (Compute Transfer Function + Apply Transfer Function),
each with the same Save actions.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np
import pandas as pd

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QFont
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox, QTabWidget,
    QWidget, QLabel, QComboBox, QLineEdit, QPushButton, QFileDialog,
    QMessageBox, QApplication,
)

from .mpl_canvas import FigureView
from .parallel import threaded_joblib


def _run_off_ui_thread(fn):
    """Run ``fn()`` on a worker thread while the Qt event loop keeps running,
    so QGIS stays responsive during long fits; returns ``fn()``'s value or
    re-raises its exception.  ``fn`` must not touch Qt widgets."""
    import threading
    from qgis.PyQt.QtCore import QEventLoop, QTimer
    result = {}

    def _work():
        try:
            # joblib's backend choice is thread-local: set it in this thread.
            with threaded_joblib(1):
                result['value'] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            result['error'] = exc

    worker = threading.Thread(target=_work, daemon=True)
    worker.start()
    loop = QEventLoop()
    timer = QTimer()
    timer.timeout.connect(lambda: None if worker.is_alive() else loop.quit())
    timer.start(50)
    (getattr(loop, 'exec', None) or loop.exec_)()
    timer.stop()
    worker.join()
    if 'error' in result:
        raise result['error']
    return result.get('value')


# ---------------------------------------------------------------- shared helper
def _extract_spectra(df):
    """Return (X, wavelengths) for the numeric wavelength columns of *df*."""
    wl_cols = []
    for col in df.columns:
        with contextlib.suppress((ValueError, TypeError)):
            val = float(col)
            if 0.3 <= val <= 20000:
                wl_cols.append(col)
    return df[wl_cols].values.astype(float), [float(c) for c in wl_cols]


def _is_numeric_col(col, lo, hi):
    try:
        val = float(col)
        return lo <= val <= hi
    except (ValueError, TypeError):
        return False


def _load_file(path):
    if str(path).lower().endswith('.csv'):
        return pd.read_csv(path)
    return pd.read_excel(path)


class RandomizeDialog(QDialog):
    """Label-permutation test + spectral-mixing integrity check (desktop parity)."""

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("Check Spectral Integrity - Label Permutation & Mixing Tests")
        self.resize(900, 720)
        props = (panel.ds.soil_properties if panel.ds else []) or []
        self._perm_state = {}
        self._mix_state = {}

        v = QVBoxLayout(self)
        tabs = QTabWidget()
        v.addWidget(tabs, 1)

        # ============================================================= Tab 1
        t1 = QWidget()
        l1 = QVBoxLayout(t1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Property:"))
        self.perm_prop = QComboBox()
        self.perm_prop.addItems(props)
        row.addWidget(self.perm_prop)
        row.addWidget(QLabel("Permutations:"))
        self.perm_n = QLineEdit("200")
        self.perm_n.setFixedWidth(60)
        row.addWidget(self.perm_n)
        row.addWidget(QLabel("CV folds:"))
        self.perm_cv = QLineEdit("5")
        self.perm_cv.setFixedWidth(48)
        row.addWidget(self.perm_cv)
        row.addStretch(1)
        l1.addLayout(row)

        brow = QHBoxLayout()
        b_run = QPushButton("▶ Run Permutation Test")
        b_run.setProperty("variant", "primary")
        b_run.clicked.connect(self._run_perm)
        b_save = QPushButton("💾 Save Results")
        b_save.clicked.connect(self._save_perm)
        brow.addWidget(b_run)
        brow.addWidget(b_save)
        brow.addStretch(1)
        l1.addLayout(brow)

        self.perm_result = QLabel("")
        self.perm_result.setWordWrap(True)
        l1.addWidget(self.perm_result)
        self.perm_fig = FigureView(toolbar=True)
        l1.addWidget(self.perm_fig, 1)
        tabs.addTab(t1, "Label Permutation Test")

        # ============================================================= Tab 2
        t2 = QWidget()
        l2 = QVBoxLayout(t2)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Property:"))
        self.mix_prop = QComboBox()
        self.mix_prop.addItems(props)
        row2.addWidget(self.mix_prop)
        row2.addWidget(QLabel("Mix fraction (0–1):"))
        self.mix_frac = QLineEdit("0.20")
        self.mix_frac.setFixedWidth(56)
        row2.addWidget(self.mix_frac)
        row2.addWidget(QLabel("CV folds:"))
        self.mix_cv = QLineEdit("5")
        self.mix_cv.setFixedWidth(48)
        row2.addWidget(self.mix_cv)
        row2.addStretch(1)
        l2.addLayout(row2)

        brow2 = QHBoxLayout()
        b_run2 = QPushButton("▶ Run Mixing Integrity Check")
        b_run2.setProperty("variant", "primary")
        b_run2.clicked.connect(self._run_mix)
        b_save2 = QPushButton("💾 Save Results")
        b_save2.clicked.connect(self._save_mix)
        brow2.addWidget(b_run2)
        brow2.addWidget(b_save2)
        brow2.addStretch(1)
        l2.addLayout(brow2)

        self.mix_result = QLabel("")
        self.mix_result.setWordWrap(True)
        l2.addWidget(self.mix_result)

        mix_nb = QTabWidget()
        self.mix_fig_r2 = FigureView(toolbar=True)
        self.mix_fig_spec = FigureView(toolbar=True)
        mix_nb.addTab(self.mix_fig_r2, "R² Impact")
        spec_wrap = QWidget()
        sv = QVBoxLayout(spec_wrap)
        sv.setContentsMargins(0, 0, 0, 0)
        sv.addWidget(self.mix_fig_spec, 1)
        # Before→after label mapping, laid out across columns: a single tall
        # column of a dozen rows squeezed the plot above it off the dialog.
        self.mix_map_box = QGroupBox("Label reassignment (true → assigned)")
        self._mix_map_layout = QGridLayout(self.mix_map_box)
        self._mix_map_layout.setContentsMargins(8, 4, 8, 4)
        self._mix_map_layout.setHorizontalSpacing(18)
        self._mix_map_layout.setVerticalSpacing(1)
        self._mix_map_layout.addWidget(QLabel("(runs after the check)"), 0, 0)
        sv.addWidget(self.mix_map_box)
        mix_nb.addTab(spec_wrap, "Mixing Applied (spectra)")
        l2.addWidget(mix_nb, 1)
        tabs.addTab(t2, "Spectral Mixing Integrity")

    def _fill_map_grid(self, rows, n_hidden):
        """Lay the reassignment rows out in as many columns as fit."""
        import math

        while self._mix_map_layout.count():
            item = self._mix_map_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if not rows:
            return
        ncols = 4 if len(rows) > 12 else (3 if len(rows) > 6 else 2)
        nrows = int(math.ceil(len(rows) / ncols))
        mono = QFont("Consolas")
        mono.setPointSize(8)
        for k, text in enumerate(rows):
            lbl = QLabel(text)
            lbl.setFont(mono)
            self._mix_map_layout.addWidget(lbl, k % nrows, k // nrows)
        if n_hidden:
            more = QLabel(f"… (+{n_hidden} more relabelled)")
            more.setObjectName("Muted")
            self._mix_map_layout.addWidget(more, nrows, 0, 1, ncols)

    # ------------------------------------------------------------------ data
    def _xy(self, prop):
        from ..preprocessing.data_processing import handle_missing_data
        panel = self.panel
        X = panel.ds.df[panel.ds.wavelengths].values
        y = panel.ds.df[prop].values
        method = panel.wizard.combo_missing.currentText()
        X, y, _ = handle_missing_data(X, y, method)
        return X, y

    # ------------------------------------------------------- permutation test
    def _run_perm(self):
        from ..preprocessing.data_processing import (
            randomize_label_test, permutation_n_components, permutation_p_value,
            integrity_cv)
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import cross_val_score
        from matplotlib.figure import Figure
        try:
            prop = self.perm_prop.currentText()
            n_perm = max(10, int(self.perm_n.text()))
            cv_k = max(2, int(self.perm_cv.text()))
            X, y = self._xy(prop)
            cv_k = min(cv_k, len(y))
            # Observed and permuted fits share the folds AND the component count.
            n_comp = permutation_n_components(X.shape[0], X.shape[1], cv_k)

            def _compute():
                perm = randomize_label_test(X, y, n_permutations=n_perm,
                                            n_components=n_comp, cv=cv_k)
                obs = float(np.mean(cross_val_score(
                    PLSRegression(n_components=n_comp), X, y,
                    cv=integrity_cv(len(y), cv_k), scoring='r2')))
                return perm, obs

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                perm_scores, obs_r2 = _run_off_ui_thread(_compute)
            finally:
                QApplication.restoreOverrideCursor()
            perm_scores = np.asarray(perm_scores)
            # (b + 1) / (m + 1): never 0 with a finite number of permutations.
            p_val = permutation_p_value(perm_scores, obs_r2)

            fig = Figure(figsize=(6.2, 3.2), tight_layout=True)
            ax = fig.add_subplot(111)
            ax.hist(perm_scores, bins=min(30, n_perm // 5 + 5), color='steelblue',
                    alpha=0.75, edgecolor='white', label=f'Permuted R² (n={n_perm})')
            ax.axvline(obs_r2, color='crimson', lw=2, ls='--',
                       label=f'Observed R²={obs_r2:.3f}')
            ax.axvline(float(np.mean(perm_scores)), color='orange', lw=1.5, ls=':',
                       label=f'Permuted mean={np.mean(perm_scores):.3f}')
            ax.set_xlabel("Cross-validated R²")
            ax.set_ylabel("Frequency")
            ax.set_title(f"Label Permutation Test - {prop}", fontweight='bold')
            ax.legend(fontsize=9)
            self.perm_fig.set_figure(fig)

            interp = ("✔ Model is statistically significant (p<0.05)."
                      if p_val < 0.05 else
                      "✘ Model is NOT significant (p≥0.05) - labels may be uninformative.")
            self.perm_result.setText(
                f"Observed R²={obs_r2:.4f}  |  Permuted mean={np.mean(perm_scores):.4f}  |  "
                f"p-value={p_val:.4f}  ({n_perm} permutations, {cv_k}-fold CV)\n{interp}")

            self._perm_state = {
                'prop': prop, 'obs_r2': obs_r2, 'perm_scores': perm_scores,
                'p_val': p_val, 'n_perm': n_perm, 'cv_k': cv_k, 'fig': fig,
            }
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Permutation test error", str(e))

    def _save_perm(self):
        if not self._perm_state:
            QMessageBox.warning(self, "No results", "Run the permutation test first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save permutation test results",
            f"permutation_test_{self._perm_state['prop']}.xlsx",
            "Excel files (*.xlsx)")
        if not out:
            return
        try:
            s = self._perm_state
            scores = s['perm_scores']
            df_out = pd.DataFrame({
                'Permuted_R2': scores,
                'Rank': pd.Series(scores).rank(ascending=False).astype(int)})
            summary = pd.DataFrame({
                'Metric': ['Property', 'Observed_R2', 'Permuted_Mean_R2',
                           'Permuted_Std_R2', 'p_value', 'n_permutations', 'CV_folds'],
                'Value': [s['prop'], f"{s['obs_r2']:.6f}", f"{scores.mean():.6f}",
                          f"{scores.std():.6f}", f"{s['p_val']:.6f}",
                          s['n_perm'], s['cv_k']]})
            with pd.ExcelWriter(out, engine='openpyxl') as writer:
                summary.to_excel(writer, sheet_name='Summary', index=False)
                df_out.to_excel(writer, sheet_name='Permuted_Scores', index=False)
            plot_out = out.replace('.xlsx', '_plot.png')
            s['fig'].savefig(plot_out, dpi=150, bbox_inches='tight')
            QMessageBox.information(
                self, "Saved",
                f"Results: {os.path.basename(out)}\nPlot: {os.path.basename(plot_out)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save Error", str(e))

    # ----------------------------------------------------- mixing integrity
    def _run_mix(self):
        from ..preprocessing.data_processing import mix_spectra_integrity_check
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.model_selection import cross_val_score
        from matplotlib.figure import Figure
        try:
            prop = self.mix_prop.currentText()
            frac = float(self.mix_frac.text())
            cv_k = max(2, int(self.mix_cv.text()))
            if not (0.0 < frac < 1.0):
                QMessageBox.critical(self, "Input Error",
                                     "Mix fraction must be between 0 and 1 (exclusive).")
                return
            X, y = self._xy(prop)
            X_mix, y_mix, changed_idx = mix_spectra_integrity_check(
                X, y, mix_fraction=frac)
            changed_idx = np.asarray(changed_idx)
            n_mix = int(len(changed_idx))
            if n_mix == 0:
                QMessageBox.warning(
                    self, "No change",
                    "Mixing produced no label changes (too few samples or identical "
                    "values). Try a larger fraction or dataset.")
                return

            from ..preprocessing.data_processing import (
                permutation_n_components, integrity_cv)
            cv_k = min(cv_k, len(y))
            # Valid for the smallest CV training fold.
            n_comp = permutation_n_components(X.shape[0], X.shape[1], cv_k)

            def _compute():
                folds = integrity_cv(len(y), cv_k)   # same folds on both sides
                a = float(np.mean(cross_val_score(
                    PLSRegression(n_components=n_comp), X, y,
                    cv=folds, scoring='r2')))
                b = float(np.mean(cross_val_score(
                    PLSRegression(n_components=n_comp), X_mix, y_mix,
                    cv=folds, scoring='r2')))
                return a, b

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                r2_orig, r2_mix = _run_off_ui_thread(_compute)
            finally:
                QApplication.restoreOverrideCursor()
            delta = r2_orig - r2_mix

            # R² impact bar chart
            fig2 = Figure(figsize=(6.2, 3.2), tight_layout=True)
            ax2 = fig2.add_subplot(111)
            bars = ax2.bar(['Original data', f'After {frac * 100:.0f}% mixing'],
                           [r2_orig, r2_mix], color=['steelblue', 'tomato'],
                           width=0.45, edgecolor='white', linewidth=1.2)
            for bar, val in zip(bars, [r2_orig, r2_mix]):
                ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{val:.3f}', ha='center', va='bottom', fontsize=11,
                         fontweight='bold')
            ax2.set_ylabel("Cross-validated R²")
            ax2.set_title(f"Spectral Mixing Integrity - {prop}", fontweight='bold')
            ax2.set_ylim(bottom=min(0, r2_mix - 0.15), top=max(1.0, r2_orig + 0.15))
            ax2.axhline(0, color='grey', linewidth=0.8, linestyle='--')
            self.mix_fig_r2.set_figure(fig2)

            # Mixing swaps labels, it never touches a spectrum - so drawing the
            # same curves twice (once per label set) showed nothing.  The shared
            # figure instead colours the affected spectra by their TRUE value
            # and charts where each label was moved to.
            from ..utils.integrity_plots import (create_mixing_figure,
                                               label_reassignment_rows)
            fig_spec = create_mixing_figure(
                self.panel.ds.wavelengths, X_mix, y, y_mix, changed_idx,
                prop=prop, unit=getattr(self.panel.ds, 'wavelength_unit', 'nm'),
                mix_fraction=frac, palette=getattr(self.panel, '_palette', None))
            self.mix_fig_spec.set_figure(fig_spec)

            self._fill_map_grid(*label_reassignment_rows(y, y_mix, changed_idx))

            interp = (f"✔ Label integrity confirmed - R² dropped by {delta:.4f} after mixing."
                      if delta > 0.02 else
                      f"⚠ Small R² change ({delta:.4f}) - labels may not carry strong signal.")
            self.mix_result.setText(
                f"Original R²={r2_orig:.4f}  |  Mixed R²={r2_mix:.4f}  |  Δ={delta:.4f}  |  "
                f"{n_mix} samples relabelled ({frac * 100:.0f}% requested),  {cv_k}-fold CV\n{interp}")

            self._mix_state = {
                'prop': prop, 'frac': frac, 'n_mix': n_mix, 'r2_orig': r2_orig,
                'r2_mix': r2_mix, 'delta': delta, 'cv_k': cv_k, 'fig': fig2,
                'fig_spec': fig_spec, 'X': X, 'y': y, 'X_mix': X_mix,
                'y_mix': y_mix, 'changed_idx': changed_idx,
            }
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Mixing integrity error", str(e))

    def _save_mix(self):
        if not self._mix_state:
            QMessageBox.warning(self, "No results", "Run the mixing test first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save mixing integrity results",
            f"mixing_integrity_{self._mix_state['prop']}.xlsx", "Excel files (*.xlsx)")
        if not out:
            return
        try:
            s = self._mix_state
            summary = pd.DataFrame({
                'Metric': ['Property', 'Mix_Fraction', 'N_Mixed_Samples',
                           'Original_R2 (CV)', 'Mixed_R2 (CV)', 'Delta_R2', 'CV_folds'],
                'Value': [s['prop'], s['frac'], s['n_mix'], f"{s['r2_orig']:.6f}",
                          f"{s['r2_mix']:.6f}", f"{s['delta']:.6f}", s['cv_k']]})
            wl_names = list(self.panel.ds.wavelengths)
            df_mixed = pd.DataFrame(s['X_mix'], columns=wl_names)
            df_mixed.insert(0, s['prop'], s['y_mix'])
            cidx = s['changed_idx'].astype(int)
            df_map = pd.DataFrame({
                'Sample_Index': cidx, 'True_Value': s['y'][cidx],
                'Assigned_Value': s['y_mix'][cidx]})
            with pd.ExcelWriter(out, engine='openpyxl') as writer:
                summary.to_excel(writer, sheet_name='Summary', index=False)
                df_map.to_excel(writer, sheet_name='Relabelled_Map', index=False)
                df_mixed.to_excel(writer, sheet_name='Mixed_Dataset', index=False)
            plot_out = out.replace('.xlsx', '_plot.png')
            s['fig'].savefig(plot_out, dpi=300, bbox_inches='tight')
            spec_out = out.replace('.xlsx', '_mixing_spectra.png')
            s['fig_spec'].savefig(spec_out, dpi=300, bbox_inches='tight')
            QMessageBox.information(
                self, "Saved",
                f"Results: {os.path.basename(out)}\nPlot: {os.path.basename(plot_out)}\n"
                f"Spectra: {os.path.basename(spec_out)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save Error", str(e))


class HarmonizeDialog(QDialog):
    """Cross-sensor spectral transfer functions - Compute + Apply (desktop parity)."""

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setWindowTitle("Spectral Harmonization - Transfer Function")
        self.resize(780, 700)
        self._tf_state = {}
        self._apply_state = {}
        self._src_path = None
        self._tgt_path = None
        self._tf_file = None
        self._input_file = None

        v = QVBoxLayout(self)
        nb = QTabWidget()
        v.addWidget(nb, 1)
        nb.addTab(self._build_compute_tab(), "Compute Transfer Function")
        nb.addTab(self._build_apply_tab(), "Apply Transfer Function")

    # =============================================================== Compute
    def _build_compute_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.addWidget(QLabel(
            "Build a PLS transfer function mapping a SOURCE sensor's spectra onto a "
            "TARGET sensor. Load paired files with the same samples; wavelength grids "
            "are auto-aligned by interpolation."))

        r1 = QHBoxLayout()
        self.b_src = QPushButton("📂 Browse Source…")
        self.b_src.clicked.connect(lambda: self._browse_spectra("src"))
        self.src_lbl = QLabel("Source (field instrument): no file selected")
        self.src_lbl.setObjectName("Muted")
        r1.addWidget(self.b_src)
        r1.addWidget(self.src_lbl, 1)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.b_tgt = QPushButton("📂 Browse Target…")
        self.b_tgt.clicked.connect(lambda: self._browse_spectra("tgt"))
        self.tgt_lbl = QLabel("Target (satellite / reference): no file selected")
        self.tgt_lbl.setObjectName("Muted")
        r2.addWidget(self.b_tgt)
        r2.addWidget(self.tgt_lbl, 1)
        lay.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("PLS components:"))
        self.n_comp = QLineEdit("5")
        self.n_comp.setFixedWidth(48)
        r3.addWidget(self.n_comp)
        b_run = QPushButton("▶ Compute Transfer Function")
        b_run.setProperty("variant", "primary")
        b_run.clicked.connect(self._compute)
        b_save = QPushButton("💾 Save TF (.joblib)")
        b_save.clicked.connect(self._save_tf)
        b_rep = QPushButton("📊 Save R² Report")
        b_rep.clicked.connect(self._save_r2_report)
        for b in (b_run, b_save, b_rep):
            r3.addWidget(b)
        r3.addStretch(1)
        lay.addLayout(r3)

        self.compute_status = QLabel("Load a source and a target file.")
        self.compute_status.setWordWrap(True)
        lay.addWidget(self.compute_status)
        self.compute_fig = FigureView(toolbar=True)
        lay.addWidget(self.compute_fig, 1)
        return tab

    def _browse_spectra(self, which):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Load {which} data", filter="Excel/CSV (*.xlsx *.xls *.csv)")
        if not path:
            return
        setattr(self, f"_{which}_path", path)
        lbl = self.src_lbl if which == "src" else self.tgt_lbl
        prefix = ("Source (field instrument): " if which == "src"
                  else "Target (satellite / reference): ")
        lbl.setText(prefix + os.path.basename(path))

    def _compute(self):
        from ..preprocessing.data_processing import (
            detect_wavelength_unit, safe_interpolate_spectra, spectral_transfer_function)
        from matplotlib.figure import Figure
        if not self._src_path or not self._tgt_path:
            QMessageBox.warning(self, "Warning", "Please select both source and target files.")
            return
        try:
            n_comp = max(1, int(self.n_comp.text()))
            df_src = _load_file(self._src_path)
            df_tgt = _load_file(self._tgt_path)
            X_src, wl_src = _extract_spectra(df_src)
            X_tgt, wl_tgt = _extract_spectra(df_tgt)
            _unit_s, wl_nm_s = detect_wavelength_unit(wl_src)
            _unit_t, wl_nm_t = detect_wavelength_unit(wl_tgt)

            if not np.allclose(wl_nm_s, wl_nm_t, atol=2.0):
                X_src = safe_interpolate_spectra(X_src, wl_nm_s, wl_nm_t)
                wl_nm_s = wl_nm_t

            if X_src.shape[0] != X_tgt.shape[0]:
                QMessageBox.critical(
                    self, "Row mismatch",
                    f"Source ({X_src.shape[0]} rows) and target ({X_tgt.shape[0]} rows) "
                    "must have the same number of paired measurements.")
                return

            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                with threaded_joblib(1):
                    pls, scaler_s, scaler_t, r2_per_band = spectral_transfer_function(
                        X_src, X_tgt, n_components=n_comp)
            finally:
                QApplication.restoreOverrideCursor()
            r2_per_band = np.asarray(r2_per_band)
            mean_r2 = float(np.mean(r2_per_band))

            fig = Figure(figsize=(6.5, 3.2), tight_layout=True)
            ax = fig.add_subplot(111)
            ax.plot(wl_nm_t, r2_per_band, color='steelblue', lw=1.5, label='Per-band R²')
            ax.axhline(mean_r2, color='crimson', ls='--', lw=1.2,
                       label=f'Mean R²={mean_r2:.3f}')
            ax.fill_between(wl_nm_t, r2_per_band, alpha=0.15, color='steelblue')
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel("R²")
            ax.set_title("Transfer Function Quality - Per-band R²", fontweight='bold')
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=9)
            self.compute_fig.set_figure(fig)

            self.compute_status.setText(
                f"Transfer function computed.  Mean band R²={mean_r2:.4f}  "
                f"(min={np.min(r2_per_band):.4f}, max={np.max(r2_per_band):.4f})")
            self._tf_state = {
                'pls': pls, 'scaler_s': scaler_s, 'scaler_t': scaler_t,
                'r2_per_band': r2_per_band, 'wl_nm_s': wl_nm_s, 'wl_nm_t': wl_nm_t,
                'n_comp': n_comp, 'fig': fig,
            }
        except Exception as e:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Compute error", str(e))

    def _save_tf(self):
        from ..utils.file_operations import save_transfer_function
        if not self._tf_state:
            QMessageBox.warning(self, "No results", "Compute the transfer function first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save transfer function", "transfer_function.joblib",
            "Joblib files (*.joblib)")
        if not out:
            return
        s = self._tf_state
        try:
            save_transfer_function(out, s['pls'], s['scaler_s'], s['scaler_t'],
                                   s['r2_per_band'].tolist(),
                                   list(s['wl_nm_s']), list(s['wl_nm_t']))
            self.compute_status.setText(
                self.compute_status.text() + f"\n✔ Saved → {os.path.basename(out)}")
            self.panel.append_status(f"Transfer function saved: {out}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save error", str(e))

    def _save_r2_report(self):
        if not self._tf_state:
            QMessageBox.warning(self, "No results", "Compute the transfer function first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save R² report", "transfer_function_r2_report.xlsx",
            "Excel files (*.xlsx)")
        if not out:
            return
        try:
            s = self._tf_state
            r2 = s['r2_per_band']
            df_r2 = pd.DataFrame({'Wavelength_nm': s['wl_nm_t'], 'R2_per_band': r2})
            summary = pd.DataFrame({
                'Metric': ['Mean_R2', 'Min_R2', 'Max_R2', 'Std_R2', 'N_bands',
                           'PLS_components'],
                'Value': [f"{r2.mean():.6f}", f"{r2.min():.6f}", f"{r2.max():.6f}",
                          f"{r2.std():.6f}", len(r2), s['n_comp']]})
            with pd.ExcelWriter(out, engine='openpyxl') as writer:
                summary.to_excel(writer, sheet_name='Summary', index=False)
                df_r2.to_excel(writer, sheet_name='Per_Band_R2', index=False)
            plot_out = out.replace('.xlsx', '_plot.png')
            s['fig'].savefig(plot_out, dpi=150, bbox_inches='tight')
            QMessageBox.information(
                self, "Saved",
                f"Report: {os.path.basename(out)}\nPlot: {os.path.basename(plot_out)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save Error", str(e))

    # ================================================================= Apply
    def _build_apply_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.addWidget(QLabel(
            "Apply a saved transfer function to a spectra file, mapping it onto the "
            "target sensor's grid."))

        r1 = QHBoxLayout()
        b_tf = QPushButton("📂 Browse TF (.joblib)…")
        b_tf.clicked.connect(self._browse_tf)
        self.tf_lbl = QLabel("Transfer function: no file selected")
        self.tf_lbl.setObjectName("Muted")
        r1.addWidget(b_tf)
        r1.addWidget(self.tf_lbl, 1)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        b_in = QPushButton("📂 Browse Spectra…")
        b_in.clicked.connect(self._browse_input)
        self.in_lbl = QLabel("Spectra to harmonize: no file selected")
        self.in_lbl.setObjectName("Muted")
        r2.addWidget(b_in)
        r2.addWidget(self.in_lbl, 1)
        lay.addLayout(r2)

        r3 = QHBoxLayout()
        b_apply = QPushButton("▶ Apply Transfer Function")
        b_apply.setProperty("variant", "primary")
        b_apply.clicked.connect(self._apply_tf)
        b_save = QPushButton("💾 Save Harmonized Spectra")
        b_save.clicked.connect(self._save_harmonized)
        r3.addWidget(b_apply)
        r3.addWidget(b_save)
        r3.addStretch(1)
        lay.addLayout(r3)

        self.apply_status = QLabel("Load a transfer function and a spectra file.")
        self.apply_status.setWordWrap(True)
        lay.addWidget(self.apply_status)
        self.apply_fig = FigureView(toolbar=True)
        lay.addWidget(self.apply_fig, 1)
        return tab

    def _browse_tf(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load transfer function", filter="Joblib (*.joblib)")
        if path:
            self._tf_file = path
            self.tf_lbl.setText("Transfer function: " + os.path.basename(path))

    def _browse_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load spectra to harmonize", filter="Excel/CSV (*.xlsx *.xls *.csv)")
        if path:
            self._input_file = path
            self.in_lbl.setText("Spectra to harmonize: " + os.path.basename(path))

    def _apply_tf(self):
        from ..preprocessing.data_processing import (
            detect_wavelength_unit, safe_interpolate_spectra)
        from ..utils.file_operations import load_transfer_function
        from matplotlib.figure import Figure
        if not self._tf_file:
            QMessageBox.warning(self, "Missing", "Please select a transfer function file.")
            return
        if not self._input_file:
            QMessageBox.warning(self, "Missing", "Please select the spectra file to harmonize.")
            return
        try:
            tf_data = load_transfer_function(self._tf_file)
            pls_m = tf_data['pls']
            sc_s = tf_data['scaler_source']
            sc_t = tf_data['scaler_target']
            wl_s = np.array(tf_data['source_wavelengths'])
            wl_t = np.array(tf_data['target_wavelengths'])

            df_in = _load_file(self._input_file)
            X_in, wl_in = _extract_spectra(df_in)
            _, wl_in_nm = detect_wavelength_unit(wl_in)

            if not np.allclose(wl_in_nm, wl_s, atol=2.0):
                X_in = safe_interpolate_spectra(X_in, wl_in_nm, wl_s)

            X_scaled = sc_s.transform(X_in)
            X_harm = sc_t.inverse_transform(pls_m.predict(X_scaled))
            X_harm = np.clip(X_harm, 0, None)

            fig = Figure(figsize=(6.5, 3.2), tight_layout=True)
            ax = fig.add_subplot(111)
            orig_mean = np.interp(wl_t, wl_s, X_in.mean(axis=0))
            ax.plot(wl_t, orig_mean, color='steelblue', alpha=0.8,
                    label='Original (mean)', lw=1.5)
            ax.plot(wl_t, X_harm.mean(axis=0), color='crimson', alpha=0.8,
                    label='Harmonized (mean)', lw=1.5)
            ax.set_xlabel("Wavelength (nm)")
            ax.set_ylabel("Reflectance")
            ax.set_title("Harmonized Spectra - Mean Comparison", fontweight='bold')
            ax.legend(fontsize=9)
            self.apply_fig.set_figure(fig)

            self.apply_status.setText(
                f"✔ Harmonized {X_harm.shape[0]} spectra → {X_harm.shape[1]} bands on "
                f"target grid ({wl_t[0]:.0f}–{wl_t[-1]:.0f} nm).")
            self._apply_state = {'X_harm': X_harm, 'wl_t': wl_t, 'df_in': df_in,
                                 'fig': fig}
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Apply error", str(e))

    def _save_harmonized(self):
        if not self._apply_state:
            QMessageBox.warning(self, "No results", "Apply a transfer function first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save harmonized spectra", "harmonized_spectra.xlsx",
            "Excel files (*.xlsx);;CSV files (*.csv)")
        if not out:
            return
        try:
            s = self._apply_state
            X_h, wl_t = s['X_harm'], s['wl_t']
            df_harm = pd.DataFrame(X_h, columns=[str(w) for w in wl_t])
            df_orig = s['df_in']
            wl_str = [str(w) for w in wl_t]
            meta_cols = [c for c in df_orig.columns
                         if c not in wl_str and not _is_numeric_col(c, 0.3, 20000)]
            for col in meta_cols:
                if len(df_orig) == len(df_harm):
                    df_harm.insert(0, col, df_orig[col].values)
            if out.lower().endswith('.csv'):
                df_harm.to_csv(out, index=False)
            else:
                df_harm.to_excel(out, index=False)
            plot_out = out.rsplit('.', 1)[0] + '_plot.png'
            s['fig'].savefig(plot_out, dpi=150, bbox_inches='tight')
            self.panel.append_status(f"Harmonized spectra saved: {out}")
            QMessageBox.information(
                self, "Saved",
                f"Harmonized data: {os.path.basename(out)}\nPlot: {os.path.basename(plot_out)}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Save Error", str(e))
