"""
flow_chart.py
=============
The live "Model Development Flow" diagram - the Qt port of
``gui/flowchart_mixin``.  The matplotlib figure builders are reproduced almost
verbatim (they are toolkit-agnostic); only stage-gathering reads the Qt wizard
widgets instead of Tk vars, and live refresh is driven by Qt signals + a
debounce timer rather than Tk traces + polling.
"""
from __future__ import annotations



DOMAIN_SHORT = {"VSWIR (350–2500 nm)": "VSWIR",
                "VSWIR+LWIR (350–14000 nm)": "VSWIR+LWIR",
                "LWIR (7500–14000 nm)": "LWIR"}


class FlowChart:
    def __init__(self, panel):
        self.panel = panel
        self.touched = set()

    # -------------------------------------------------------- stage gather
    def gather_stages(self):
        panel = self.panel
        wiz = panel.wizard
        ds = panel.ds
        trained = panel.trained_model is not None or panel.bundle is not None
        touched = self.touched

        stages = []
        fname = ds.input_filename if ds else None
        stages.append(("1", "Data", fname or "No file loaded", bool(fname)))

        props = panel.selected_properties or []
        if len(props) > 1:
            prop_val = f"{len(props)} properties: " + ", ".join(map(str, props[:4]))
            if len(props) > 4:
                prop_val += " …"
        elif props:
            prop_val = str(props[0])
        else:
            prop_val = "Not selected"
        stages.append(("2", "Property", prop_val, bool(props)))

        domain = DOMAIN_SHORT.get(wiz.combo_domain.currentText(),
                                  wiz.combo_domain.currentText())
        unit = ds.wavelength_unit if ds else "nm"
        lo, hi = wiz.ed_min_wave.text(), wiz.ed_max_wave.text()
        rng = f"{lo}–{hi} {unit}" if (lo and hi) else "full range"
        stages.append(("3a", "Spectral domain", f"{domain}\n{rng}",
                       ("3a" in touched) or trained))

        excl = wiz.ed_exclude.text().strip()
        stages.append(("3b", "Excluded bands", excl or "none", bool(excl)))

        resampling_on = wiz.combo_resample.currentText() == "Yes"
        if resampling_on:
            method = wiz.combo_method.currentText()
            sensor = wiz.combo_sensor.currentText()
            extra = (f"{wiz.ed_spacing.text()} nm grid" if sensor == "Custom"
                     else f"{sensor} bands")
            binning = (f", bin 1/{wiz.ed_bin_size.text()}"
                       if wiz.combo_binning.currentText() == "Yes" else "")
            resamp_val = f"{method}\n{extra}{binning}"
        else:
            resamp_val = "Off (native bands)"
        stages.append(("4", "Resampling", resamp_val, resampling_on))

        if trained and panel.bundle is not None:
            pre = panel.bundle.preprocessing
        elif wiz.chk_find_best.isChecked():
            pre = "Auto (find best)"
        else:
            pre = wiz.combo_preprocess.currentText()
        missing = wiz.combo_missing.currentText()
        pre_val = pre + (f"\nMissing: {missing}" if missing else "")
        stages.append(("5", "Preprocessing", pre_val,
                       pre not in ("", "No Preprocessing")))

        batch = wiz.radio_batch.isChecked()
        if batch:
            sel = panel.selected_models or []
            algo = ", ".join(map(str, sel)) if sel else "not selected"
            mode_line = f"Batch: {algo}"
            if wiz.chk_auto_select.isChecked():
                mode_line += "\nauto-select best"
        else:
            mode_line = f"Single: {wiz.combo_model.currentText()}"
        if wiz.chk_tune.isChecked():
            mode_line += f"\nOptuna ×{wiz.ed_tune_trials.text()} tuning"
        stages.append(("6", "Model", mode_line, ("6" in touched) or trained))

        val_val = (f"Test size {wiz.ed_test_size.text()}\n"
                   f"CV: {wiz.combo_cv.currentText()}  |  "
                   f"{wiz.combo_cores.currentText()} core(s)")
        if hasattr(wiz, "uncertainty_flow_text"):
            val_val += "\n" + wiz.uncertainty_flow_text()
        stages.append(("7", "Validation", val_val, ("7" in touched) or trained))

        targets = []
        au = getattr(panel, "apply_ui", None)
        if au is not None:
            if au.chk_tabular.isChecked():
                targets.append("Tabular data")
            if au.chk_image.isChecked():
                targets.append("Spectral image")
        apply_val = " + ".join(targets) if targets else "Not configured"
        stages.append(("8", "Apply", apply_val, bool(targets)))
        return stages

    # -------------------------------------------------------- figure build
    def _palette(self):
        pal = getattr(self.panel, "_palette", None) or {}
        return dict(
            card=pal.get('CARD', '#FFFFFF'), win=pal.get('WIN', '#EFF4FC'),
            line=pal.get('LINE', '#C8D8EE'), bnr=pal.get('BNR', '#1B3A6B'),
            pri=pal.get('PRI', '#1A56DB'), mut=pal.get('MUT', '#6B7280'),
            acc=pal.get('ACCENT', pal.get('PRI', '#1A56DB')),
            ok=pal.get('OK', '#15803D'), font=pal.get('FONT', 'DejaVu Sans'))

    def build_figure(self, compact=False, figsize=None, dpi=100):
        c = self._palette()
        stages = self.gather_stages()
        trained = self.panel.trained_model is not None or self.panel.bundle is not None

        if compact:
            return self._build_compact(stages, c, figsize, dpi)

        # Detailed vertical column: text wraps to the measured box width and
        # every box grows with its own content (shared with the desktop app).
        from ..utils.flow_figure import build_flow_column_figure
        width = figsize[0] if figsize else 6.2
        return build_flow_column_figure(stages, c, trained=trained,
                                        width=width, dpi=dpi)

    def _build_compact(self, stages, c, figsize, dpi):
        """Docked overview strip; labels shrink to fit their chips."""
        from ..utils.flow_figure import build_flow_strip_figure
        w, h = figsize if figsize else (max(7.0, 1.15 * len(stages)), 1.7)
        return build_flow_strip_figure(stages, c, width=w, height=h, dpi=dpi)
