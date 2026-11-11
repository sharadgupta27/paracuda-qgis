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

import os
import textwrap

from matplotlib.figure import Figure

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
        from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        c = self._palette()
        stages = self.gather_stages()
        n = len(stages)
        trained = self.panel.trained_model is not None or self.panel.bundle is not None

        if compact:
            return self._build_compact(stages, c, figsize, dpi)

        # Each box grows with its own content so multi-line values never spill
        # over the title or the box below (fixed-height rows used to overlap).
        box_w, x_left = 8.4, 0.8
        xc = x_left + box_w / 2.0
        wrap_width = 44
        title_h = 0.46          # room for the "n  Title" line
        line_h = 0.34           # per wrapped value line
        pad = 0.22              # inner vertical padding
        gap = 0.42              # gap between successive boxes
        header_h = 0.95

        laid = []
        for num, stitle, value, active in stages:
            wrapped = "\n".join(textwrap.fill(ln, wrap_width)
                                for ln in str(value).split("\n"))
            nlines = wrapped.count("\n") + 1
            h = title_h + nlines * line_h + 2 * pad
            laid.append({"num": num, "title": stitle, "value": wrapped,
                         "active": active, "h": h})

        boxes_h = sum(d["h"] for d in laid) + gap * (n - 1)
        total = boxes_h + header_h + 0.5
        if figsize is None:
            # Natural size keeps the point-sized text proportional to the boxes.
            figsize = (5.8, max(5.0, total * 0.62))
        fig = Figure(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor(c['win'])
        ax = fig.add_subplot(111)
        ax.set_xlim(0, box_w + 2 * x_left)
        ax.set_ylim(0, total)
        ax.axis('off')

        # header banner
        hy = total - header_h - 0.1
        ax.add_patch(FancyBboxPatch(
            (x_left, hy), box_w, header_h,
            boxstyle="round,pad=0.02,rounding_size=0.12", linewidth=0,
            facecolor=c['bnr'], zorder=2))
        ax.text(xc, hy + header_h * 0.62, "Model Development Flow", ha='center',
                va='center', color='white', fontsize=12, fontweight='bold',
                family=c['font'], zorder=3)
        ax.text(xc, hy + header_h * 0.24,
                "Model trained" if trained else "configuration preview",
                ha='center', va='center',
                color=(c['ok'] if trained else '#B9C7DE'), fontsize=8.5,
                fontstyle='italic', family=c['font'], zorder=3)

        cursor = hy - gap
        tops, bottoms = [], []
        for d in laid:
            top_y, bot_y = cursor, cursor - d["h"]
            tops.append(top_y)
            bottoms.append(bot_y)
            active = d["active"]
            fill = c['card'] if active else c['win']
            edge = c['pri'] if active else c['line']
            tcol = c['bnr'] if active else c['mut']
            ax.add_patch(FancyBboxPatch(
                (x_left, bot_y), box_w, d["h"],
                boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1.4,
                edgecolor=edge, facecolor=fill,
                linestyle=('solid' if active else 'dashed'), zorder=2))
            ax.add_patch(FancyBboxPatch(
                (x_left, bot_y), 0.16, d["h"],
                boxstyle="round,pad=0.0,rounding_size=0.02", linewidth=0,
                facecolor=(c['acc'] if active else c['line']), zorder=3))
            ty = top_y - pad - title_h * 0.45
            ax.text(x_left + 0.42, ty, d["num"], ha='center', va='center',
                    color=c['acc'] if active else c['mut'], fontsize=9,
                    fontweight='bold', family=c['font'], zorder=3)
            ax.text(x_left + 0.78, ty, d["title"], ha='left', va='center',
                    color=tcol, fontsize=9.5, fontweight='bold', family=c['font'],
                    zorder=3)
            ax.text(x_left + 0.78, top_y - pad - title_h, d["value"], ha='left',
                    va='top', color=tcol, fontsize=8, family=c['font'], zorder=3,
                    linespacing=1.2)
            cursor = bot_y - gap

        ax.add_patch(FancyArrowPatch(
            (xc, hy), (xc, tops[0]), arrowstyle='-|>', mutation_scale=12,
            linewidth=1.4, color=c['mut'], zorder=1))
        for i in range(n - 1):
            ax.add_patch(FancyArrowPatch(
                (xc, bottoms[i]), (xc, tops[i + 1]), arrowstyle='-|>',
                mutation_scale=12, linewidth=1.4, color=c['mut'], zorder=1))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.01)
        return fig

    def _build_compact(self, stages, c, figsize, dpi):
        from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
        font = c['font']
        n = len(stages)
        card_w, gap, card_h = 1.0, 0.42, 1.15
        slot = card_w + gap
        total_w = n * slot - gap
        yc = 0.0
        if figsize is None:
            figsize = (max(7.0, 1.15 * n), 1.7)
        fig = Figure(figsize=figsize, dpi=dpi)
        fig.patch.set_facecolor(c['win'])
        ax = fig.add_subplot(111)
        ax.set_xlim(-0.2, total_w + 0.2)
        ax.set_ylim(-card_h / 2.0 - 0.15, card_h / 2.0 + 0.15)
        ax.axis('off')
        short = {"Spectral domain": "Spectral", "Excluded bands": "Excluded",
                 "Preprocessing": "Preprocess", "Property": "Property"}
        centers = []
        for i, (num, title, value, active) in enumerate(stages):
            x0 = i * slot
            xcen = x0 + card_w / 2.0
            centers.append((x0, xcen))
            fill = c['card'] if active else c['win']
            edge = c['pri'] if active else c['line']
            tcol = c['bnr'] if active else c['mut']
            ax.add_patch(FancyBboxPatch(
                (x0, yc - card_h / 2.0), card_w, card_h,
                boxstyle="round,pad=0.02,rounding_size=0.10", linewidth=1.3,
                edgecolor=edge, facecolor=fill,
                linestyle=('solid' if active else 'dashed'), zorder=2))
            ax.text(xcen, yc + card_h * 0.30, num, ha='center', va='center',
                    color=(c['acc'] if active else c['mut']), fontsize=9,
                    fontweight='bold', family=font, zorder=3)
            lbl = short.get(title, title)
            ax.text(xcen, yc - card_h * 0.08, textwrap.fill(lbl, 10), ha='center',
                    va='center', color=tcol, fontsize=7.5, fontweight='bold',
                    family=font, zorder=3, linespacing=0.95)
        for i in range(n - 1):
            ax.add_patch(FancyArrowPatch(
                (centers[i][0] + card_w, yc), (centers[i + 1][0], yc),
                arrowstyle='-|>', mutation_scale=9, linewidth=1.2, color=c['mut'], zorder=1))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
        return fig
