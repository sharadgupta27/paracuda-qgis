"""
Figures for the uncertainty-analysis report.

Every builder returns a standalone ``matplotlib.figure.Figure`` (OO API, never
pyplot) so the figures can be embedded in the Tk / Qt visualization tab and
written to the PDF report without leaking into pyplot's global registry.

Colour roles: interval methods and data splits use fixed categorical slots (a
method keeps its colour in every figure); points outside an interval are marked
with a hollow red marker *and* a different marker shape, so the distinction never
rests on colour alone.

@author: Sharad Kumar Gupta
"""
import math

import numpy as np

from .uncertainty import (SHORT_NAMES, METHOD_ORDER, split_label,
                                    _split_order, STOCK_INPUTS)

# Validated categorical order (blue, orange, aqua, yellow, magenta, …).
_CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300',
        '#6250d6', '#e34948']
METHOD_COLORS = {k: _CAT[i] for i, k in enumerate(METHOD_ORDER)}
METHOD_MARKERS = {'leverage': 'o', 'fk': 's', 'bootstrap': '^', 'qrf': 'D',
                  'conformal': 'v'}
_INK = '#0b0b0b'
_MUTED = '#52514e'
_GRID = '#d9d8d3'
_OUT = '#e34948'
_IN = '#7d7c78'


def _fig(w, h):
    from matplotlib.figure import Figure
    return Figure(figsize=(w, h), constrained_layout=True)


def _style(ax):
    ax.grid(True, color=_GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, labelsize=8)


def _hist(ax, values, bins, **kw):
    """Histogram that tolerates constant data (e.g. conformal widths are equal)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    lo, hi = float(v.min()), float(v.max())
    if hi - lo <= 1e-12 * max(1.0, abs(hi)):
        d = 0.05 * max(abs(lo), 1e-6)
        bins = np.linspace(lo - d, hi + d, 3)
    ax.hist(v, bins=bins, **kw)


def _safe_max(*arrays):
    """Upper axis limit (5 % headroom) over the finite values of ``arrays``;
    1.0 when there are none or they are all zero (avoids NaN/zero limits)."""
    vals = np.concatenate([np.asarray(a, float).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    mx = float(vals.max()) * 1.05 if vals.size else 0.0
    return mx if mx > 0 else 1.0


def _split_colors(order):
    return {s: _CAT[i % len(_CAT)] for i, s in enumerate(order)}


def _title(fig, text, sub=None):
    fig.suptitle(text + (f"\n{sub}" if sub else ""), fontsize=11,
                 fontweight='bold', color=_INK)


# ═════════════════════════════════════════════════════════════════════════════
# Training / labelled-set report
# ═════════════════════════════════════════════════════════════════════════════
def _table_ax(ax, df, fontsize=7):
    ax.axis('off')
    if df is None or df.empty:
        ax.text(0.5, 0.5, "n/a", ha='center', va='center', color=_MUTED)
        return

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not math.isfinite(v):
                return "-"
            return f"{v:.4g}"
        return str(v)
    cells = [[fmt(v) for v in row] for row in df.itertuples(index=False)]
    tbl = ax.table(cellText=cells, colLabels=[str(c) for c in df.columns],
                   loc='upper center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(1.0, 1.35)
    tbl.auto_set_column_width(list(range(len(df.columns))))
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor(_GRID)
        if r == 0:
            cell.set_facecolor('#eef3fb')
            cell.set_text_props(fontweight='bold', color=_INK)


_SHORT_SPLIT = {'Train': 'Train', 'CV': 'CV (OOF)', 'Test': 'Test'}


def _fom_display(result):
    """Figures of merit transposed (metrics as rows, splits as columns)."""
    import pandas as pd
    order = _split_order(result)
    keys = [('n', 'n'), ('bias', 'Bias'), ('rmsep', 'RMSEP'), ('sep', 'SEP'),
            ('rpiq', 'RPIQ'), ('rpd', 'RPD'), ('r2', 'R²'), ('ccc', 'Lin ρc'),
            ('decomp_ratio', 'Decomp. ratio')]
    if result['settings'].get('sigma_ref'):
        keys += [('rmsep_true', 'RMSEP true'), ('rpiq_true', 'RPIQ true'),
                 ('ref_share', 'σ²ref share')]
    data = {'Metric': [lbl for _k, lbl in keys]}
    for s in order:
        data[_SHORT_SPLIT.get(s, s)] = [result['fom'][s].get(k, float('nan')) for k, _l in keys]
    return pd.DataFrame(data)


def _coverage_display(result):
    import pandas as pd
    rows = []
    for key in result['methods']:
        for s in _split_order(result):
            md = result['splits'][s]['methods'].get(key)
            if md is None:
                continue
            lo, hi = md['picp_band']
            rows.append({'Method': SHORT_NAMES[key], 'Split': _SHORT_SPLIT.get(s, s),
                         'PICP': md['picp'], 'Accept band': f"{lo:.2f}-{min(hi, 1):.2f}",
                         'Verdict': md['verdict'], 'MPIW': md['mpiw'],
                         'nMPIW': md['nmpiw'], 'CRPS': md['mean_crps'],
                         'Int. score': md['mean_is'], 'PIT KS': md['pit_ks'],
                         'ρs(|e|,w)': md['abs_err_corr']})
    return pd.DataFrame(rows)


def fig_summary(result, property_name, model_name):
    """Figures-of-merit + interval-validation tables and the method notes."""
    import textwrap
    fom = _fom_display(result)
    cov = _coverage_display(result)
    fig = _fig(11.7, 8.3)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 2.6], height_ratios=[2.2, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    _table_ax(ax1, fom, fontsize=7.5)
    ax1.set_title("Layers 1 & 3 - figures of merit\n(bias = mean(ŷ−y); decomp. ratio = "
                  "(SEP²+bias²)/RMSEP²)", fontsize=8, loc='left', color=_INK)
    ax2 = fig.add_subplot(gs[0, 1])
    _table_ax(ax2, cov, fontsize=7)
    ax2.set_title(f"Layer 5 - interval validation ({result['level']:.0%} nominal)",
                  fontsize=9, loc='left', color=_INK)
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')
    notes = list(result.get('notes', [])) + [f"⚠ {w}" for w in result.get('warnings', [])]
    txt = "\n".join("• " + "\n   ".join(textwrap.wrap(n, 170)) for n in notes)
    ax3.text(0.0, 1.0, txt, va='top', ha='left', fontsize=7, color=_MUTED,
             transform=ax3.transAxes)
    _title(fig, f"Uncertainty analysis - {property_name}", model_name)
    return fig


def fig_error_decomposition(result, property_name, model_name):
    """RMSEP² = SEP² + bias² per split (+ σ²_ref share) and apparent vs true RMSEP."""
    order = _split_order(result)
    fig = _fig(11, 4.6)
    ax1, ax2 = fig.subplots(1, 2)
    x = np.arange(len(order))
    sref = result['settings'].get('sigma_ref') or 0.0
    bias2 = np.array([result['fom'][s]['bias'] ** 2 for s in order])
    sep2 = np.array([result['fom'][s]['sep'] ** 2 for s in order])
    ref2 = np.minimum(np.full(len(order), sref ** 2), sep2)
    rem = sep2 - ref2
    ax1.bar(x, bias2, 0.55, color=_CAT[1], label='bias²', edgecolor='white', linewidth=2)
    ax1.bar(x, rem, 0.55, bottom=bias2, color=_CAT[0],
            label='SEP² (model)' if sref else 'SEP²', edgecolor='white', linewidth=2)
    if sref:
        ax1.bar(x, ref2, 0.55, bottom=bias2 + rem, color=_CAT[3], label='σ²_ref (lab error)',
                edgecolor='white', linewidth=2)
    rm2 = np.array([result['fom'][s]['rmsep'] ** 2 for s in order])
    ax1.scatter(x, rm2, marker='_', s=900, color=_INK, zorder=5, label='RMSEP²')
    ax1.set_xticks(x, [split_label(s) for s in order], fontsize=8)
    ax1.set_ylabel(f"Squared error ({property_name} units²)", fontsize=9)
    ax1.set_title("Error decomposition: RMSEP² ≈ SEP² + bias²", fontsize=10)
    ax1.legend(fontsize=8, frameon=False, ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, -0.12))
    _style(ax1)

    w = 0.36
    app = np.array([result['fom'][s]['rmsep'] for s in order])
    ax2.bar(x - w / 2, app, w, color=_CAT[0], label='Apparent RMSEP')
    if sref:
        true = np.array([result['fom'][s]['rmsep_true'] for s in order])
        ax2.bar(x + w / 2, true, w, color=_CAT[2], label='True RMSEP (σ_ref removed)')
        ax2.set_title(f"Reference-error correction (σ_ref = {sref:.3g})", fontsize=10)
    else:
        ax2.set_title("RMSEP per split (no reference-error σ given)", fontsize=10)
    # RPIQ / ρc as text labels on the one axis - never a second y-scale.
    for i, s in enumerate(order):
        f = result['fom'][s]
        ax2.annotate(f"RPIQ {f['rpiq']:.2f}\nρc {f['ccc']:.3f}", (x[i] - w / 2, app[i]),
                     textcoords='offset points', xytext=(0, 4), ha='center',
                     fontsize=7, color=_MUTED)
    ax2.set_xticks(x, [split_label(s) for s in order], fontsize=8)
    ax2.set_ylabel(f"RMSEP ({property_name} units)", fontsize=9)
    ax2.set_ylim(0, float(np.nanmax(app)) * 1.25 if np.isfinite(app).any() else 1)
    ax2.legend(fontsize=8, frameon=False, ncol=2, loc='upper center',
               bbox_to_anchor=(0.5, -0.12))
    _style(ax2)
    _title(fig, f"Layers 1 & 3 - prediction error - {property_name}", model_name)
    return fig


def fig_intervals(result, split, property_name, model_name):
    """Observed vs predicted with each method's interval (one panel per method)."""
    sp = result['splits'][split]
    methods = [m for m in result['methods'] if m in sp['methods']]
    k = max(1, len(methods))
    cols = min(3, k)
    rows = int(math.ceil(k / cols))
    fig = _fig(4.2 * cols, 4.0 * rows + 0.4)
    axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
    y, yhat = sp['y'], sp['pred']
    lo_all = np.nanmin([np.nanmin(y), np.nanmin(yhat)] +
                       [np.nanmin(sp['methods'][m]['lower']) for m in methods])
    hi_all = np.nanmax([np.nanmax(y), np.nanmax(yhat)] +
                       [np.nanmax(sp['methods'][m]['upper']) for m in methods])
    pad = 0.04 * ((hi_all - lo_all) or 1.0)
    lim = (lo_all - pad, hi_all + pad)
    for ax, m in zip(axes, methods):
        md = sp['methods'][m]
        inside = md['inside']
        err = np.vstack([yhat - md['lower'], md['upper'] - yhat])
        err = np.maximum(err, 0)
        ax.errorbar(y[inside], yhat[inside], yerr=err[:, inside], fmt='o', ms=4,
                    color=METHOD_COLORS[m], ecolor=METHOD_COLORS[m], elinewidth=0.8,
                    alpha=0.75, capsize=0, label='interval covers y')
        if (~inside).any():
            ax.errorbar(y[~inside], yhat[~inside], yerr=err[:, ~inside], fmt='x', ms=6,
                        color=_OUT, ecolor=_OUT, elinewidth=0.8, capsize=0,
                        label='y outside interval')
        ax.plot(lim, lim, '--', color=_MUTED, lw=1)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(f"{SHORT_NAMES[m]} - PICP {md['picp']:.2f} "
                     f"(nominal {result['level']:.2f})", fontsize=9)
        ax.set_xlabel(f"Observed {property_name}", fontsize=8)
        ax.set_ylabel(f"Predicted {property_name}", fontsize=8)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
        _style(ax)
    for ax in axes[len(methods):]:
        ax.axis('off')
    _title(fig, f"{result['level']:.0%} prediction intervals - {split_label(split)}",
           f"{property_name} | {model_name}")
    return fig


def fig_ribbon(result, split, property_name, model_name):
    """Samples sorted by prediction with each method's interval band."""
    sp = result['splits'][split]
    methods = [m for m in result['methods'] if m in sp['methods']]
    k = max(1, len(methods))
    fig = _fig(11, 2.3 * k + 0.6)
    axes = np.atleast_1d(fig.subplots(k, 1, sharex=True))
    order = np.argsort(sp['pred'])
    x = np.arange(order.size)
    for ax, m in zip(axes, methods):
        md = sp['methods'][m]
        ax.fill_between(x, md['lower'][order], md['upper'][order],
                        color=METHOD_COLORS[m], alpha=0.25, lw=0,
                        label=f"{result['level']:.0%} interval")
        ax.plot(x, sp['pred'][order], color=METHOD_COLORS[m], lw=1.5, label='prediction')
        ins = md['inside'][order]
        ax.scatter(x[ins], sp['y'][order][ins], s=12, color=_IN, label='observed (inside)',
                   zorder=3)
        if (~ins).any():
            ax.scatter(x[~ins], sp['y'][order][~ins], s=22, marker='x', color=_OUT,
                       label='observed (outside)', zorder=4)
        ax.set_ylabel(property_name, fontsize=8)
        ax.set_title(f"{SHORT_NAMES[m]}: PICP {md['picp']:.2f}, MPIW {md['mpiw']:.3g}",
                     fontsize=9, loc='left')
        ax.legend(fontsize=7, frameon=False, ncol=4, loc='upper left')
        _style(ax)
    axes[-1].set_xlabel("Samples ranked by prediction", fontsize=8)
    _title(fig, f"Interval ribbons - {split_label(split)}", f"{property_name} | {model_name}")
    return fig


def fig_coverage(result, property_name, model_name):
    """PICP (with binomial acceptance band) and mean interval width."""
    order = _split_order(result)
    methods = result['methods']
    sc = _split_colors(order)
    fig = _fig(11, 4.6)
    ax1, ax2 = fig.subplots(1, 2)
    x = np.arange(len(methods))
    w = 0.8 / max(1, len(order))
    for i, s in enumerate(order):
        picp = [result['splits'][s]['methods'].get(m, {}).get('picp', np.nan) for m in methods]
        mpiw = [result['splits'][s]['methods'].get(m, {}).get('mpiw', np.nan) for m in methods]
        xs = x - 0.4 + w / 2 + i * w
        ax1.bar(xs, picp, w * 0.92, color=sc[s], label=split_label(s), zorder=3)
        ax2.bar(xs, mpiw, w * 0.92, color=sc[s], label=split_label(s), zorder=3)
    lvl = result['level']
    ax1.axhline(lvl, color=_INK, lw=1.2, ls='--', label=f'nominal {lvl:.2f}', zorder=4)
    test_key = 'Test' if 'Test' in order else order[-1]
    n_test = len(result['splits'][test_key]['y'])
    band = 1.96 * math.sqrt(lvl * (1 - lvl) / max(n_test, 1))
    ax1.axhspan(lvl - band, min(1.0, lvl + band), color='#c9c8c2', alpha=0.45, zorder=1,
                label=f'95% binomial band (n={n_test})')
    ax1.set_ylim(max(0, min(0.5, lvl - 0.35)), 1.02)
    ax1.set_xticks(x, [SHORT_NAMES[m] for m in methods], fontsize=8)
    ax1.set_ylabel("PICP", fontsize=9)
    ax1.set_title("Prediction-interval coverage probability", fontsize=10)
    ax1.legend(fontsize=7, frameon=False, ncol=3, loc='upper center',
               bbox_to_anchor=(0.5, -0.1))
    ax2.set_xticks(x, [SHORT_NAMES[m] for m in methods], fontsize=8)
    ax2.set_ylabel(f"Mean interval width ({property_name} units)", fontsize=9)
    ax2.set_title("Sharpness (MPIW) - narrower is better at equal coverage", fontsize=10)
    ax2.legend(fontsize=7, frameon=False, ncol=3, loc='upper center',
               bbox_to_anchor=(0.5, -0.1))
    _style(ax1)
    _style(ax2)
    _title(fig, f"Layer 5 - coverage and sharpness - {property_name}", model_name)
    return fig


def fig_pit(result, property_name, model_name):
    """PIT histograms (method rows × split columns); flat = calibrated."""
    order = _split_order(result)
    methods = result['methods']
    fig = _fig(3.2 * len(order) + 0.6, 2.2 * len(methods) + 0.8)
    axes = np.array(fig.subplots(len(methods), len(order), squeeze=False))
    bins = np.linspace(0, 1, 11)
    for i, m in enumerate(methods):
        for j, s in enumerate(order):
            ax = axes[i, j]
            md = result['splits'][s]['methods'].get(m)
            if md is None:
                ax.axis('off')
                continue
            ax.hist(md['pit'], bins=bins, density=True, color=METHOD_COLORS[m],
                    edgecolor='white', linewidth=1.5)
            ax.axhline(1.0, color=_INK, lw=1, ls='--')
            ax.set_xlim(0, 1)
            ax.set_title(f"{SHORT_NAMES[m]} | {split_label(s)}\nKS {md['pit_ks']:.3f}",
                         fontsize=7.5)
            _style(ax)
            if i == len(methods) - 1:
                ax.set_xlabel("PIT", fontsize=8)
    _title(fig, f"PIT histograms - {property_name}",
           "U-shape = intervals too narrow, hump = too wide, slope = bias | " + model_name)
    return fig


def fig_reliability(result, property_name, model_name):
    """Quantile-coverage curves: nominal vs empirical coverage per method."""
    order = _split_order(result)
    fig = _fig(3.8 * len(order) + 0.4, 4.2)
    axes = np.atleast_1d(fig.subplots(1, len(order)))
    for ax, s in zip(axes, order):
        ax.plot([0, 1], [0, 1], '--', color=_MUTED, lw=1, label='ideal')
        for m in result['methods']:
            md = result['splits'][s]['methods'].get(m)
            if md is None:
                continue
            ax.plot(md['q_levels'], md['q_cov'], marker=METHOD_MARKERS[m], ms=5, lw=1.8,
                    color=METHOD_COLORS[m], label=SHORT_NAMES[m])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel("Nominal coverage", fontsize=8)
        ax.set_ylabel("Empirical coverage", fontsize=8)
        ax.set_title(split_label(s), fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc='upper left')
        _style(ax)
    _title(fig, f"Quantile-coverage (reliability) plots - {property_name}",
           "below the diagonal = over-confident | " + model_name)
    return fig


def fig_scores(result, property_name, model_name):
    """Proper scoring rules: mean CRPS and mean interval score."""
    order = _split_order(result)
    methods = result['methods']
    sc = _split_colors(order)
    fig = _fig(11, 4.2)
    ax1, ax2 = fig.subplots(1, 2)
    x = np.arange(len(methods))
    w = 0.8 / max(1, len(order))
    for i, s in enumerate(order):
        cr = [result['splits'][s]['methods'].get(m, {}).get('mean_crps', np.nan) for m in methods]
        isc = [result['splits'][s]['methods'].get(m, {}).get('mean_is', np.nan) for m in methods]
        xs = x - 0.4 + w / 2 + i * w
        ax1.bar(xs, cr, w * 0.92, color=sc[s], label=split_label(s))
        ax2.bar(xs, isc, w * 0.92, color=sc[s], label=split_label(s))
    for ax, t in ((ax1, "Mean CRPS (lower is better)"),
                  (ax2, f"Mean interval score, α={1 - result['level']:.2f} (lower is better)")):
        ax.set_xticks(x, [SHORT_NAMES[m] for m in methods], fontsize=8)
        ax.set_title(t, fontsize=10)
        ax.set_ylabel(f"{property_name} units", fontsize=9)
        ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper center',
                  bbox_to_anchor=(0.5, -0.1))
        _style(ax)
    _title(fig, f"Proper scoring rules - {property_name}", model_name)
    return fig


def fig_leverage(result, property_name, model_name):
    """Leverage vs prediction (with h*) and interval width vs leverage."""
    order = [s for s in _split_order(result) if s != 'CV']
    if not order or result['splits'][order[0]].get('h') is None:
        return None
    sc = _split_colors(_split_order(result))
    fig = _fig(11, 4.4)
    ax1, ax2 = fig.subplots(1, 2)
    hlim = result.get('h_limit')
    for s in order:
        sp = result['splits'][s]
        if sp.get('h') is None:
            continue
        ax1.scatter(sp['pred'], sp['h'], s=16, color=sc[s], alpha=0.75, label=split_label(s))
    if hlim:
        ax1.axhline(hlim, color=_OUT, ls='--', lw=1.2, label=f'h* = 3·mean(h) = {hlim:.3g}')
    ax1.set_xlabel(f"Predicted {property_name}", fontsize=8)
    ax1.set_ylabel("Leverage h", fontsize=8)
    ax1.set_title(f"Leverage ({result.get('leverage_kind') or 'score space'})", fontsize=10)
    ax1.legend(fontsize=7, frameon=False)
    _style(ax1)
    s0 = 'Test' if 'Test' in order else order[-1]
    sp = result['splits'][s0]
    for m in ('leverage', 'fk'):
        md = sp['methods'].get(m)
        if md is None:
            continue
        ax2.scatter(sp['h'], md['upper'] - md['lower'], s=16, color=METHOD_COLORS[m],
                    marker=METHOD_MARKERS[m], alpha=0.8, label=SHORT_NAMES[m])
    ax2.set_xlabel("Leverage h", fontsize=8)
    ax2.set_ylabel("Interval width", fontsize=8)
    ax2.set_title(f"Sample-specific width vs leverage - {split_label(s0)}", fontsize=10)
    ax2.legend(fontsize=7, frameon=False)
    _style(ax2)
    _title(fig, f"Layer 2 - leverage diagnostics - {property_name}", model_name)
    return fig


def fig_fk_budget(result, property_name, model_name):
    """Mean Faber-Kowalski variance budget per split (stacked shares)."""
    budget = result.get('fk_budget') or {}
    if not budget:
        return None
    order = [s for s in _split_order(result) if s in budget]
    terms = list(next(iter(budget.values())).keys())
    fig = _fig(8.5, 4.4)
    ax = fig.add_subplot(111)
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for i, t in enumerate(terms):
        vals = np.array([budget[s][t] for s in order])
        tot = np.array([sum(budget[s].values()) for s in order])
        share = np.where(tot > 0, vals / np.where(tot > 0, tot, 1), 0)
        ax.bar(x, share, 0.55, bottom=bottom, color=_CAT[i % len(_CAT)], label=t,
               edgecolor='white', linewidth=2)
        bottom += share
    ax.set_xticks(x, [split_label(s) for s in order], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of predicted variance", fontsize=9)
    ax.legend(fontsize=8, frameon=False, bbox_to_anchor=(1.01, 1), loc='upper left')
    _style(ax)
    _title(fig, f"Faber-Kowalski variance budget - {property_name}", model_name)
    return fig


def fig_error_vs_width(result, property_name, model_name):
    """|error| vs interval width (Test): useful intervals widen where errors grow."""
    s0 = 'Test' if 'Test' in result['splits'] else _split_order(result)[-1]
    sp = result['splits'][s0]
    methods = [m for m in result['methods'] if m in sp['methods']]
    k = max(1, len(methods))
    cols = min(3, k)
    rows = int(math.ceil(k / cols))
    fig = _fig(4.0 * cols, 3.6 * rows + 0.4)
    axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
    ae = np.abs(sp['y'] - sp['pred'])
    for ax, m in zip(axes, methods):
        md = sp['methods'][m]
        half = (md['upper'] - md['lower']) / 2
        ax.scatter(half, ae, s=14, color=METHOD_COLORS[m], alpha=0.75)
        mx = _safe_max(half, ae)
        ax.plot([0, mx], [0, mx], '--', color=_MUTED, lw=1)
        ax.set_xlim(0, mx)
        ax.set_ylim(0, mx)
        ax.set_xlabel("Interval half-width", fontsize=8)
        ax.set_ylabel("|observed − predicted|", fontsize=8)
        ax.set_title(f"{SHORT_NAMES[m]} - Spearman ρ = {md['abs_err_corr']:.2f}", fontsize=9)
        _style(ax)
    for ax in axes[len(methods):]:
        ax.axis('off')
    _title(fig, f"Error vs interval half-width - {split_label(s0)}",
           f"points above the dashed line fall outside | {property_name} | {model_name}")
    return fig


def training_figures(result, property_name, model_name):
    """All report figures for a training-time (or labelled-set) analysis, in
    reading order.  Returns ``[(title, Figure), …]``."""
    out = [("Uncertainty summary", fig_summary(result, property_name, model_name)),
           ("Error decomposition", fig_error_decomposition(result, property_name, model_name))]
    for s in _split_order(result):
        out.append((f"Intervals ({split_label(s)})",
                    fig_intervals(result, s, property_name, model_name)))
    s0 = 'Test' if 'Test' in result['splits'] else _split_order(result)[-1]
    out.append((f"Interval ribbons ({split_label(s0)})",
                fig_ribbon(result, s0, property_name, model_name)))
    out.append(("Coverage", fig_coverage(result, property_name, model_name)))
    out.append(("PIT histograms", fig_pit(result, property_name, model_name)))
    out.append(("Reliability", fig_reliability(result, property_name, model_name)))
    out.append(("Scoring rules", fig_scores(result, property_name, model_name)))
    out.append(("Error vs width", fig_error_vs_width(result, property_name, model_name)))
    lev = fig_leverage(result, property_name, model_name)
    if lev is not None:
        out.append(("Leverage", lev))
    fk = fig_fk_budget(result, property_name, model_name)
    if fk is not None:
        out.append(("FK budget", fk))
    return out


PREDICTION_NOTE = (
    "These samples have no reference values, so their actual error cannot be "
    "measured. Each range is the uncertainty EXPECTED from the calibration: the "
    "typical cross-validated error of the model, widened for spectra that are unlike "
    "the calibration data (leverage), plus the bootstrap / quantile-forest spread and "
    "any instrument or lab error you supplied. How honest these ranges are was "
    "checked on the independent test set when the model was trained (see that "
    "run's PDF report). Samples flagged 'outside the calibration domain' (leverage "
    "above h*) are extrapolations: treat their predictions and ranges with caution.")


def fig_note(title, predictor, extra=None):
    """Text page that explains how to read a prediction-uncertainty report."""
    import textwrap
    fig = _fig(11, 4.2)
    ax = fig.add_subplot(111)
    ax.axis('off')
    lines = [f"Confidence level: {predictor.level:.0%}    |    Methods: "
             + ", ".join(SHORT_NAMES[k] for k in predictor.available()),
             f"Cross-validated model error s_e = {predictor.s_e:.4g}"
             + (f"    |    Leverage limit h* = {predictor.lev.h_limit:.3g} "
                f"({predictor.lev.kind})" if predictor.lev is not None else ""),
             ""]
    lines += textwrap.wrap(PREDICTION_NOTE, 150)
    if extra:
        lines += [""] + textwrap.wrap(extra, 150)
    ax.text(0.0, 1.0, "\n".join(lines), va='top', ha='left', fontsize=9, color=_INK,
            transform=ax.transAxes)
    _title(fig, title)
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Unlabelled predictions (tabular)
# ═════════════════════════════════════════════════════════════════════════════
def tabular_figures(pred, predictor, property_name, title_suffix=''):
    """Figures for predictions on unknown tabular data (no reference values)."""
    out = [("How to read", fig_note(f"Prediction uncertainty - {property_name}{title_suffix}",
                                    predictor))]
    methods = [m for m in predictor.available() if m in pred['methods']]
    # Rows without a prediction (unreadable spectra) are not drawn - NaNs would
    # otherwise reach the axis limits.
    keep = np.isfinite(np.asarray(pred['pred'], float))
    if not keep.all():
        pred = dict(pred)
        pred['pred'] = np.asarray(pred['pred'], float)[keep]
        for key in ('h', 'ad_flag', 'spec_sd'):
            if pred.get(key) is not None:
                pred[key] = np.asarray(pred[key])[keep]
        pred['methods'] = {m: {k: np.asarray(v)[keep] for k, v in md.items()}
                           for m, md in pred['methods'].items()}
    yhat = pred['pred']
    order = np.argsort(yhat)
    x = np.arange(order.size)
    k = max(1, len(methods))
    fig = _fig(11, 2.2 * k + 0.6)
    axes = np.atleast_1d(fig.subplots(k, 1, sharex=True))
    for ax, m in zip(axes, methods):
        md = pred['methods'][m]
        ax.fill_between(x, md['lower'][order], md['upper'][order], color=METHOD_COLORS[m],
                        alpha=0.25, lw=0, label=f"{predictor.level:.0%} interval")
        ax.plot(x, yhat[order], color=METHOD_COLORS[m], lw=1.5, label='prediction')
        if pred.get('ad_flag') is not None:
            fl = pred['ad_flag'][order] > 0
            if fl.any():
                ax.scatter(x[fl], yhat[order][fl], marker='x', s=24, color=_OUT,
                           label='outside model domain (h > h*)', zorder=4)
        ax.set_ylabel(property_name, fontsize=8)
        ax.set_title(SHORT_NAMES[m], fontsize=9, loc='left')
        ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper left')
        _style(ax)
    axes[-1].set_xlabel("Samples ranked by prediction", fontsize=8)
    _title(fig, f"Prediction intervals - unknown samples{title_suffix}", property_name)
    out.append(("Prediction intervals", fig))

    fig = _fig(11, 4.2)
    ax1, ax2 = fig.subplots(1, 2)
    for m in methods:
        md = pred['methods'][m]
        width = md['upper'] - md['lower']
        _hist(ax1, width, 30, histtype='step', lw=1.8,
              color=METHOD_COLORS[m], label=SHORT_NAMES[m])
    ax1.set_xlabel(f"Interval width ({property_name} units)", fontsize=8)
    ax1.set_ylabel("Samples", fontsize=8)
    ax1.set_title("Distribution of interval widths", fontsize=10)
    ax1.legend(fontsize=7, frameon=False)
    _style(ax1)
    if pred.get('h') is not None:
        h = pred['h']
        _hist(ax2, h, 30, color=_CAT[0], edgecolor='white')
        ax2.axvline(predictor.lev.h_limit, color=_OUT, ls='--',
                    label=f"h* = {predictor.lev.h_limit:.3g}")
        frac = float(np.nanmean(pred['ad_flag'])) if pred.get('ad_flag') is not None else 0
        ax2.set_title(f"Leverage - {frac:.1%} of samples outside the model domain",
                      fontsize=10)
        ax2.set_xlabel("Leverage h", fontsize=8)
        ax2.legend(fontsize=7, frameon=False)
    else:
        ax2.axis('off')
    _style(ax2)
    _title(fig, f"Uncertainty overview - unknown samples{title_suffix}", property_name)
    out.append(("Width & leverage", fig))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Images
# ═════════════════════════════════════════════════════════════════════════════
def _imshow(fig, ax, arr, title, cmap='viridis', label='', vmin=None, vmax=None):
    a = np.ma.masked_invalid(np.asarray(arr, float))
    if vmin is None and a.count():
        vmin, vmax = np.nanpercentile(a.compressed(), [2, 98])
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.ax.tick_params(labelsize=7)
    if label:
        cb.set_label(label, fontsize=8)


def image_figures(bands, predictor, property_name, stock=None, cmap='viridis'):
    """Uncertainty maps for an image prediction.

    ``bands`` maps :meth:`UncertaintyModel.image_band_names` → 2-D arrays (NaN
    outside valid pixels).
    """
    out = [("How to read", fig_note(f"Per-pixel prediction uncertainty - {property_name}",
                                    predictor))]
    pred = bands['prediction']
    prim = predictor.primary if predictor.primary in predictor.available() else (
        predictor.available()[0] if predictor.available() else None)

    fig = _fig(11, 8.4)
    axes = fig.subplots(2, 2).ravel()
    _imshow(fig, axes[0], pred, f"Predicted {property_name}", cmap, property_name)
    if prim:
        sig = bands[f'{prim}_sigma']
        _imshow(fig, axes[1], sig, f"σ - {SHORT_NAMES[prim]}", 'magma', property_name)
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = 100.0 * sig / np.where(np.abs(pred) > 1e-12, np.abs(pred), np.nan)
        _imshow(fig, axes[2], rel, "Relative uncertainty σ/ŷ", 'magma', '%')
    else:
        axes[1].axis('off')
        axes[2].axis('off')
    if 'outside_domain' in bands:
        ad = np.asarray(bands['outside_domain'], float)
        frac = float(np.nanmean(ad)) if np.isfinite(ad).any() else 0.0
        from matplotlib.colors import ListedColormap
        _imshow(fig, axes[3], ad, f"Outside model domain (h > h*) - {frac:.1%} of pixels",
                ListedColormap(['#e8e7e3', _OUT]), '', 0, 1)
    else:
        axes[3].axis('off')
    _title(fig, f"Uncertainty maps - {property_name}",
           f"{predictor.level:.0%} intervals | primary method: "
           f"{SHORT_NAMES.get(prim, '-')}")
    out.append(("Uncertainty maps", fig))

    methods = predictor.available()
    if methods:
        k = len(methods)
        cols = min(3, k)
        rows = int(math.ceil(k / cols))
        fig = _fig(4.2 * cols, 3.6 * rows + 0.5)
        axes = np.atleast_1d(fig.subplots(rows, cols)).ravel()
        widths = [bands[f'{m}_upper'] - bands[f'{m}_lower'] for m in methods]
        allw = np.concatenate([w[np.isfinite(w)].ravel() for w in widths]) if widths else []
        vmin, vmax = (np.percentile(allw, [2, 98]) if len(allw) else (None, None))
        for ax, m, w in zip(axes, methods, widths):
            _imshow(fig, ax, w, f"{SHORT_NAMES[m]} interval width", 'magma',
                    property_name, vmin, vmax)
        for ax in axes[k:]:
            ax.axis('off')
        _title(fig, f"{predictor.level:.0%} interval width by method - {property_name}",
               "common colour scale")
        out.append(("Interval width maps", fig))

        fig = _fig(11, 4.4)
        ax1, ax2 = fig.subplots(1, 2)
        for m, w in zip(methods, widths):
            _hist(ax1, w, 40, histtype='step', lw=1.8, color=METHOD_COLORS[m],
                  label=SHORT_NAMES[m])
        ax1.set_xlabel(f"Interval width ({property_name} units)", fontsize=8)
        ax1.set_ylabel("Pixels", fontsize=8)
        ax1.set_title("Pixel distribution of interval widths", fontsize=10)
        ax1.legend(fontsize=7, frameon=False)
        _style(ax1)
        if prim:
            sig = bands[f'{prim}_sigma']
            ok = np.isfinite(sig) & np.isfinite(pred)
            if ok.sum() > 0:
                hb = ax2.hexbin(pred[ok], sig[ok], gridsize=50, cmap='Blues', mincnt=1,
                                bins='log')
                fig.colorbar(hb, ax=ax2, shrink=0.85).set_label('pixels (log)', fontsize=8)
            ax2.set_xlabel(f"Predicted {property_name}", fontsize=8)
            ax2.set_ylabel(f"σ ({SHORT_NAMES[prim]})", fontsize=8)
            ax2.set_title("Uncertainty vs prediction", fontsize=10)
            _style(ax2)
        else:
            ax2.axis('off')
        _title(fig, f"Uncertainty distribution - {property_name}")
        out.append(("Uncertainty distribution", fig))

    if 'spectral_noise_sd' in bands:
        fig = _fig(7, 5.6)
        ax = fig.add_subplot(111)
        _imshow(fig, ax, bands['spectral_noise_sd'],
                f"Prediction SD from spectral noise σ(ΔX) = {predictor.sigma_x:.3g}",
                'magma', property_name)
        _title(fig, "Monte Carlo propagation of radiometric noise")
        out.append(("Spectral-noise map", fig))

    if stock is not None:
        out.extend(stock_figures(stock, property_name, image_shape=pred.shape, cmap=cmap))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Layer 6 - stock propagation
# ═════════════════════════════════════════════════════════════════════════════
def stock_figures(stock, property_name, image_shape=None, cmap='viridis'):
    out = []
    S = np.asarray(stock['stock'], float)
    U = np.asarray(stock['U_gum'], float)
    if image_shape is not None:
        fig = _fig(11, 4.6)
        ax1, ax2 = fig.subplots(1, 2)
        _imshow(fig, ax1, S.reshape(image_shape), "SOC stock", cmap, "Mg C/ha")
        _imshow(fig, ax2, U.reshape(image_shape), "Expanded uncertainty U (k=2, GUM)",
                'magma', "Mg C/ha")
        _title(fig, "Layer 6 - SOC stock map and GUM uncertainty",
               "stock = SOC(%) × BD × depth × (1 − coarse)")
        out.append(("Stock maps", fig))

    fig = _fig(11, 4.6)
    ax1, ax2 = fig.subplots(1, 2)
    names = list(stock['budget'].keys())
    vals = [stock['budget'][n] for n in names]
    ax1.barh(names, vals, color=[_CAT[i] for i in range(len(names))], height=0.55)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            ax1.text(v, i, f"  {v:.1%}", va='center', fontsize=8, color=_INK)
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("Share of u²(stock), summed over samples", fontsize=8)
    ax1.set_title("GUM uncertainty budget", fontsize=10)
    _style(ax1)
    mc = stock['mc']
    if mc['index'].size:
        u_g = stock['u_gum'][mc['index']]
        ax2.scatter(u_g, mc['sd'], s=10, color=_CAT[0], alpha=0.6)
        mx = _safe_max(u_g, mc['sd'])
        ax2.plot([0, mx], [0, mx], '--', color=_MUTED, lw=1)
        ax2.set_xlim(0, mx)
        ax2.set_ylim(0, mx)
        ax2.set_xlabel("GUM standard uncertainty u_c (Mg C/ha)", fontsize=8)
        ax2.set_ylabel("Monte Carlo SD (Mg C/ha)", fontsize=8)
        ax2.set_title(f"GUM vs JCGM 101 Monte Carlo ({mc['index'].size} samples)",
                      fontsize=10)
    _style(ax2)
    rows = []
    for label, a in stock.get('aggregate', {}).items():
        rows.append(f"Mean stock ({label}): {a['mean_stock']:.3f} ± {a['U_gum']:.3f} "
                    f"(GUM, k=2) | MC 95%: {a['mc_lo']:.3f}-{a['mc_hi']:.3f} Mg C/ha "
                    f"(n={a['n']})")
    st = stock['settings']
    rows.append(f"Inputs: BD {st['bd']:.3g}±{st['u_bd']:.3g} g/cm³, depth "
                f"{st['depth']:.3g}±{st['u_depth']:.3g} cm, coarse {st['coarse']:.3g}"
                f"±{st['u_coarse']:.3g}; SOC from model ({property_name}, %).")
    fig.text(0.01, -0.02, "\n".join(rows), fontsize=7.5, color=_MUTED, va='top')
    _title(fig, "Layer 6 - metrological propagation to SOC stock")
    out.append(("Stock budget", fig))
    return out


def stock_inputs():
    return list(STOCK_INPUTS)
