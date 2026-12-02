"""
flow_figure.py
==============
Toolkit-agnostic builder for the detailed (vertical) "Model Development Flow"
figure, shared by the Tk desktop app and the Qt/QGIS plugin.

The layout is done in *inches* (axes span the whole figure, 1 data unit = 1 in)
so point-sized text and box geometry stay in proportion at any DPI:

* every stage value is word-wrapped against the **measured** width of the text
  area, so a line uses the full box width instead of a fixed character count;
* every box grows to fit its own wrapped text, and the figure height follows,
  so a long batch-model list or uncertainty line never spills over the title or
  into the box below.

Only the figure *width* of a requested ``figsize`` is honoured - the height is
always derived from the content.

@author: Sharad Kumar Gupta
"""
from __future__ import annotations

from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import TextPath

# Typography (points) and spacing (inches).
_TITLE_PT = 9.5
_VALUE_PT = 8.0
_VALUE_LINESPACING = 1.25
_MARGIN_X = 0.22        # figure edge -> box
_MARGIN_Y = 0.14        # figure edge -> header / last box
_HEADER_H = 0.62
_STRIPE_W = 0.07
_NUM_X = 0.27           # number chip centre, from the box's left edge
_TEXT_X = 0.52          # title/value left edge, from the box's left edge
_PAD_R = 0.18           # right inner padding
_PAD_Y = 0.11           # top/bottom inner padding
_TITLE_GAP = 0.05       # title row -> first value line
_ARROW_GAP = 0.26       # vertical gap between boxes (holds the arrow)
_MIN_BOX_H = 0.56


def _text_width_in(text, fontprops, size_pt):
    """Rendered width of *text* in inches (font-accurate, DPI-independent)."""
    if not text:
        return 0.0
    try:
        ext = TextPath((0, 0), text, size=size_pt, prop=fontprops).get_extents()
        return ext.width / 72.0
    except Exception:  # pragma: no cover - glyph/font lookup failure
        return len(text) * size_pt * 0.55 / 72.0


def wrap_to_width(text, max_w_in, fontprops, size_pt=_VALUE_PT, hyphen=False):
    """Greedy word-wrap of *text* (which may contain newlines) to *max_w_in*.

    Words longer than a whole line (e.g. long file names) are broken by
    character so nothing ever overflows the box; with ``hyphen=True`` each
    broken piece ends in "-"."""
    mark = "-" if hyphen else ""
    def fits(s):
        return _text_width_in(s, fontprops, size_pt) <= max_w_in

    out = []
    for para in str(text).split("\n"):
        words = para.split(" ")
        line = ""
        for word in words:
            cand = word if not line else f"{line} {word}"
            if fits(cand):
                line = cand
                continue
            if line:
                out.append(line)
                line = ""
            # word alone: break it if it is wider than the line
            while word and not fits(word):
                cut = len(word) - 1
                while cut > 1 and not fits(word[:cut] + mark):
                    cut -= 1
                # never strand a 1-2 letter tail ("Resampli-ng")
                if hyphen and 0 < len(word) - cut < 3 and len(word) >= 6:
                    cut = len(word) - 3
                out.append(word[:cut] + mark)
                word = word[cut:]
            line = word
        out.append(line)
    return out


def build_flow_column_figure(stages, colors, trained=False, width=6.2, dpi=100):
    """Return the detailed vertical flow figure.

    ``stages`` is a list of ``(number, title, value, active)`` tuples and
    ``colors`` a dict with keys ``card, win, line, bnr, pri, mut, acc, ok, font``.
    """
    c = colors
    font = c.get('font', 'DejaVu Sans')
    fp_value = FontProperties(family=font, size=_VALUE_PT)

    W = float(width)
    box_w = W - 2 * _MARGIN_X
    text_w = box_w - _TEXT_X - _PAD_R
    title_h = _TITLE_PT * 1.3 / 72.0
    line_h = _VALUE_PT * _VALUE_LINESPACING / 72.0

    laid = []
    for num, stitle, value, active in stages:
        lines = wrap_to_width(value, text_w, fp_value)
        h = max(_MIN_BOX_H,
                2 * _PAD_Y + title_h + _TITLE_GAP + len(lines) * line_h)
        laid.append((num, stitle, "\n".join(lines), active, h))

    n = len(laid)
    H = (2 * _MARGIN_Y + _HEADER_H + _ARROW_GAP
         + sum(d[4] for d in laid) + _ARROW_GAP * max(n - 1, 0))

    fig = Figure(figsize=(W, H), dpi=dpi)
    fig.patch.set_facecolor(c['win'])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    x0 = _MARGIN_X
    xc = W / 2.0

    # ── Header banner ────────────────────────────────────────────────────────
    hy = H - _MARGIN_Y - _HEADER_H
    ax.add_patch(FancyBboxPatch(
        (x0, hy), box_w, _HEADER_H,
        boxstyle="round,pad=0,rounding_size=0.08", linewidth=0,
        facecolor=c['bnr'], zorder=2))
    ax.text(xc, hy + _HEADER_H * 0.63, "Model Development Flow",
            ha='center', va='center', color='white', fontsize=12,
            fontweight='bold', family=font, zorder=3)
    ax.text(xc, hy + _HEADER_H * 0.27,
            "Model trained" if trained else "configuration preview",
            ha='center', va='center',
            color=(c['ok'] if trained else '#B9C7DE'), fontsize=8.5,
            fontstyle='italic', family=font, zorder=3)

    # ── Stage cards ──────────────────────────────────────────────────────────
    cursor = hy - _ARROW_GAP
    tops, bottoms = [], []
    for num, stitle, value, active, h in laid:
        top_y, bot_y = cursor, cursor - h
        tops.append(top_y)
        bottoms.append(bot_y)
        fill = c['card'] if active else c['win']
        edge = c['pri'] if active else c['line']
        tcol = c['bnr'] if active else c['mut']
        ax.add_patch(FancyBboxPatch(
            (x0, bot_y), box_w, h,
            boxstyle="round,pad=0,rounding_size=0.06", linewidth=1.4,
            edgecolor=edge, facecolor=fill,
            linestyle=('solid' if active else 'dashed'), zorder=2))
        ax.add_patch(FancyBboxPatch(
            (x0, bot_y), _STRIPE_W, h,
            boxstyle="round,pad=0,rounding_size=0.02", linewidth=0,
            facecolor=(c['acc'] if active else c['line']), zorder=3))
        ty = top_y - _PAD_Y - title_h / 2.0
        ax.text(x0 + _NUM_X, ty, num, ha='center', va='center',
                color=(c['acc'] if active else c['mut']), fontsize=9,
                fontweight='bold', family=font, zorder=3)
        ax.text(x0 + _TEXT_X, ty, stitle, ha='left', va='center', color=tcol,
                fontsize=_TITLE_PT, fontweight='bold', family=font, zorder=3)
        ax.text(x0 + _TEXT_X, top_y - _PAD_Y - title_h - _TITLE_GAP, value,
                ha='left', va='top', color=tcol, fontsize=_VALUE_PT,
                family=font, linespacing=_VALUE_LINESPACING, zorder=3)
        cursor = bot_y - _ARROW_GAP

    # ── Arrows ───────────────────────────────────────────────────────────────
    if tops:
        ax.add_patch(FancyArrowPatch(
            (xc, hy), (xc, tops[0]), arrowstyle='-|>', mutation_scale=11,
            linewidth=1.3, color=c['mut'], zorder=1, shrinkA=0, shrinkB=0))
    for i in range(n - 1):
        ax.add_patch(FancyArrowPatch(
            (xc, bottoms[i]), (xc, tops[i + 1]), arrowstyle='-|>',
            mutation_scale=11, linewidth=1.3, color=c['mut'], zorder=1,
            shrinkA=0, shrinkB=0))
    return fig


# Short chip labels for the compact strip.
_SHORT = {"Spectral domain": "Spectral", "Excluded bands": "Excluded",
          "Preprocessing": "Preprocess"}


def build_flow_strip_figure(stages, colors, width=7.0, height=1.7, dpi=100):
    """Return the compact horizontal strip of numbered chips (docked overview).

    Laid out in inches like :func:`build_flow_column_figure`: chips share the
    available width, and the label font shrinks (then wraps, as a last resort)
    until the widest label fits inside its chip - so labels never overlap at
    any pane size."""
    c = colors
    font = c.get('font', 'DejaVu Sans')
    W, H = float(width), float(height)
    n = max(len(stages), 1)

    m = 0.05
    gap = min(0.34, max(0.07, W * 0.028))
    chip_w = max(0.2, (W - 2 * m - gap * (n - 1)) / n)
    chip_h = max(0.4, H - 2 * m)
    inner_w = chip_w - 0.05

    labels = [_SHORT.get(t, t) for _n, t, _v, _a in stages]
    # Largest label size (pt) at which every label fits on one line.
    size = 8.0
    while size > 5.0:
        fp = FontProperties(family=font, weight='bold', size=size)
        if all(_text_width_in(lb, fp, size) <= inner_w for lb in labels):
            break
        size -= 0.25
    fp = FontProperties(family=font, weight='bold', size=size)
    num_size = min(9.0, size + 1.5)

    fig = Figure(figsize=(W, H), dpi=dpi)
    fig.patch.set_facecolor(c['win'])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')

    yc = H / 2.0
    for i, ((num, _t, _v, active), lbl) in enumerate(zip(stages, labels)):
        x0 = m + i * (chip_w + gap)
        xcen = x0 + chip_w / 2.0
        fill = c['card'] if active else c['win']
        edge = c['pri'] if active else c['line']
        tcol = c['bnr'] if active else c['mut']
        ax.add_patch(FancyBboxPatch(
            (x0, yc - chip_h / 2.0), chip_w, chip_h,
            boxstyle=f"round,pad=0,rounding_size={min(0.08, chip_w / 6):.3f}",
            linewidth=1.2, edgecolor=edge, facecolor=fill,
            linestyle=('solid' if active else 'dashed'), zorder=2))
        ax.text(xcen, yc + chip_h * 0.22, num, ha='center', va='center',
                color=(c['acc'] if active else c['mut']), fontsize=num_size,
                fontweight='bold', family=font, zorder=3)
        text = "\n".join(wrap_to_width(lbl, inner_w, fp, size, hyphen=True))
        ax.text(xcen, yc - chip_h * 0.14, text, ha='center', va='center',
                color=tcol, fontsize=size, fontweight='bold', family=font,
                linespacing=0.95, zorder=3)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch(
                (x0 + chip_w, yc), (x0 + chip_w + gap, yc), arrowstyle='-|>',
                mutation_scale=min(9, 30 * gap), linewidth=1.1,
                color=c['mut'], zorder=1, shrinkA=0, shrinkB=0))
    return fig
