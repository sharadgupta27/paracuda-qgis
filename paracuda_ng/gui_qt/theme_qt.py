"""
theme_qt.py
===========
Translate the shared PARACUDA-NG palettes (``paracuda_theme.PALETTES``) into a Qt
Style Sheet (QSS) so the QGIS plugin reproduces the desktop tool's card / banner
look across all five themes (Ocean, Slate, Forest, Light-Contrast, Dark).

The palette keys are identical to the ones ``apply_ttk_theme`` consumed:
    WIN  window bg      CARD panel fill      LINE border/separator
    BNR  banner/heading PRI  primary btn     PRI2 primary hover
    ACT  action btn     ACT2 action hover    GHO  ghost btn
    INF/MUT text        ODD/EVEN/SEL/THDR    TAB/TABA tabs
    OK/WRN/ERR/ACCENT   FONT ui font family

Button variants are selected in Qt with a dynamic property ``variant`` set on the
QPushButton (``btn.setProperty("variant", "primary")``).
"""
from __future__ import annotations

import contextlib
try:  # vendored alongside the plugin
    from ..paracuda_theme import (PALETTES, DEFAULT_THEME, get_palette,
                                list_palettes, load_theme_name, save_theme_name)
except Exception:  # pragma: no cover - defensive fallback
    PALETTES = {}
    DEFAULT_THEME = "Ocean"

    def get_palette(name=None):
        return {}

    def list_palettes():
        return ["Ocean"]

    def load_theme_name():
        return "Ocean"

    def save_theme_name(name):
        pass


def build_qss(palette: dict) -> str:
    """Return a full application-scoped QSS string built from *palette*."""
    C = palette.get
    font = palette.get("FONT", "Segoe UI")
    WIN = C("WIN", "#EFF4FC")
    CARD = C("CARD", "#FFFFFF")
    LINE = C("LINE", "#C8D8EE")
    BNR = C("BNR", "#1B3A6B")
    # TXT is the readable foreground.  On light themes it falls back to BNR
    # (dark-on-light); dark themes supply a light TXT so text isn't rendered in
    # the near-black banner colour on a dark background.
    TXT = C("TXT", BNR)
    PRI = C("PRI", "#1A56DB")
    PRI2 = C("PRI2", "#1446C0")
    ACT = C("ACT", "#E8EDF8")
    ACT2 = C("ACT2", "#D0DCF2")
    GHO = C("GHO", WIN)
    INF = C("INF", "#1E40AF")
    MUT = C("MUT", "#6B7280")
    ODD = C("ODD", "#F5F8FD")
    EVEN = C("EVEN", "#FFFFFF")
    SEL = C("SEL", "#BFDBFE")
    THDR = C("THDR", "#DDE8F5")
    TAB = C("TAB", "#D6E4F5")
    TABA = C("TABA", "#FFFFFF")

    return f"""
    /* ---- base ---- */
    QWidget {{
        background-color: {WIN};
        color: {TXT};
        font-family: "{font}";
        font-size: 10pt;
    }}
    QToolTip {{
        background-color: {CARD}; color: {TXT};
        border: 1px solid {LINE}; padding: 4px;
    }}

    /* ---- cards / group boxes (ttk LabelFrame look) ---- */
    QGroupBox {{
        background-color: {CARD};
        border: 1px solid {LINE};
        border-radius: 6px;
        margin-top: 14px;
        padding: 8px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px; top: 2px;
        padding: 0 4px;
        color: {TXT};
        font-weight: bold;
    }}
    QFrame#Card {{
        background-color: {CARD};
        border: 1px solid {LINE};
        border-radius: 6px;
    }}
    QLabel {{ background: transparent; color: {TXT}; }}
    QLabel#Banner {{
        color: white; background-color: {BNR};
        padding: 8px 12px; font-size: 15pt; font-weight: bold;
        border-radius: 6px;
    }}
    QLabel#Muted {{ color: {MUT}; }}
    QLabel#Hint  {{ color: {MUT}; font-size: 8pt; font-style: italic; }}
    QLabel#StepHead {{ color: {INF}; font-weight: bold; }}
    QLabel#Title {{ color: {TXT}; font-size: 16pt; font-weight: bold; }}

    /* ---- buttons ---- */
    QPushButton {{
        background-color: {ACT}; color: {TXT};
        border: 1px solid {LINE}; border-radius: 5px;
        padding: 6px 12px; font-weight: bold;
    }}
    QPushButton:hover {{ background-color: {ACT2}; }}
    QPushButton:disabled {{ color: {MUT}; background-color: {WIN}; border-color: {LINE}; }}
    QPushButton[variant="primary"] {{
        background-color: {PRI}; color: white; border: 1px solid {PRI};
        padding: 8px 16px;
    }}
    QPushButton[variant="primary"]:hover {{ background-color: {PRI2}; border-color: {PRI2}; }}
    QPushButton[variant="primary"]:disabled {{ background-color: {LINE}; color: {MUT}; border-color: {LINE}; }}
    QPushButton[variant="ghost"] {{
        background-color: {GHO}; color: {MUT}; border: 1px solid {GHO}; font-weight: normal;
    }}
    QPushButton[variant="ghost"]:hover {{ background-color: {LINE}; }}

    /* ---- tabs (ttk Notebook look) ---- */
    QTabWidget::pane {{ border: 1px solid {LINE}; background-color: {WIN}; top: -1px; }}
    QTabBar::tab {{
        background: {TAB}; color: {MUT};
        padding: 8px 16px; margin-right: 2px; font-weight: bold;
        border: 1px solid {LINE}; border-bottom: none;
        border-top-left-radius: 5px; border-top-right-radius: 5px;
    }}
    QTabBar::tab:selected {{ background: {TABA}; color: {TXT}; }}
    QTabBar::tab:hover {{ background: {ACT2}; }}

    /* ---- inputs ---- */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit#Field {{
        background-color: {CARD}; color: {TXT};
        border: 1px solid {LINE}; border-radius: 4px; padding: 4px 6px;
        selection-background-color: {SEL}; selection-color: {TXT};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {PRI};
    }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox QAbstractItemView {{
        background-color: {CARD}; color: {TXT};
        selection-background-color: {SEL}; selection-color: {TXT};
        border: 1px solid {LINE};
    }}

    /* ---- check / radio ---- */
    QCheckBox, QRadioButton {{ background: transparent; color: {TXT}; spacing: 6px; }}
    QCheckBox::indicator, QRadioButton::indicator {{
        width: 15px; height: 15px;
        border: 1px solid {MUT}; background-color: {CARD};
    }}
    QCheckBox::indicator {{ border-radius: 3px; }}
    QRadioButton::indicator {{ border-radius: 8px; }}
    QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {PRI}; }}
    QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
        background-color: {PRI}; border: 1px solid {PRI};
    }}
    QRadioButton::indicator:checked {{ border: 4px solid {CARD}; }}
    QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{
        border-color: {LINE}; background-color: {WIN};
    }}

    /* ---- trees / tables (ttk Treeview look) ---- */
    QTreeWidget, QTreeView, QTableWidget, QTableView, QListWidget {{
        background-color: {EVEN}; alternate-background-color: {ODD};
        color: {TXT}; border: 1px solid {LINE};
        selection-background-color: {SEL}; selection-color: {TXT};
    }}
    QHeaderView::section {{
        background-color: {THDR}; color: {TXT};
        padding: 5px; border: none; border-right: 1px solid {LINE};
        font-weight: bold;
    }}

    /* ---- console (Status & Log) ---- */
    QPlainTextEdit#Console, QTextEdit#Console {{
        background-color: {BNR}; color: #ECF0F1;
        font-family: Consolas, "Courier New", monospace; font-size: 9pt;
        border: 1px solid {LINE};
    }}
    QPlainTextEdit#DataView {{
        background-color: {CARD}; color: {TXT};
        font-family: Consolas, "Courier New", monospace; font-size: 9pt;
        border: 1px solid {LINE};
    }}

    /* ---- misc ---- */
    QProgressBar {{
        background-color: {ACT}; border: 1px solid {LINE};
        border-radius: 4px; text-align: center; color: {TXT};
    }}
    QProgressBar::chunk {{ background-color: {PRI}; border-radius: 3px; }}
    QScrollBar:vertical {{ background: {WIN}; width: 12px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 6px; min-height: 24px; }}
    QScrollBar:horizontal {{ background: {WIN}; height: 12px; margin: 0; }}
    QScrollBar::handle:horizontal {{ background: {LINE}; border-radius: 6px; min-width: 24px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QScrollArea {{ border: none; background: {WIN}; }}
    QSplitter::handle {{ background: {LINE}; }}
    QMenuBar {{ background-color: {WIN}; color: {TXT}; }}
    QMenuBar::item:selected {{ background: {ACT2}; }}
    QMenu {{ background-color: {CARD}; color: {TXT}; border: 1px solid {LINE}; }}
    QMenu::item:selected {{ background: {SEL}; }}
    """


def apply_theme(widget, name: str | None = None) -> dict:
    """Apply the palette *name* (or the persisted one) to *widget* and return it.

    Returns the palette dict, which callers keep for matplotlib figures and other
    non-QSS colouring (mirrors how the desktop kept ``self._palette``).
    """
    palette = get_palette(name)
    with contextlib.suppress(Exception):
        widget.setStyleSheet(build_qss(palette))
    return palette
