"""
tooltips_qt.py
==============
Hover help for every PARACUDA-NG control in the QGIS plugin - the Qt port of the
desktop tool's ``gui/tooltip.py``.

Texts come from the shared table in ``utils/tooltips.py`` (identical in all three
versions).  Rather than walking the widget tree once - which would miss the
parameter grids that are rebuilt on every model change and the plugin's
dialogs - an application event filter resolves a tooltip *lazily* the first time
the pointer rests on a widget that has none.  Only widgets belonging to the
PARACUDA-NG panel (or windows opened from it) are touched; everything else in
QGIS is passed through untouched.
"""
from __future__ import annotations

import contextlib
import html

from qgis.PyQt.QtCore import QObject, QEvent
from qgis.PyQt.QtWidgets import (
    QAbstractButton, QLabel, QGroupBox, QLineEdit, QComboBox, QAbstractSpinBox,
    QApplication, QWidget,
)

from ..utils.tooltips import lookup

_TOOLTIP = QEvent.Type.ToolTip


def _rich(text):
    """Rich text so Qt wraps long tooltips instead of one very wide line."""
    return f"<p style='max-width:360px'>{html.escape(text)}</p>"


def _group_title(widget):
    w = widget.parentWidget()
    while w is not None:
        if isinstance(w, QGroupBox):
            return w.title()
        w = w.parentWidget()
    return None


def _caption_before(widget, group):
    """Tooltip of the nearest preceding label in the same container."""
    parent = widget.parentWidget()
    if parent is None:
        return None
    tip = None
    for sib in parent.children():
        if sib is widget:
            break
        if isinstance(sib, QLabel):
            t = sib.toolTip() or lookup(sib.text(), group)
            if t:
                tip = t
    return tip


def resolve(widget):
    """Tooltip text for *widget* from the shared table, or None."""
    group = _group_title(widget)
    if isinstance(widget, QGroupBox):
        return lookup(widget.title(), None)
    if isinstance(widget, (QAbstractButton, QLabel)):
        return lookup(widget.text(), group)
    if isinstance(widget, (QLineEdit, QComboBox, QAbstractSpinBox)):
        return _caption_before(widget, group)
    return None


class _TooltipFilter(QObject):
    def __init__(self, panel):
        super().__init__()
        self._panel = panel

    def _ours(self, widget):
        w = widget
        while w is not None:
            if w is self._panel:
                return True
            w = w.parentWidget()
        return False

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API name
        if event.type() == _TOOLTIP and isinstance(obj, QWidget):
            with contextlib.suppress(Exception):
                if not obj.toolTip() and self._ours(obj):
                    # A widget inside a combo box / line edit (view, popup) asks
                    # for the tip of the control it belongs to.
                    target = obj
                    while (target is not None and not resolve(target)
                           and isinstance(target.parentWidget(),
                                          (QComboBox, QAbstractSpinBox))):
                        target = target.parentWidget()
                    tip = resolve(target) if target is not None else None
                    if tip:
                        obj.setToolTip(_rich(tip))
        return False


def install(panel):
    """Enable lazy tooltips for *panel* (and dialogs parented to it)."""
    app = QApplication.instance()
    if app is None or getattr(panel, "_tooltip_filter", None) is not None:
        return
    flt = _TooltipFilter(panel)
    app.installEventFilter(flt)
    panel._tooltip_filter = flt

    def _remove(*_):
        with contextlib.suppress(Exception):
            app.removeEventFilter(flt)
    panel.destroyed.connect(_remove)


def uninstall(panel):
    flt = getattr(panel, "_tooltip_filter", None)
    if flt is not None:
        with contextlib.suppress(Exception):
            QApplication.instance().removeEventFilter(flt)
        panel._tooltip_filter = None
