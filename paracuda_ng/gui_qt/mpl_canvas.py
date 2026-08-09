"""
mpl_canvas.py
=============
Embed matplotlib Figures inside Qt, replacing the desktop tool's
``FigureCanvasTkAgg`` with the Qt Agg canvas.  The backend plot builders in
``models/`` and ``gui/flowchart_mixin`` return standalone ``Figure`` objects, so
here we only need to wrap them in a widget.

Force the Agg backend before importing pyplot so no stray backend windows open;
``FigureCanvasQTAgg`` can wrap any Figure regardless of the active rc backend.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from matplotlib.backends.backend_qtagg import (  # noqa: E402
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)

from qgis.PyQt.QtWidgets import QWidget, QVBoxLayout, QSizePolicy  # noqa: E402


class FigureView(QWidget):
    """A QWidget that displays a matplotlib Figure with a navigation toolbar.

    ``fill=True`` (the default) decouples the canvas from the Figure's own size:
    the canvas is given an *Ignored* size policy so it simply fills whatever space
    the layout offers.  Without this, ``FigureCanvasQTAgg.sizeHint()`` tracks the
    Figure's ``figsize`` - so swapping in a plot with a different ``figsize`` (e.g.
    picking another entry in the Visualization dropdown) changes the widget's
    preferred size and can make a floating dock/window resize itself.  Use
    ``fill=False`` when the canvas should keep the Figure's natural size (e.g.
    inside a scroll area).
    """

    def __init__(self, parent=None, toolbar=True, fill=True):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = None
        self.toolbar = None
        self._show_toolbar = toolbar
        self._fill = fill

    def set_figure(self, fig):
        """Show *fig*, replacing any previously displayed figure."""
        self.clear()
        if fig is None:
            return
        self.canvas = FigureCanvas(fig)
        if self._fill:
            # Ignore the figure's size hint so a new plot never resizes the window.
            self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored,
                                      QSizePolicy.Policy.Ignored)
            self.canvas.setMinimumSize(10, 10)
        if self._show_toolbar:
            self.toolbar = NavigationToolbar(self.canvas, self)
            self._layout.addWidget(self.toolbar)
        self._layout.addWidget(self.canvas)
        self.canvas.draw_idle()

    def clear(self):
        for w in (self.toolbar, self.canvas):
            if w is not None:
                self._layout.removeWidget(w)
                w.setParent(None)
                w.deleteLater()
        self.toolbar = None
        self.canvas = None
