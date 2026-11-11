"""
PARACUDA-NG - main plugin class.

Wires a toolbar button and a Plugins-menu entry that toggle the PARACUDA-NG dock
panel (the 7-step spectral-ML wizard).  The panel and all scientific work live in
``gui_qt`` / the vendored backend packages.
"""
import contextlib
import os

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon, QAction

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))


class ParacudaPlugin:
    """QGIS plugin entry object."""

    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.panel = None
        # True once the panel's default geometry has been applied, so a later
        # show/hide never overrides a size the user has chosen themselves.
        self._sized = False
        self.menu = "&PARACUDA-NG"
        # Prevent scikit-learn/joblib worker PROCESSES from relaunching the QGIS
        # executable (they would otherwise open many QGIS windows on multi-core runs).
        with contextlib.suppress(Exception):
            from .gui_qt.parallel import redirect_child_executable
            redirect_child_executable()

    # -- QGIS lifecycle ----------------------------------------------------
    def initGui(self):
        icon_path = os.path.join(PLUGIN_DIR, "icon.png")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()
        self.action = QAction(icon, "PARACUDA-NG", self.iface.mainWindow())
        self.action.setToolTip("PARACUDA-NG - spectral machine learning")
        self.action.setCheckable(True)
        self.action.triggered.connect(self._toggle_panel)

        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu(self.menu, self.action)

    def unload(self):
        if self.panel is not None:
            with contextlib.suppress(Exception):
                from .gui_qt import tooltips_qt
                tooltips_qt.uninstall(self.panel)
            with contextlib.suppress(Exception):
                self.iface.removeDockWidget(self.panel)
            self.panel.deleteLater()
            self.panel = None
        if self.action is not None:
            self.iface.removePluginMenu(self.menu, self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action = None

    # -- panel toggle ------------------------------------------------------
    def _toggle_panel(self, checked):
        if self.panel is None:
            self._create_panel()
        if checked:
            self.panel.show()
            self.panel.raise_()
            if not self._sized:
                # Geometry only sticks once the window actually exists, so the
                # default size is applied on the first show rather than at
                # construction time.
                self._sized = True
                self._apply_default_geometry()
        else:
            self.panel.hide()

    # Share of the QGIS main window the panel occupies when it first opens.
    _DEFAULT_WIDTH_FRAC = 0.90
    _DEFAULT_HEIGHT_FRAC = 0.77
    _DEFAULT_LEFT_FRAC = 0.035
    _DEFAULT_TOP_FRAC = 0.14

    def _apply_default_geometry(self):
        """Open the panel floating, large enough to show the whole wizard.

        Docked to the side the panel is forced to the full height of the dock
        area and a narrow strip of width, which left the 7-step wizard cramped.
        It opens floating at roughly nine-tenths of the QGIS window instead;
        it stays dockable, so dragging it to an edge still works.
        """
        with contextlib.suppress(Exception):
            mw = self.iface.mainWindow()
            geo = mw.geometry()
            self.panel.setFloating(True)
            width = max(1040, int(geo.width() * self._DEFAULT_WIDTH_FRAC))
            height = max(700, int(geo.height() * self._DEFAULT_HEIGHT_FRAC))
            # Never open larger than the window that hosts it.
            width = min(width, geo.width())
            height = min(height, geo.height())
            self.panel.resize(width, height)
            # Offset from the top-left, then pulled back so the panel stays
            # fully inside the window - on a small screen the offset alone
            # would push its bottom-right corner off the edge.
            x = geo.x() + max(0, int(geo.width() * self._DEFAULT_LEFT_FRAC))
            y = geo.y() + max(0, int(geo.height() * self._DEFAULT_TOP_FRAC))
            x = max(geo.x(), min(x, geo.x() + geo.width() - width))
            y = max(geo.y(), min(y, geo.y() + geo.height() - height))
            self.panel.move(x, y)

    def _create_panel(self):
        from .gui_qt.main_panel import ParacudaPanel
        self.panel = ParacudaPanel(self.iface, parent=self.iface.mainWindow())
        self._sized = False
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.panel)
        # Restrict where it may dock so it can't be dropped into the central map
        # area; the default geometry (applied on first show) floats it.
        with contextlib.suppress(Exception):
            self.panel.setAllowedAreas(
                Qt.DockWidgetArea.LeftDockWidgetArea
                | Qt.DockWidgetArea.RightDockWidgetArea)
        # Keep the toolbar toggle in sync when the user closes the dock via its X.
        self.panel.visibilityChanged.connect(
            lambda vis: self.action.setChecked(vis) if self.action else None
        )
