"""
PARACUDA-NG - a QGIS plugin for spectral machine learning.

QGIS calls :func:`classFactory` when the plugin is loaded; it returns the plugin
object that wires the toolbar / menu and opens the PARACUDA-NG dock panel.

The heavy scientific backend (preprocessing / models / validation / utils) is the
same toolkit-agnostic code as the PARACUDA-NG desktop tool, vendored into this
folder so the plugin installs standalone.
"""


# noinspection PyPep8Naming
def classFactory(iface):  # pragma: no cover - entry point exercised by QGIS
    """Load ParacudaPlugin.

    :param iface: A QGIS interface instance (``qgis.gui.QgisInterface``).
    """
    from .paracuda_plugin import ParacudaPlugin
    return ParacudaPlugin(iface)
