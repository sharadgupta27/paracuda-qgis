"""
dialogs.py
==========
Modal dialogs for PARACUDA-NG - the Qt equivalents of the Tkinter ``Toplevel``
windows in ``gui/data_io_mixin`` and ``gui/dialogs_mixin``.

Phase 2 provides the multi-select Property Selection dialog; the Model Selection,
Randomization and Harmonization dialogs are added in later phases.
"""
from __future__ import annotations

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPushButton, QDialogButtonBox,
)


class MultiSelectDialog(QDialog):
    """Generic multi-select list (desktop: ``select_soil_property`` /
    ``select_models``)."""

    def __init__(self, items, preselected=None, parent=None,
                 title="Select", header="Select one or more items:"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(400, 360)
        preselected = set(preselected or [])

        v = QVBoxLayout(self)
        head = QLabel(header)
        head.setStyleSheet("font-weight: bold;")
        v.addWidget(head)

        self.listw = QListWidget()
        self.listw.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        for it in items:
            item = QListWidgetItem(str(it))
            self.listw.addItem(item)
            if it in preselected:
                item.setSelected(True)
        v.addWidget(self.listw, 1)

        btn_row = QHBoxLayout()
        b_all = QPushButton("Select All")
        b_all.setProperty("variant", "ghost")
        b_all.clicked.connect(self.listw.selectAll)
        b_none = QPushButton("Clear All")
        b_none.setProperty("variant", "ghost")
        b_none.clicked.connect(self.listw.clearSelection)
        btn_row.addWidget(b_all)
        btn_row.addWidget(b_none)
        btn_row.addStretch(1)
        v.addLayout(btn_row)

        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Confirm Selection")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def selected(self):
        return [i.text() for i in self.listw.selectedItems()]


def PropertySelectionDialog(properties, preselected=None, parent=None):
    """Backwards-compatible helper: property-flavoured MultiSelectDialog."""
    return MultiSelectDialog(
        properties, preselected=preselected, parent=parent,
        title="Select Properties", header="Select one or more properties:")
