"""
apply_ui.py
===========
The ⑦ Apply wizard step: model management (save / load / view), tabular
prediction, and image prediction with **QGIS raster-layer integration** - pick a
loaded raster layer (or a file), predict, and add the result back as a new QGIS
layer.  Port of the Apply controls + handlers from ``gui/data_io_mixin`` /
``gui/layout_mixin``.
"""
from __future__ import annotations

import contextlib
import os

from qgis.PyQt.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox, QPushButton,
    QCheckBox, QComboBox, QFileDialog, QMessageBox,
)

try:
    from qgis.gui import QgsMapLayerComboBox
    from qgis.core import QgsMapLayerProxyModel
    _HAS_QGIS_GUI = True
except Exception:  # pragma: no cover
    _HAS_QGIS_GUI = False

COLORMAPS = ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'RdYlGn', 'Spectral']


def _raster_filter():
    """The "raster layers only" filter, across the QGIS versions we support.

    QGIS 3.34 moved this enum to ``Qgis.LayerFilter`` and left the nested
    ``Filter`` scope behind as a monkeypatched alias, so the scoped form is the
    right one from 3.34 through QGIS 4.  QGIS 3.30-3.33 - still inside our
    ``qgisMinimumVersion`` - carries the members unscoped on the proxy-model
    class itself, which is why the fallback has to stay.  It is reached with
    getattr because plugins.qgis.org's Qt6 checker reads the literal unscoped
    attribute as an error even inside a branch that can never run on Qt6.
    """
    scoped = getattr(QgsMapLayerProxyModel, 'Filter', None)
    if scoped is not None:
        return scoped.RasterLayer
    return getattr(QgsMapLayerProxyModel, 'RasterLayer')


class ApplyUI:
    """Builds and drives the Apply page."""

    def __init__(self, panel):
        self.panel = panel
        self.worker = None
        self._last_out_path = None

    # ----------------------------------------------------------------- build
    def build(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 10, 10, 10)

        intro = QLabel("A trained model + its resampling is re-applied here to a "
                       "multispectral or hyperspectral image, or an unknown tabular "
                       "dataset. Save or load a model, then predict.")
        intro.setObjectName("Hint")
        intro.setWordWrap(True)
        v.addWidget(intro)

        # -- Model Management --
        mbox = QGroupBox("Model Management")
        mh = QHBoxLayout(mbox)
        self.btn_save = QPushButton("💾 Save")
        self.btn_save.clicked.connect(self.save_model)
        self.btn_save.setEnabled(False)
        self.btn_load = QPushButton("📂 Load")
        self.btn_load.clicked.connect(self.load_model)
        self.btn_view = QPushButton("ℹ View")
        self.btn_view.clicked.connect(self.view_model)
        self.btn_view.setEnabled(False)
        mh.addWidget(self.btn_save)
        mh.addWidget(self.btn_load)
        mh.addWidget(self.btn_view)
        v.addWidget(mbox)

        # -- Tabular Prediction --
        tbox = QGroupBox("Tabular Prediction")
        tv = QVBoxLayout(tbox)
        self.chk_tabular = QCheckBox("Apply on Tabular Data")
        self.chk_tabular.toggled.connect(self._sync_tabular)
        tv.addWidget(self.chk_tabular)
        self.chk_export_tab = QCheckBox("Export resampled data (to validate resampling)")
        tv.addWidget(self.chk_export_tab)
        trow = QHBoxLayout()
        self.btn_load_tab = QPushButton("📂 Load Excel")
        self.btn_load_tab.clicked.connect(self.load_tabular)
        self.btn_check_tab = QPushButton("🔍 Check Excel")
        self.btn_check_tab.clicked.connect(self.check_tabular)
        self.btn_predict_tab = QPushButton("📊 Predict")
        self.btn_predict_tab.clicked.connect(self.predict_tabular)
        for b in (self.btn_load_tab, self.btn_check_tab, self.btn_predict_tab):
            b.setEnabled(False)
            trow.addWidget(b)
        tv.addLayout(trow)
        v.addWidget(tbox)

        # -- Image Processing --
        ibox = QGroupBox("Image Processing")
        iv = QVBoxLayout(ibox)
        self.chk_image = QCheckBox("Apply on Image")
        self.chk_image.toggled.connect(self._sync_image)
        iv.addWidget(self.chk_image)

        src = QHBoxLayout()
        src.addWidget(QLabel("QGIS layer:"))
        if _HAS_QGIS_GUI:
            self.layer_combo = QgsMapLayerComboBox()
            self.layer_combo.setFilters(_raster_filter())
            self.layer_combo.setAllowEmptyLayer(True)
            src.addWidget(self.layer_combo, 1)
        else:
            self.layer_combo = None
            src.addWidget(QLabel("(QGIS layer picker unavailable)"), 1)
        iv.addLayout(src)

        self.chk_add_to_qgis = QCheckBox("Add prediction result to QGIS as a new layer")
        self.chk_add_to_qgis.setChecked(True)
        iv.addWidget(self.chk_add_to_qgis)
        self.chk_mask_bg = QCheckBox("Mask background / no-data pixels (skip NaN, zero & extreme)")
        self.chk_mask_bg.setChecked(True)
        iv.addWidget(self.chk_mask_bg)
        self.chk_export_cube = QCheckBox("Export resampled cube (to validate resampling)")
        iv.addWidget(self.chk_export_cube)

        irow = QHBoxLayout()
        self.btn_load_img = QPushButton("📁 Load")
        self.btn_load_img.clicked.connect(self.load_image)
        self.btn_predict_img = QPushButton("🔮 Predict")
        self.btn_predict_img.clicked.connect(self.predict_image)
        self.btn_view_img = QPushButton("👁 View")
        self.btn_view_img.clicked.connect(self.view_image)
        for b in (self.btn_load_img, self.btn_predict_img, self.btn_view_img):
            b.setEnabled(False)
            irow.addWidget(b)
        iv.addLayout(irow)

        crow = QHBoxLayout()
        crow.addWidget(QLabel("Colormap:"))
        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(COLORMAPS)
        self.combo_cmap.setEnabled(False)
        self.combo_cmap.currentTextChanged.connect(self._on_cmap_change)
        crow.addWidget(self.combo_cmap, 1)
        iv.addLayout(crow)
        v.addWidget(ibox)
        v.addStretch(1)

        self._sync_tabular()
        self._sync_image()
        return page

    # -------------------------------------------------------- enable/disable
    def on_model_available(self):
        self.btn_save.setEnabled(self.panel.save_state is not None)
        self.btn_view.setEnabled(self.panel.bundle is not None)
        self._sync_tabular()
        self._sync_image()

    def _model_ready(self):
        return self.panel.bundle is not None

    def _sync_tabular(self, *_):
        on = self.chk_tabular.isChecked()
        self.btn_load_tab.setEnabled(on)
        self.btn_check_tab.setEnabled(on)
        self.btn_predict_tab.setEnabled(
            on and self.panel.tabular_df is not None and self._model_ready())
        if hasattr(self.panel, "flow"):
            self.panel.refresh_flow()

    def _sync_image(self, *_):
        on = self.chk_image.isChecked()
        self.btn_load_img.setEnabled(on)
        self.combo_cmap.setEnabled(on)
        self.btn_predict_img.setEnabled(
            on and self.panel.image_data is not None and self._model_ready())
        self.btn_view_img.setEnabled(self.panel.predicted_image is not None)
        if hasattr(self.panel, "flow"):
            self.panel.refresh_flow()

    # ------------------------------------------------------- model mgmt
    def save_model(self):
        panel = self.panel
        if panel.save_state is None:
            QMessageBox.warning(panel, "Warning", "Please train or load a model first")
            return
        from . import predict
        prop = panel.save_state.get('selected_property') or "model"
        mtype = panel.save_state.get('model_type') or "model"
        default = f"{panel.save_state.get('input_filename', 'data')}_{prop}_{mtype}.joblib"
        path, _ = QFileDialog.getSaveFileName(
            panel, "Save model", default, "Joblib files (*.joblib)")
        if not path:
            return
        predict.save_bundle(panel.save_state, path)
        panel.model_basename = os.path.splitext(os.path.basename(path))[0]
        panel.append_status(f"Model saved to: {path}")

    def load_model(self):
        panel = self.panel
        path, _ = QFileDialog.getOpenFileName(
            panel, "Load model", filter="Joblib files (*.joblib);;All files (*.*)")
        if not path:
            return
        from . import predict
        try:
            data = predict.load_bundle(path)
            panel.load_bundle_dict(data)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(panel, "Error", f"Failed to load model: {e}")
            return
        panel.model_basename = os.path.splitext(os.path.basename(path))[0]
        panel.append_status(f"Model loaded from: {path}")
        if panel.bundle.has_resampling:
            panel.append_status(
                f"  ↳ Model resampling: {panel.bundle.resample_method}, "
                f"{len(panel.bundle.new_wavelengths)} target bands.")
        self.on_model_available()

    def view_model(self):
        panel = self.panel
        if panel.bundle is None:
            QMessageBox.warning(panel, "Warning", "No model loaded")
            return
        from . import predict
        QMessageBox.information(panel, "Model Properties",
                                predict.view_text(panel.bundle))

    # ------------------------------------------------------- tabular predict
    def load_tabular(self):
        panel = self.panel
        path, _ = QFileDialog.getOpenFileName(
            panel, "Select unknown data file", filter="Data files (*.xlsx *.xls *.csv)")
        if not path:
            return
        from . import controller
        from .worker import load_dataframe_async
        from ..preprocessing.data_processing import detect_wavelength_unit

        def on_ok(df):
            raw = [c for c in df.columns
                   if str(c).replace('.', '', 1).replace('-', '', 1).isdigit()]
            if not raw:
                QMessageBox.critical(panel, "Error",
                                     "No numeric wavelength columns found.")
                return
            unit, wl_nm = detect_wavelength_unit([float(c) for c in raw])
            if unit == "μm":
                rename = {c: str(w) for c, w in zip(raw, wl_nm)}
                df.rename(columns=rename, inplace=True)
                cols = list(rename.values())
            else:
                cols = list(raw)
            panel.tabular_df = df
            panel.tabular_wl_nm = list(wl_nm)
            panel.tabular_wl_cols = cols
            panel.tabular_file_path = path
            panel.append_status(f"[Tabular] Loaded {os.path.basename(path)} - "
                                f"{len(df)} samples, {len(wl_nm)} wavelengths ({unit}).")
            self._sync_tabular()

        # Read off the UI thread behind a progress dialog; keep the worker
        # referenced so the QThread is not destroyed mid-run.
        self._tabular_loader = load_dataframe_async(
            panel, path, on_ok, reader=controller.read_dataframe)

    def check_tabular(self):
        panel = self.panel
        if panel.tabular_df is None:
            QMessageBox.warning(panel, "Warning", "Load an unknown data file first.")
            return
        wl = panel.tabular_wl_nm or []
        info = (f"Unknown data file: {os.path.basename(panel.tabular_file_path)}\n"
                f"Samples: {len(panel.tabular_df)}\n"
                f"Wavelengths: {len(wl)}"
                + (f" ({min(wl):.1f}–{max(wl):.1f} nm)" if wl else "") + "\n"
                f"Model loaded: {'Yes' if panel.bundle is not None else 'No'}")
        QMessageBox.information(panel, "Unknown Data Info", info)

    def predict_tabular(self):
        panel = self.panel
        if panel.bundle is None:
            QMessageBox.warning(panel, "Warning", "Load or train a model first.")
            return
        if panel.tabular_df is None:
            QMessageBox.warning(panel, "Warning", "Load an unknown data file first.")
            return
        from . import predict
        bundle = panel.bundle
        resample = self._resolve_resample(bundle, panel.tabular_wl_nm, "unknown data")

        # Compositional model → write one column per part (parts sum to total).
        if bundle.compositional:
            try:
                comp, parts = predict.predict_composition_tabular(
                    bundle, panel.tabular_df, panel.tabular_wl_nm,
                    panel.tabular_wl_cols, resample=resample, status=panel.append_status)
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(panel, "Prediction Error", str(e))
                return
            out_df = panel.tabular_df.copy()
            for d, p in enumerate(parts):
                out_df[f"Predicted_{p}"] = comp[:, d]
            out_df["Predicted_sum"] = comp.sum(axis=1)
            base = os.path.splitext(os.path.basename(panel.tabular_file_path))[0]
            default = f"{base}_predicted_composition.xlsx"
            out, _ = QFileDialog.getSaveFileName(
                panel, "Save compositional predictions", default, "Excel files (*.xlsx)")
            if not out:
                return
            out_df.to_excel(out, index=False)
            panel.append_status(f"Compositional predictions saved: {out}")
            QMessageBox.information(panel, "Done", f"Predictions saved to:\n{out}")
            return

        try:
            predictions, export_mtx, export_wl = predict.predict_tabular(
                bundle, panel.tabular_df, panel.tabular_wl_nm, panel.tabular_wl_cols,
                "nm", resample=resample, status=panel.append_status)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(panel, "Prediction Error", str(e))
            return
        import numpy as np
        panel.append_status(
            f"[Tabular prediction] n={len(predictions)}, "
            f"mean={np.mean(predictions):.4f}, std={np.std(predictions):.4f}")
        prop = bundle.selected_property or "property"
        base = os.path.splitext(os.path.basename(panel.tabular_file_path))[0]
        default = f"{base}_predicted_{panel.model_basename or bundle.model_type}.xlsx"
        out, _ = QFileDialog.getSaveFileName(
            panel, "Save predictions", default, "Excel files (*.xlsx)")
        if not out:
            return
        predict.save_tabular_predictions(out, panel.tabular_df, predictions, prop,
                                         bundle.model_type, "nm")
        panel.append_status(f"Predictions saved: {out}")
        if self.chk_export_tab.isChecked():
            from ..utils.file_operations import save_resampled_tabular_to_excel
            id_cols = [c for c in panel.tabular_df.columns
                       if c not in panel.tabular_wl_cols]
            rpath = os.path.join(os.path.dirname(out), f"{base}_resampled.xlsx")
            try:
                save_resampled_tabular_to_excel(
                    rpath, panel.tabular_df[id_cols], export_mtx, export_wl, "nm")
                panel.append_status(f"Resampled data exported: {rpath}")
            except Exception as ce:  # noqa: BLE001
                panel.append_status(f"Could not export resampled data: {ce}")
        QMessageBox.information(panel, "Done", f"Predictions saved to:\n{out}")

    # ------------------------------------------------------- image predict
    def load_image(self):
        panel = self.panel
        path = self._resolve_image_source()
        if not path:
            return
        from . import predict
        try:
            (panel.image_data, panel.image_meta, panel.image_wavelengths,
             panel.image_fwhms, info) = predict.read_image(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(panel, "Error", f"Failed to load image: {e}")
            return
        panel.image_path = path
        panel.image_interleave = info.get('interleave')
        panel.append_status(f"Loaded image: {path}")
        panel.append_status(f"Format: {info.get('driver')}  "
                           f"Shape (bands, rows, cols): {panel.image_data.shape}")
        if panel.image_wavelengths:
            wl = panel.image_wavelengths
            panel.append_status(f"Header wavelengths: {len(wl)} bands "
                               f"({wl[0]:.1f}–{wl[-1]:.1f} nm)")
        self._sync_image()

    def _resolve_image_source(self):
        """Prefer the selected QGIS raster layer; else a file dialog."""
        panel = self.panel
        if self.layer_combo is not None:
            layer = self.layer_combo.currentLayer()
            if layer is not None:
                src = layer.source().split("|")[0]
                if os.path.exists(src):
                    return src
                panel.append_status("Selected layer has no readable file source - "
                                    "choose a file instead.")
        from . import predict
        path, _ = QFileDialog.getOpenFileName(
            panel, "Load geospatial image",
            filter="Images (*.tif *.tiff *.img *.dat *.bil *.bip *.bsq *.hdr);;All files (*.*)")
        return path

    def predict_image(self):
        panel = self.panel
        if panel.image_data is None:
            QMessageBox.warning(panel, "Warning", "Load an image first")
            return
        if panel.bundle is None:
            QMessageBox.warning(panel, "Warning", "Load or train a model first")
            return
        bundle = panel.bundle
        img_wl = (panel.image_wavelengths
                  if panel.image_wavelengths
                  and len(panel.image_wavelengths) == panel.image_data.shape[0]
                  else None)
        resample = self._resolve_resample(bundle, img_wl, "image")

        base = os.path.splitext(os.path.basename(panel.image_path or "image"))[0]
        in_ext = os.path.splitext(panel.image_path or "")[1] or ".tif"
        default = f"{base}_predicted_{panel.model_basename or bundle.model_type}{in_ext}"
        out, _ = QFileDialog.getSaveFileName(
            panel, "Save prediction map", default,
            f"Same as input (*{in_ext});;GeoTIFF (*.tif *.tiff);;ENVI (*.dat *.bil *.bsq);;"
            "ERDAS Imagine (*.img);;All files (*.*)")
        if not out:
            return

        from .worker import PredictImageWorker
        panel.show_status_tab()
        panel.append_status("\n🔮 Predicting image…")
        self.btn_predict_img.setEnabled(False)
        band_name = f"Predicted {bundle.selected_property or 'value'}"
        self.worker = PredictImageWorker(
            bundle, panel.image_data, img_wl, panel.image_meta, out, band_name,
            resample, self.chk_mask_bg.isChecked(), self.chk_export_cube.isChecked(),
            image_path=panel.image_path, interleave=panel.image_interleave,
            parent=panel)
        self.worker.progressed.connect(panel.set_progress)
        self.worker.logged.connect(panel.append_status)
        self.worker.finished_ok.connect(self._on_image_done)
        self.worker.failed.connect(self._on_image_failed)
        self.worker.start()

    def _on_image_done(self, result):
        panel = self.panel
        self.btn_predict_img.setEnabled(True)
        if not result:
            return
        panel.predicted_image = result['predicted_image']
        out_path = result['out_path']
        self._last_out_path = out_path
        panel.append_status(f"Prediction saved to: {out_path}")
        # Add the result back to QGIS as a raster layer.
        if (self.chk_add_to_qgis.isChecked() and panel.iface is not None):
            try:
                name = os.path.splitext(os.path.basename(out_path))[0]
                layer = panel.iface.addRasterLayer(out_path, name)
                panel.append_status(f"  ↳ Added to QGIS: {name}")
                # Style it with the same colormap as the Visualization tab.
                if layer is not None and getattr(layer, "isValid", lambda: False)():
                    self._apply_layer_colormap(layer)
            except Exception as e:  # noqa: BLE001
                panel.append_status(f"  ↳ Could not add to QGIS: {e}")
        # Also render it in the Visualization tab.
        self._render_predicted()
        self.btn_view_img.setEnabled(True)

    def _on_image_failed(self, msg):
        panel = self.panel
        self.btn_predict_img.setEnabled(True)
        panel.append_status(f"✖ Image prediction failed: {msg}")
        QMessageBox.critical(panel, "Prediction failed", msg.splitlines()[0])

    def view_image(self):
        if self.panel.predicted_image is not None:
            self._render_predicted()

    def _render_predicted(self):
        panel = self.panel
        if panel.predicted_image is None:
            return
        import numpy as np
        from matplotlib.figure import Figure
        prop = (panel.bundle.selected_property if panel.bundle else None) or "value"
        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        masked = np.ma.masked_where(panel.predicted_image <= 0, panel.predicted_image)
        im = ax.imshow(masked, cmap=panel.colormap)
        fig.colorbar(im, ax=ax)
        ax.set_title(f"Predicted {prop}")
        panel.store_plot("Image Output", fig)

    def _on_cmap_change(self, name):
        self.panel.colormap = name
        if self.panel.predicted_image is not None:
            self._render_predicted()
            # Re-style the QGIS layer too, if one was added for this prediction.
            layer = self._find_prediction_layer()
            if layer is not None:
                self._apply_layer_colormap(layer)

    def _find_prediction_layer(self):
        """Locate the most recently added prediction raster layer, if present."""
        try:
            from qgis.core import QgsProject, QgsRasterLayer
        except Exception:
            return None
        out = getattr(self, "_last_out_path", None)
        if not out:
            return None
        for lyr in QgsProject.instance().mapLayers().values():
            if (isinstance(lyr, QgsRasterLayer)
                    and os.path.normcase(os.path.abspath(lyr.source().split("|")[0]))
                    == os.path.normcase(os.path.abspath(out))):
                return lyr
        return None

    def _apply_layer_colormap(self, layer):
        """Give *layer* a single-band pseudocolor renderer sampled from the active
        matplotlib colormap, stretched over the prediction's value range - so the
        QGIS layer matches the Visualization tab.  No-data pixels stay transparent
        (the raster is written with a -9999 no-data value)."""
        panel = self.panel
        try:
            import numpy as np
            import matplotlib
            from qgis.PyQt.QtGui import QColor
            from qgis.core import (QgsSingleBandPseudoColorRenderer,
                                   QgsColorRampShader, QgsRasterShader)

            arr = panel.predicted_image
            if arr is None:
                return
            valid = np.asarray(arr, dtype=float)
            valid = valid[np.isfinite(valid) & (valid > 0)]
            if valid.size == 0:
                return
            vmin, vmax = float(np.min(valid)), float(np.max(valid))
            if vmax <= vmin:
                vmax = vmin + 1e-6

            cmap = matplotlib.colormaps[panel.colormap]
            n = 32
            Item = QgsColorRampShader.ColorRampItem
            items = []
            for i in range(n + 1):
                t = i / n
                val = vmin + t * (vmax - vmin)
                r, g, b, _a = cmap(t)
                items.append(Item(val, QColor(int(r * 255), int(g * 255),
                                              int(b * 255)), f"{val:.3g}"))

            ramp = QgsColorRampShader(vmin, vmax)
            interp = getattr(QgsColorRampShader, "Interpolated", None)
            if interp is None:  # Qt6/newer API nests the enum
                interp = QgsColorRampShader.Type.Interpolated
            ramp.setColorRampType(interp)
            ramp.setColorRampItemList(items)

            shader = QgsRasterShader()
            shader.setRasterShaderFunction(ramp)
            renderer = QgsSingleBandPseudoColorRenderer(
                layer.dataProvider(), 1, shader)
            renderer.setClassificationMin(vmin)
            renderer.setClassificationMax(vmax)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
            if panel.iface is not None:
                with contextlib.suppress(Exception):
                    panel.iface.layerTreeView().refreshLayerSymbology(layer.id())
            panel.append_status(f"  ↳ Applied '{panel.colormap}' colormap to the "
                                f"QGIS layer ({vmin:.3g}–{vmax:.3g}).")
        except Exception as e:  # noqa: BLE001
            panel.append_status(f"  ↳ Could not apply colormap to layer: {e}")

    # ------------------------------------------------------------- helpers
    def _resolve_resample(self, bundle, source_wl, context):
        """Decide whether to re-apply the model's resampling to *source_wl*."""
        from . import predict
        if not bundle.has_resampling:
            return True
        if predict.image_matches_grid(source_wl, bundle.new_wavelengths):
            self.panel.append_status(
                f"  ↳ Resampling skipped - {context} already matches the model's "
                f"{len(bundle.new_wavelengths)}-band grid.")
            return False
        resp = QMessageBox.question(
            self.panel, "Apply Spectral Resampling?",
            f"This model was trained with resampling:\n"
            f"    • Method: {bundle.resample_method}\n"
            f"    • Target: {len(bundle.new_wavelengths)} bands\n\n"
            f"Apply the same resampling to the {context} before prediction?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        return resp == QMessageBox.StandardButton.Yes
