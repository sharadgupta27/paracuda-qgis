"""
worker.py
=========
Runs the analysis engine on a background ``QThread`` so QGIS stays responsive
(the desktop tool used Python threads + ``self.after``; here Qt's queued
signal/slot delivery marshals progress, log lines and figures back to the UI
thread).

Heavy scientific imports are deferred to :mod:`engine`, imported inside
``run()`` so merely opening the panel never pays for sklearn/matplotlib.
"""
from __future__ import annotations

from qgis.PyQt.QtCore import QThread, pyqtSignal


class AnalysisWorker(QThread):
    progressed = pyqtSignal(int, str)
    logged = pyqtSignal(str)
    plotted = pyqtSignal(str, object)     # (name, matplotlib Figure)
    finished_ok = pyqtSignal(object)      # save_state | None
    failed = pyqtSignal(str)

    def __init__(self, ctx, mode, output_path, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.mode = mode                  # "single" | "batch"
        self.output_path = output_path

    def run(self):
        try:
            from . import engine
            from .parallel import threaded_joblib
            ctx = self.ctx
            ctx.status = lambda msg: self.logged.emit(str(msg))
            ctx.progress = lambda val, msg="": self.progressed.emit(int(val), msg)
            ctx.plot = lambda name, fig: self.plotted.emit(name, fig)
            # Force joblib's threading backend so training never spawns worker
            # PROCESSES - inside QGIS those would relaunch the QGIS executable.
            with threaded_joblib(ctx.n_cores):
                if self.mode == "compositional":
                    engine.run_compositional(ctx, self.output_path)
                elif self.mode == "batch":
                    engine.run_batch(ctx, self.output_path)
                else:
                    engine.run_single(ctx, self.output_path)
            self.finished_ok.emit(ctx.save_state)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.failed.emit(f"{e}\n{traceback.format_exc()}")


class LoadFileWorker(QThread):
    """Reads a spreadsheet/CSV off the UI thread.

    A large spectral file took the best part of a minute to read; done on the
    UI thread that froze the whole panel with nothing to show for it.  The
    shared ``load_file`` reports progress through a callback, which is relayed
    here as a queued signal so the dialog's bar can move.

    ``reader`` overrides the default ``load_file`` - the panel passes
    ``controller.read_dataframe`` so an extension the fast loader does not claim
    still falls through to pandas.
    """

    progressed = pyqtSignal(float, str)   # fraction (<0 = indeterminate), text
    finished_ok = pyqtSignal(object)      # DataFrame
    failed = pyqtSignal(str)

    def __init__(self, path, sheet=None, reader=None, parent=None):
        super().__init__(parent)
        self.path = path
        self.sheet = sheet
        self.reader = reader

    def run(self):
        try:
            def report(frac, msg):
                self.progressed.emit(-1.0 if frac is None else float(frac),
                                     str(msg))
            if self.reader is not None:
                df = self.reader(self.path, progress=report)
            else:
                from ..utils.data_converter import load_file
                df = load_file(self.path, sheet=self.sheet, progress=report)
            self.finished_ok.emit(df)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


def load_dataframe_async(parent, path, on_ok, sheet=None, reader=None,
                         on_fail=None):
    """Read ``path`` on a worker thread behind a modal progress dialog.

    ``on_ok(df)`` runs on the UI thread once the read finishes; ``on_fail(msg)``
    (default: a critical message box) runs if it does not.  Returns the worker,
    which the caller must keep a reference to - a QThread that goes out of scope
    is destroyed mid-run.
    """
    import os

    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtWidgets import QMessageBox, QProgressDialog

    prog = QProgressDialog(f"Opening {os.path.basename(path)}…", "", 0, 0, parent)
    prog.setWindowTitle("Loading data")
    prog.setCancelButton(None)          # the read owns its own lifetime
    prog.setWindowModality(Qt.WindowModality.WindowModal)
    prog.setMinimumDuration(0)
    prog.setAutoClose(False)
    prog.setAutoReset(False)
    prog.show()

    def on_progress(fraction, message):
        if message:
            prog.setLabelText(message)
        if fraction < 0:
            prog.setRange(0, 0)          # indeterminate
        else:
            prog.setRange(0, 100)
            prog.setValue(int(max(0.0, min(1.0, fraction)) * 100))

    def ok(df):
        prog.close()
        on_ok(df)

    def fail(msg):
        prog.close()
        if on_fail is not None:
            on_fail(msg)
        else:
            QMessageBox.critical(parent, "Load error", f"Failed to load file: {msg}")

    worker = LoadFileWorker(path, sheet, reader, parent)
    worker.progressed.connect(on_progress)
    worker.finished_ok.connect(ok)
    worker.failed.connect(fail)
    worker.start()
    return worker


class ReadImageWorker(QThread):
    """Reads a geospatial image cube off the UI thread.

    A hyperspectral scene is gigabytes; reading it on the UI thread froze QGIS
    for the whole read.  Emits the ``read_image`` 5-tuple on success.
    """

    finished_ok = pyqtSignal(object)      # (data, meta, wavelengths, fwhms, info)
    failed = pyqtSignal(str)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            from . import predict
            self.finished_ok.emit(predict.read_image(self.path))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))


class PredictImageWorker(QThread):
    """Runs whole-image prediction (resample→preprocess→predict→write) off-thread."""

    progressed = pyqtSignal(int, str)
    logged = pyqtSignal(str)
    finished_ok = pyqtSignal(object)     # dict result | None
    failed = pyqtSignal(str)

    def __init__(self, bundle, image_data, image_wavelengths, image_meta,
                 out_path, band_name, resample, mask_background, export_cube,
                 image_path=None, interleave=None, uncertainty=None, cmap='viridis',
                 parent=None):
        super().__init__(parent)
        self.bundle = bundle
        self.image_data = image_data
        self.image_wavelengths = image_wavelengths
        self.image_meta = image_meta
        self.out_path = out_path
        self.band_name = band_name
        self.resample = resample
        self.mask_background = mask_background
        self.export_cube = export_cube
        self.image_path = image_path
        self.interleave = interleave
        self.uncertainty = uncertainty     # settings dict, or None = off
        self.cmap = cmap

    def run(self):
        try:
            from . import predict
            from .parallel import threaded_joblib
            self.progressed.emit(10, "Processing image…")
            with threaded_joblib(1):
                (predictions, original_shape, valid_mask, resampled_cube,
                 target_wl) = predict.predict_image(
                    self.bundle, self.image_data, self.image_wavelengths,
                    resample=self.resample, mask_background=self.mask_background,
                    return_cube=self.export_cube,
                    status=lambda m: self.logged.emit(str(m)),
                    with_uncertainty=self.uncertainty is not None)
            unc_outputs = None
            if self.uncertainty is not None:
                import numpy as np
                unc_outputs = predictions
                predictions = np.asarray(unc_outputs)[:, 0]
            n_bg = int((~valid_mask).sum()) if valid_mask is not None else 0
            if n_bg:
                self.logged.emit(f"  ↳ Masked {n_bg} background/no-data pixel(s).")
            from ..utils import image_processing as _imgproc
            for msg in _imgproc.last_warnings:
                self.logged.emit(f"  ⚠ {msg}")
            self.progressed.emit(70, "Writing prediction…")
            predicted_image = predict.write_prediction_image(
                predictions, original_shape, self.image_meta, self.out_path,
                self.band_name, valid_mask)

            unc_path, unc_figs = None, []
            if unc_outputs is not None:
                self.progressed.emit(80, "Writing uncertainty…")
                try:
                    unc_path, unc_figs = predict.write_image_uncertainty(
                        self.bundle, unc_outputs, original_shape, valid_mask,
                        self.image_meta, self.out_path,
                        self.bundle.selected_property or "value", self.uncertainty,
                        cmap=self.cmap, status=lambda m: self.logged.emit(str(m)))
                except Exception as ue:  # noqa: BLE001
                    self.logged.emit(f"  ⚠ Image uncertainty export failed: {ue}")

            cube_path = None
            if self.export_cube and resampled_cube is not None:
                try:
                    from ..utils.image_processing import save_cube_image
                    base = self.out_path.rsplit(".", 1)
                    cube_path = (base[0] + "_resampled." + base[1]) if len(base) == 2 \
                        else self.out_path + "_resampled"
                    save_cube_image(resampled_cube, original_shape, target_wl,
                                    self.bundle.training_input_fwhms or self.bundle.new_fwhms,
                                    self.image_meta, cube_path,
                                    interleave=self.interleave,
                                    src_image_path=self.image_path)
                    self.logged.emit(f"  ↳ Resampled cube exported: {cube_path}")
                except Exception as ce:  # noqa: BLE001
                    self.logged.emit(f"  ↳ Could not export resampled cube: {ce}")

            self.progressed.emit(100, "Prediction saved")
            self.finished_ok.emit({
                'predicted_image': predicted_image,
                'out_path': self.out_path,
                'cube_path': cube_path,
                'uncertainty_path': unc_path,
                'uncertainty_figures': unc_figs,
            })
        except Exception as e:  # noqa: BLE001
            import traceback
            self.failed.emit(f"{e}\n{traceback.format_exc()}")
