"""
predict.py
==========
Model view / save / load and the tabular + image prediction logic - a
toolkit-agnostic port of ``gui/data_io_mixin`` (``view_model``, ``load_model``,
``predict_unknown_csv``, ``save_prediction``).

A :class:`ModelBundle` wraps the desktop-format ``model_data`` dict (produced by
the engine at train time or read from a ``.joblib`` file) and exposes the fields
the prediction paths need, with the same legacy fallbacks the desktop used.
"""
from __future__ import annotations

import os
import numpy as np
import joblib

from ..preprocessing.data_processing import (
    safe_interpolate_spectra, resample_spectra, preprocess_spectra,
    parse_exclude_ranges, normalize_resample_method,
)
from ..utils.image_processing import (
    read_geospatial_image, process_image_for_prediction, save_prediction_image,
    save_cube_image, open_image_filetypes,
)
from ..utils.file_operations import (
    save_unknown_predictions_to_excel, save_resampled_tabular_to_excel,
)


class ModelBundle:
    """View onto a loaded/trained ``model_data`` dict."""

    def __init__(self, data: dict):
        self.data = data
        self.model = data.get('model')
        self.pca_component = data.get('pca_component')
        self.scaler_X = data.get('scaler_X')
        self.scaler_y = data.get('scaler_y')
        self.wavelengths = data.get('wavelengths')
        self.filtered_wavelengths = data.get('filtered_wavelengths')
        self.new_wavelengths = data.get('new_wavelengths')
        self.new_fwhms = data.get('new_fwhms')
        self.training_input_fwhms = data.get('training_input_fwhms', self.new_fwhms)
        self.resample_method = normalize_resample_method(
            data.get('resample_method', 'Linear Interpolation'))
        self.srf_table = data.get('srf_table')
        self.custom_fwhm_table = data.get('custom_fwhm_table')
        self.exclude_ranges = data.get('exclude_ranges', []) or []
        self.model_type = data.get('model_type', 'model')
        self.preprocessing = data.get('preprocessing', 'No Preprocessing')
        self.preprocessing_kwargs = data.get('preprocessing_kwargs', {}) or {}
        self.selected_property = data.get('selected_property')
        # compositional (CLR/ALR/ILR) bundle fields
        self.compositional = bool(data.get('compositional'))
        self.parts = data.get('parts') or []
        self.total = data.get('total', 100.0)
        self.transform = data.get('transform')
        self.coord_models = data.get('coord_models') or []
        self.coord_scalers_y = data.get('coord_scalers_y') or []

    @property
    def has_resampling(self):
        return self.new_wavelengths is not None and len(self.new_wavelengths) > 0


def load_bundle(path: str) -> dict:
    return joblib.load(path)


def save_bundle(data: dict, path: str) -> None:
    joblib.dump(data, path)


def view_text(bundle: ModelBundle) -> str:
    """Human-readable model properties (desktop ``view_model``)."""
    if bundle.compositional:
        lines = [
            "Compositional Model Properties:", "",
            f"Transform: {bundle.transform}",
            f"Parts: {', '.join(bundle.parts)} (sum to {bundle.total:.0f}%)",
            f"Model Type: {bundle.model_type}",
            f"Preprocessing: {bundle.preprocessing}",
        ]
        if bundle.new_wavelengths is not None:
            lines.append(f"Resampling: {bundle.resample_method} "
                         f"→ {len(bundle.new_wavelengths)} bands")
        return "\n".join(lines)
    if bundle.new_wavelengths is not None:
        n_features = len(bundle.new_wavelengths)
    elif bundle.filtered_wavelengths is not None:
        n_features = len(bundle.filtered_wavelengths)
    elif bundle.wavelengths:
        n_features = len(bundle.wavelengths)
    else:
        n_features = "Unknown"
    lines = [
        "Model Properties:", "",
        f"Model Type: {bundle.model_type}",
        f"Property: {bundle.selected_property}",
        f"Preprocessing: {bundle.preprocessing}",
        f"Number of Input Features: {n_features}",
    ]
    if bundle.new_wavelengths is not None:
        lines.append(f"Resampling: {bundle.resample_method} "
                     f"→ {len(bundle.new_wavelengths)} bands")
    params = bundle.data.get('model_parameters')
    if params:
        lines.append("")
        lines.append("Parameters: " + ", ".join(f"{k}={v}" for k, v in params.items()))
    return "\n".join(str(x) for x in lines)


def image_matches_grid(img_wl, model_wl) -> bool:
    """True when *img_wl* already coincides with *model_wl* (desktop
    ``_image_matches_model_grid``)."""
    try:
        if not img_wl or model_wl is None or len(img_wl) != len(model_wl):
            return False
        a = np.sort(np.asarray([float(w) for w in img_wl], dtype=float))
        b = np.sort(np.asarray([float(w) for w in model_wl], dtype=float))
        tol = max(0.5, 0.1 * float(np.min(np.diff(b)))) if b.size >= 2 else 0.5
        return bool(np.all(np.abs(a - b) <= tol))
    except Exception:
        return False


# ------------------------------------------------------------------ tabular
def _prepare_unknown(bundle, unknown_df, wl_nm, wl_cols, resample, status):
    """Align → filter → resample → preprocess → scale the unknown spectra to the
    model's input space.  Returns ``(X_scaled, export_matrix, export_wl)``."""
    wl_cols = [c for c in wl_cols if c in unknown_df.columns]
    wl_nm = [w for c, w in zip(list(wl_cols), list(wl_nm)) if c in wl_cols] \
        if len(wl_cols) == len(wl_nm) else list(wl_nm)[:len(wl_cols)]
    X = unknown_df[wl_cols].values.astype(float)

    model_wl = [float(w) for w in bundle.wavelengths]
    if len(wl_nm) != len(model_wl) or not np.allclose(
            sorted(wl_nm), sorted(model_wl), atol=2.0):
        model_wl_arr = np.asarray(model_wl, dtype=float)
        lo, hi = min(wl_nm), max(wl_nm)
        target_wl = model_wl_arr[(model_wl_arr >= lo) & (model_wl_arr <= hi)]
        if len(target_wl) == 0:
            raise ValueError("The unknown data's wavelength range does not overlap "
                             "the model's training wavelengths.")
        X = safe_interpolate_spectra(X, wl_nm, target_wl)
        current_wl = list(target_wl)
    else:
        current_wl = wl_nm

    if bundle.filtered_wavelengths is not None and len(bundle.filtered_wavelengths) > 0:
        lo = min(bundle.filtered_wavelengths)
        hi = max(bundle.filtered_wavelengths)
        excl = parse_exclude_ranges(bundle.exclude_ranges)

        def _kept(w):
            return (lo <= w <= hi) and not any(a <= w <= b for a, b in excl)
        idx = [i for i, w in enumerate(current_wl) if _kept(w)]
        X = X[:, idx]
        filt_wl = [current_wl[i] for i in idx]
    else:
        filt_wl = current_wl

    export_wl = filt_wl
    if bundle.has_resampling and resample and not image_matches_grid(
            filt_wl, bundle.new_wavelengths):
        X = resample_spectra(X, filt_wl, bundle.new_wavelengths,
                             method=bundle.resample_method, fwhms=bundle.new_fwhms,
                             srf_table=bundle.srf_table)
        export_wl = bundle.new_wavelengths
        status(f"  ↳ Applied resampling: {bundle.resample_method} → "
               f"{len(bundle.new_wavelengths)} bands.")

    export_matrix = X.copy()

    method = bundle.preprocessing
    if method not in ("No Preprocessing", "Spectral Outlier Removal", ""):
        X = preprocess_spectra(X, method, **bundle.preprocessing_kwargs)
    status(f"  ↳ Preprocessing applied (from model): {method}")

    X_scaled = bundle.scaler_X.transform(X)
    if bundle.pca_component is not None:
        X_scaled = bundle.pca_component.transform(X_scaled)
    return X_scaled, export_matrix, export_wl


def predict_tabular(bundle: ModelBundle, unknown_df, wl_nm, wl_cols,
                    wavelength_unit, resample: bool, status=lambda m: None):
    """Predict a single property for unknown tabular data.  Returns
    ``(predictions, export_matrix, export_wl)``."""
    X_scaled, export_matrix, export_wl = _prepare_unknown(
        bundle, unknown_df, wl_nm, wl_cols, resample, status)
    y_pred_scaled = bundle.model.predict(X_scaled)
    predictions = bundle.scaler_y.inverse_transform(
        np.asarray(y_pred_scaled).ravel().reshape(-1, 1)).ravel()
    return predictions, export_matrix, export_wl


def predict_composition_tabular(bundle: ModelBundle, unknown_df, wl_nm, wl_cols,
                                resample: bool, status=lambda m: None):
    """Predict a closed composition (parts sum to the bundle total) for unknown
    tabular data.  Returns ``(comp2d, parts)`` where ``comp2d`` is (n, D)."""
    X_scaled, _em, _ew = _prepare_unknown(
        bundle, unknown_df, wl_nm, wl_cols, resample, status)
    from ..preprocessing.compositional import inverse as comp_inverse
    Z = np.column_stack([
        sy.inverse_transform(np.asarray(m.predict(X_scaled)).reshape(-1, 1)).ravel()
        for m, sy in zip(bundle.coord_models, bundle.coord_scalers_y)])
    comp = comp_inverse(Z, bundle.transform, total=bundle.total)
    return comp, bundle.parts


def save_tabular_predictions(out_path, unknown_df, predictions, prop, model_type,
                             wavelength_unit):
    save_unknown_predictions_to_excel(out_path, unknown_df, predictions, prop,
                                      model_type, wavelength_unit)


# -------------------------------------------------------------------- image
def read_image(path):
    """Read a geospatial image (returns image_data, meta, wavelengths, fwhms, info)."""
    return read_geospatial_image(path)


def predict_image(bundle: ModelBundle, image_data, image_wavelengths,
                  resample: bool, mask_background: bool, return_cube: bool,
                  status=lambda m: None):
    """Resample→preprocess→predict a whole image cube (desktop ``save_prediction``
    core).  Returns (predictions, original_shape, valid_mask, resampled_cube,
    target_wl)."""
    pca = bundle.pca_component
    model = bundle.model
    scaler_y = bundle.scaler_y

    def _predict_chunk(scaled_block):
        Xb = pca.transform(scaled_block) if pca is not None else scaled_block
        ps = np.asarray(model.predict(Xb)).reshape(-1, 1)
        return scaler_y.inverse_transform(ps).ravel()

    img_wl = image_wavelengths if image_wavelengths is not None else bundle.wavelengths
    return process_image_for_prediction(
        image_data, img_wl, bundle.preprocessing, bundle.scaler_X,
        bundle.filtered_wavelengths, bundle.new_wavelengths,
        preprocess_kwargs=dict(bundle.preprocessing_kwargs),
        resample_method=bundle.resample_method, new_fwhms=bundle.new_fwhms,
        srf_table=bundle.srf_table, resample=resample,
        mask_background=mask_background, return_cube=return_cube,
        predict_fn=_predict_chunk)


def write_prediction_image(predictions, original_shape, image_meta, out_path,
                           band_name, valid_mask):
    return save_prediction_image(predictions, original_shape, image_meta, out_path,
                                 band_name=band_name, valid_mask=valid_mask)
