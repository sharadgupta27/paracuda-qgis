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
    parse_exclude_ranges, normalize_resample_method, fill_missing_spectra,
    upgrade_legacy_preprocess_kwargs, format_preprocess_kwargs,
)
from ..utils.image_processing import (
    read_geospatial_image, process_image_for_prediction, save_prediction_image,
    save_cube_image, open_image_filetypes, save_band_stack, tabular_scale_warning,
)
from ..utils.file_operations import (
    save_unknown_predictions_to_excel, save_resampled_tabular_to_excel,
    load_model_bundle,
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
        # Models saved before the continuum-removal fix are flagged so they keep
        # receiving the transform they were trained with.
        self.preprocessing_kwargs = upgrade_legacy_preprocess_kwargs(
            self.preprocessing, data.get('preprocessing_kwargs', {}) or {})
        self.selected_property = data.get('selected_property')
        # compositional (CLR/ALR/ILR) bundle fields
        self.compositional = bool(data.get('compositional'))
        self.parts = data.get('parts') or []
        self.total = data.get('total', 100.0)
        self.transform = data.get('transform')
        self.coord_models = data.get('coord_models') or []
        self.coord_scalers_y = data.get('coord_scalers_y') or []
        # Fitted interval model (validation.uncertainty.UncertaintyModel) or None.
        self.uncertainty = data.get('uncertainty')
        pipe = getattr(self.uncertainty, 'pipeline', None)
        if pipe is not None:
            pipe.preprocessing_kwargs = upgrade_legacy_preprocess_kwargs(
                pipe.preprocessing, pipe.preprocessing_kwargs)

    @property
    def has_resampling(self):
        return self.new_wavelengths is not None and len(self.new_wavelengths) > 0


def load_bundle(path: str) -> dict:
    # Also opens models saved by the desktop tool and the Python package.
    return load_model_bundle(path)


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
    lines.append("")
    lines.append(bundle.uncertainty.describe() if bundle.uncertainty is not None
                 else "Uncertainty: none (trained without uncertainty analysis)")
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
    model's input space.  Returns ``(X_scaled, export_matrix, export_wl,
    empty_rows)`` where ``X_scaled`` is BEFORE any PCA projection (callers apply
    ``pca_component``), ``export_matrix`` is the spectra on the model grid before
    preprocessing and ``empty_rows`` flags rows with no readable band (their
    predictions must be blanked)."""
    # Keep each column paired with ITS wavelength while dropping columns that
    # are absent from the frame (truncating the wavelength list instead would
    # shift every later wavelength onto the wrong column).
    if len(wl_cols) != len(wl_nm):
        raise ValueError(f"{len(wl_cols)} spectral columns but {len(wl_nm)} "
                         "wavelengths - reload the unknown-data file.")
    pairs = [(c, w) for c, w in zip(list(wl_cols), list(wl_nm))
             if c in unknown_df.columns]
    if not pairs:
        raise ValueError("Wavelength columns not found in the loaded file.")
    wl_cols = [c for c, _ in pairs]
    wl_nm = [w for _, w in pairs]
    import pandas as pd
    X = unknown_df[wl_cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    # Empty / non-numeric cells would abort the whole prediction; repair them
    # along each spectrum so every row keeps its place.
    X, empty_rows, n_filled = fill_missing_spectra(X)
    if n_filled:
        status(f"  ↳ Filled {n_filled} missing/invalid spectral cell(s) by "
               f"interpolation along the spectrum"
               + (f"; {int(empty_rows.sum())} row(s) have no valid band and are "
                  f"left unpredicted" if empty_rows.any() else "") + ".")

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
    scale_msg = tabular_scale_warning(X[~empty_rows], method, bundle.scaler_X)
    if scale_msg:
        status(f"  ⚠ {scale_msg}")
    if method not in ("No Preprocessing", "Spectral Outlier Removal", ""):
        X = preprocess_spectra(X, method, **bundle.preprocessing_kwargs)
    status(f"  ↳ Preprocessing applied (from model): {method}"
           + (f"  {format_preprocess_kwargs(bundle.preprocessing_kwargs)}"
              if bundle.preprocessing_kwargs else ""))

    X_scaled = bundle.scaler_X.transform(X)
    return X_scaled, export_matrix, export_wl, empty_rows


def predict_tabular(bundle: ModelBundle, unknown_df, wl_nm, wl_cols,
                    wavelength_unit, resample: bool, status=lambda m: None,
                    return_scaled=False):
    """Predict a single property for unknown tabular data.  Returns
    ``(predictions, export_matrix, export_wl)`` - plus the pre-PCA scaled
    matrix as a 4th element when ``return_scaled`` (for uncertainty)."""
    X_scaled, export_matrix, export_wl, empty_rows = _prepare_unknown(
        bundle, unknown_df, wl_nm, wl_cols, resample, status)
    X_model = (bundle.pca_component.transform(X_scaled)
               if bundle.pca_component is not None else X_scaled)
    y_pred_scaled = bundle.model.predict(X_model)
    predictions = bundle.scaler_y.inverse_transform(
        np.asarray(y_pred_scaled).ravel().reshape(-1, 1)).ravel()
    predictions[empty_rows] = np.nan
    if return_scaled:
        return predictions, export_matrix, export_wl, X_scaled
    return predictions, export_matrix, export_wl


def tabular_uncertainty(bundle: ModelBundle, X_scaled, X_raw, predictions, unknown_df,
                        wl_cols, out_path, prop, settings, status=lambda m: None):
    """Per-sample intervals for an unknown-data prediction (toolkit-free).

    Appends an 'Uncertainty' sheet (and stock / reference-validation sheets) to
    ``out_path`` and writes ``<out>_uncertainty.pdf``.  When the file carries the
    property column, the saved intervals are validated on it as an independent
    set.  Returns ``[(title, Figure), …]`` for the Visualization tab.
    """
    import pandas as pd
    from matplotlib.backends.backend_pdf import PdfPages
    from ..validation import uncertainty as U
    from ..validation import uncertainty_plots as UP
    um = bundle.uncertainty
    pred = um.predict(X_scaled, predictions, X_raw)
    frame = U.prediction_frame(pred, um)
    wl = set(wl_cols or [])
    id_cols = [c for c in unknown_df.columns if c not in wl]
    out_df = pd.concat([unknown_df[id_cols].reset_index(drop=True), frame], axis=1)
    figs = UP.tabular_figures(pred, um, prop)
    stock = None
    if settings.get('stock_enabled'):
        _k, sig = U.primary_sigma(pred, um)
        if sig is not None:
            stock = U.propagate_stock(pred['pred'], sig, settings)
            out_df = pd.concat([out_df, U.stock_frame(stock)], axis=1)
            figs += UP.stock_figures(stock, prop)
            for line in U.stock_summary_lines(stock):
                status(line)
    labelled = None
    if prop in unknown_df.columns:
        yref = pd.to_numeric(unknown_df[prop], errors='coerce').to_numpy(float)
        if np.isfinite(yref).sum() >= 5:
            labelled = U.evaluate_labelled(um, X_scaled, yref, X_raw, predictions,
                                           label="Prediction file (reference values)")
            for line in U.report_lines(labelled, prop):
                status(line)
            figs += UP.training_figures(labelled, prop, "independent validation")
    with pd.ExcelWriter(out_path, engine='openpyxl', mode='a',
                        if_sheet_exists='replace') as w:
        out_df.to_excel(w, sheet_name='Uncertainty', index=False)
        if stock is not None:
            U.stock_summary_frame(stock).to_excel(w, sheet_name='Stock_Summary', index=False)
    if labelled is not None:
        U.write_uncertainty_sheets(out_path, labelled, prefix='Ref_')
    pdf_path = os.path.splitext(out_path)[0] + "_uncertainty.pdf"
    with PdfPages(pdf_path) as pdf:
        for _t, f in figs:
            pdf.savefig(f, bbox_inches='tight')
    n_out = int(np.nansum(pred['ad_flag'])) if pred.get('ad_flag') is not None else 0
    status(f"  ✔ Uncertainty ({um.level:.0%}, "
           f"{', '.join(U.SHORT_NAMES[k] for k in um.available())}) added to the "
           f"'Uncertainty' sheet; report: {os.path.basename(pdf_path)}"
           + (f"; {n_out} sample(s) outside the calibration domain" if n_out else ""))
    return figs


def predict_composition_tabular(bundle: ModelBundle, unknown_df, wl_nm, wl_cols,
                                resample: bool, status=lambda m: None):
    """Predict a closed composition (parts sum to the bundle total) for unknown
    tabular data.  Returns ``(comp2d, parts)`` where ``comp2d`` is (n, D)."""
    X_scaled, _em, _ew, empty_rows = _prepare_unknown(
        bundle, unknown_df, wl_nm, wl_cols, resample, status)
    from ..preprocessing.compositional import inverse as comp_inverse
    Z = np.column_stack([
        sy.inverse_transform(np.asarray(m.predict(X_scaled)).reshape(-1, 1)).ravel()
        for m, sy in zip(bundle.coord_models, bundle.coord_scalers_y)])
    comp = comp_inverse(Z, bundle.transform, total=bundle.total)
    comp[empty_rows] = np.nan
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
                  status=lambda m: None, with_uncertainty=False):
    """Resample→preprocess→predict a whole image cube (desktop ``save_prediction``
    core).  Returns (predictions, original_shape, valid_mask, resampled_cube,
    target_wl).  With ``with_uncertainty`` (and an interval model in the bundle)
    ``predictions`` is ``(n_px, k)`` in ``bundle.uncertainty.image_band_names``
    order - column 0 is the prediction."""
    pca = bundle.pca_component
    model = bundle.model
    scaler_y = bundle.scaler_y
    um = bundle.uncertainty if with_uncertainty else None

    def _predict_chunk(scaled_block):
        Xb = pca.transform(scaled_block) if pca is not None else scaled_block
        ps = np.asarray(model.predict(Xb)).reshape(-1, 1)
        return scaler_y.inverse_transform(ps).ravel()

    if um is not None:
        status(f"  ↳ Per-pixel uncertainty: "
               f"{', '.join(str(k) for k in um.available())} ({um.level:.0%}).")

        def _predict_with_uncertainty(scaled_block, raw_block):
            return um.image_chunk(scaled_block, raw_block)

    img_wl = image_wavelengths if image_wavelengths is not None else bundle.wavelengths
    if img_wl is None or len(img_wl) != image_data.shape[0]:
        raise ValueError(
            f"The image has {image_data.shape[0]} bands but no matching wavelengths "
            f"({0 if img_wl is None else len(img_wl)} available) - the bands cannot "
            "be aligned to the model grid.")
    return process_image_for_prediction(
        image_data, img_wl, bundle.preprocessing, bundle.scaler_X,
        bundle.filtered_wavelengths, bundle.new_wavelengths,
        preprocess_kwargs=dict(bundle.preprocessing_kwargs),
        resample_method=bundle.resample_method, new_fwhms=bundle.new_fwhms,
        srf_table=bundle.srf_table, resample=resample,
        mask_background=mask_background, return_cube=return_cube,
        predict_fn=(_predict_with_uncertainty if um is not None
                    else _predict_chunk),
        predict_fn_raw=um is not None)


def image_uncertainty_names(bundle: ModelBundle):
    um = bundle.uncertainty
    return um.image_band_names(with_spec=um.sigma_x > 0 and 'fk' in um.available())


def write_image_uncertainty(bundle: ModelBundle, outputs, original_shape, valid_mask,
                            image_meta, out_path, prop, settings, cmap='viridis',
                            status=lambda m: None):
    """Write ``<out>_uncertainty.<ext>`` (interval / σ / leverage / stock bands)
    and ``<out>_uncertainty_report.pdf``.  Returns ``(raster_path, figures)``."""
    from matplotlib.backends.backend_pdf import PdfPages
    from ..validation import uncertainty as U
    from ..validation import uncertainty_plots as UP
    um = bundle.uncertainty
    names = image_uncertainty_names(bundle)
    if len(names) < 2:
        # Only the prediction itself - no interval method was fitted.
        status("  ↳ No uncertainty layers to write: none of the selected interval "
               "methods could be fitted for this model.")
        return None, []
    bands = U.image_bands(outputs, names, original_shape, valid_mask)
    layer_names = list(names[1:])
    layers = [bands[n].ravel() for n in layer_names]
    stock = None
    if settings.get('stock_enabled') and um.available():
        key = um.primary if um.primary in um.available() else um.available()[0]
        ok = np.isfinite(bands['prediction'].ravel())
        stock = U.propagate_stock(bands['prediction'].ravel(),
                                  bands[f'{key}_sigma'].ravel(), settings)
        stock['stock'][~ok] = np.nan
        stock['U_gum'][~ok] = np.nan
        layer_names += ['soc_stock', 'soc_stock_U_k2']
        layers += [stock['stock'], stock['U_gum']]
        for line in U.stock_summary_lines(stock):
            status(line)
    base, ext = os.path.splitext(out_path)
    unc_path = f"{base}_uncertainty{ext or '.tif'}"
    save_band_stack(np.column_stack(layers), layer_names, original_shape, image_meta,
                    unc_path, valid_mask=valid_mask)
    for line in U.image_summary_lines(bands, um):
        status(line)
    figs = UP.image_figures(bands, um, prop, stock=stock, cmap=cmap)
    pdf_path = f"{base}_uncertainty_report.pdf"
    with PdfPages(pdf_path) as pdf:
        for _t, f in figs:
            pdf.savefig(f, bbox_inches='tight')
    status(f"  ✔ Uncertainty raster ({len(layer_names)} bands): {unc_path}")
    status(f"  ✔ Uncertainty report: {pdf_path}")
    return unc_path, figs


def write_prediction_image(predictions, original_shape, image_meta, out_path,
                           band_name, valid_mask):
    return save_prediction_image(predictions, original_shape, image_meta, out_path,
                                 band_name=band_name, valid_mask=valid_mask)
