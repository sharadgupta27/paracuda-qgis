"""
engine.py
=========
The PARACUDA-NG analysis engine - a toolkit-agnostic port of the desktop tool's
``gui/analysis_mixin`` (``run_single_model_analysis``, ``_start_analysis_impl``,
``_run_batch_analysis_impl`` and helpers).

All GUI coupling is replaced by a :class:`RunContext` that carries the settings
read from the wizard, the loaded data, and three callbacks (``status``,
``progress``, ``plot``).  The heavy scientific imports live here (not at plugin
load) so importing this module is the first slow step of a run, on the worker
thread.
"""
from __future__ import annotations

import contextlib
import os
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages

from ..preprocessing.data_processing import (
    preprocess_spectra, resample_spectra, filter_wavelengths,
    normalize_resample_method, handle_missing_data, remove_target_outliers,
    calculate_statistics, calculate_confidence_interval, estimate_fwhms_from_grid,
    MISSING_DATA_METHODS, TARGET_OUTLIER_METHODS, ensure_msc_reference,
    ensure_grid_kwargs, training_row_indices, normalize_preprocess_method,
    FITTED_PREPROCESS_METHODS,
)
from ..models.model_training import (
    create_model, optimize_components_parallel, parse_parameter_value,
    clamp_n_components, make_pcr_estimator, full_spectrum_estimator,
    predict_full_spectrum, spectral_rank,
)
from ..models.hyperparameter_tuning import (
    tune_hyperparameters, format_params, format_search_space, search_space_table,
    search_n_features,
)
from ..models.batch_processing import (
    create_scatter_plot, create_feature_importance_plot, create_comparison_plots,
    suggest_best_model, assess_overfitting, compute_rpd, compute_nrmsep,
    rpd_quality,
)
from ..validation.cross_validation import (perform_cross_validation, cv_derived_metrics,
                                          format_cv_line)
from ..validation.uncertainty import (
    run_uncertainty_analysis, report_lines as unc_report_lines,
    write_uncertainty_sheets, normalize_settings as unc_normalize_settings,
    cv_folds_for as unc_cv_folds_for, SHORT_NAMES as UNC_SHORT,
)
from ..validation.uncertainty_plots import training_figures as unc_training_figures
from ..preprocessing.compositional import (
    forward as comp_forward, inverse as comp_inverse, close as comp_close,
)
from ..utils.file_operations import (
    save_results_to_excel, generate_default_filename, make_timestamp,
    generate_property_filename, save_property_batch_results,
)

# Sourced from the shared backend so every version offers the same methods.
from ..preprocessing.data_processing import PREPROCESS_METHODS as PREPROCESSING_METHODS


class RunContext:
    """Everything a run needs: settings, data, runtime grids and callbacks."""

    def __init__(self):
        # data
        self.df = None
        self.wavelengths = []
        self.selected_property = None
        self.selected_properties = []
        self.custom_fwhm_table = None
        self.srf_table = None
        self.input_filename = "data"
        self.reflectance_fig = None
        # config (scalars)
        self.test_size = 0.2
        self.n_cores = 1
        self.min_wave = ""
        self.max_wave = ""
        self.resampling = "No"
        self.spacing = "10"
        self.sensor = "Custom"
        self.resample_method_raw = "Linear Interpolation"
        self.exclude_ranges = []
        self.apply_binning = False
        self.bin_size = 30
        self.preprocess = "No Preprocessing"
        self.preprocess_kwargs = {}
        self.missing_data = MISSING_DATA_METHODS[0]
        self.target_outlier_on = False
        self.target_outlier_method = TARGET_OUTLIER_METHODS[0]
        self.target_outlier_threshold = 2.5
        self.optimize_components = False
        self.tune = False
        self.tune_trials = 30
        self.tune_cv = 3
        self.cv_strategy = "None"
        self.cv_params = {}
        self.export_stats = False
        self.model_type = "PLS-R"
        self.model_param_values = {}          # values for the GUI-selected model
        self.model_params_config = {}         # MODEL_PARAMS
        self.batch_mode = False
        self.selected_models = []
        self.auto_select_best = False
        self.find_best = False
        self.comp_transform = "None"
        # uncertainty analysis settings (validation.uncertainty.normalize_settings)
        self.uncertainty = unc_normalize_settings({'enabled': False})
        # runtime (set by setup_filtering)
        self.filtered_wavelengths = None
        self.new_wavelengths = None
        self.new_fwhms = None
        self.resample_method = "Linear Interpolation"
        # callbacks (set by the worker)
        self.status = lambda msg: None
        self.progress = lambda val, msg="": None
        self.plot = lambda name, fig: None
        self._to_cache = {}
        # results captured for Save Model
        self.save_state = None

    # -- offloading is a no-op: the engine already runs on a worker thread.
    @staticmethod
    def run_offloaded(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    # -- ported helpers ------------------------------------------------------
    def filtered_column_indices(self):
        src = np.asarray([float(w) for w in self.wavelengths], dtype=float)
        keep = np.asarray([float(w) for w in self.filtered_wavelengths], dtype=float)
        return np.nonzero(np.isin(src, keep))[0].tolist()

    def apply_missing_data_handling(self, X, y):
        X_clean, y_clean, info = handle_missing_data(X, y, self.missing_data)
        if info.get('message'):
            self.status(f"  ↳ {info['message']}")
        return X_clean, y_clean, info

    def apply_target_outlier_removal(self, X, y, property_name=None):
        if not self.target_outlier_on:
            return X, y
        method = self.target_outlier_method
        threshold = self.target_outlier_threshold
        cache_key = (method, threshold, y.tobytes())
        if cache_key in self._to_cache:
            keep = self._to_cache[cache_key]
            return (X[keep], y[keep]) if keep is not None else (X, y)
        keep = remove_target_outliers(y, method=method, threshold=threshold)
        n_removed = int((~keep).sum())
        if n_removed and int(keep.sum()) >= 2:
            self.status(f"  ↳ Target outlier removal [{property_name or 'target'}]: "
                        f"removed {n_removed} sample(s) ({method}, "
                        f"threshold={threshold:g}). {int(keep.sum())} remaining.")
            self._to_cache[cache_key] = keep
            return X[keep], y[keep]
        if n_removed:
            self.status("  ↳ Target outlier removal skipped: would leave too few "
                        f"samples ({int(keep.sum())}).")
        self._to_cache[cache_key] = None
        return X, y

    def default_preprocess_kwargs(self, method):
        if method == "Smoothing":
            return {'window_length': 11, 'polyorder': 2}
        if method == "Spectral Outlier Removal":
            return {'outlier_method': 'iqr', 'threshold': 3.0}
        if method == "Baseline Correction":
            return {'baseline_method': 'linear', 'degree': 3}
        return {}

    def maybe_tune(self, model_name, base_params, X_train_scaled, y_train_scaled):
        if not self.tune:
            return {}, None
        n_trials = max(1, int(self.tune_trials))
        cv_folds = max(2, int(self.tune_cv))
        self.status(f"  ⚙ Tuning {model_name} hyperparameters "
                    f"(Optuna, {n_trials} trials, {cv_folds}-fold CV)...")
        n_s = np.asarray(X_train_scaled).shape[0]
        n_f = search_n_features(model_name, X_train_scaled)
        self.status(f"    Search space: "
                    f"{format_search_space(model_name, n_f, n_s, cv_folds)}")
        best_params, best_rmse, _study, msg = tune_hyperparameters(
            model_name, base_params, X_train_scaled, y_train_scaled,
            n_trials=n_trials, n_cores=max(1, self.n_cores), cv_folds=cv_folds)
        if best_params:
            # Optuna scores the STANDARDISED target: a fraction of the SD.
            self.status(f"  ✔ Best hyperparameters [{format_params(best_params)}] "
                        f"(inner-CV RMSE = {best_rmse:.4f} × SD of the property)")
        else:
            self.status(f"  ↳ Tuning skipped: {msg}")
        return best_params, best_rmse


# --------------------------------------------------------------------------
def setup_filtering(ctx: RunContext) -> None:
    """Populate the wavelength grids (desktop: the ``filter_wavelengths`` block)."""
    ctx.resample_method = normalize_resample_method(
        ctx.resample_method_raw if ctx.resampling == "Yes" else "Linear Interpolation")
    ctx.filtered_wavelengths, ctx.new_wavelengths, ctx.new_fwhms = filter_wavelengths(
        ctx.wavelengths, ctx.min_wave, ctx.max_wave, ctx.resampling, ctx.spacing,
        sensor=ctx.sensor, resample_method=ctx.resample_method,
        exclude_ranges=ctx.exclude_ranges, custom_fwhm=ctx.custom_fwhm_table,
        apply_binning=ctx.apply_binning, bin_size=ctx.bin_size)


def report_resampling_target(ctx: RunContext) -> None:
    if ctx.exclude_ranges:
        excl = ", ".join(f"{int(lo)}-{int(hi)}" for lo, hi in ctx.exclude_ranges)
        ctx.status(f"Excluded ranges: {excl} nm.")
    if ctx.new_wavelengths is None:
        if ctx.apply_binning:
            ctx.status("Binning requested but skipped - grid has too few bands.")
        return
    target = (f"{ctx.sensor} sensor bands" if ctx.sensor != "Custom"
              else f"{ctx.spacing} nm uniform grid")
    ctx.status(f"Resampling {len(ctx.filtered_wavelengths)} → "
               f"{len(ctx.new_wavelengths)} bands ({target}, {ctx.resample_method}).")
    # When a satellite sensor's nominal bands don't all appear, say WHY - a band
    # is dropped when its centre falls outside the selected wavelength range or
    # inside an excluded region (e.g. Sentinel-2 B12 @ 2190 nm with a 400-1700 nm
    # range) - so a "9 instead of 10 bands" result isn't mistaken for a bug.
    if ctx.sensor and ctx.sensor != "Custom":
        with contextlib.suppress(Exception):  # noqa: BLE001
            from ..preprocessing.data_processing import (SATELLITE_SENSORS,
                                                       parse_exclude_ranges)
            nominal = list(SATELLITE_SENSORS.get(ctx.sensor, {}).get("reflective", []))
            produced = set(int(round(float(w))) for w in ctx.new_wavelengths)
            excl = parse_exclude_ranges(ctx.exclude_ranges)
            lo = float(min(ctx.filtered_wavelengths))
            hi = float(max(ctx.filtered_wavelengths))
            dropped = []
            for c in nominal:
                if int(round(c)) in produced:
                    continue
                if c < lo or c > hi:
                    dropped.append(f"{int(round(c))} nm (outside {lo:.0f}-{hi:.0f} nm range)")
                elif any(a <= c <= b for a, b in excl):
                    dropped.append(f"{int(round(c))} nm (in an excluded range)")
                else:
                    dropped.append(f"{int(round(c))} nm (not covered by the data)")
            if dropped:
                ctx.status(f"  ↳ {len(dropped)} of {len(nominal)} {ctx.sensor} bands "
                           f"omitted: " + "; ".join(dropped))


def verify_resampling_feasible(ctx: RunContext) -> bool:
    if ctx.new_wavelengths is None:
        return True
    try:
        probe = np.ones((1, len(ctx.filtered_wavelengths)), dtype=float)
        resample_spectra(probe, ctx.filtered_wavelengths, ctx.new_wavelengths,
                         method=ctx.resample_method, fwhms=ctx.new_fwhms,
                         srf_table=ctx.srf_table)
        return True
    except Exception as e:  # noqa: BLE001
        ctx.status(f"✖ Resampling not feasible for this input grid - aborting.\n{e}")
        return False


def _resolve_params(ctx, model_name):
    """Return a parsed parameter dict for *model_name* (GUI values for the
    selected model, defaults otherwise) - desktop lines 1048-1059."""
    params = {}
    if model_name == ctx.model_type and ctx.model_param_values:
        for pname, pval in ctx.model_param_values.items():
            params[pname] = parse_parameter_value(pname, pval, pname)
    else:
        for pname, pinfo in ctx.model_params_config.get(model_name, {}).get("params", {}).items():
            params[pname] = parse_parameter_value(pname, pinfo.get("default", ""), pname)
    return params


def train_one(ctx: RunContext, property_name, model_name, progress_base,
              progress_range, override_preprocess=None,
              override_preprocess_kwargs=None, tune=False, uncertainty=True):
    """Train one property×model combination - port of run_single_model_analysis.

    ``uncertainty`` runs the uncertainty analysis when it is enabled; the
    best-preprocessing screening fits pass False and only the winner is analysed.
    """
    try:
        test_size = ctx.test_size
        n_cores = ctx.n_cores

        X = ctx.df[ctx.wavelengths].values
        y = ctx.df[property_name].values
        X = X[:, ctx.filtered_column_indices()]

        try:
            X, y, _ = ctx.apply_missing_data_handling(X, y)
        except ValueError as miss_err:
            ctx.status(f"  ↳ Skipped [{property_name}]: {miss_err}")
            return None

        if ctx.new_wavelengths is not None:
            try:
                X = resample_spectra(X, ctx.filtered_wavelengths, ctx.new_wavelengths,
                                     method=ctx.resample_method, fwhms=ctx.new_fwhms,
                                     srf_table=ctx.srf_table)
                current_wavelengths = ctx.new_wavelengths
            except Exception as interp_err:  # noqa: BLE001
                ctx.status(f"  ↳ Skipped: interpolation incompatible - {interp_err}")
                return None
        else:
            current_wavelengths = ctx.filtered_wavelengths

        ctx.progress(progress_base + progress_range * 0.2, "Preprocessing...")

        active_preprocess = (override_preprocess if override_preprocess is not None
                             else ctx.preprocess)
        if override_preprocess_kwargs is not None:
            # Copy: the fitted entries (MSC reference, band grid) added below
            # belong to THIS run and must not leak into the caller's dict.
            preprocess_kwargs = dict(override_preprocess_kwargs)
        elif active_preprocess == ctx.preprocess:
            preprocess_kwargs = dict(ctx.preprocess_kwargs)
        else:
            preprocess_kwargs = ctx.default_preprocess_kwargs(active_preprocess)

        # Multiplicative Scatter Correction is fitted on the training spectra, so
        # capture the reference into the kwargs that get saved with the model.
        # Spectra on the model grid BEFORE preprocessing (noise propagation).
        X_raw = np.asarray(X, dtype=float).copy()
        ensure_grid_kwargs(active_preprocess, preprocess_kwargs, current_wavelengths)
        ensure_msc_reference(
            X, active_preprocess, preprocess_kwargs,
            fit_rows=_preprocess_fit_rows(ctx, y, test_size, active_preprocess,
                                          property_name))
        if active_preprocess == "Spectral Outlier Removal":
            X, outlier_mask = preprocess_spectra(X, active_preprocess, **preprocess_kwargs)
            y = y[outlier_mask]
            X_raw = X_raw[outlier_mask]
        else:
            X = preprocess_spectra(X, active_preprocess, **preprocess_kwargs)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # The raw spectra ride along as extra columns so rows stay aligned.
        n_feat = X.shape[1]
        X_both, y = ctx.apply_target_outlier_removal(
            np.hstack([X, X_raw]), y, property_name=property_name)
        X, X_raw = X_both[:, :n_feat], X_both[:, n_feat:]

        # Same permutation for the raw array (depends only on n / test_size / seed).
        X_train, X_test, y_train, y_test, X_raw_train, X_raw_test = train_test_split(
            X, y, X_raw, test_size=test_size, random_state=42)

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        scaler_X.fit(X_train)
        scaler_X.scale_ = np.maximum(scaler_X.scale_, 1e-6)
        scaler_X.var_ = scaler_X.scale_ ** 2
        X_train_scaled = scaler_X.transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

        ctx.progress(progress_base + progress_range * 0.4, f"Training {model_name}...")
        params = _resolve_params(ctx, model_name)

        component_optimization_results = None
        if ctx.optimize_components and model_name == "PLS-R":
            max_components = min(50, spectral_rank(X_train_scaled), X_train.shape[0] - 1)
            # Chosen by CV on the training set - never on the test set.
            optimal_components, components, rmse_values, r2_values = \
                optimize_components_parallel(
                    X_train_scaled, y_train_scaled,
                    model_name, max_components, scaler_y, n_cores)
            if optimal_components is not None:
                params['n_components'] = optimal_components
                component_optimization_results = {
                    'Components': components,
                    'RMSE': rmse_values,       # RMSECV on the training set
                    'R2_Score': r2_values,     # Q² on the training set
                    'optimal_components': optimal_components}
                ctx.status(f"Optimal components: {optimal_components}")

        tuned_params, search_space = {}, None
        if tune:
            tuned_params, _rmse = ctx.maybe_tune(
                model_name, params, X_train_scaled, y_train_scaled)
            params.update(tuned_params)
            n_s = X_train_scaled.shape[0]
            n_f = search_n_features(model_name, X_train_scaled)
            search_space = search_space_table(model_name, n_f, n_s,
                                              max(2, int(ctx.tune_cv)))

        trained_model = create_model(model_name, params, n_cores)
        trained_model = clamp_n_components(
            trained_model, X_train_scaled.shape[0], X_train_scaled.shape[1],
            X=X_train_scaled)

        pca_component = None
        if model_name == "PCA":
            pca = trained_model
            X_train_pca = pca.fit_transform(X_train_scaled)
            X_test_pca = pca.transform(X_test_scaled)
            trained_model = LinearRegression()
            trained_model.fit(X_train_pca, y_train_scaled)
            y_pred_scaled = trained_model.predict(X_test_pca)
            y_train_pred_scaled = trained_model.predict(X_train_pca)
            pca_component = pca
        else:
            trained_model.fit(X_train_scaled, y_train_scaled)
            y_pred_scaled = trained_model.predict(X_test_scaled)
            y_train_pred_scaled = trained_model.predict(X_train_scaled)

        ctx.progress(progress_base + progress_range * 0.7, "Calculating metrics...")
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled.reshape(-1, 1)).ravel()

        test_r2 = r2_score(y_test, y_pred)
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_mae = mean_absolute_error(y_test, y_pred)
        train_r2 = r2_score(y_train, y_train_pred)
        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        train_mae = mean_absolute_error(y_train, y_train_pred)
        # RPD and normalized RMSEP on both splits (see models/batch_processing).
        test_rpd = compute_rpd(y_test, rmse=test_rmse)
        test_nrmsep = compute_nrmsep(y_test, rmse=test_rmse)
        train_rpd = compute_rpd(y_train, rmse=train_rmse)
        train_nrmsep = compute_nrmsep(y_train, rmse=train_rmse)
        confidence_intervals = calculate_confidence_interval(y_test, y_pred, confidence=0.95)

        correlations = _feature_correlations(
            model_name, trained_model, X, scaler_X, scaler_y, pca_component)

        cv_results = None
        if ctx.cv_strategy != "None":
            (cv_rmse_scores, cv_r2_scores, cv_rmse_mean, cv_r2_mean,
             cv_rmse_std, cv_r2_std) = perform_cross_validation(
                X_train_scaled, y_train_scaled,
                # PCA models are refitted as PCA → regression on each fold.
                full_spectrum_estimator(trained_model, pca_component),
                ctx.cv_strategy, ctx.cv_params, scaler_y, n_cores)
            cv_results = {
                'strategy': ctx.cv_strategy, 'cv_rmse_scores': cv_rmse_scores,
                'cv_r2_scores': cv_r2_scores, 'rmse_mean': cv_rmse_mean,
                'rmse_std': cv_rmse_std, 'r2_mean': cv_r2_mean, 'r2_std': cv_r2_std,
                'parameters': ctx.cv_params,
                **cv_derived_metrics(y_train, cv_rmse_mean)}

        ctx.progress(progress_base + progress_range, "Complete")
        assessment = assess_overfitting(
            train_r2, test_r2, train_rmse, test_rmse,
            cv_results['r2_mean'] if cv_results else None)
        if assessment['flag']:
            ctx.status(f"⚠ WARNING: Overfitting detected for {model_name} "
                       f"[{assessment['severity']}] - {'; '.join(assessment['reasons'])}")

        unc_result = None
        if uncertainty:
            unc_result = compute_uncertainty(
                ctx, trained_model, pca_component, scaler_X, scaler_y,
                X_train_scaled, y_train, X_test_scaled, y_test, X_raw_train, X_raw_test,
                active_preprocess, preprocess_kwargs, model_name, property_name)

        return {
            'y_test': y_test, 'y_pred': y_pred, 'test_r2': test_r2,
            'test_rmse': test_rmse, 'test_rmsep': test_rmse,
            'test_mae': test_mae, 'test_rpd': test_rpd, 'test_nrmsep': test_nrmsep,
            'confidence_intervals': confidence_intervals,
            'y_train': y_train, 'y_train_pred': y_train_pred, 'train_r2': train_r2,
            'train_rmse': train_rmse, 'train_mae': train_mae,
            'train_rpd': train_rpd, 'train_nrmsep': train_nrmsep,
            'overfitting_gap': assessment['gap'], 'overfitting_flag': assessment['flag'],
            'overfitting_severity': assessment['severity'],
            'overfitting_reasons': assessment['reasons'],
            'model': trained_model, 'pca_component': pca_component,
            'scaler_X': scaler_X, 'scaler_y': scaler_y,
            'wavelengths': current_wavelengths, 'correlations': correlations,
            'params': params, 'tuned_params': tuned_params,
            'hyperparameter_search_space': search_space, 'cv_results': cv_results,
            'component_optimization_results': component_optimization_results,
            'preprocessing': active_preprocess, 'preprocessing_kwargs': preprocess_kwargs,
            'model_type': model_name, 'property_name': property_name,
            'uncertainty': unc_result,
        }
    except Exception as e:  # noqa: BLE001
        ctx.status(f"Error in {model_name}: {e}")
        return None


def compute_uncertainty(ctx, model, pca_component, scaler_X, scaler_y, X_train_s, y_train,
                        X_test_s, y_test, X_raw_train, X_raw_test, preprocessing,
                        preprocessing_kwargs, model_name, property_name):
    """Run the shared uncertainty analysis for one trained model; log it.

    Never raises - a failed analysis is reported and the model run continues.
    """
    st = dict(ctx.uncertainty or {})
    if not st.get('enabled'):
        return None
    if not st.get('methods'):
        ctx.status("  ↳ Uncertainty analysis enabled but no method selected.")
        return None
    # Normalised like the desktop does, so the fold count is clamped the same way.
    st = unc_normalize_settings(
        {**st, 'cv_folds': unc_cv_folds_for(ctx.cv_strategy, ctx.cv_params, len(y_train))})
    ctx.status(f"\n⊕ Uncertainty analysis for {model_name} - {property_name} "
               f"({', '.join(UNC_SHORT[m] for m in st['methods'])})")
    try:
        res = run_uncertainty_analysis(
            model, scaler_X, scaler_y, X_train_s, y_train, X_test_s, y_test,
            pca_component=pca_component, model_type=model_name,
            X_train_raw=X_raw_train, X_test_raw=X_raw_test,
            preprocessing=preprocessing, preprocessing_kwargs=preprocessing_kwargs,
            settings=st, n_jobs=ctx.n_cores, status=ctx.status)
    except Exception as e:  # noqa: BLE001
        ctx.status(f"  ⚠ Uncertainty analysis failed: {e}")
        return None
    for line in unc_report_lines(res, f"{model_name} - {property_name}"):
        ctx.status(line)
    return res


def unc_sheet_prefix(model_name):
    """Short, unique, sheet-safe prefix for a model's uncertainty sheets."""
    tuned = "(Tuned)" in str(model_name)
    base = str(model_name).replace("(Tuned)", "").replace(" ", "").strip()
    return (base[:9] + "T" if tuned else base[:10]) + "_"


def export_uncertainty(ctx, res, property_name, model_name, excel_path=None, pdf=None,
                       prefix='', plots='all'):
    """Excel sheets + PDF pages + Visualization-tab figures for one analysis."""
    if not res:
        return
    if excel_path:
        try:
            write_uncertainty_sheets(excel_path, res, prefix=prefix)
            ctx.status(f"  ✔ Uncertainty tables added to {os.path.basename(excel_path)}")
        except Exception as e:  # noqa: BLE001
            ctx.status(f"  ⚠ Could not write uncertainty sheets: {e}")
    try:
        figs = unc_training_figures(res, property_name, model_name)
    except Exception as e:  # noqa: BLE001
        ctx.status(f"  ⚠ Could not build uncertainty figures: {e}")
        return
    if pdf is not None:
        for _t, f in figs:
            pdf.savefig(f, bbox_inches='tight')
    key = {"Uncertainty summary", "Coverage", "Reliability", "Intervals (Test (independent))"}
    for title, f in figs:
        if plots == 'all' or (plots == 'key' and title in key):
            ctx.plot(f"{model_name} - {property_name} - Uncertainty: {title}", f)


def _preprocess_fit_rows(ctx, y, test_size, method, property_name=None):
    """Training-split rows a fitted preprocessing transform (MSC) may learn
    from; mirrors target-outlier removal + train_test_split(random_state=42)."""
    if normalize_preprocess_method(method) not in FITTED_PREPROCESS_METHODS:
        return None
    y = np.asarray(y)
    idx = np.arange(len(y), dtype=float)[:, None]
    kept, _ = ctx.apply_target_outlier_removal(idx, y, property_name=property_name)
    kept = kept[:, 0].astype(int)
    return kept[training_row_indices(len(kept), test_size)]


def _feature_correlations(model_name, trained_model, X, scaler_X, scaler_y,
                          pca_component=None):
    """Coefficient-based (linear) or prediction-correlation feature importance."""
    correlations = None
    if model_name in ('PLS-R', 'Ridge', 'Lasso', 'Elastic Net'):
        if hasattr(trained_model, 'coef_'):
            coef = trained_model.coef_
            correlations = coef[0, :] if getattr(coef, 'ndim', 1) > 1 else coef
            max_abs = np.max(np.abs(correlations))
            if max_abs > 0:
                correlations = correlations / max_abs
    if correlations is None:
        # PCA models predict from the PCA scores, not the raw scaled spectra.
        full_pred = predict_full_spectrum(trained_model, scaler_X.transform(X),
                                          pca_component)
        if getattr(full_pred, 'ndim', 1) > 1:
            full_pred = full_pred.ravel()
        full_pred_unscaled = scaler_y.inverse_transform(full_pred.reshape(-1, 1)).ravel()
        std_X = X.std(axis=0)
        valid_cols = (std_X >= 1e-10) & np.all(np.isfinite(X), axis=0)
        y_std = full_pred_unscaled.std()
        if y_std < 1e-10:
            correlations = [0.0] * X.shape[1]
        else:
            X_c = X - X.mean(axis=0)
            y_c = full_pred_unscaled - full_pred_unscaled.mean()
            numer = (X_c * y_c[:, None]).mean(axis=0)
            corr = np.divide(numer, std_X * y_std, out=np.zeros(X.shape[1]), where=valid_cols)
            correlations = np.where(valid_cols & np.isfinite(corr), corr, 0.0).tolist()
    return correlations


def _importance_fig(model, model_type, wavelengths, property_name, correlations):
    fig = Figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    create_feature_importance_plot(model, model_type, wavelengths, property_name,
                                   correlations, ax)
    return fig


# =========================================================================
# Top-level orchestration
# =========================================================================
def run_best_preprocessing(ctx: RunContext, property_name, models_to_run,
                           progress_base=0.0, progress_span=80.0):
    """Evaluate every preprocessing × model for one property; return the best
    ``(preprocess, model, all_results)`` (desktop ``run_best_preprocessing_search``)."""
    ctx.status("\n" + "=" * 60)
    ctx.status(f"FIND BEST PREPROCESSING SEARCH - {property_name}")
    ctx.status(f"Models: {', '.join(models_to_run)}")
    ctx.status("=" * 60)
    all_results = []
    n_combos = len(PREPROCESSING_METHODS) * len(models_to_run)
    idx = 0
    for pp in PREPROCESSING_METHODS:
        pp_kwargs = ctx.default_preprocess_kwargs(pp)
        for model_name in models_to_run:
            idx += 1
            base = progress_base + (idx - 1) / n_combos * progress_span
            result = train_one(ctx, property_name, model_name, base,
                               progress_span / n_combos, override_preprocess=pp,
                               override_preprocess_kwargs=pp_kwargs, uncertainty=False)
            if result:
                r2 = result.get('test_r2', float('-inf'))
                rmse = result.get('test_rmse', float('inf'))
                unrel = result.get('overfitting_flag', False)
                ctx.status(f"  [{idx}/{n_combos}] {pp} + {model_name}: "
                           f"R²={r2:.4f} RMSE={rmse:.4f}"
                           + ("  ⚠ unreliable" if unrel else ""))
                all_results.append({'Preprocessing': pp, 'Model': model_name,
                                    'Test_R2': r2, 'Test_RMSE': rmse,
                                    'unreliable': unrel})
            else:
                ctx.status(f"  [{idx}/{n_combos}] {pp} + {model_name}: failed")
                all_results.append({'Preprocessing': pp, 'Model': model_name,
                                    'Test_R2': float('-inf'), 'Test_RMSE': float('inf'),
                                    'unreliable': True})
    if not all_results:
        return None, None, []
    all_results.sort(key=lambda r: (r['unreliable'], -r['Test_R2'], r['Test_RMSE']))
    reliable = [r for r in all_results
                if not r['unreliable'] and r['Test_R2'] > float('-inf')]
    best = reliable[0] if reliable else all_results[0]

    # Ranked results table (desktop: RANKING by Test R²).
    displayable = [r for r in all_results if r['Test_R2'] > float('-inf')]
    ctx.status("\n" + "─" * 72)
    ctx.status("RANKING (by Test R²):")
    ctx.status(f"{'Rank':<5} {'Preprocessing':<28} {'Model':<24} {'R2':>7}  {'RMSE':>10}")
    ctx.status("─" * 72)
    for rank, row in enumerate(displayable, 1):
        marker = " ★" if rank == 1 and not row['unreliable'] else ""
        tag = "  ⚠ unreliable" if row['unreliable'] else ""
        ctx.status(f"{rank:<5} {str(row['Preprocessing'])[:28]:<28} "
                   f"{str(row['Model'])[:24]:<24} "
                   f"{row['Test_R2']:>7.4f}  {row['Test_RMSE']:>10.4f}{marker}{tag}")
    ctx.status("─" * 72)
    ctx.status(f"\n★ Best combo: {best['Preprocessing']} + {best['Model']} "
               f"(R²={best['Test_R2']:.4f}, RMSE={best['Test_RMSE']:.4f})")
    return best['Preprocessing'], best['Model'], all_results


def run_single(ctx: RunContext, output_path: str) -> None:
    """Plain single-property, single-model run (desktop _start_analysis_impl)."""
    setup_filtering(ctx)
    report_resampling_target(ctx)
    if not verify_resampling_feasible(ctx):
        return
    ctx.status(f"Using {ctx.n_cores} cores for model training")
    ctx.progress(0, "Starting analysis...")

    prop = ctx.selected_property
    if ctx.find_best:
        best_pp, best_model, _ = run_best_preprocessing(ctx, prop, [ctx.model_type], 0, 80)
        if best_pp is None:
            ctx.status("Best-preprocessing search produced no usable combination.")
            return
        model_type = best_model
        result = train_one(ctx, prop, best_model, 80, 20,
                           override_preprocess=best_pp,
                           override_preprocess_kwargs=ctx.default_preprocess_kwargs(best_pp),
                           tune=ctx.tune)
    else:
        model_type = ctx.model_type
        result = train_one(ctx, prop, model_type, 0, 100, tune=ctx.tune)
    if not result:
        ctx.status("Analysis produced no result.")
        return

    timestamp = make_timestamp()
    results_data = {
        'y_test': result['y_test'], 'y_pred': result['y_pred'],
        'test_r2': result['test_r2'], 'test_rmse': result['test_rmse'],
        'test_rmsep': result['test_rmse'],
        'test_mae': result['test_mae'],
        'test_rpd': result['test_rpd'], 'test_nrmsep': result['test_nrmsep'],
        'confidence_intervals': result['confidence_intervals'],
        'train_r2': result['train_r2'], 'train_rmse': result['train_rmse'],
        'train_rpd': result['train_rpd'], 'train_nrmsep': result['train_nrmsep'],
        'test_size': ctx.test_size, 'selected_property': prop,
        'preprocessing': result['preprocessing'], 'n_cores': ctx.n_cores,
        'model_type': model_type, 'filtered_wavelengths': result['wavelengths'],
        'correlations': result['correlations'], 'params': result['params'],
        'tuned_params': result['tuned_params'], 'cv_results': result['cv_results'],
        'component_optimization_results': result.get('component_optimization_results'),
        'export_stats': ctx.export_stats,
        'data_stats': _data_stats(ctx, prop) if ctx.export_stats else None,
        'model': result['model'], 'wavelengths_used': result['wavelengths'],
    }
    save_results_to_excel(output_path, results_data)

    # Separate test and training scatter plots (both shown in the GUI + PDF).
    fig, _ = create_scatter_plot(
        result['y_test'], result['y_pred'], model_type, prop,
        {'r2': result['test_r2'], 'rmse': result['test_rmse']},
        overfitting_flag=result['overfitting_flag'])
    ctx.plot(f"{model_type} - {prop} (Test)", fig)
    fig_train, _ = create_scatter_plot(
        result['y_train'], result['y_train_pred'], model_type, prop,
        {'r2': result['train_r2'], 'rmse': result['train_rmse']},
        dataset_label="Training Data")
    ctx.plot(f"{model_type} - {prop} (Train)", fig_train)
    fig_imp = _importance_fig(result['model'], model_type, result['wavelengths'],
                              prop, result['correlations'])
    ctx.plot(f"{model_type} Importance - {prop}", fig_imp)

    try:
        pdf_path = os.path.splitext(output_path)[0] + "_plots.pdf"
        with PdfPages(pdf_path) as pdf:
            if ctx.reflectance_fig is not None:
                pdf.savefig(ctx.reflectance_fig, bbox_inches='tight')
            pdf.savefig(fig_train, bbox_inches='tight')
            pdf.savefig(fig, bbox_inches='tight')
            pdf.savefig(fig_imp, bbox_inches='tight')
            export_uncertainty(ctx, result.get('uncertainty'), prop, model_type,
                               excel_path=output_path, pdf=pdf)
        ctx.status(f"Plots saved to {pdf_path}")
    except Exception as e:  # noqa: BLE001
        ctx.status(f"  ⚠ PDF plot export failed: {e}")

    _report_metrics(ctx, result)
    ctx.status(f"Results saved to {output_path}")
    ctx.progress(100, f"Analysis complete for {model_type}!")
    ctx.save_state = _make_save_state(ctx, result, timestamp)


def run_batch(ctx: RunContext, output_folder: str) -> None:
    """Multi-model / multi-property run (desktop _run_batch_analysis_impl)."""
    setup_filtering(ctx)
    report_resampling_target(ctx)
    if not verify_resampling_feasible(ctx):
        return

    models_to_run = ctx.selected_models if ctx.batch_mode else [ctx.model_type]
    properties = ctx.selected_properties or ([ctx.selected_property]
                                             if ctx.selected_property else [])

    # Find-Best-Preprocessing: search per property, then export each winner.
    if ctx.find_best:
        timestamp = make_timestamp()
        n = max(1, len(properties))
        for i, prop in enumerate(properties):
            slice_start = i / n * 100
            best_pp, best_model, _ = run_best_preprocessing(
                ctx, prop, models_to_run, slice_start, 85 / n)
            if best_pp is None:
                ctx.status(f"  ↳ Skipped {prop}: no usable combination.")
                continue
            result = train_one(ctx, prop, best_model, slice_start + 85 / n, 15 / n,
                               override_preprocess=best_pp,
                               override_preprocess_kwargs=ctx.default_preprocess_kwargs(best_pp),
                               tune=ctx.tune)
            if not result:
                continue
            fname = generate_property_filename(ctx.input_filename, prop, timestamp=timestamp)
            fpath = os.path.join(output_folder, fname)
            # The dict key becomes an Excel sheet-name prefix, so keep it sheet-safe
            # (no [] : * ? / \\); the winning preprocessing is recorded in the log
            # and the plot label instead.
            save_property_batch_results(fpath, prop, {best_model: result},
                                        auto_select_best=False, best_model=None)
            name = f"{best_model} ({best_pp}) - {prop}"
            fig, _ = create_scatter_plot(
                result['y_test'], result['y_pred'], f"{best_model} ({best_pp})", prop,
                {'r2': result['test_r2'], 'rmse': result['test_rmse']},
                overfitting_flag=result.get('overfitting_flag', False))
            ctx.plot(f"{name} (Test)", fig)
            fig_tr, _ = create_scatter_plot(
                result['y_train'], result['y_train_pred'], f"{best_model} ({best_pp})",
                prop, {'r2': result['train_r2'], 'rmse': result['train_rmse']},
                dataset_label="Training Data")
            ctx.plot(f"{name} (Train)", fig_tr)
            ctx.status(f"Results saved: {os.path.basename(fpath)}")
            if result.get('uncertainty'):
                try:
                    with PdfPages(os.path.splitext(fpath)[0] + "_uncertainty.pdf") as pdf:
                        export_uncertainty(ctx, result['uncertainty'], prop,
                                           f"{best_model} ({best_pp})", excel_path=fpath,
                                           pdf=pdf, prefix=unc_sheet_prefix(best_model))
                except Exception as e:  # noqa: BLE001
                    ctx.status(f"  ⚠ Uncertainty export failed: {e}")
            if len(properties) == 1:
                ctx.save_state = _make_save_state(ctx, result, timestamp)
        ctx.progress(100, "Best-preprocessing search complete!")
        return

    ctx.status("\nBATCH PROCESSING:")
    ctx.status(f"Properties: {', '.join(properties)}")
    ctx.status(f"Models: {', '.join(models_to_run)}")
    ctx.status("=" * 50)

    batch_results = {}
    total = max(1, len(properties) * len(models_to_run))
    n = 0
    for prop in properties:
        batch_results[prop] = {}
        for model_name in models_to_run:
            n += 1
            base = (n - 1) / total * 100
            ctx.status(f"\n[{n}/{total}] Running {model_name} for {prop}...")
            result = train_one(ctx, prop, model_name, base, 100 / total)
            if not result:
                ctx.status(f"✗ {model_name}: Failed")
                continue
            batch_results[prop][model_name] = result
            fig, _ = create_scatter_plot(
                result['y_test'], result['y_pred'], model_name, prop,
                {'r2': result['test_r2'], 'rmse': result['test_rmse']},
                overfitting_flag=result.get('overfitting_flag', False))
            ctx.plot(f"{model_name} - {prop} (Test)", fig)
            fig_tr, _ = create_scatter_plot(
                result['y_train'], result['y_train_pred'], model_name, prop,
                {'r2': result['train_r2'], 'rmse': result['train_rmse']},
                dataset_label="Training Data")
            ctx.plot(f"{model_name} - {prop} (Train)", fig_tr)
            ci = result.get('confidence_intervals')
            if ci:
                ctx.status(f"✓ {model_name}: R²={result['test_r2']:.4f} "
                           f"[{ci['r2_ci'][0]:.4f}, {ci['r2_ci'][1]:.4f}], "
                           f"RMSE={result['test_rmse']:.4f}, MAE={result['test_mae']:.4f}")
            else:
                ctx.status(f"✓ {model_name}: R²={result['test_r2']:.4f}, "
                           f"RMSE={result['test_rmse']:.4f}")

    # Rankings + best-model suggestion.
    for prop, results in batch_results.items():
        if not results:
            continue
        best_model, best_scores, comparison_df = suggest_best_model(results)
        _print_ranking(ctx, prop, comparison_df)
        results['_comparison'] = comparison_df
        results['_best_model'] = best_model if ctx.auto_select_best else None
        results['_winner_key'] = best_model
        if ctx.auto_select_best:
            ctx.status(f"\n{prop}: Best Model = {best_model}  "
                       f"R²={best_scores['test_r2']:.3f}, "
                       f"RMSE={best_scores['test_rmse']:.3f}")

    # Save per-property Excel + PDF.
    ctx.progress(90, "Saving results...")
    timestamp = make_timestamp()
    saved = []
    for prop, results in batch_results.items():
        model_results = {k: v for k, v in results.items() if not k.startswith('_')}
        if not model_results:
            continue
        fname = generate_property_filename(ctx.input_filename, prop, timestamp=timestamp)
        fpath = os.path.join(output_folder, fname)
        save_property_batch_results(fpath, prop, model_results,
                                    auto_select_best=False,
                                    best_model=results.get('_best_model'))
        saved.append(fpath)
        ctx.status(f"\nResults saved: {os.path.basename(fpath)}")

        pdf_path = os.path.splitext(fpath)[0] + "_plots.pdf"
        try:
            with PdfPages(pdf_path) as pdf:
                if ctx.reflectance_fig is not None:
                    pdf.savefig(ctx.reflectance_fig, bbox_inches='tight')
                if '_comparison' in results and ctx.batch_mode:
                    cfig = create_comparison_plots(results['_comparison'], prop)
                    pdf.savefig(cfig, bbox_inches='tight')
                for model_name, res in model_results.items():
                    ftr, _ = create_scatter_plot(
                        res['y_train'], res['y_train_pred'], model_name, prop,
                        {'r2': res['train_r2'], 'rmse': res['train_rmse']},
                        dataset_label="Training Data")
                    pdf.savefig(ftr, bbox_inches='tight')
                    fsc, _ = create_scatter_plot(
                        res['y_test'], res['y_pred'], model_name, prop,
                        {'r2': res['test_r2'], 'rmse': res['test_rmse']},
                        overfitting_flag=res.get('overfitting_flag', False))
                    pdf.savefig(fsc, bbox_inches='tight')
                    pdf.savefig(_importance_fig(res['model'], model_name,
                                                res['wavelengths'], prop,
                                                res.get('correlations')),
                                bbox_inches='tight')
                    export_uncertainty(ctx, res.get('uncertainty'), prop, model_name,
                                       excel_path=fpath, pdf=pdf,
                                       prefix=unc_sheet_prefix(model_name), plots='key')
            ctx.status(f"Plots saved: {os.path.basename(pdf_path)}")
        except Exception as e:  # noqa: BLE001
            ctx.status(f"  ⚠ PDF export failed: {e}")

    ctx.progress(100, "Batch analysis complete!")
    ctx.status("\n" + "=" * 50 + "\nBATCH ANALYSIS COMPLETE!\n" + "=" * 50)

    # Single-property batch → promote winner for Save Model.
    if len(properties) == 1:
        prop = properties[0]
        wkey = batch_results.get(prop, {}).get('_winner_key')
        winner = batch_results.get(prop, {}).get(wkey) if wkey else None
        if winner:
            ctx.save_state = _make_save_state(ctx, winner, timestamp)
            ctx.status(f"\n💾 Best model ready to save: {wkey} for {prop}.")


# ---- small helpers ----
def _data_stats(ctx, prop):
    X = ctx.df[ctx.wavelengths].values
    y = ctx.df[prop].values
    return {
        'Input Data Statistics': calculate_statistics(y),
        'Spectral Statistics': {
            'Mean Reflectance': calculate_statistics(np.nanmean(X, axis=1)),
            'Min Reflectance': calculate_statistics(np.nanmin(X, axis=1)),
            'Max Reflectance': calculate_statistics(np.nanmax(X, axis=1))},
    }


def _report_metrics(ctx, result):
    ci = result.get('confidence_intervals')
    if ci:
        ctx.status(f"Test R² = {result['test_r2']:.4f} "
                   f"[95% CI: {ci['r2_ci'][0]:.4f}, {ci['r2_ci'][1]:.4f}]")
        ctx.status(f"Test RMSE = {result['test_rmse']:.4f} "
                   f"[95% CI: {ci['rmse_ci'][0]:.4f}, {ci['rmse_ci'][1]:.4f}]")
        ctx.status(f"Test MAE = {result['test_mae']:.4f} "
                   f"[95% CI: {ci['mae_ci'][0]:.4f}, {ci['mae_ci'][1]:.4f}]")
    else:
        ctx.status(f"Test R² = {result['test_r2']:.4f}, "
                   f"Test RMSE = {result['test_rmse']:.4f}, MAE = {result['test_mae']:.4f}")
    # RPD (SD/RMSE) and normalized RMSEP (% of observed range) put the error on
    # a scale that is comparable between properties.
    _rpd = result.get('test_rpd', float('nan'))
    ctx.status(f"Test RMSEP = {result['test_rmse']:.4f}, "
               f"nRMSEP = {result.get('test_nrmsep', float('nan')):.2f}% of range, "
               f"RPD = {_rpd:.3f} ({rpd_quality(_rpd)})")
    ctx.status(f"Train R² = {result['train_r2']:.4f}, "
               f"Train RMSE = {result['train_rmse']:.4f}")
    _trpd = result.get('train_rpd', float('nan'))
    ctx.status(f"Train nRMSEP = {result.get('train_nrmsep', float('nan')):.2f}% of range, "
               f"RPD = {_trpd:.3f} ({rpd_quality(_trpd)})")
    if result.get('overfitting_flag'):
        ctx.status(f"⚠ WARNING: Overfitting detected! [{result['overfitting_severity']}] - "
                   f"{'; '.join(result['overfitting_reasons'])}")
    cv = result.get('cv_results')
    if cv:
        ctx.status(format_cv_line("CV R²", cv['r2_mean'], cv['r2_std']))
        ctx.status(format_cv_line("CV RMSE", cv['rmse_mean'], cv['rmse_std']))
        if cv.get('cv_rpd') is not None:
            ctx.status(f"CV RPD = {cv['cv_rpd']:.3f}, "
                       f"CV nRMSEP = {cv.get('cv_nrmsep', float('nan')):.2f}% of range")


def _print_ranking(ctx, prop, comparison_df):
    """Ranked per-property summary table (desktop ``_print_batch_summary_table``):
    Train/Test R², Test RMSE, CV R² and overfitting, best-first."""
    def _fmt(v, width=9, prec=4):
        try:
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                return f"{'-':>{width}}"
            return f"{float(v):>{width}.{prec}f}"
        except (TypeError, ValueError):
            return f"{'-':>{width}}"

    with contextlib.suppress(Exception):  # noqa: BLE001
        ctx.status("\n" + "─" * 110)
        ctx.status(f"MODEL SUMMARY - {prop} (ranked by Score):")
        ctx.status(f"{'Rank':<5} {'Model':<22} {'Train R2':>9} {'Test R2':>9} "
                   f"{'RMSEP':>10} {'nRMSEP%':>9} {'RPD':>7} {'CV R2':>8}  {'Overfit':<8}")
        ctx.status("─" * 110)
        for rank, (_, row) in enumerate(comparison_df.iterrows(), 1):
            overfit = row.get('Overfitting_Flag', False)
            severity = row.get('Overfitting_Severity', 'none')
            overfit_tag = f"⚠ {severity}" if overfit else "ok"
            ctx.status(
                f"{rank:<5} {str(row['Model'])[:22]:<22} "
                f"{_fmt(row.get('Train_R2'))} {_fmt(row.get('Test_R2'))} "
                f"{_fmt(row.get('Test_RMSE'), 10)} {_fmt(row.get('Test_nRMSEP'), 9, 2)} "
                f"{_fmt(row.get('Test_RPD'), 7, 3)} {_fmt(row.get('CV_R2_Mean'), 8)}  "
                f"{overfit_tag:<8}")
        ctx.status("─" * 110)
        ctx.status("  RMSEP = RMSE on the held-out split | nRMSEP = % of observed "
                   "range | RPD = SD/RMSE (>2 good, >2.5 excellent)\n")


def run_compositional(ctx: RunContext, output_path: str) -> None:
    """Train sum-constrained parts in log-ratio space (desktop
    ``run_compositional_analysis``).  Writes an Excel report and a compositional
    ``.joblib`` bundle; sets ``ctx.save_state`` to that bundle."""
    import pandas as pd
    transform = ctx.comp_transform
    parts = list(ctx.selected_properties)
    total = 100.0
    ctx.status(f"\n=== Compositional modelling ({transform}) - parts: "
               f"{', '.join(parts)} ===")
    setup_filtering(ctx)
    report_resampling_target(ctx)

    X = ctx.df[ctx.wavelengths].values.astype(float)
    Y = ctx.df[parts].values.astype(float)
    X = X[:, ctx.filtered_column_indices()]
    good = (np.all(np.isfinite(X), axis=1) & np.all(np.isfinite(Y), axis=1)
            & np.all(Y >= 0, axis=1) & (Y.sum(axis=1) > 0))
    X, Y = X[good], Y[good]
    if len(X) < 10:
        ctx.status("Too few complete samples with all parts present (need ≥ 10).")
        return
    if ctx.new_wavelengths is not None:
        X = resample_spectra(X, ctx.filtered_wavelengths, ctx.new_wavelengths,
                             method=ctx.resample_method, fwhms=ctx.new_fwhms,
                             srf_table=ctx.srf_table)
    pp_method = ctx.preprocess
    pp_kwargs = dict(ctx.preprocess_kwargs)
    ensure_grid_kwargs(pp_method, pp_kwargs,
                       ctx.new_wavelengths if ctx.new_wavelengths is not None
                       else ctx.filtered_wavelengths)
    # The split below is train_test_split(random_state=42) on these rows, so the
    # MSC reference is fitted on the training rows only.
    ensure_msc_reference(X, pp_method, pp_kwargs,
                         fit_rows=training_row_indices(len(X), ctx.test_size))
    if pp_method == "Spectral Outlier Removal":
        X, omask = preprocess_spectra(X, pp_method, **pp_kwargs)
        Y = Y[omask]
    else:
        X = preprocess_spectra(X, pp_method, **pp_kwargs)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    comp = comp_close(Y, total)
    Z = comp_forward(comp, transform)
    k = Z.shape[1]
    idx = np.arange(len(X))
    Xtr, Xte, Ztr, Zte, itr, ite = train_test_split(
        X, Z, idx, test_size=ctx.test_size, random_state=42)
    comp_te = comp[ite]
    scaler_X = StandardScaler().fit(Xtr)
    scaler_X.scale_ = np.maximum(scaler_X.scale_, 1e-6)
    scaler_X.var_ = scaler_X.scale_ ** 2
    Xtr_s, Xte_s = scaler_X.transform(Xtr), scaler_X.transform(Xte)
    params = _resolve_params(ctx, ctx.model_type)

    coord_models, coord_scalers = [], []
    Zte_pred = np.zeros_like(Zte)
    for j in range(k):
        ctx.progress(10 + 70 * j / max(k, 1), f"Training coordinate {j + 1}/{k}…")
        sy = StandardScaler().fit(Ztr[:, j:j + 1])
        mdl = create_model(ctx.model_type, params, ctx.n_cores)
        if ctx.model_type == "PCA":
            # A bare PCA cannot predict; refit it as PCA → regression.
            mdl = make_pcr_estimator(mdl)
        mdl = clamp_n_components(mdl, Xtr_s.shape[0], Xtr_s.shape[1], X=Xtr_s)
        mdl.fit(Xtr_s, sy.transform(Ztr[:, j:j + 1]).ravel())
        zp = np.asarray(mdl.predict(Xte_s)).ravel()
        Zte_pred[:, j] = sy.inverse_transform(zp.reshape(-1, 1)).ravel()
        coord_models.append(mdl)
        coord_scalers.append(sy)

    comp_pred = comp_inverse(Zte_pred, transform, total=total)
    ctx.progress(85, "Scoring composition…")
    metric_rows = []
    for d, p in enumerate(parts):
        r2 = r2_score(comp_te[:, d], comp_pred[:, d])
        rmse = float(np.sqrt(mean_squared_error(comp_te[:, d], comp_pred[:, d])))
        metric_rows.append({'Property': p, 'R2': r2, 'RMSE': rmse})
        ctx.status(f"  {p:>10}: R² = {r2:.3f}   RMSE = {rmse:.3f}")
    ctx.status(f"  (all test predictions sum to {total:.0f}% by construction)")

    bundle = {
        'compositional': True, 'transform': transform, 'parts': parts,
        'total': total, 'model_type': ctx.model_type,
        'coord_models': coord_models, 'coord_scalers_y': coord_scalers,
        'scaler_X': scaler_X, 'pca_component': None, 'wavelengths': ctx.wavelengths,
        'filtered_wavelengths': ctx.filtered_wavelengths,
        'new_wavelengths': ctx.new_wavelengths, 'new_fwhms': ctx.new_fwhms,
        'resample_method': ctx.resample_method, 'srf_table': ctx.srf_table,
        'custom_fwhm_table': ctx.custom_fwhm_table, 'exclude_ranges': ctx.exclude_ranges,
        'preprocessing': pp_method, 'preprocessing_kwargs': pp_kwargs,
        'model_parameters': {k2: str(v) for k2, v in params.items()},
        'selected_property': ", ".join(parts), 'input_filename': ctx.input_filename,
    }
    ctx.save_state = bundle

    pred_df = pd.DataFrame({f"{p}_obs": comp_te[:, d] for d, p in enumerate(parts)})
    for d, p in enumerate(parts):
        pred_df[f"{p}_pred"] = comp_pred[:, d]
    pred_df["pred_sum"] = comp_pred.sum(axis=1)
    with pd.ExcelWriter(output_path, engine='openpyxl') as w:
        pd.DataFrame(metric_rows).to_excel(w, sheet_name='Metrics', index=False)
        pred_df.to_excel(w, sheet_name='Test Predictions', index=False)
        pd.DataFrame({'Setting': ['Transform', 'Parts', 'Model', 'Preprocessing',
                                  'Test size', 'Total'],
                      'Value': [transform, ', '.join(parts), ctx.model_type,
                                pp_method, ctx.test_size, total]}
                     ).to_excel(w, sheet_name='Config', index=False)
    import joblib as _joblib
    bundle_path = os.path.splitext(output_path)[0] + "_model.joblib"
    _joblib.dump(bundle, bundle_path)
    ctx.status(f"Compositional results saved: {output_path}")
    ctx.status(f"Compositional model saved: {bundle_path}")
    ctx.progress(100, "Compositional analysis complete")


def _make_save_state(ctx, result, timestamp):
    """Build the desktop-compatible ``model_data`` bundle from a finished run.

    The keys match ``gui/data_io_mixin.save_model`` exactly, so PARACUDA-NG model
    files are interchangeable with the PARACUDA-NG desktop tool and the
    prediction paths (image / tabular) find everything they expect.
    """
    fw = ctx.filtered_wavelengths
    nw = ctx.new_wavelengths
    return {
        'model': result['model'],
        'pca_component': result.get('pca_component'),
        'scaler_X': result['scaler_X'],
        'scaler_y': result['scaler_y'],
        'wavelengths': ctx.wavelengths,
        'filtered_wavelengths': fw,
        'new_wavelengths': nw,
        'new_fwhms': ctx.new_fwhms,
        'training_input_wavelengths': (list(nw) if nw is not None
                                       else list(fw) if fw is not None else None),
        'training_input_fwhms': (
            list(ctx.new_fwhms) if ctx.new_fwhms is not None
            else (list(estimate_fwhms_from_grid(fw)) if fw is not None else None)),
        'resample_method': ctx.resample_method,
        'resampling_enabled': nw is not None,
        'resample_sensor': ctx.sensor,
        'resample_spacing': ctx.spacing,
        'srf_table': ctx.srf_table,
        'custom_fwhm_table': ctx.custom_fwhm_table,
        'exclude_ranges': ctx.exclude_ranges,
        'model_type': result['model_type'],
        'preprocessing': result['preprocessing'],
        'preprocessing_kwargs': result['preprocessing_kwargs'],
        'model_parameters': {k: str(v) for k, v in result['params'].items()},
        'selected_property': result['property_name'],
        'timestamp': timestamp,
        'input_filename': ctx.input_filename,
        # Fitted interval model (desktop-compatible key) for tabular / image
        # prediction uncertainty; None when the analysis was off.
        'uncertainty': (result.get('uncertainty') or {}).get('predictor'),
    }
