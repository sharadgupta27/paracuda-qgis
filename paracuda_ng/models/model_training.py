"""
Model training utilities for spectral analysis

@author: Sharad Kumar Gupta
"""
import re

import numpy as np
from joblib import Parallel, delayed

# Heavy libs imported lazily so importing this module (done at GUI startup to
# expose create_model etc.) does not pull in scikit-learn / XGBoost until a model
# is actually built. Proxies resolve to the real objects on first call.
from ..utils.lazy_imports import LazyModule, LazyCallable

PLSRegression = LazyCallable('sklearn.cross_decomposition', 'PLSRegression')
SVR = LazyCallable('sklearn.svm', 'SVR')
Ridge = LazyCallable('sklearn.linear_model', 'Ridge')
Lasso = LazyCallable('sklearn.linear_model', 'Lasso')
LinearRegression = LazyCallable('sklearn.linear_model', 'LinearRegression')
ElasticNet = LazyCallable('sklearn.linear_model', 'ElasticNet')
HuberRegressor = LazyCallable('sklearn.linear_model', 'HuberRegressor')
PCA = LazyCallable('sklearn.decomposition', 'PCA')
RandomForestRegressor = LazyCallable('sklearn.ensemble', 'RandomForestRegressor')
GradientBoostingRegressor = LazyCallable('sklearn.ensemble', 'GradientBoostingRegressor')
GaussianProcessRegressor = LazyCallable('sklearn.gaussian_process', 'GaussianProcessRegressor')
MLPRegressor = LazyCallable('sklearn.neural_network', 'MLPRegressor')
RBF = LazyCallable('sklearn.gaussian_process.kernels', 'RBF')
C = LazyCallable('sklearn.gaussian_process.kernels', 'ConstantKernel')
StandardScaler = LazyCallable('sklearn.preprocessing', 'StandardScaler')
mean_squared_error = LazyCallable('sklearn.metrics', 'mean_squared_error')
r2_score = LazyCallable('sklearn.metrics', 'r2_score')
clone = LazyCallable('sklearn.base', 'clone')
xgb = LazyModule('xgboost')


def parse_hidden_layers(value, default=(64, 32)):
    """Parse an ANN hidden-layer spec into a tuple of positive ints.

    Accepts what a user is likely to type in a text box: ``"64, 32"``,
    ``"64-32"``, ``"(64, 32)"``, ``"100"``, or an already-built tuple/list.
    Anything unparseable falls back to *default* rather than raising, so a typo
    cannot abort a long batch run.
    """
    if isinstance(value, (tuple, list)):
        sizes = [int(v) for v in value if int(v) > 0]
        return tuple(sizes) if sizes else tuple(default)
    text = str(value).strip().strip("()[]")
    if not text:
        return tuple(default)
    parts = [p for p in re.split(r"[,\-;x\s]+", text) if p]
    sizes = []
    for p in parts:
        try:
            n = int(float(p))
        except (TypeError, ValueError):
            continue
        if n > 0:
            sizes.append(n)
    return tuple(sizes) if sizes else tuple(default)


PLS_DEFAULT_COMPONENTS = 32


def default_pls_components(n_bands):
    """Default PLS-R component count for a dataset with *n_bands* bands.

    The parameter-table default (32), capped at the band count.  Every GUI uses
    this once data is loaded, so the desktop tool and the QGIS plugin start from
    the same model."""
    try:
        n = int(n_bands)
    except (TypeError, ValueError):
        return PLS_DEFAULT_COMPONENTS
    return max(1, min(PLS_DEFAULT_COMPONENTS, n)) if n > 0 else PLS_DEFAULT_COMPONENTS


# Singular values below this fraction of the largest carry no signal: a
# component along such a direction only fits rounding noise.
RANK_RTOL = 1e-10


def spectral_rank(X):
    """Numerical rank of a (scaled) spectra matrix.

    Smoothing, derivatives, SNV, continuum removal and band binning leave
    fewer independent directions than bands.  A PLS/PCA component count above
    this rank fits rounding noise: the coefficients explode (1e12 and more) and
    the predictions change with the BLAS build.  The relative tolerance is far
    from both real signal and rounding, so every platform finds the same rank.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or min(X.shape) == 0:
        return 0
    try:
        s = np.linalg.svd(np.nan_to_num(X), compute_uv=False)
    except np.linalg.LinAlgError:
        return int(min(X.shape))
    if s.size == 0 or not s[0] > 0:
        return 1
    return max(1, int((s > s[0] * RANK_RTOL).sum()))


def clamp_n_components(model, n_samples, n_features, X=None):
    """Clamp a decomposition estimator's ``n_components`` to what the data allows.

    With the training matrix ``X`` the bound is also its numerical rank
    (:func:`spectral_rank`), so no component is fitted to rounding noise.

    PLS / PCA require ``n_components <= min(n_samples, n_features)``.  A user-set
    or default count (e.g. 50, or ``len(wavelengths)``) can exceed that bound once
    the training set is small or the feature grid has been thinned (resampling /
    binning), making ``fit`` raise ``ValueError: n_components upper bound is ...``.

    Returns the model unchanged when it has no ``n_components`` or the value is
    already valid; otherwise returns a clone with a clamped ``n_components`` (>= 1)
    so the caller's estimator is never mutated.
    """
    try:
        params = model.get_params()
    except Exception:
        return model
    upper = max(1, min(int(n_samples), int(n_features)))
    rank_needed = X is not None and any(
        k == 'n_components' or k.endswith('__n_components') for k in params)
    if rank_needed:
        upper = max(1, min(upper, spectral_rank(X)))
    # Plain estimators use 'n_components'; pipelines (PCR = PCA → regressor)
    # expose it as '<step>__n_components'.
    updates = {}
    for key, val in params.items():
        if key != 'n_components' and not key.endswith('__n_components'):
            continue
        if val is None or isinstance(val, bool):
            continue
        try:
            requested = int(val)
        except (TypeError, ValueError):
            continue
        if float(val) != requested:   # fractional PCA "variance to keep" spec
            continue
        if requested > upper:
            updates[key] = upper
    if not updates:
        return model
    clamped = clone(model)
    clamped.set_params(**updates)
    return clamped


def make_pcr_estimator(pca, regressor=None):
    """Unfitted PCA → linear-regression pipeline (principal component regression).

    The GUI's "PCA" model is fitted as a separate PCA projection plus a
    ``LinearRegression`` on the scores.  Anything that refits the model on the
    full spectra (cross-validation, compositional coordinates) must refit BOTH
    steps together, which this pipeline does.
    """
    from sklearn.pipeline import Pipeline
    reg = LinearRegression() if regressor is None else clone(regressor)
    return Pipeline([('pca', clone(pca)), ('regressor', reg)])


def full_spectrum_estimator(model, pca_component=None):
    """Estimator that maps SCALED spectra → scaled y (what CV refits).

    ``model`` alone for every algorithm except PCA, where it is the score-space
    regressor and has to be preceded by the PCA projection.
    """
    if pca_component is not None:
        return make_pcr_estimator(pca_component, model)
    return model


def predict_full_spectrum(model, X_scaled, pca_component=None):
    """Predict (scaled y) from scaled spectra, applying the PCA projection first
    for PCA models."""
    Z = pca_component.transform(X_scaled) if pca_component is not None else X_scaled
    return np.asarray(model.predict(Z), dtype=float).ravel()


def create_model(model_type, params, n_cores=1):
    """
    Create a model instance based on type and parameters
    """
    try:
        if model_type == "PLS-R":
            # Cap at a reasonable upper limit and floor at 1: PLSRegression requires
            # n_components >= 1, so a 0/negative entry must not reach the estimator
            # (clamp_n_components only bounds it from above).
            n_components = max(1, min(int(params['n_components']), 50))
            return PLSRegression(n_components=n_components)

        elif model_type == "PCA":
            # NOTE: a bare PCA is a transformer, not a regressor.  Training
            # fits it as the projection step and puts a LinearRegression on the
            # scores; use make_pcr_estimator() wherever a single estimator
            # with fit/predict on the spectra is needed.
            n_components = max(1, min(int(params['n_components']), 50))
            return PCA(n_components=n_components,
                      svd_solver=params['svd_solver'],
                      whiten=params['whiten'])
        
        elif model_type == "Ridge":
            return Ridge(
                alpha=float(params['alpha']),
                solver=params['solver'],
                max_iter=int(params['max_iter'])
            )
        
        elif model_type == "Lasso":
            return Lasso(
                alpha=float(params['alpha']),
                max_iter=int(params['max_iter']),
                selection=params['selection'],
                tol=float(params['tol'])
            )
        
        elif model_type == "Multiple Linear Regression":
            return LinearRegression(fit_intercept=params['fit_intercept'])
        
        elif model_type == "Elastic Net":
            return ElasticNet(
                alpha=float(params['alpha']),
                l1_ratio=float(params['l1_ratio']),
                max_iter=int(params['max_iter']),
                tol=float(params['tol'])
            )
        
        elif model_type == "Huber Regressor":
            return HuberRegressor(
                epsilon=float(params['epsilon']),
                max_iter=int(params['max_iter']),
                alpha=float(params['alpha'])
            )
        
        elif model_type == "Gradient Boosting":
            return GradientBoostingRegressor(
                n_estimators=int(params['n_estimators']),
                learning_rate=float(params['learning_rate']),
                max_depth=int(params['max_depth']),
                min_samples_split=int(params['min_samples_split']),
                min_samples_leaf=int(params['min_samples_leaf']),
                subsample=float(params['subsample']),
                random_state=42
            )
        
        elif model_type == "Gaussian Process":
            # Create RBF kernel with length scale
            kernel = C(1.0, (1e-3, 1e3)) * RBF(params['length_scale'], (1e-2, 1e2))
            return GaussianProcessRegressor(
                kernel=kernel,
                alpha=float(params['alpha']),
                n_restarts_optimizer=int(params['n_restarts_optimizer']),
                random_state=42
            )
        
        elif model_type == "Random Forest":
            max_depth = None if str(params['max_depth']).lower() == "none" else int(params['max_depth'])
            
            # Parse max_features safely
            max_feat_raw = str(params['max_features']).strip().lower()
            if max_feat_raw == 'none':
                max_features = None
            elif max_feat_raw in ['sqrt', 'log2']:
                max_features = max_feat_raw
            else:
                try:
                    max_features = int(max_feat_raw)
                except ValueError:
                    try:
                        max_features = float(max_feat_raw)
                    except ValueError:
                        max_features = 'sqrt'
            
            return RandomForestRegressor(
                n_estimators=int(params['n_estimators']),
                max_depth=max_depth,
                min_samples_split=int(params['min_samples_split']),
                min_samples_leaf=int(params['min_samples_leaf']),
                max_features=max_features,
                bootstrap=bool(params['bootstrap']),
                n_jobs=n_cores,
                random_state=42
            )
        
        elif model_type == "Artificial Neural Network":
            # Multi-layer perceptron.  "64, 32" in the GUI means two hidden
            # layers of 64 and 32 neurons; a single number means one layer.
            hidden = parse_hidden_layers(params.get('hidden_layer_sizes', '64, 32'))
            early = bool(params.get('early_stopping', True))
            return MLPRegressor(
                hidden_layer_sizes=hidden,
                activation=params.get('activation', 'relu'),
                solver=params.get('solver', 'adam'),
                alpha=float(params.get('alpha', 1e-4)),
                learning_rate_init=float(params.get('learning_rate_init', 1e-3)),
                max_iter=int(params.get('max_iter', 2000)),
                # A validation split only makes sense with enough samples; the
                # GUI default keeps it on, and sklearn needs >= 2 rows to split.
                early_stopping=early,
                validation_fraction=float(params.get('validation_fraction', 0.1)),
                n_iter_no_change=int(params.get('n_iter_no_change', 20)),
                random_state=42,
            )

        elif model_type == "XGBoost":
            return xgb.XGBRegressor(
                n_estimators=int(params['n_estimators']),
                max_depth=int(params['max_depth']),
                learning_rate=float(params['learning_rate']),
                subsample=float(params['subsample']),
                colsample_bytree=float(params['colsample_bytree']),
                reg_alpha=float(params['reg_alpha']),
                reg_lambda=float(params['reg_lambda']),
                n_jobs=n_cores,
                random_state=42
            )
        
        else:  # SVM
            gamma_val = params['gamma'] if params['gamma'] in ['scale', 'auto'] else float(params['gamma'])
            return SVR(
                kernel=params['kernel'],
                C=float(params['C']),
                degree=int(params['degree']),
                gamma=gamma_val,
                epsilon=float(params['epsilon'])
            )
            
    except Exception as e:
        raise Exception(f"Model creation failed: {str(e)}")

def _component_estimator(model_type, n_comp):
    if model_type == "PLS-R":
        return PLSRegression(n_components=n_comp)
    if model_type == "PCA":
        return make_pcr_estimator(PCA(n_components=n_comp))
    return None


def evaluate_component_counts(n_comps, X, y, folds, model_type, scaler_y):
    """Cross-validated RMSE / R² (original y scale) for several component counts.

    Every count is scored on the SAME folds of the TRAINING data only; the
    out-of-fold predictions are pooled (RMSECV = sqrt(PRESS / n), Q²).
    Returns ``[(n_comp, rmse, r2), ...]`` (``inf`` / ``nan`` when a fit fails).
    """
    y_orig = scaler_y.inverse_transform(np.asarray(y).reshape(-1, 1)).ravel()
    out = []
    for n_comp in n_comps:
        try:
            pred = np.empty(len(y), dtype=float)
            for tr, te in folds:
                est = _component_estimator(model_type, n_comp)
                if est is None:
                    raise ValueError(f"no component model for {model_type}")
                est.fit(X[tr], y[tr])
                pred[te] = np.asarray(est.predict(X[te]), dtype=float).ravel()
            yp = scaler_y.inverse_transform(pred.reshape(-1, 1)).ravel()
            rmse = float(np.sqrt(mean_squared_error(y_orig, yp)))
            out.append((n_comp, rmse, float(r2_score(y_orig, yp))))
        except Exception:
            out.append((n_comp, float('inf'), float('nan')))
    return out


def optimize_components_parallel(X_train_scaled, y_train_scaled, model_type,
                                 max_components, scaler_y, n_jobs, cv_folds=5,
                                 random_state=42):
    """Choose the PLS-R / PCR component count by K-fold CV on the TRAINING set.

    The held-out test set is never used here: selecting the count on the test
    set and then reporting test metrics would make those metrics optimistic.

    Returns ``(optimal_components, components, rmse_values, r2_values)`` where
    the RMSE / R² are cross-validated (RMSECV / Q²); ``(None, [], [], [])`` when
    nothing could be evaluated.
    """
    try:
        from sklearn.model_selection import KFold as _KFold
        X = np.asarray(X_train_scaled, dtype=float)
        y = np.asarray(y_train_scaled, dtype=float).ravel()
        n, p = X.shape
        k = int(max(2, min(cv_folds, n)))
        folds = list(_KFold(n_splits=k, shuffle=True,
                            random_state=random_state).split(X))
        min_train = min(len(tr) for tr, _ in folds)
        upper = int(min(max_components, p, min_train))
        component_range = list(range(1, upper + 1))
        if not component_range:
            return None, [], [], []

        # One task per worker (not per component count): each task receives
        # the training matrix once, instead of once per evaluated count.
        n_jobs = max(1, int(n_jobs or 1))
        chunks = [component_range[i::n_jobs] for i in range(n_jobs)]
        chunks = [c for c in chunks if c]
        # max_nbytes=None disables loky's array memmapping, which on Windows can
        # leave a temp memmap folder whose cleanup races the resource_tracker and
        # spams "FileNotFoundError" warnings at shutdown.
        parts = Parallel(n_jobs=len(chunks), max_nbytes=None)(
            delayed(evaluate_component_counts)(c, X, y, folds, model_type, scaler_y)
            for c in chunks)
        results = sorted(r for part in parts for r in part)

        components = [r[0] for r in results]
        rmse_values = [r[1] for r in results]
        r2_values = [r[2] for r in results]
        if not np.any(np.isfinite(rmse_values)):
            return None, components, rmse_values, r2_values
        optimal_components = components[int(np.nanargmin(rmse_values))]
        return optimal_components, components, rmse_values, r2_values

    except Exception:
        return None, [], [], []

def parse_parameter_value(param_name, param_value, param_type):
    """Parse parameter value based on its expected type"""
    try:
        if param_value.lower() == "none":
            return None
        elif param_value.lower() in ["true", "false"]:
            return param_value.lower() == "true"
        elif param_type in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf",
                           "n_components", "degree", "max_iter", "n_restarts_optimizer",
                           "n_iter_no_change"]:
            return int(float(param_value)) if param_value.lower() != "none" else None
        elif param_type in ["alpha", "C", "epsilon", "tol", "learning_rate", "subsample",
                           "colsample_bytree", "reg_alpha", "reg_lambda", "l1_ratio",
                           "length_scale", "learning_rate_init", "validation_fraction"]:
            return float(param_value)
        elif param_type == "hidden_layer_sizes":
            # Free text such as "64, 32"; validated by parse_hidden_layers when
            # the estimator is built, so a typo cannot abort a batch run here.
            return param_value
        else:
            return param_value
    except Exception:
        return param_value
