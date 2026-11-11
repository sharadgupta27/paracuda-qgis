"""
Cross-validation utilities for spectral analysis

@author: Sharad Kumar Gupta
"""
import math

import numpy as np
from ..models.model_training import clamp_n_components

# scikit-learn imported lazily (see utils/lazy_imports.py) so this module is cheap
# to import at GUI startup; it loads on first cross-validation run.
from ..utils.lazy_imports import LazyCallable

KFold = LazyCallable('sklearn.model_selection', 'KFold')
LeaveOneOut = LazyCallable('sklearn.model_selection', 'LeaveOneOut')
mean_squared_error = LazyCallable('sklearn.metrics', 'mean_squared_error')
r2_score = LazyCallable('sklearn.metrics', 'r2_score')
clone = LazyCallable('sklearn.base', 'clone')

# Leave-P-Out has C(n, p) splits (161 700 for n=100, p=3).  Beyond this many,
# a reproducible random subset of p-subsets is evaluated instead (Monte-Carlo
# leave-p-out), which estimates the same quantity at bounded cost.
MAX_LPO_SPLITS = 1000

_NAN6 = ([], [], float('nan'), float('nan'), float('nan'), float('nan'))

# Last cross-validation failure message (None when the last run succeeded), so
# callers can report WHY a CV result is NaN.
last_error = None


def rmse_original_scale_factory(scaler_y):
    """
    Returns a scorer function that computes RMSE in the original y scale.
    """
    def rmse_original(y_true_scaled, y_pred_scaled):
        # Inverse transform both y_true and y_pred
        y_true = scaler_y.inverse_transform(np.asarray(y_true_scaled).reshape(-1, 1)).ravel()
        y_pred = scaler_y.inverse_transform(np.asarray(y_pred_scaled).reshape(-1, 1)).ravel()
        return np.sqrt(mean_squared_error(y_true, y_pred))
    return rmse_original


def r2_original_scale_factory(scaler_y):
    """
    Returns a scorer function that computes R2 in the original y scale.
    """
    def r2_original(y_true_scaled, y_pred_scaled):
        # Inverse transform both y_true and y_pred
        y_true = scaler_y.inverse_transform(np.asarray(y_true_scaled).reshape(-1, 1)).ravel()
        y_pred = scaler_y.inverse_transform(np.asarray(y_pred_scaled).reshape(-1, 1)).ravel()
        return r2_score(y_true, y_pred)
    return r2_original


def _leave_p_out_splits(n, p, max_splits=MAX_LPO_SPLITS, seed=42):
    """All leave-p-out splits when there are at most ``max_splits`` of them,
    otherwise a reproducible random sample of ``max_splits`` distinct p-subsets."""
    from itertools import combinations
    idx = np.arange(n)
    total = math.comb(n, p)
    if total <= max_splits:
        subsets = combinations(range(n), p)
    else:
        rng = np.random.default_rng(seed)
        seen, subsets = set(), []
        while len(subsets) < max_splits:
            s = tuple(sorted(rng.choice(n, p, replace=False).tolist()))
            if s not in seen:
                seen.add(s)
                subsets.append(s)
    out = []
    for s in subsets:
        te = np.asarray(s, dtype=int)
        mask = np.ones(n, dtype=bool)
        mask[te] = False
        out.append((idx[mask], te))
    return out, total


def make_cv_splits(cv_strategy, cv_params, X, y):
    """Return ``(splits, kind)`` for a GUI CV choice, or ``(None, None)``.

    K-Fold only passes ``random_state`` when shuffling: scikit-learn rejects a
    seed with ``shuffle=False``.
    """
    cv_params = cv_params or {}
    n = X.shape[0]
    if cv_strategy == "K-Fold":
        k = int(cv_params.get('k_folds', 5))
        k = max(2, min(k, n))
        shuffle = bool(cv_params.get('shuffle', True))
        cv = KFold(n_splits=k, shuffle=shuffle, random_state=42 if shuffle else None)
        return list(cv.split(X, y)), 'kfold'
    if cv_strategy == "Leave-One-Out":
        return list(LeaveOneOut().split(X, y)), 'loo'
    if cv_strategy == "Leave-P-Out":
        p = int(cv_params.get('p_out', 2))
        if not 1 <= p < n:
            raise ValueError(f"Leave-P-Out needs 1 <= p < n (p={p}, n={n}).")
        if p == 1:
            return list(LeaveOneOut().split(X, y)), 'loo'
        splits, _total = _leave_p_out_splits(n, p)
        return splits, 'lpo'
    return None, None


def _single_threaded(model):
    """Clone of ``model`` with its own ``n_jobs`` set to 1 (when it has one), so
    an outer parallel CV loop does not multiply into n_jobs² workers."""
    est = clone(model)
    try:
        params = est.get_params()
    except Exception:  # noqa: BLE001
        return est
    for key in [k for k in params if k == 'n_jobs' or k.endswith('__n_jobs')]:
        try:
            est.set_params(**{key: 1})
        except Exception:  # noqa: BLE001
            pass
    return est


def _fit_fold(model, X, y, tr, te):
    est = clone(model)
    est.fit(X[tr], y[tr])
    return te, np.asarray(est.predict(X[te]), dtype=float).ravel()


def perform_cross_validation(X_scaled, y_scaled, model, cv_strategy, cv_params, scaler_y, n_jobs):
    """Cross-validate ``model`` and report metrics on the ORIGINAL scale of y.

    Returns ``(rmse_scores, r2_scores, rmse_mean, r2_mean, rmse_std, r2_std)``.

    * K-Fold: per-fold RMSE / R²; the means and SDs are over folds.
    * Leave-One-Out: a one-sample fold has no R², and the mean of one-sample
      RMSEs is the MAE, so the headline RMSE and R² are POOLED over all
      out-of-fold predictions (RMSECV = sqrt(PRESS / n), Q²).  The per-fold
      list holds the absolute errors; R² per fold and both SDs are NaN.
    * Leave-P-Out: per-fold scores as K-Fold, headline RMSE / R² pooled over
      every (sample, fold) prediction; at most ``MAX_LPO_SPLITS`` splits.

    Each fold is fitted once (both metrics come from the same predictions).  A
    failure returns NaN metrics - never zeros, which would read as a perfect
    model - and the reason is kept in :data:`last_error`.
    """
    global last_error
    last_error = None
    try:
        X_scaled = np.asarray(X_scaled, dtype=float)
        y_scaled = np.asarray(y_scaled, dtype=float).ravel()
        splits, kind = make_cv_splits(cv_strategy, cv_params, X_scaled, y_scaled)
        if splits is None:
            return _NAN6

        # PLS/PCA require n_components <= min(n_samples, n_features) for EVERY
        # training fold, so clamp to the smallest fold.
        min_train = min(len(tr) for tr, _ in splits)
        model = clamp_n_components(model, min_train, X_scaled.shape[1])

        n_jobs = max(1, int(n_jobs or 1))
        base = _single_threaded(model) if n_jobs > 1 else model

        import joblib
        # max_nbytes=None: no loky memmap folder (avoids the Windows
        # resource_tracker "FileNotFoundError" cleanup warning at shutdown).
        with joblib.parallel_config(max_nbytes=None):
            results = joblib.Parallel(n_jobs=n_jobs)(
                joblib.delayed(_fit_fold)(base, X_scaled, y_scaled, tr, te)
                for tr, te in splits)

        def _orig(v):
            return scaler_y.inverse_transform(np.asarray(v, float).reshape(-1, 1)).ravel()

        y_orig = _orig(y_scaled)
        fold_rmse, fold_r2, all_true, all_pred = [], [], [], []
        for te, pred_s in results:
            yt, yp = y_orig[te], _orig(pred_s)
            all_true.append(yt)
            all_pred.append(yp)
            fold_rmse.append(float(np.sqrt(np.mean((yt - yp) ** 2))))
            fold_r2.append(float(r2_score(yt, yp)) if yt.size >= 2 else float('nan'))
        yt_all = np.concatenate(all_true)
        yp_all = np.concatenate(all_pred)

        if kind == 'kfold':
            rmse_mean = float(np.mean(fold_rmse))
            r2_mean = float(np.nanmean(fold_r2))
            rmse_std = float(np.std(fold_rmse))
            r2_std = float(np.nanstd(fold_r2))
            return fold_rmse, fold_r2, rmse_mean, r2_mean, rmse_std, r2_std

        # Pooled out-of-fold metrics (LOO / LPO).
        rmse_mean = float(np.sqrt(np.mean((yt_all - yp_all) ** 2)))
        ss_tot = float(np.sum((yt_all - yt_all.mean()) ** 2))
        r2_mean = (1.0 - float(np.sum((yt_all - yp_all) ** 2)) / ss_tot
                   if ss_tot > 0 else float('nan'))
        if kind == 'loo':
            return fold_rmse, [], rmse_mean, r2_mean, float('nan'), float('nan')
        return (fold_rmse, fold_r2, rmse_mean, r2_mean,
                float(np.std(fold_rmse)), float(np.nanstd(fold_r2)))

    except Exception as e:  # noqa: BLE001
        last_error = str(e)
        print(f"Cross-validation error: {e}")
        return _NAN6


def cv_derived_metrics(y_original, cv_rmse_mean):
    """RPD and normalized RMSEP for a cross-validation run.

    ``perform_cross_validation`` returns a fixed 6-tuple that several callers
    unpack positionally, so these two extra measures are provided separately
    rather than by widening that signature.

    Args:
        y_original: the target values on their ORIGINAL scale (not scaled).
        cv_rmse_mean: mean CV RMSE, already back-transformed to that scale.

    Returns:
        ``{'cv_rpd': float, 'cv_nrmsep': float}`` - ``nan`` when undefined.
    """
    from ..models.batch_processing import compute_rpd, compute_nrmsep

    return {
        'cv_rpd': compute_rpd(y_original, rmse=cv_rmse_mean),
        'cv_nrmsep': compute_nrmsep(y_original, rmse=cv_rmse_mean),
    }


def format_cv_line(label, mean, std, prec=3):
    """``"CV R² = 0.812 ± 0.034"`` - the ``± …`` is dropped when the spread is
    undefined (Leave-One-Out), and a failed run reads ``n/a``."""
    if mean is None or not np.isfinite(mean):
        return f"{label} = n/a (cross-validation failed{': ' + last_error if last_error else ''})"
    if std is None or not np.isfinite(std):
        return f"{label} = {mean:.{prec}f} (pooled)"
    return f"{label} = {mean:.{prec}f} ± {std:.{prec}f}"
