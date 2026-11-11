"""
Uncertainty analysis for spectral calibration models.

Implements the layered reporting package anchored on the IUPAC technical report
on multivariate calibration (Olivieri et al., 2006, Pure Appl. Chem. 78:633-661):

  1. Global figures of merit on each split - bias, RMSEP, SEP, RPIQ and Lin's
     concordance correlation coefficient, with the RMSEP² ≈ SEP² + bias²
     decomposition (Fearn, 2002; Bellon-Maurel et al., 2010; Lin, 1989).
  2. Sample-specific prediction intervals - the leverage-based interval used by
     ASTM E1655 / The Unscrambler, and the Faber & Kowalski (1997) error-
     propagation interval (calibration, spectral-noise and reference-noise terms).
  3. Correction of the apparent prediction error for reference-lab error,
     MSEP_true ≈ MSEP_apparent − σ²_ref (Faber & Kowalski, 1997b).
  4. Resampling / machine-learning intervals - bootstrap (bagging) prediction
     variance, quantile regression forests (Meinshausen, 2006) and split/cross
     conformal prediction (Lei et al., 2018).
  5. Validation of the intervals themselves - PICP (Malone et al., 2011), mean
     interval width, PIT histograms, quantile-coverage curves and proper scoring
     rules (CRPS, interval score), as recommended by Schmidinger & Heuvelink (2023).
  6. Metrological propagation (JCGM 100 GUM law + JCGM 101 Monte Carlo) of the
     prediction uncertainty to a soil-organic-carbon stock.

Everything here is toolkit-free (no Tk / Qt) so the desktop tool, the QGIS
plugin and the PyPI package share one implementation.  The fitted
:class:`UncertaintyModel` is picklable and is stored inside the saved model file,
so a loaded model produces the same intervals for unknown tabular data and for
every pixel of an image.

Conventions: ``Xs`` is the *scaled* feature matrix (after preprocessing and the
model's ``scaler_X``, before any PCA projection); ``X_raw`` is the spectra on the
model grid *before* preprocessing (used to propagate radiometric noise).  All
returned values are in the property's original units.

@author: Sharad Kumar Gupta
"""
import contextlib
import math

import numpy as np

from ..preprocessing.data_processing import preprocess_spectra

# ── Method catalogue ─────────────────────────────────────────────────────────
METHODS = {
    'leverage': "Leverage (ASTM E1655)",
    'fk': "Faber-Kowalski (error propagation)",
    'bootstrap': "Bootstrap / bagging",
    'qrf': "Quantile regression forest",
    'conformal': "Conformal prediction",
}
METHOD_ORDER = list(METHODS)
SHORT_NAMES = {
    'leverage': "Leverage", 'fk': "Faber-Kowalski", 'bootstrap': "Bootstrap",
    'qrf': "QRF", 'conformal': "Conformal",
}
# Order in which the "primary" method is chosen for single-number outputs
# (image σ map, stock propagation): analytic error propagation first.
PRIMARY_PREFERENCE = ['fk', 'leverage', 'bootstrap', 'conformal', 'qrf']
CONFIDENCE_LEVELS = ["0.90", "0.95", "0.99"]
SPLITS = ['Train', 'CV', 'Test']
SPLIT_LABELS = {
    'Train': "Training (in-sample)",
    'CV': "Validation (CV out-of-fold)",
    'Test': "Test (independent)",
}
# Nominal levels for the quantile-coverage (reliability) curve.
COVERAGE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])

DEFAULT_SETTINGS = {
    'enabled': True,
    'methods': ['leverage', 'fk', 'conformal'],
    'level': 0.95,
    'n_boot': 50,
    'sigma_ref': None,        # reference-lab SD, property units (None = no correction)
    'sigma_x': 'auto',        # spectral noise SD on the raw spectra ('auto' | float)
    'mc_draws': 20,           # Monte Carlo draws for spectral-noise propagation
    'cv_folds': 5,            # folds for the out-of-fold residuals (s_e, conformal)
    'stock_enabled': False,   # GUM / Monte Carlo propagation to SOC stock
    'bd': 1.30, 'u_bd': 0.10,         # bulk density, g/cm³
    'depth': 30.0, 'u_depth': 1.0,    # layer depth, cm
    'coarse': 0.0, 'u_coarse': 0.0,   # coarse (>2 mm) fraction, 0-1
    'stock_draws': 5000,
    'seed': 42,
}

# Process-wide cap on the pixel block pushed through the heavier interval
# methods at once (QRF weights are block × n_train dense).
_SUB_CHUNK = 4000


# Plain-language explanations shared by every GUI (panel captions, tooltips and
# the "How does this work?" dialog).  (one-line caption, tooltip)
METHOD_HELP = {
    'leverage': (
        "Wider ranges for samples that look unlike the calibration spectra.",
        "Leverage-based interval (ASTM E1655). The typical cross-validated error is "
        "scaled up for samples far from the centre of the calibration data "
        "(high leverage h): ŷ ± t·s_e·√(1+h). Native for PLS-R and PCR; for other "
        "algorithms h is measured in a PCA space of the spectra. Fast."),
    'fk': (
        "Adds up the error sources: model, instrument noise and lab error.",
        "Faber-Kowalski error propagation. The predicted variance is the sum of a "
        "calibration term (h·s_e²), the instrument (spectral) noise pushed through "
        "preprocessing + model, the reference-lab error and the remaining model "
        "error. Use 'Known error sources' below to supply the noise and lab error. Fast."),
    'bootstrap': (
        "Refits the model many times; disagreement between refits = uncertainty.",
        "Bootstrap / bagging. The model is refitted on resampled training sets; the "
        "spread of their predictions (model variance) plus the out-of-bag residual "
        "variance gives the interval. Works for any algorithm, but costs one refit "
        "per 'Bootstrap refits' and the refits are stored in the saved model."),
    'qrf': (
        "Learns how large the errors are in each region of the spectra.",
        "Quantile regression forest (Meinshausen 2006). For a Random Forest model the "
        "forest itself gives conditional quantiles; for other algorithms a forest is "
        "trained on the model's cross-validated errors, so the interval can be "
        "asymmetric and change from sample to sample. Moderate cost."),
    'conformal': (
        "Distribution-free range from cross-validated errors (same width for all).",
        "Conformal prediction (Lei et al. 2018). The interval half-width is the "
        "quantile of the absolute cross-validated errors, which guarantees the chosen "
        "coverage on average without assuming normal errors. Same width for every "
        "sample. Fast."),
}

UNCERTAINTY_HELP = """\
WHAT IS UNCERTAINTY ANALYSIS?
Every prediction is given a range (a prediction interval) that should contain the
true value with the chosen confidence - e.g. at 95 %, 95 of 100 true values fall
inside their ranges.  A narrow range means a reliable prediction.

1. WHEN YOU RUN THE MODEL (training)
The data are split into a training set, cross-validation folds (CV) and an
independent test set (step 5, Validate).  For these samples the true values are
known, so PARACUDA-NG can CHECK how honest the ranges are:
  • Accuracy: bias, RMSEP, SEP, RPIQ and Lin's concordance (ρc) per set, with the
    RMSEP² = SEP² + bias² split and - if you give the lab error - the "true" RMSEP
    after removing reference-lab noise.
  • Coverage (PICP): the share of true values inside their ranges.  Close to the
    confidence level = honest; lower = ranges too narrow (over-confident).
  • Width (MPIW): narrower is better at equal coverage.
  • PIT histogram: flat = well calibrated; U-shape = too narrow; hump = too wide.
  • Quantile coverage: coverage at 10 %…99 % (curve on the diagonal = ideal).
  • CRPS and interval score: one number that rewards honest AND narrow ranges.
  The TEST set is the independent check.  Training coverage is in-sample and
  optimistic; CV coverage is partly built in because the ranges are learned from
  the CV errors.
  Results: Excel sheets "Unc_…", extra pages in the PDF report, the Visualization tab.

2. WHEN YOU PREDICT NEW SPECTRA OR AN IMAGE (Step step 7 (Apply))
New samples have no reference values, so their actual error cannot be measured.
Instead, the error behaviour learned in step 1 is transferred to each new sample:
  • the typical error size from cross-validation (s_e) - the baseline width,
  • how unusual the new spectrum is compared with the calibration spectra
    (leverage h) - unusual samples get wider ranges and are flagged
    "outside the calibration domain",
  • the disagreement between bootstrap models, or the error spread of similar
    training samples (quantile forest),
  • instrument noise and lab error, if you supplied them.
The result is an EXPECTED uncertainty per sample / pixel, whose reliability was
proven on the test set in step 1.  If your prediction file does contain the
property column, PARACUDA-NG also checks the ranges against it automatically.

OPTIONAL: SOC STOCK (Step step 7 (Apply))
Stock (Mg C/ha) = SOC (%) × bulk density × depth × (1 − coarse fraction).  The
prediction uncertainty and the uncertainties of bulk density, depth and coarse
fraction are combined with the GUM law of propagation and checked by Monte Carlo,
with a budget showing which input dominates.

CHOOSING METHODS
  Leverage / Faber-Kowalski - fast, sample-specific; standard for PLS-R.
  Conformal - fast, guaranteed average coverage, same width for all samples.
  Bootstrap - any algorithm; slower; larger model file.
  Quantile forest - adapts to where errors are large; any algorithm.
Select several to compare them side by side in the report.

Key references: Olivieri et al. 2006 (IUPAC); ASTM E1655; Faber & Kowalski 1997;
Bellon-Maurel et al. 2010 (RPIQ); Lin 1989; Meinshausen 2006; Lei et al. 2018;
Malone et al. 2011 (PICP); Schmidinger & Heuvelink 2023; JCGM 100/101 (GUM).
"""


def _num(value, default, lo=None, hi=None, allow_none=False):
    """Parse a user-typed number with a fallback and optional clamping."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None if allow_none else default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None if allow_none else default
    if not math.isfinite(v):
        return None if allow_none else default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def normalize_settings(raw=None):
    """Return a complete, validated settings dict from GUI values.

    Accepts strings straight from entry widgets; anything unparseable falls back
    to the default rather than raising, so a typo cannot abort a long run.
    """
    s = dict(DEFAULT_SETTINGS)
    raw = dict(raw or {})
    s['enabled'] = bool(raw.get('enabled', s['enabled']))
    methods = raw.get('methods', s['methods'])
    if isinstance(methods, str):
        methods = [m.strip() for m in methods.split(',')]
    s['methods'] = [m for m in METHOD_ORDER if m in set(methods or [])]
    lvl = _num(raw.get('level', s['level']), 0.95, 0.5, 0.999)
    s['level'] = lvl
    s['n_boot'] = int(_num(raw.get('n_boot', s['n_boot']), 50, 10, 1000))
    s['sigma_ref'] = _num(raw.get('sigma_ref'), None, 0.0, allow_none=True)
    sx = raw.get('sigma_x', s['sigma_x'])
    if isinstance(sx, str) and sx.strip().lower() in ('auto', ''):
        s['sigma_x'] = 'auto'
    else:
        s['sigma_x'] = _num(sx, 0.0, 0.0)
    s['mc_draws'] = int(_num(raw.get('mc_draws', s['mc_draws']), 20, 5, 500))
    # Up to 100 so cv_folds_for's true Leave-One-Out (n_train <= 100) survives.
    s['cv_folds'] = int(_num(raw.get('cv_folds', s['cv_folds']), 5, 2, 100))
    s['stock_enabled'] = bool(raw.get('stock_enabled', False))
    for key, lo, hi in (('bd', 0.01, 5.0), ('u_bd', 0.0, 5.0),
                        ('depth', 0.1, 1000.0), ('u_depth', 0.0, 1000.0),
                        ('coarse', 0.0, 0.99), ('u_coarse', 0.0, 1.0)):
        s[key] = _num(raw.get(key, s[key]), DEFAULT_SETTINGS[key], lo, hi)
    s['stock_draws'] = int(_num(raw.get('stock_draws', s['stock_draws']), 5000, 500, 100000))
    s['seed'] = int(_num(raw.get('seed', s['seed']), 42))
    return s


def cv_folds_for(cv_strategy, cv_params, n_train, default=5):
    """Fold count for the out-of-fold residuals, following the user's CV choice.

    K-Fold uses its K; Leave-One-Out becomes true LOO for small sets (≤ 100) and
    10-fold otherwise (LOO residuals are near-identical to 10-fold for larger n
    at n times the cost); Leave-P-Out and None fall back to ``default``.
    """
    n_train = int(n_train)
    if cv_strategy == "K-Fold":
        with contextlib.suppress(Exception):
            return max(2, min(int((cv_params or {}).get('k_folds', default)), n_train))
    if cv_strategy == "Leave-One-Out":
        return n_train if n_train <= 100 else 10
    return max(2, min(int(default), n_train))


def method_label(key):
    return METHODS.get(key, key)


# ═════════════════════════════════════════════════════════════════════════════
# Layer 1 + 3 - global figures of merit and reference-error correction
# ═════════════════════════════════════════════════════════════════════════════
def lin_ccc(y, yhat):
    """Lin's (1989) concordance correlation coefficient ρc."""
    y = np.asarray(y, float).ravel()
    yhat = np.asarray(yhat, float).ravel()
    if y.size < 2:
        return float('nan')
    sy2 = np.var(y)
    sp2 = np.var(yhat)
    syp = np.mean((y - y.mean()) * (yhat - yhat.mean()))
    den = sy2 + sp2 + (y.mean() - yhat.mean()) ** 2
    return float(2.0 * syp / den) if den > 0 else float('nan')


def figures_of_merit(y, yhat, sigma_ref=None):
    """Bias, RMSEP, SEP, RPIQ, ρc (+ reference-error-corrected values).

    Definitions follow the docx/Fearn (2002) conventions: ``bias = mean(ŷ − y)``,
    ``SEP`` uses n − 1 and is computed about the bias, ``RPIQ = (Q3 − Q1) / RMSEP``.
    When ``sigma_ref`` is given, the apparent errors are corrected with
    ``MSEP_true ≈ MSEP_apparent − σ²_ref`` (floored at zero).
    """
    y = np.asarray(y, float).ravel()
    yhat = np.asarray(yhat, float).ravel()
    ok = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[ok], yhat[ok]
    n = int(y.size)
    out = {'n': n}
    if n < 2:
        for k in ('bias', 'rmsep', 'sep', 'rpiq', 'rpd', 'r2', 'ccc', 'decomp_ratio',
                  'bias_share', 'rmsep_true', 'sep_true', 'rpiq_true', 'ref_share'):
            out[k] = float('nan')
        return out
    e = yhat - y
    bias = float(e.mean())
    rmsep = float(np.sqrt(np.mean(e ** 2)))
    sep = float(np.sqrt(np.sum((e - bias) ** 2) / (n - 1)))
    q1, q3 = np.percentile(y, [25, 75])
    iqr = float(q3 - q1)
    sd = float(np.std(y, ddof=1))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    out.update({
        'bias': bias, 'rmsep': rmsep, 'sep': sep,
        'rpiq': iqr / rmsep if rmsep > 1e-12 else float('nan'),
        'rpd': sd / rmsep if rmsep > 1e-12 else float('nan'),
        'r2': 1.0 - float(np.sum(e ** 2)) / ss_tot if ss_tot > 0 else float('nan'),
        'ccc': lin_ccc(y, yhat),
        # RMSEP² ≈ SEP² + bias² (exact up to the n vs n−1 factor) - ratio ≈ 1.
        'decomp_ratio': (sep ** 2 + bias ** 2) / rmsep ** 2 if rmsep > 1e-12 else float('nan'),
        'bias_share': bias ** 2 / rmsep ** 2 if rmsep > 1e-12 else float('nan'),
        'iqr': iqr,
    })
    if sigma_ref is not None and sigma_ref > 0:
        s2 = float(sigma_ref) ** 2
        rm_t = math.sqrt(max(rmsep ** 2 - s2, 0.0))
        out['rmsep_true'] = rm_t
        out['sep_true'] = math.sqrt(max(sep ** 2 - s2, 0.0))
        out['rpiq_true'] = iqr / rm_t if rm_t > 1e-12 else float('nan')
        out['ref_share'] = min(s2 / rmsep ** 2, 1.0) if rmsep > 1e-12 else float('nan')
    else:
        out['rmsep_true'] = out['sep_true'] = out['rpiq_true'] = float('nan')
        out['ref_share'] = float('nan')
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Shared model plumbing
# ═════════════════════════════════════════════════════════════════════════════
class SpectralPipeline:
    """Raw spectra → preprocessing → scaler_X → [PCA] → model → original units.

    Mirrors the prediction paths (tabular / image): 'Spectral Outlier Removal' is
    a training-time row filter and is therefore not re-applied to new spectra.
    """

    def __init__(self, model, scaler_X, scaler_y, pca_component=None,
                 preprocessing='No Preprocessing', preprocessing_kwargs=None):
        self.model = model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.pca = pca_component
        self.preprocessing = preprocessing or 'No Preprocessing'
        self.preprocessing_kwargs = dict(preprocessing_kwargs or {})

    def predict_scaled(self, Xs):
        Z = self.pca.transform(Xs) if self.pca is not None else Xs
        p = np.asarray(self.model.predict(Z), float).reshape(-1, 1)
        return self.scaler_y.inverse_transform(p).ravel()

    def scale_raw(self, X_raw):
        X = np.asarray(X_raw, float)
        if self.preprocessing not in ('', 'No Preprocessing', 'Spectral Outlier Removal'):
            X = preprocess_spectra(X, self.preprocessing, **self.preprocessing_kwargs)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return self.scaler_X.transform(X)

    def predict_raw(self, X_raw):
        return self.predict_scaled(self.scale_raw(X_raw))


def _base_estimator(model, pca_component):
    """Unfitted copy of the trained estimator (PCA → linear model for PCR)."""
    from sklearn.base import clone
    if pca_component is not None:
        from sklearn.pipeline import make_pipeline
        return make_pipeline(clone(pca_component), clone(model))
    return clone(model)


def _clamp_components(est, n_samples, n_features):
    """PLS / PCA need n_components ≤ min(n, p) on every refit subset."""
    upper = max(1, min(int(n_samples) - 1, int(n_features)))
    with contextlib.suppress(Exception):
        params = est.get_params()
        for key in ('n_components', 'pca__n_components'):
            val = params.get(key)
            if isinstance(val, (int, np.integer)) and val > upper:
                est.set_params(**{key: upper})
    return est


def _fit_predict(est, X_fit, y_fit, X_pred_list):
    est.fit(X_fit, y_fit)
    return [np.asarray(est.predict(Xp), float).ravel() for Xp in X_pred_list]


def out_of_fold_predictions(model, pca_component, Xs, y_scaled, folds, seed=42):
    """K-fold out-of-fold predictions (scaled y) for the training set."""
    from sklearn.model_selection import KFold
    n = Xs.shape[0]
    folds = max(2, min(int(folds), n))
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.empty(n, float)
    for tr, te in kf.split(Xs):
        est = _clamp_components(_base_estimator(model, pca_component), len(tr), Xs.shape[1])
        oof[te] = _fit_predict(est, Xs[tr], y_scaled[tr], [Xs[te]])[0]
    return oof


def estimate_spectral_noise(X_raw, min_bands=50):
    """Robust white-noise SD of the raw spectra from second differences.

    For white noise of SD σ the second difference x[k+1] − 2x[k] + x[k−1] has
    SD σ·√6; a MAD estimate keeps genuine absorption features from inflating it.
    Coarse multispectral grids carry real curvature between bands, so fewer than
    ``min_bands`` bands returns 0 (no automatic noise term) - type a value in
    the GUI instead when the instrument noise of a multispectral sensor is known.

    Returns ``(sigma, note)``.
    """
    if X_raw is None:
        return 0.0, "no raw spectra available"
    X = np.asarray(X_raw, float)
    if X.ndim != 2 or X.shape[1] < min_bands:
        return 0.0, (f"only {0 if X.ndim != 2 else X.shape[1]} bands - automatic "
                     "noise estimate needs a dense spectral grid; term set to 0")
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    d2 = d2[np.isfinite(d2)]
    if d2.size == 0:
        return 0.0, "spectra not finite"
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    return 1.4826 * mad / math.sqrt(6.0), "estimated from spectral second differences (MAD)"


def spectral_noise_variance(pipeline, X_raw, sigma_x, draws, seed=0, chunk=2000):
    """Var[ŷ] induced by white noise of SD ``sigma_x`` on the raw spectra.

    Generalises the Faber-Kowalski term ‖b‖²σ²(ΔX): the noise is propagated by
    Monte Carlo through the full preprocessing + scaling + model chain, so it is
    exact for linear chains and still meaningful for derivative / SNV / non-linear
    models.
    """
    if X_raw is None or not sigma_x or sigma_x <= 0:
        return None
    X = np.asarray(X_raw, float)
    n = X.shape[0]
    out = np.empty(n, float)
    rng = np.random.default_rng(seed)
    draws = max(2, int(draws))
    for s in range(0, n, chunk):
        Xc = X[s:s + chunk]
        preds = np.empty((draws, Xc.shape[0]), float)
        for d in range(draws):
            preds[d] = pipeline.predict_raw(Xc + rng.normal(0.0, sigma_x, Xc.shape))
        out[s:s + chunk] = preds.var(axis=0, ddof=1)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Layer 2 - leverage space
# ═════════════════════════════════════════════════════════════════════════════
class LeverageSpace:
    """Score space for h = 1/n + tᵀ(TᵀT)⁻¹t.

    PLS-R uses its own x-scores and PCR its PCA scores (the native ASTM E1655
    setting).  Other models have no latent space, so a surrogate PCA on the
    scaled training spectra (components to 99 % variance, ≤ 20) provides a
    Mahalanobis-type leverage - an applicability-domain measure rather than the
    model's own leverage, and labelled as such in the report.
    """

    def __init__(self, model, pca_component, Xs_train, model_type=''):
        if hasattr(model, 'x_rotations_') and hasattr(model, 'transform'):
            self.kind, self.proj = 'PLS scores', model
        elif pca_component is not None:
            self.kind, self.proj = 'PCR scores', pca_component
        else:
            from sklearn.decomposition import PCA
            n, p = Xs_train.shape
            cap = max(1, min(20, n - 2, p))
            probe = PCA(n_components=cap, svd_solver='full').fit(Xs_train)
            cum = np.cumsum(probe.explained_variance_ratio_)
            a = int(min(cap, max(1, np.searchsorted(cum, 0.99) + 1)))
            self.kind = f'surrogate PCA ({a} PCs)'
            self.proj = PCA(n_components=a, svd_solver='full').fit(Xs_train)
        T = np.asarray(self.proj.transform(Xs_train), float)
        if T.ndim == 1:
            T = T.reshape(-1, 1)
        self.n = int(Xs_train.shape[0])
        self.A = int(T.shape[1])
        self.G = np.linalg.pinv(T.T @ T)
        h = self.leverage(Xs_train)
        self.h_mean = float(np.mean(h))
        # ASTM E1655 flags samples beyond ~3× the average leverage ((A+1)/n).
        self.h_limit = 3.0 * self.h_mean

    def leverage(self, Xs):
        T = np.asarray(self.proj.transform(Xs), float)
        if T.ndim == 1:
            T = T.reshape(-1, 1)
        return 1.0 / self.n + np.einsum('ij,jk,ik->i', T, self.G, T)


# ═════════════════════════════════════════════════════════════════════════════
# Layer 4 - quantile regression forest
# ═════════════════════════════════════════════════════════════════════════════
class QuantileForest:
    """Meinshausen (2006) QRF weights from a fitted sklearn forest.

    ``support`` are the training responses the conditional distribution is
    built from.  Weights are computed with sparse leaf-indicator products so a
    block of new samples costs O(block × trees × leaf size).
    """

    def __init__(self, forest, Xs_train, support):
        self.forest = forest
        leaves = np.asarray(forest.apply(Xs_train))
        self.n, self.T = leaves.shape
        n_nodes = np.array([e.tree_.node_count for e in forest.estimators_])
        self.offsets = np.concatenate([[0], np.cumsum(n_nodes)[:-1]])
        self.n_cols = int(n_nodes.sum())
        g = leaves + self.offsets[None, :]
        support = np.asarray(support, float).ravel()
        self.order = np.argsort(support, kind='mergesort')
        self.support_sorted = support[self.order]
        g_sorted = g[self.order]
        self.leaf_size = np.bincount(g_sorted.ravel(), minlength=self.n_cols).astype(float)
        from scipy.sparse import csr_matrix
        rows = np.repeat(np.arange(self.n), self.T)
        self.B = csr_matrix((np.ones(rows.size), (rows, g_sorted.ravel())),
                            shape=(self.n, self.n_cols))

    def weights(self, Xs):
        """Dense (m, n_train) weights in sorted-support order (rows sum to 1)."""
        from scipy.sparse import csr_matrix
        leaves = np.asarray(self.forest.apply(Xs)) + self.offsets[None, :]
        m = leaves.shape[0]
        vals = 1.0 / (self.T * np.maximum(self.leaf_size[leaves.ravel()], 1.0))
        A = csr_matrix((vals, (np.repeat(np.arange(m), self.T), leaves.ravel())),
                       shape=(m, self.n_cols))
        W = (A @ self.B.T).toarray()
        s = W.sum(axis=1, keepdims=True)
        return W / np.where(s > 0, s, 1.0)


def _weighted_quantiles(W, support_sorted, qs):
    """Rows of W (weights over sorted support) → quantiles at levels ``qs``."""
    cum = np.cumsum(W, axis=1)
    n = W.shape[1]
    out = np.empty((W.shape[0], len(qs)), float)
    for j, q in enumerate(qs):
        idx = np.minimum((cum < q - 1e-12).sum(axis=1), n - 1)
        out[:, j] = support_sorted[idx]
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Distribution helpers (PIT / CRPS / central intervals)
# ═════════════════════════════════════════════════════════════════════════════
def _z(level):
    from scipy.stats import norm
    return float(norm.ppf(0.5 + level / 2.0))


def _t(level, df):
    from scipy.stats import t
    return float(t.ppf(0.5 + level / 2.0, max(df, 1)))


def _crps_normal(y, mu, sigma):
    from scipy.stats import norm
    sigma = np.maximum(sigma, 1e-12)
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))


def _crps_t(y, mu, sigma, df):
    """Closed-form CRPS of a scaled Student-t (needs df > 1)."""
    from scipy.stats import t as tdist
    from scipy.special import beta
    if df <= 1:
        return _crps_normal(y, mu, sigma)
    sigma = np.maximum(sigma, 1e-12)
    z = (y - mu) / sigma
    F, f = tdist.cdf(z, df), tdist.pdf(z, df)
    term = (2 * math.sqrt(df) * beta(0.5, df - 0.5)) / ((df - 1) * beta(0.5, df / 2) ** 2)
    return sigma * (z * (2 * F - 1) + 2 * f * (df + z ** 2) / (df - 1) - term)


def _sample_crps(y, base, s_sorted, W=None):
    """CRPS of a (weighted) sample: base_i + s_sorted (weights W rows or equal).

    CRPS = Σ w|x − y| − Σ w x (P − Q), with P/Q the weight strictly below/above
    each sorted support point - the exact pairwise term in O(n) per row.
    """
    y = np.asarray(y, float).ravel()
    base = np.asarray(base, float).ravel()
    n = s_sorted.size
    m = y.size
    if W is None:
        W = np.full((m, n), 1.0 / n)
    cum = np.cumsum(W, axis=1)
    P = cum - W
    Q = 1.0 - cum
    d = (base[:, None] + s_sorted[None, :]) - y[:, None]
    term1 = np.sum(W * np.abs(d), axis=1)
    term2 = np.sum(W * s_sorted[None, :] * (P - Q), axis=1)
    return term1 - term2


def _sample_cdf(y, base, s_sorted, W=None):
    d = np.asarray(y, float).ravel() - np.asarray(base, float).ravel()
    if W is None:
        return np.searchsorted(s_sorted, d, side='right') / s_sorted.size
    return np.sum(W * (s_sorted[None, :] <= d[:, None]), axis=1)


def conformal_min_samples(level):
    """Smallest calibration size n for which ⌈(n+1)·level⌉ ≤ n, i.e. for which
    the split-conformal quantile exists and the coverage guarantee holds."""
    return int(math.ceil(level / (1.0 - level) - 1e-9))


def _conformal_q(abs_sorted, level):
    """Split-conformal quantile: the ⌈(n+1)·level⌉-th smallest |residual|.

    When ⌈(n+1)·level⌉ > n the exact interval is unbounded; the largest
    residual is used instead and :func:`run_uncertainty_analysis` warns."""
    n = abs_sorted.size
    # The epsilon keeps binary rounding of (n+1)·level (e.g. 19.000000000000004)
    # from skipping to the next order statistic.
    k = int(math.ceil((n + 1) * level - 1e-9))
    return float(abs_sorted[min(max(k, 1), n) - 1])


# ═════════════════════════════════════════════════════════════════════════════
# The fitted uncertainty model (saved with the trained model)
# ═════════════════════════════════════════════════════════════════════════════
class UncertaintyModel:
    """All fitted pieces needed to put intervals on new predictions."""

    version = 1

    def __init__(self, pipeline, settings, model_type=''):
        self.pipeline = pipeline
        self.settings = dict(settings)
        self.model_type = model_type
        self.methods = list(settings['methods'])
        self.level = float(settings['level'])
        self.alpha = 1.0 - self.level
        self.s_e = float('nan')
        self.nu = 1
        self.sigma_x = 0.0
        self.sigma_x_source = ''
        self.sigma_ref = settings.get('sigma_ref')
        self.lev = None
        self.sigma2_model = 0.0
        self.mean_spec_var = 0.0
        self.boot_models = []
        self.sigma2_res = 0.0
        self.qrf = None
        self.qrf_mode = None
        self.res_signed_sorted = None
        self.res_abs_sorted = None
        self.n_train = 0

    # ---- convenience -------------------------------------------------------
    @property
    def primary(self):
        for key in PRIMARY_PREFERENCE:
            if key in self.methods:
                return key
        return None

    def describe(self):
        """Short multi-line summary for the model-properties dialog."""
        lines = [f"Uncertainty: {', '.join(SHORT_NAMES[m] for m in self.methods)}",
                 f"  Level {self.level:.0%}, s_e (RMSECV) = {self.s_e:.4g}"]
        if self.lev is not None:
            lines.append(f"  Leverage space: {self.lev.kind}, limit h* = {self.lev.h_limit:.3g}")
        if self.sigma_ref:
            lines.append(f"  Reference-lab σ = {self.sigma_ref:.4g}")
        if self.sigma_x:
            lines.append(f"  Spectral noise σ(ΔX) = {self.sigma_x:.3g} ({self.sigma_x_source})")
        return "\n".join(lines)

    # ---- predictive distributions -------------------------------------------
    def _boot_var(self, Xs):
        if not self.boot_models:
            return None
        P = np.vstack([np.asarray(m.predict(Xs), float).ravel() for m in self.boot_models])
        P = self.pipeline.scaler_y.inverse_transform(P.reshape(-1, 1)).reshape(P.shape)
        return P.var(axis=0, ddof=1)

    def distributions(self, Xs, yhat, X_raw=None, spec_var=None, h=None):
        """Predictive distribution per selected method for a block of samples.

        Returns ``(dists, aux)``; ``aux`` carries leverage, the spectral-noise
        variance and the FK variance budget for reporting.
        """
        yhat = np.asarray(yhat, float).ravel()
        m = yhat.size
        aux = {}
        if self.lev is not None:
            h = self.lev.leverage(Xs) if h is None else h
            aux['h'] = h
            aux['ad_flag'] = (h > self.lev.h_limit).astype(float)
        if 'fk' in self.methods and spec_var is None and self.sigma_x > 0 and X_raw is not None:
            spec_var = spectral_noise_variance(
                self.pipeline, X_raw, self.sigma_x, self.settings['mc_draws'],
                seed=self.settings.get('seed', 42))
        if spec_var is not None:
            aux['spec_var'] = spec_var
        s2 = self.s_e ** 2
        dists = {}
        if 'leverage' in self.methods and h is not None:
            dists['leverage'] = ('t', yhat, self.s_e * np.sqrt(1.0 + h), self.nu)
        if 'fk' in self.methods and h is not None:
            sv = spec_var if spec_var is not None else np.zeros(m)
            ref2 = float(self.sigma_ref) ** 2 if self.sigma_ref else 0.0
            cal = h * s2
            var = cal + sv + ref2 + self.sigma2_model
            dists['fk'] = ('normal', yhat, np.sqrt(var))
            aux['fk_terms'] = {
                'Calibration (h·s²e)': cal,
                'Spectral noise': sv,
                'Reference noise': np.full(m, ref2),
                'Unmodelled residual': np.full(m, self.sigma2_model),
            }
            # Interval for the TRUE value: reference noise removed (layer 3).
            aux['fk_sigma_true'] = np.sqrt(np.maximum(var - ref2, 0.0))
        if 'bootstrap' in self.methods and self.boot_models:
            dists['bootstrap'] = ('normal', yhat, np.sqrt(self._boot_var(Xs) + self.sigma2_res))
        if 'qrf' in self.methods and self.qrf is not None:
            W = self.qrf.weights(Xs)
            base = np.zeros(m) if self.qrf_mode == 'native' else yhat
            dists['qrf'] = ('weighted', base, self.qrf.support_sorted, W)
        if 'conformal' in self.methods and self.res_abs_sorted is not None:
            dists['conformal'] = ('conformal', yhat, self.res_signed_sorted, self.res_abs_sorted)
        return dists, aux

    def central_interval(self, dist, level):
        kind = dist[0]
        if kind == 't':
            q = _t(level, dist[3])
            return dist[1] - q * dist[2], dist[1] + q * dist[2]
        if kind == 'normal':
            q = _z(level)
            return dist[1] - q * dist[2], dist[1] + q * dist[2]
        if kind == 'weighted':
            qs = _weighted_quantiles(dist[3], dist[2], [0.5 - level / 2, 0.5 + level / 2])
            return dist[1] + qs[:, 0], dist[1] + qs[:, 1]
        q = _conformal_q(dist[3], level)
        return dist[1] - q, dist[1] + q

    def sigma_equivalent(self, dist, lower=None, upper=None):
        """Gaussian-equivalent SD (exact for t/normal, (U−L)/2z otherwise)."""
        if dist[0] in ('t', 'normal'):
            return np.asarray(dist[2], float)
        return (upper - lower) / (2.0 * _z(self.level))

    @staticmethod
    def pit(dist, y):
        from scipy.stats import norm, t as tdist
        kind = dist[0]
        if kind == 't':
            return tdist.cdf((y - dist[1]) / np.maximum(dist[2], 1e-12), dist[3])
        if kind == 'normal':
            return norm.cdf((y - dist[1]) / np.maximum(dist[2], 1e-12))
        if kind == 'weighted':
            return _sample_cdf(y, dist[1], dist[2], dist[3])
        return _sample_cdf(y, dist[1], dist[2])

    @staticmethod
    def crps(dist, y):
        kind = dist[0]
        if kind == 't':
            return _crps_t(y, dist[1], dist[2], dist[3])
        if kind == 'normal':
            return _crps_normal(y, dist[1], dist[2])
        if kind == 'weighted':
            return _sample_crps(y, dist[1], dist[2], dist[3])
        return _sample_crps(y, dist[1], dist[2])

    # ---- unlabelled prediction (tabular / image) -----------------------------
    def predict(self, Xs, yhat=None, X_raw=None):
        """Intervals for new samples (no reference values).

        Returns ``{'pred', 'h', 'ad_flag', 'spec_sd', 'methods': {key:
        {'lower', 'upper', 'sigma'}}}`` with arrays of length ``len(Xs)``.
        Large inputs are processed in sub-blocks to bound memory.
        """
        Xs = np.asarray(Xs, float)
        n = Xs.shape[0]
        if yhat is None:
            yhat = self.pipeline.predict_scaled(Xs)
        yhat = np.asarray(yhat, float).ravel()
        out = {'pred': yhat, 'methods': {k: {'lower': np.empty(n), 'upper': np.empty(n),
                                             'sigma': np.empty(n)} for k in self.methods}}
        h_all = np.full(n, np.nan) if self.lev is not None else None
        sv_all = np.full(n, np.nan) if ('fk' in self.methods and self.sigma_x > 0
                                        and X_raw is not None) else None
        sig_true = np.full(n, np.nan) if 'fk' in self.methods else None
        for s in range(0, n, _SUB_CHUNK):
            e = min(s + _SUB_CHUNK, n)
            xr = None if X_raw is None else np.asarray(X_raw[s:e], float)
            dists, aux = self.distributions(Xs[s:e], yhat[s:e], X_raw=xr)
            if h_all is not None and 'h' in aux:
                h_all[s:e] = aux['h']
            if sv_all is not None and 'spec_var' in aux:
                sv_all[s:e] = aux['spec_var']
            if sig_true is not None and 'fk_sigma_true' in aux:
                sig_true[s:e] = aux['fk_sigma_true']
            for key, dist in dists.items():
                lo, hi = self.central_interval(dist, self.level)
                slot = out['methods'][key]
                slot['lower'][s:e] = lo
                slot['upper'][s:e] = hi
                slot['sigma'][s:e] = self.sigma_equivalent(dist, lo, hi)
        out['methods'] = {k: v for k, v in out['methods'].items() if k in self.available()}
        out['h'] = h_all
        out['ad_flag'] = (None if h_all is None
                          else (h_all > self.lev.h_limit).astype(float))
        out['spec_sd'] = None if sv_all is None else np.sqrt(np.maximum(sv_all, 0.0))
        out['fk_sigma_true'] = sig_true
        return out

    def available(self):
        """Selected methods that were actually fitted."""
        ok = []
        for k in self.methods:
            if k in ('leverage', 'fk') and self.lev is None:
                continue
            if k == 'bootstrap' and not self.boot_models:
                continue
            if k == 'qrf' and self.qrf is None:
                continue
            if k == 'conformal' and self.res_abs_sorted is None:
                continue
            ok.append(k)
        return ok

    # ---- image band layout ---------------------------------------------------
    def image_band_names(self, with_spec=False):
        names = ['prediction']
        if self.lev is not None:
            names += ['leverage', 'outside_domain']
        for k in self.available():
            names += [f'{k}_lower', f'{k}_upper', f'{k}_sigma']
        if with_spec:
            names.append('spectral_noise_sd')
        return names

    def image_chunk(self, Xs, X_raw=None):
        """(m, k) float32 block in :meth:`image_band_names` order."""
        res = self.predict(Xs, X_raw=X_raw if self.sigma_x > 0 else None)
        cols = [res['pred']]
        if self.lev is not None:
            cols += [res['h'], res['ad_flag']]
        for k in self.available():
            md = res['methods'][k]
            cols += [md['lower'], md['upper'], md['sigma']]
        if self.sigma_x > 0 and X_raw is not None and 'fk' in self.methods:
            cols.append(res['spec_sd'] if res['spec_sd'] is not None
                        else np.zeros_like(res['pred']))
        return np.column_stack(cols).astype('float32')


# ═════════════════════════════════════════════════════════════════════════════
# Fitting + full evaluation on Train / CV / Test
# ═════════════════════════════════════════════════════════════════════════════
def _evaluate_split(um, Xs, y, yhat, X_raw, spec_var=None):
    """Intervals + coverage + scores for one labelled split."""
    y = np.asarray(y, float).ravel()
    yhat = np.asarray(yhat, float).ravel()
    dists, aux = um.distributions(Xs, yhat, X_raw=X_raw, spec_var=spec_var)
    rng_y = float(np.ptp(y)) if y.size else float('nan')
    split = {'y': y, 'pred': yhat, 'h': aux.get('h'), 'ad_flag': aux.get('ad_flag'),
             'spec_var': aux.get('spec_var'), 'fk_terms': aux.get('fk_terms'),
             'fk_sigma_true': aux.get('fk_sigma_true'), 'methods': {}}
    for key, dist in dists.items():
        lo, hi = um.central_interval(dist, um.level)
        inside = (y >= lo) & (y <= hi)
        width = hi - lo
        a = um.alpha
        iscore = width + (2 / a) * (lo - y) * (y < lo) + (2 / a) * (y - hi) * (y > hi)
        pit = np.clip(np.asarray(um.pit(dist, y), float), 0.0, 1.0)
        crps = np.asarray(um.crps(dist, y), float)
        qcov = []
        for p in COVERAGE_LEVELS:
            l2, h2 = um.central_interval(dist, float(p))
            qcov.append(float(np.mean((y >= l2) & (y <= h2))))
        n = y.size
        se_b = math.sqrt(um.level * (1 - um.level) / max(n, 1))
        picp = float(np.mean(inside)) if n else float('nan')
        if picp < um.level - 1.96 * se_b:
            verdict = "under-covers"
        elif picp > um.level + 1.96 * se_b:
            verdict = "over-covers"
        else:
            verdict = "OK"
        # Kolmogorov-Smirnov distance of the PIT values from Uniform(0, 1):
        # D = max_i max(i/n - u_(i), u_(i) - (i-1)/n) = 1/(2n) + max|u_(i) - (i-½)/n|.
        ecdf = np.sort(pit)
        ks = (float(0.5 / n + np.max(np.abs(ecdf - (np.arange(1, n + 1) - 0.5) / n)))
              if n else float('nan'))
        split['methods'][key] = {
            'lower': lo, 'upper': hi, 'sigma': um.sigma_equivalent(dist, lo, hi),
            'inside': inside, 'pit': pit, 'crps': crps, 'interval_score': iscore,
            'q_levels': COVERAGE_LEVELS.copy(), 'q_cov': np.array(qcov),
            'picp': picp, 'mpiw': float(np.mean(width)),
            'nmpiw': float(np.mean(width) / rng_y) if rng_y > 0 else float('nan'),
            'mean_crps': float(np.mean(crps)), 'mean_is': float(np.mean(iscore)),
            'pit_ks': ks, 'picp_band': (um.level - 1.96 * se_b, um.level + 1.96 * se_b),
            'verdict': verdict,
            'abs_err_corr': _spearman(np.abs(y - yhat), hi - lo),
        }
    return split


def _spearman(a, b):
    """Spearman rank correlation with average ranks for ties (interval widths
    are often tied - e.g. leverage intervals of samples with equal h)."""
    from scipy.stats import rankdata
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def run_uncertainty_analysis(model, scaler_X, scaler_y, X_train_s, y_train,
                             X_test_s, y_test, *, pca_component=None, model_type='',
                             X_train_raw=None, X_test_raw=None,
                             preprocessing='No Preprocessing', preprocessing_kwargs=None,
                             settings=None, n_jobs=1, status=None):
    """Fit every selected method and evaluate it on Train, CV and Test.

    Returns a result dict (see :func:`report_lines` / :func:`result_tables`)
    whose ``'predictor'`` entry is the picklable :class:`UncertaintyModel`.
    """
    say = status or (lambda msg: None)
    st = normalize_settings(settings)
    pipeline = SpectralPipeline(model, scaler_X, scaler_y, pca_component,
                                preprocessing, preprocessing_kwargs)
    um = UncertaintyModel(pipeline, st, model_type)
    notes, warnings = [], []

    X_train_s = np.asarray(X_train_s, float)
    X_test_s = np.asarray(X_test_s, float)
    y_train = np.asarray(y_train, float).ravel()
    y_test = np.asarray(y_test, float).ravel()
    n, p = X_train_s.shape
    um.n_train = n
    y_train_s = scaler_y.transform(y_train.reshape(-1, 1)).ravel()

    yhat_train = pipeline.predict_scaled(X_train_s)
    yhat_test = pipeline.predict_scaled(X_test_s)

    # ── out-of-fold residuals → s_e (Skou et al. 2023: never the calibration error)
    folds = max(2, min(int(st['cv_folds']), n))
    say(f"  ↳ Uncertainty: {folds}-fold out-of-fold residuals for s_e…")
    oof_s = out_of_fold_predictions(model, pca_component, X_train_s, y_train_s,
                                    folds, seed=st['seed'])
    yhat_oof = scaler_y.inverse_transform(oof_s.reshape(-1, 1)).ravel()
    res_oof = y_train - yhat_oof
    um.s_e = float(np.sqrt(np.mean(res_oof ** 2)))
    notes.append(f"s_e = RMSECV from {folds}-fold out-of-fold residuals "
                 f"({um.s_e:.4g}); the calibration error RMSEC is biased low "
                 "(Skou et al., 2023) and is not used.")

    # ── leverage space (layer 2)
    if any(m in st['methods'] for m in ('leverage', 'fk')):
        try:
            um.lev = LeverageSpace(model, pca_component, X_train_s, model_type)
            um.nu = max(1, n - um.lev.A - 1)
            if um.lev.kind.startswith('surrogate'):
                notes.append(f"{model_type or 'This model'} has no latent score space; "
                             f"leverage is computed in a {um.lev.kind} space of the "
                             "scaled spectra (applicability domain), not the model's own.")
        except Exception as e:  # noqa: BLE001
            warnings.append(f"Leverage space unavailable: {e}")
            um.lev = None

    # ── spectral noise (FK term)
    if 'fk' in st['methods']:
        if st['sigma_x'] == 'auto':
            um.sigma_x, um.sigma_x_source = estimate_spectral_noise(X_train_raw)
        else:
            um.sigma_x = float(st['sigma_x'])
            um.sigma_x_source = "user value"
        um.sigma_ref = st['sigma_ref']
    spec_train = spec_test = None
    if 'fk' in st['methods'] and um.sigma_x > 0 and X_train_raw is not None:
        say(f"  ↳ Uncertainty: propagating spectral noise σ={um.sigma_x:.3g} "
            f"({st['mc_draws']} Monte Carlo draws)…")
        spec_train = spectral_noise_variance(pipeline, X_train_raw, um.sigma_x,
                                             st['mc_draws'], seed=st['seed'])
        if X_test_raw is not None:
            spec_test = spectral_noise_variance(pipeline, X_test_raw, um.sigma_x,
                                                st['mc_draws'], seed=st['seed'] + 1)
        um.mean_spec_var = float(np.mean(spec_train))
    if 'fk' in st['methods']:
        ref2 = (st['sigma_ref'] or 0.0) ** 2
        um.sigma2_model = max(um.s_e ** 2 - ref2 - um.mean_spec_var, 0.0)
        if ref2 + um.mean_spec_var > um.s_e ** 2:
            warnings.append("Reference + spectral noise exceed s_e²: the stated "
                            "σ_ref / σ(ΔX) are larger than the whole prediction error, "
                            "so FK intervals will be conservative.")

    # ── bootstrap / bagging (layer 4)
    if 'bootstrap' in st['methods']:
        B = st['n_boot']
        say(f"  ↳ Uncertainty: bootstrap - refitting {B} models…")
        rng = np.random.default_rng(st['seed'])
        P_train = np.empty((B, n))
        inbag = np.zeros((B, n), bool)
        for b in range(B):
            idx = rng.integers(0, n, n)
            uniq = np.unique(idx)
            est = _clamp_components(_base_estimator(model, pca_component), uniq.size, p)
            with contextlib.suppress(Exception):
                est.fit(X_train_s[idx], y_train_s[idx])
                pred_b = np.asarray(est.predict(X_train_s), float).ravel()
                P_train[len(um.boot_models)] = pred_b
                inbag[len(um.boot_models), uniq] = True
                um.boot_models.append(est)
        nb = len(um.boot_models)
        if nb >= 5:
            P = scaler_y.inverse_transform(P_train[:nb].reshape(-1, 1)).reshape(nb, n)
            oob = ~inbag[:nb]
            cnt = oob.sum(axis=0)
            has = cnt >= 2
            # Out-of-bag mean and variance per training sample: only refits that
            # did NOT see sample i behave like they would on a new sample.
            # (Mixing in the in-bag refits, which nearly reproduce y_i for
            # flexible models, inflated the "model variance" and drove the
            # residual term to zero → intervals far too narrow.)
            Pm = np.where(oob, P, np.nan)
            with np.errstate(all='ignore'):
                oob_mean = np.nanmean(Pm[:, has], axis=0)
                oob_var = np.nanvar(Pm[:, has], axis=0, ddof=1)
            if has.sum() >= 2:
                # E[(y − ȳ_oob)²] = σ²_res + Var(ȳ_oob), and Var(ȳ_oob) is the
                # per-model OOB variance divided by the number of OOB refits.
                mse_oob = float(np.nanmean((y_train[has] - oob_mean) ** 2))
                var_mean = float(np.nanmean(oob_var / cnt[has]))
                um.sigma2_res = max(mse_oob - var_mean, 0.0)
            else:
                um.sigma2_res = float(um.s_e ** 2)
            notes.append(f"Bootstrap: {nb} refits; prediction variance = model "
                         f"(bootstrap) variance + residual variance {um.sigma2_res:.4g} "
                         "(out-of-bag MSE minus the variance of the out-of-bag mean).")
        else:
            um.boot_models = []
            warnings.append("Bootstrap failed - too few successful refits.")

    # ── quantile regression forest (layer 4)
    if 'qrf' in st['methods']:
        try:
            if model_type == 'Random Forest' and hasattr(model, 'estimators_'):
                um.qrf = QuantileForest(model, X_train_s, y_train)
                um.qrf_mode = 'native'
                notes.append("QRF: the trained random forest itself is used as a "
                             "quantile regression forest (Meinshausen, 2006).")
            else:
                from sklearn.ensemble import RandomForestRegressor
                say("  ↳ Uncertainty: fitting a quantile forest on out-of-fold residuals…")
                rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                           max_features=0.33, random_state=st['seed'],
                                           n_jobs=max(1, int(n_jobs)))
                rf.fit(X_train_s, res_oof)
                um.qrf = QuantileForest(rf, X_train_s, res_oof)
                um.qrf_mode = 'residual'
                notes.append(f"QRF: {model_type or 'the model'} is not a forest, so a "
                             "quantile regression forest of its out-of-fold residuals "
                             "gives the conditional interval around its prediction.")
        except Exception as e:  # noqa: BLE001
            warnings.append(f"QRF unavailable: {e}")
            um.qrf = None

    # ── conformal (layer 4)
    if 'conformal' in st['methods']:
        um.res_signed_sorted = np.sort(res_oof)
        um.res_abs_sorted = np.sort(np.abs(res_oof))
        notes.append(f"Conformal: absolute out-of-fold residual score, "
                     f"q = {_conformal_q(um.res_abs_sorted, um.level):.4g} at "
                     f"{um.level:.0%} (Lei et al., 2018).")
        n_min = conformal_min_samples(um.level)
        if um.res_abs_sorted.size < n_min:
            warnings.append(
                f"Conformal: {um.res_abs_sorted.size} calibration residuals are too "
                f"few for a guaranteed {um.level:.0%} interval (needs ≥ {n_min}); "
                "the largest residual is used, so coverage may fall short.")

    um.methods = [m for m in st['methods'] if m in um.available()]

    # ── evaluation (layers 1, 3, 5)
    say("  ↳ Uncertainty: evaluating intervals on Train / CV / Test…")
    splits = {
        'Train': _evaluate_split(um, X_train_s, y_train, yhat_train, X_train_raw, spec_train),
        'CV': _evaluate_split(um, X_train_s, y_train, yhat_oof, X_train_raw, spec_train),
        'Test': _evaluate_split(um, X_test_s, y_test, yhat_test, X_test_raw, spec_test),
    }
    fom = {k: figures_of_merit(v['y'], v['pred'], st['sigma_ref']) for k, v in splits.items()}
    fk_budget = {}
    for k, v in splits.items():
        if v.get('fk_terms'):
            fk_budget[k] = {t: float(np.mean(a)) for t, a in v['fk_terms'].items()}

    notes.append("Training coverage is in-sample and optimistic; CV coverage of "
                 "the residual-calibrated methods (conformal, QRF, leverage s_e) "
                 "is partly by construction. The Test split is the independent check.")
    if st['sigma_ref']:
        notes.append(f"Reference-error correction applied with σ_ref = "
                     f"{st['sigma_ref']:.4g} (MSEP_true ≈ MSEP_apparent − σ²_ref).")
    if 'fk' in um.methods:
        notes.append("Faber-Kowalski variance = h·s²e (calibration) + spectral-noise "
                     "term (Monte Carlo through the full chain) + σ²_ref + unmodelled "
                     "residual; verify the exact form against Olivieri et al. (2006).")

    return {
        'settings': st, 'model_type': model_type, 'level': um.level,
        'methods': list(um.methods), 'primary': um.primary,
        's_e': um.s_e, 'nu': um.nu, 'folds': folds,
        'sigma_x': um.sigma_x, 'sigma_x_source': um.sigma_x_source,
        'leverage_kind': um.lev.kind if um.lev is not None else None,
        'h_limit': um.lev.h_limit if um.lev is not None else None,
        'fom': fom, 'splits': splits, 'fk_budget': fk_budget,
        'notes': notes, 'warnings': warnings, 'predictor': um,
    }


def evaluate_labelled(predictor, Xs, y, X_raw=None, yhat=None,
                      label='Independent set'):
    """Evaluate a saved predictor on a new labelled set (e.g. an unknown file that
    carries reference values) - an extra independent validation.

    Returns a result dict shaped like :func:`run_uncertainty_analysis`'s (one
    split named ``label``), so the same tables, log lines and figures apply.
    """
    y = np.asarray(y, float).ravel()
    Xs = np.asarray(Xs, float)
    if yhat is None:
        yhat = predictor.pipeline.predict_scaled(Xs)
    yhat = np.asarray(yhat, float).ravel()
    # Only rows with BOTH a reference value and a prediction can be validated
    # (a row whose spectrum was unreadable carries no prediction).
    ok = np.isfinite(y) & np.isfinite(yhat)
    Xs, y, yhat = Xs[ok], y[ok], yhat[ok]
    X_raw = None if X_raw is None else np.asarray(X_raw, float)[ok]
    split = _evaluate_split(predictor, Xs, y, yhat, X_raw)
    budget = {}
    if split.get('fk_terms'):
        budget[label] = {t: float(np.mean(a)) for t, a in split['fk_terms'].items()}
    return {
        'settings': predictor.settings, 'level': predictor.level,
        'methods': predictor.available(), 'primary': predictor.primary,
        'split_order': [label], 'splits': {label: split},
        'fom': {label: figures_of_merit(y, yhat, predictor.sigma_ref)},
        'fk_budget': budget,
        'h_limit': predictor.lev.h_limit if predictor.lev is not None else None,
        'leverage_kind': predictor.lev.kind if predictor.lev is not None else None,
        'notes': ["Reference values found in the prediction file - intervals from "
                  "the saved model are validated on this independent set."],
        'warnings': [],
    }


def prediction_frame(pred, predictor):
    """Per-sample uncertainty columns for unknown-data predictions (Excel)."""
    import pandas as pd
    df = pd.DataFrame({'Predicted': pred['pred']})
    if pred.get('h') is not None:
        df['Leverage h'] = pred['h']
        df['Outside domain (h>h*)'] = np.asarray(pred['ad_flag']) > 0
    if pred.get('spec_sd') is not None:
        df['Spectral-noise SD'] = pred['spec_sd']
    for key in predictor.available():
        md = pred['methods'].get(key)
        if md is None:
            continue
        nm = SHORT_NAMES[key]
        df[f'{nm} lower ({predictor.level:.0%})'] = md['lower']
        df[f'{nm} upper ({predictor.level:.0%})'] = md['upper']
        df[f'{nm} sigma'] = md['sigma']
    if pred.get('fk_sigma_true') is not None and 'fk' in predictor.available():
        df['FK sigma (true value)'] = pred['fk_sigma_true']
    return df


def primary_sigma(pred, predictor):
    """Gaussian-equivalent σ of the primary method (for maps / stock)."""
    key = predictor.primary if predictor.primary in pred['methods'] else (
        next(iter(pred['methods']), None))
    return (key, None) if key is None else (key, pred['methods'][key]['sigma'])


def image_bands(outputs, names, original_shape, valid_mask=None):
    """Split the ``(n_px, k)`` image outputs into named 2-D arrays (NaN = no data)."""
    rows, cols = original_shape[1], original_shape[2]
    arr = np.asarray(outputs, float).reshape(rows * cols, len(names))
    if valid_mask is not None:
        arr = np.where(np.asarray(valid_mask).ravel()[:, None], arr, np.nan)
    return {nm: arr[:, i].reshape(rows, cols) for i, nm in enumerate(names)}


def image_summary_lines(bands, predictor):
    """Status-log summary for an image uncertainty run."""
    L = []
    pred = bands['prediction']
    ok = np.isfinite(pred)
    L.append(f"  ↳ Uncertainty ({predictor.level:.0%}) over {int(ok.sum())} pixels:")
    for key in predictor.available():
        w = bands[f'{key}_upper'] - bands[f'{key}_lower']
        s = bands[f'{key}_sigma']
        L.append(f"     {SHORT_NAMES[key]:<15} mean width {np.nanmean(w):.4g}, "
                 f"median σ {np.nanmedian(s):.4g}")
    if 'outside_domain' in bands:
        frac = float(np.nanmean(bands['outside_domain']))
        L.append(f"     {frac:.1%} of pixels lie outside the calibration domain "
                 f"(leverage > h*) - treat their predictions with caution.")
    return L


# ═════════════════════════════════════════════════════════════════════════════
# Layer 6 - GUM / Monte Carlo propagation to SOC stock
# ═════════════════════════════════════════════════════════════════════════════
STOCK_INPUTS = ['SOC (model)', 'Bulk density', 'Depth', 'Coarse fraction']


def propagate_stock(soc, u_soc, settings, mc_samples=2000, seed=42):
    """SOC stock (Mg C/ha) = SOC(%) × BD(g/cm³) × depth(cm) × (1 − coarse).

    Per sample: the GUM law of propagation (JCGM 100, uncorrelated inputs,
    U = 2·u_c) and a JCGM 101 Monte Carlo check on up to ``mc_samples``
    samples.  For the dataset/map mean, model errors are treated as independent
    between samples while BD, depth and coarse fraction are single shared values
    (fully correlated) - so their uncertainty does not average out.
    """
    st = normalize_settings(settings)
    c = np.asarray(soc, float).ravel()
    uc = np.abs(np.asarray(u_soc, float).ravel())
    bd, ubd = st['bd'], st['u_bd']
    d, ud = st['depth'], st['u_depth']
    cf, ucf = st['coarse'], st['u_coarse']
    k = (1.0 - cf)
    stock = c * bd * d * k
    # Sensitivity coefficients
    g_c = bd * d * k
    g_bd = c * d * k
    g_d = c * bd * k
    g_cf = -c * bd * d
    contrib = {
        'SOC (model)': (g_c * uc) ** 2,
        'Bulk density': (g_bd * ubd) ** 2,
        'Depth': (g_d * ud) ** 2,
        'Coarse fraction': (g_cf * ucf) ** 2,
    }
    u2 = sum(contrib.values())
    u_gum = np.sqrt(u2)
    ok = np.isfinite(stock) & np.isfinite(u_gum)
    budget = {}
    tot = float(np.sum(u2[ok])) if ok.any() else 0.0
    for name, v in contrib.items():
        budget[name] = float(np.sum(v[ok]) / tot) if tot > 0 else float('nan')

    # Per-sample Monte Carlo on a subsample (JCGM 101)
    rng = np.random.default_rng(seed)
    idx = np.where(ok)[0]
    if idx.size > mc_samples:
        idx = np.sort(rng.choice(idx, mc_samples, replace=False))
    N = int(st['stock_draws'])
    mc = {'index': idx, 'mean': np.empty(idx.size), 'sd': np.empty(idx.size),
          'lo': np.empty(idx.size), 'hi': np.empty(idx.size)}
    for j0 in range(0, idx.size, 200):
        sel = idx[j0:j0 + 200]
        m = sel.size
        # SOC is non-negative: truncate the model-error draws at zero.
        cs = np.maximum(c[sel][:, None] + uc[sel][:, None] * rng.standard_normal((m, N)), 0.0)
        bds = bd + ubd * rng.standard_normal((1, N))
        ds = d + ud * rng.standard_normal((1, N))
        cfs = np.clip(cf + ucf * rng.standard_normal((1, N)), 0.0, 0.999)
        S = cs * bds * ds * (1.0 - cfs)
        sl = slice(j0, j0 + m)
        mc['mean'][sl] = S.mean(axis=1)
        mc['sd'][sl] = S.std(axis=1, ddof=1)
        mc['lo'][sl], mc['hi'][sl] = np.percentile(S, [2.5, 97.5], axis=1)

    # Aggregate (dataset / map mean)
    agg = {}
    if ok.any():
        cbar = float(np.mean(c[ok]))
        u_cbar_ind = float(np.sqrt(np.sum(uc[ok] ** 2)) / ok.sum())
        u_cbar_cor = float(np.mean(uc[ok]))
        S_bar = cbar * bd * d * k
        for label, ucb in (('independent model errors', u_cbar_ind),
                           ('fully correlated model errors', u_cbar_cor)):
            u_gum_bar = math.sqrt((bd * d * k * ucb) ** 2 + (cbar * d * k * ubd) ** 2
                                  + (cbar * bd * k * ud) ** 2 + (cbar * bd * d * ucf) ** 2)
            cs = np.maximum(cbar + ucb * rng.standard_normal(N), 0.0)
            bds = bd + ubd * rng.standard_normal(N)
            ds = d + ud * rng.standard_normal(N)
            cfs = np.clip(cf + ucf * rng.standard_normal(N), 0.0, 0.999)
            Sm = cs * bds * ds * (1.0 - cfs)
            lo, hi = np.percentile(Sm, [2.5, 97.5])
            agg[label] = {'mean_stock': S_bar, 'u_gum': u_gum_bar, 'U_gum': 2 * u_gum_bar,
                          'mc_mean': float(Sm.mean()), 'mc_sd': float(Sm.std(ddof=1)),
                          'mc_lo': float(lo), 'mc_hi': float(hi), 'n': int(ok.sum())}
    return {'stock': stock, 'u_gum': u_gum, 'U_gum': 2.0 * u_gum, 'mc': mc,
            'budget': budget, 'aggregate': agg, 'settings': st}


def stock_frame(stock):
    """Per-sample stock columns (GUM + Monte Carlo where sampled)."""
    import pandas as pd
    n = stock['stock'].size
    df = pd.DataFrame({'SOC stock (Mg C/ha)': stock['stock'],
                       'u_c GUM (Mg C/ha)': stock['u_gum'],
                       'U GUM k=2 (Mg C/ha)': stock['U_gum']})
    for col, key in (('MC mean', 'mean'), ('MC SD', 'sd'), ('MC 2.5%', 'lo'),
                     ('MC 97.5%', 'hi')):
        v = np.full(n, np.nan)
        v[stock['mc']['index']] = stock['mc'][key]
        df[col] = v
    return df


def stock_summary_frame(stock):
    import pandas as pd
    rows = []
    for label, a in stock['aggregate'].items():
        rows.append({'Aggregate (mean of all samples)': label, 'n': a['n'],
                     'Mean stock': a['mean_stock'], 'u GUM': a['u_gum'],
                     'U GUM (k=2)': a['U_gum'], 'MC mean': a['mc_mean'],
                     'MC SD': a['mc_sd'], 'MC 2.5%': a['mc_lo'], 'MC 97.5%': a['mc_hi']})
    for name, share in stock['budget'].items():
        rows.append({'Aggregate (mean of all samples)': f'Budget share: {name}',
                     'Mean stock': share})
    return pd.DataFrame(rows)


def stock_summary_lines(stock):
    L = ["  ↳ Layer 6 - SOC stock = SOC(%) × BD × depth × (1 − coarse):"]
    for label, a in stock['aggregate'].items():
        L.append(f"     mean ({label}): {a['mean_stock']:.3f} ± {a['U_gum']:.3f} Mg C/ha "
                 f"(GUM, k=2); Monte Carlo 95%: {a['mc_lo']:.3f}-{a['mc_hi']:.3f}")
    L.append("     budget: " + ", ".join(f"{k} {v:.0%}" for k, v in stock['budget'].items()
                                         if v == v))
    return L


# ═════════════════════════════════════════════════════════════════════════════
# Reporting - status-log lines and tables (Excel sheets)
# ═════════════════════════════════════════════════════════════════════════════
def _split_order(result):
    return [k for k in result.get('split_order', SPLITS) if k in result['splits']]


def split_label(split):
    return SPLIT_LABELS.get(split, split)


def _f(v, prec=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "-" if not math.isfinite(v) else f"{v:.{prec}f}"


def fom_table(result):
    """Rows of the figures-of-merit table (one per split)."""
    import pandas as pd
    rows = []
    for split in _split_order(result):
        f = result['fom'].get(split)
        if not f:
            continue
        row = {'Split': split_label(split), 'n': f['n'], 'Bias': f['bias'],
               'RMSEP': f['rmsep'], 'SEP': f['sep'], 'RPIQ': f['rpiq'], 'RPD': f['rpd'],
               'R2': f['r2'], 'Lin_CCC': f['ccc'],
               '(SEP²+bias²)/RMSEP²': f['decomp_ratio'], 'Bias² share': f['bias_share']}
        if result['settings'].get('sigma_ref'):
            row.update({'RMSEP_true': f['rmsep_true'], 'SEP_true': f['sep_true'],
                        'RPIQ_true': f['rpiq_true'], 'σ²_ref share of MSEP': f['ref_share']})
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_table(result):
    """Rows of the interval-validation table (method × split)."""
    import pandas as pd
    rows = []
    for key in result['methods']:
        for split in _split_order(result):
            md = result['splits'][split]['methods'].get(key)
            if md is None:
                continue
            lo, hi = md['picp_band']
            rows.append({
                'Method': method_label(key), 'Split': split_label(split),
                'Nominal': result['level'], 'PICP': md['picp'],
                'PICP 95% band': f"{lo:.3f}-{hi:.3f}", 'Coverage': md['verdict'],
                'MPIW': md['mpiw'], 'nMPIW (of range)': md['nmpiw'],
                'Mean CRPS': md['mean_crps'], 'Mean interval score': md['mean_is'],
                'PIT KS distance': md['pit_ks'],
                'Spearman(|error|, width)': md['abs_err_corr'],
            })
    return pd.DataFrame(rows)


def split_table(result, split):
    """Per-sample intervals for one split."""
    import pandas as pd
    sp = result['splits'][split]
    df = pd.DataFrame({'Observed': sp['y'], 'Predicted': sp['pred'],
                       'Error (pred-obs)': sp['pred'] - sp['y']})
    if sp.get('h') is not None:
        df['Leverage h'] = sp['h']
        df['Outside domain (h>h*)'] = sp['ad_flag'].astype(bool)
    if sp.get('spec_var') is not None:
        df['Spectral-noise SD'] = np.sqrt(np.maximum(sp['spec_var'], 0))
    for key in result['methods']:
        md = sp['methods'].get(key)
        if md is None:
            continue
        nm = SHORT_NAMES[key]
        df[f'{nm} lower'] = md['lower']
        df[f'{nm} upper'] = md['upper']
        df[f'{nm} sigma'] = md['sigma']
        df[f'{nm} inside'] = md['inside']
        df[f'{nm} PIT'] = md['pit']
        df[f'{nm} CRPS'] = md['crps']
    if sp.get('fk_sigma_true') is not None:
        df['FK sigma (true value)'] = sp['fk_sigma_true']
    return df


def settings_table(result):
    import pandas as pd
    st = result['settings']
    if 's_e' not in result:
        rows = [('Methods', ", ".join(method_label(m) for m in result['methods'])),
                ('Confidence level', st['level'])]
        rows += [(f'Note {i + 1}', n) for i, n in enumerate(result.get('notes', []))]
        return pd.DataFrame(rows, columns=['Setting', 'Value'])
    rows = [
        ('Methods', ", ".join(method_label(m) for m in result['methods'])),
        ('Confidence level', st['level']),
        ('s_e (RMSECV, out-of-fold)', result['s_e']),
        ('Out-of-fold folds', result['folds']),
        ('Residual degrees of freedom ν', result['nu']),
        ('Leverage space', result['leverage_kind'] or '-'),
        ('Leverage limit h* (3 × mean)', result['h_limit'] if result['h_limit'] else '-'),
        ('Reference-lab σ_ref', st['sigma_ref'] if st['sigma_ref'] else 'not corrected'),
        ('Spectral noise σ(ΔX)', f"{result['sigma_x']:.4g} ({result['sigma_x_source']})"
         if result['sigma_x'] else 'not propagated'),
        ('Monte Carlo draws (noise)', st['mc_draws']),
        ('Bootstrap refits', st['n_boot'] if 'bootstrap' in result['methods'] else '-'),
        ('Primary method (maps / stock)', method_label(result['primary']) if result['primary'] else '-'),
    ]
    rows += [(f'Note {i + 1}', n) for i, n in enumerate(result['notes'])]
    rows += [(f'Warning {i + 1}', w) for i, w in enumerate(result['warnings'])]
    return pd.DataFrame(rows, columns=['Setting', 'Value'])


def fk_budget_table(result):
    import pandas as pd
    rows = []
    for split, terms in result.get('fk_budget', {}).items():
        tot = sum(terms.values()) or float('nan')
        for t, v in terms.items():
            rows.append({'Split': split_label(split), 'Term': t, 'Mean variance': v,
                         'Share': v / tot if tot == tot else float('nan')})
    return pd.DataFrame(rows)


def _sheet(prefix, name):
    """Excel sheet names are capped at 31 characters and may not contain []:*?/\\."""
    bad = '[]:*?/\\'
    p = ''.join('_' if ch in bad else ch for ch in str(prefix or ''))
    full = f"{p}{name}"
    return full if len(full) <= 31 else f"{p[:max(0, 31 - len(name))]}{name}"[:31]


def write_uncertainty_sheets(path, result, prefix=''):
    """Append the uncertainty tables to an existing results workbook."""
    import os
    import pandas as pd
    mode = 'a' if os.path.exists(path) else 'w'
    kw = {'if_sheet_exists': 'replace'} if mode == 'a' else {}
    with pd.ExcelWriter(path, engine='openpyxl', mode=mode, **kw) as w:
        fom_table(result).to_excel(w, sheet_name=_sheet(prefix, 'Unc_FoM'), index=False)
        coverage_table(result).to_excel(w, sheet_name=_sheet(prefix, 'Unc_Coverage'), index=False)
        for split in _split_order(result):
            suffix = split if split in SPLITS else 'Samples'
            split_table(result, split).to_excel(
                w, sheet_name=_sheet(prefix, f'Unc_{suffix}'), index=False)
        b = fk_budget_table(result)
        if not b.empty:
            b.to_excel(w, sheet_name=_sheet(prefix, 'Unc_FK_Budget'), index=False)
        settings_table(result).to_excel(w, sheet_name=_sheet(prefix, 'Unc_Settings'), index=False)


def report_lines(result, model_name=''):
    """Compact status-log summary of a training-time uncertainty analysis."""
    L = []
    L.append("─" * 96)
    L.append(f"UNCERTAINTY ANALYSIS{(' - ' + model_name) if model_name else ''} "
             f"({result['level']:.0%} intervals)")
    L.append(f"  s_e (RMSECV) = {_f(result.get('s_e'))}  |  methods: "
             + ", ".join(SHORT_NAMES[m] for m in result['methods']))
    L.append(f"  {'Split':<30} {'Bias':>9} {'RMSEP':>9} {'SEP':>9} {'RPIQ':>7} {'ρc':>7}"
             + (f" {'RMSEP_true':>11}" if result['settings'].get('sigma_ref') else ''))
    for split in _split_order(result):
        f = result['fom'][split]
        line = (f"  {split_label(split):<30} {_f(f['bias']):>9} {_f(f['rmsep']):>9} "
                f"{_f(f['sep']):>9} {_f(f['rpiq'], 2):>7} {_f(f['ccc'], 3):>7}")
        if result['settings'].get('sigma_ref'):
            line += f" {_f(f['rmsep_true']):>11}"
        L.append(line)
    L.append(f"  {'Method':<20} {'Split':<30} {'PICP':>6} {'MPIW':>9} {'CRPS':>9}  Coverage")
    for key in result['methods']:
        for split in _split_order(result):
            md = result['splits'][split]['methods'].get(key)
            if md is None:
                continue
            L.append(f"  {SHORT_NAMES[key]:<20} {split_label(split):<30} "
                     f"{_f(md['picp'], 3):>6} {_f(md['mpiw']):>9} {_f(md['mean_crps']):>9}  "
                     f"{md['verdict']}")
    for w in result['warnings']:
        L.append(f"  ⚠ {w}")
    L.append("─" * 96)
    return L
