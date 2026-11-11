# Changelog

All notable changes to PARACUDA-NG, newest first, back to the first public
Paracuda release in 2025. The desktop tool, the QGIS plugin and the
`paracuda-ng` Python package share one scientific backend and are released
together under the same version number.

## 2.0.0 - 2026-11-11

Changes since the previous release: desktop 1.0.0, QGIS plugin 1.0.2, Python
package 1.0.2.

> **Results change in this release.** Several preprocessing methods, the
> cross-validation report and the integrity tests were corrected, so a model
> trained with 2.0.0 can score differently from the same settings in 1.x.
> Model files saved with 1.x still load. Continuum Removal and Baseline
> Correction models saved with 1.x keep their original transform, so their
> predictions do not change.

### Added

- **Uncertainty analysis** in step 5 (Validate). It offers five prediction-interval
  methods at 90, 95 or 99 % confidence:
  - leverage-based (ASTM E1655)
  - Faber-Kowalski error propagation
  - bootstrap / bagging
  - quantile regression forest
  - conformal prediction

  Each method is explained in one line. You can optionally give a
  reference-lab error and the instrument noise.
- **Interval checks for training, cross-validation and test sets.** Each set is
  reported with bias, RMSEP, SEP, RPIQ, Lin's concordance and the
  RMSEP² = SEP² + bias² split. Interval quality is reported as PICP, width, PIT,
  quantile coverage, CRPS and interval score. The results appear in the
  workbook, the PDF report and the Visualization tab.
- **Uncertainty at prediction time.** The fitted uncertainty model is saved with
  the model:
  - Step 7 (Apply) adds prediction intervals to tabular predictions.
  - It writes a per-pixel uncertainty raster with leverage and an
    outside-calibration-domain flag. In QGIS this raster is added as a layer.
  - Files that contain reference values are validated automatically.
- **SOC stock conversion (optional)**, with GUM + Monte Carlo uncertainty
  propagation and an uncertainty budget.
- **Hover tooltips** on every button, checkbox, drop-down and field. The desktop
  tool, the QGIS plugin and the Python package share one text table.
- **Scale-mismatch warning.** An image or table stored on a different scale from
  the training spectra now triggers a warning that names the likely factor,
  ×100 or ×10000. Examples are 0-10000 integer reflectance and percent values.
- **Micrometre wavelengths in image headers** are converted to nm, and ENVI's
  `reflectance scale factor` is applied.
- **Empty cells in unknown data** are filled along the spectrum. A row with no
  readable bands is left unpredicted instead of stopping the whole prediction.
- **Leave-P-Out is capped.** Beyond 1,000 splits it evaluates a reproducible
  random subset (Monte Carlo leave-p-out) instead of every combination: n = 100,
  p = 3 would otherwise mean 161,700 fits.

### Changed - methods and results

- **Continuum Removal** now divides each spectrum by its upper convex hull. In
  1.x it divided by the spectrum's maximum.
- **Baseline Correction (linear)** now subtracts the lower convex hull ("rubber
  band"). In 1.x every band below the straight edge-to-edge line was set to
  exactly 0, which flattened parts of absorption features.
- **Multiplicative Scatter Correction** takes its reference spectrum from the
  training rows only. In 1.x the test rows were included.
- **Derivatives** use the real wavelength spacing, including across excluded
  water-absorption gaps.
- **Optimize Components** picks the PLS-R component count by cross-validation
  on the training set. In 1.x it used the test set, so the reported test score
  was optimistic.
- **Leave-One-Out cross-validation** reports pooled RMSE and R² (marked
  "pooled"). Per-fold R² is undefined with one test sample, and averaging
  per-fold RMSE under LOO gives the MAE, not the RMSE.
- **A failed cross-validation** is reported as "no result" (NaN). In 1.x it was
  reported as 0, which looked like a perfect model and fed the overfitting
  check.
- **Integrity tests (label permutation and spectral mixing)** split the data
  into shuffled, fixed-seed folds, using the same folds for the real and the
  scrambled fits. In 1.x the folds followed file order. On a file sorted by
  site or property value, every fold had to extrapolate, and a good dataset
  could be reported as "no signal".
- **The permutation p-value** is now (b + 1) / (m + 1), so it can never be
  exactly 0.
- **Bootstrap / bagging intervals** no longer subtract the bootstrap variance
  twice. Test coverage at a nominal 95 % went from 61 % to 96 % in a controlled
  test.
- **Conformal intervals** use the finite-sample quantile, so they are no longer
  too narrow with a small calibration set.
- **Uncertainty report statistics:**
  - The PIT KS distance now matches SciPy's KS statistic. In 1.x it was too
    small by 1/(2n).
  - The error-vs-width Spearman correlation handles ties correctly.
- **Out-of-fold residuals for the intervals follow the CV choice.** With
  Leave-One-Out and up to 100 training samples they now use true
  leave-one-out. The desktop tool used to cap this at 50 folds while the QGIS
  plugin did not, so the two apps gave different intervals.
- **Prediction maps keep zero and negative predictions.** In 1.x they were
  written as no-data.
- **PLS-R never uses more components than the spectra support.** Smoothing,
  derivatives, SNV, continuum removal and binning leave fewer independent
  directions than bands. On the 16-band sample, Smoothing leaves 10 and
  Continuum Removal 14. In 1.x a component count above that numerical rank was
  still fitted. The extra components fitted rounding noise, the coefficients
  reached 1e12 to 1e15, and the predictions changed from one numerical library
  build to another. The count is now capped at the rank wherever it is set:
  - the fitted model
  - Optimize Components
  - the Optuna search range
  - compositional coordinates
- **The default PLS-R component count** after loading data is 32, capped at the
  number of bands. The desktop tool used to default to one component per band,
  while the QGIS plugin used 32, so on hyperspectral data the two apps trained
  different default models.
- **Optuna's PLS-R search range** stops at what the smallest inner-CV training
  fold can fit, and the logged and exported search space matches it.
- **The tuning log** gives inner-CV RMSE as "× SD of the property", which is
  what it is.
- **Batch ranking:** a model that fails no longer distorts the RMSE bonus of
  the others.
- **Data Distribution plots:** the normal reference curve is the normal
  distribution with the data's own mean and SD, drawn on the histogram's count
  scale. In 1.x it was stretched to the tallest bar, which hid skew.

### Fixed

- PCA models crashed during cross-validation, feature importance and
  compositional runs.
- K-Fold with Shuffle off always failed.
- Image prediction crashed for models trained with Spectral Outlier Removal.
- Spectral Outlier Removal could drop every sample when all spectra had the
  same mean.
- A stale PCA object from an earlier run could be applied to compositional
  predictions.
- The desktop tool used the current GUI fields instead of the trained model's
  saved settings when predicting and saving.
- Image prediction used 3 to 4 times the scene's size in memory. Validity
  checks and gap filling now run per chunk, and background pixels are skipped.
- Nested parallelism oversubscribed the CPU (cores² workers), and
  cross-validation ran twice per model.
- The comparison plot highlighted the worst model instead of the best.
- The resampling error message suggested methods by their old names.
- **Data Converter:**
  - It dropped every band below 1 µm from micrometre files.
  - It could misread sheet names that contain `&`, `<` or `>`.
- **Excel export:**
  - It failed on property names containing `/`.
  - Sheet names over 31 characters produced a workbook Excel had to repair.
- Image uncertainty export crashed when no interval method could be fitted.
- The unknown-data Summary sheet showed NaN for blank rows.
- Boxplots used a Matplotlib option removed in 3.13.
- The uniform resampling grid added a stray final band.
- Coefficient plots got the wrong axis label for PLS-R and Elastic Net.
- Literal `\n` appeared in status messages.

### Desktop tool

- The best-preprocessing search tests all 10 methods. In 1.x Standard Normal
  Variate and Multiplicative Scatter Correction were skipped.
- Figures from earlier runs are released instead of being kept for the whole
  session.
- A step whose controls fit on screen no longer scrolls.

### QGIS plugin

- The results workbook of a single run now has the same contents as the
  desktop tool's:
  - Train RPD and Train nRMSEP are filled in.
  - The component-optimisation sheet is written when Optimize Components is
    on.
- An image whose header has no wavelengths and a different band count from the
  model now gets a clear error instead of an index error or silently wrong
  bands.
- Dark-theme tables have their row striping back.
- The Mask background checkbox shows its ampersand again.

### Python package

- `__version__` is "2.0.0". Calling the module (`paracuda_ng()`) takes no
  arguments.
- Jonti Evan Shepherd is listed as a co-author.
- `validation.uncertainty` and `validation.uncertainty_plots` are new modules
  for scripting the interval methods.
- New helpers:
  - `preprocessing.data_processing.integrity_cv`
  - `utils.image_processing.tabular_scale_warning`
  - `models.model_training.default_pls_components`
  - `models.model_training.spectral_rank`
  - `models.hyperparameter_tuning.search_n_features`
  - `utils.file_operations.load_model_bundle`, which opens a model saved by any
    of the three apps

### Consistency between the three code bases

The desktop tool, the Python package and the QGIS plugin were run side by side
on the bundled `sample.xlsx` and `unknown_test.xlsx`, with the same settings and
the same Python environment. The run covered 18 configurations:

- all 12 models
- all 10 preprocessing methods
- K-Fold (with and without shuffling), Leave-One-Out and Leave-P-Out
- all 5 interval methods
- missing-data handling
- target-outlier removal
- resampling to a uniform grid and to Sentinel-2
- binning and band exclusion
- Optuna tuning
- single, batch and best-preprocessing runs
- compositional modelling
- saving and reloading the model, then predicting on the unknown table and on
  an image cube

Every training result, results workbook, prediction table and prediction /
uncertainty raster is **bit-identical** across the three.

Making them identical exposed these differences, which are now fixed:

- **Uncertainty fold count.** The QGIS plugin did not clamp it the way the
  desktop tool did. With Leave-One-Out and 51-100 training samples the two
  computed different intervals.
- **Default PLS-R component count** after loading data (see above).
- **QGIS results workbook.** Train RPD and Train nRMSEP were empty, and there was
  no component-optimisation sheet.
- **Model files were not interchangeable.** A model saved with uncertainty
  analysis carries the fitted interval model. Its pickled module path differs
  between the desktop tool and the package/plugin, so a desktop model would not
  open in the plugin or the package, and the reverse. Every app now opens a
  model from any other. Predictions with an exchanged model are bit-identical
  to the saving app's own, both ways, for tables and images.
- **PLS-R fitted beyond the rank of the spectra** (see above). This made results
  depend on the numerical library.

Results also agree across Python environments. The QGIS plugin under QGIS
4.0.3's own Python, which has other numpy, SciPy and scikit-learn builds,
matches the plugin under a standalone Python to within about 1e-13 relative.
The one exception is Huber Regressor, whose iterative solver stops within its
1e-5 tolerance at slightly different points on different SciPy builds.

### Known limitations

- Loading a `.joblib` model file can run code inside it. Only load model files
  you trust.
- Mean and median imputation of missing bands, and target-outlier removal, use
  all rows before the train/test split.

## 1.0.2 - 2026-08-11

QGIS plugin and Python package. The desktop tool received the same backend
change and kept its 1.0.0 label.

- **QGIS plugin:** the raster-layer filter resolves the QGIS 3.34+ scoped enum
  first and falls back to the older unscoped member only on QGIS 3.30-3.33. This
  keeps the Qt6 compatibility check clean.
- **All three:** an ambiguous single-letter variable (flake8 E741) was renamed
  and a bare `except` (E722) was replaced in the models backend
  (hyperparameter tuning and model training).

## 1.0.1 - 2026-08-11

QGIS plugin and Python package; the desktop tool received the same changes.
The plugin's 1.0.0 upload was blocked by the plugins.qgis.org security scan
(Bandit), so all three code bases were brought to zero Bandit findings.

- The Data Converter's fast `.xlsx` reader parses workbook XML with
  `defusedxml`. This refuses the entity declarations behind "billion laughs"
  expansion. Without `defusedxml` installed, the reader stands down and pandas
  reads the file as before.
- Every silent `try` / `except` / `pass` was replaced with
  `contextlib.suppress`, so the intent is explicit.
- The two `subprocess` call sites that launch `pip` are documented.
- Smaller clean-ups in the flowchart, layout, theme, window-icon, batch and
  image-processing code.

## 1.0.0 - 2026-08-09 - PARACUDA-NG

The tool was renamed PARACUDA-NG (PARAmetric CUbe Data Analysis, Next
Generation) and released as three distributions sharing one scientific engine:

- the desktop application
- the `paracuda-ng` Python package, packaged for PyPI and conda-forge and
  uploaded to PyPI on 2026-08-11
- the QGIS plugin

The licence changed from CC BY-NC 4.0 to MIT. The documentation site
<https://paracuda-ng.github.io/> was launched.

### New in all three

- **Ten preprocessing methods.** No Preprocessing, Smoothing (Savitzky-Golay),
  Spectral Outlier Removal, Baseline Correction, Standard Normal Variate and
  Multiplicative Scatter Correction joined Continuum Removal, the first and
  second derivatives and Absorbance.
- **Artificial Neural Network** joined the eleven regression models.
- **Data Distribution.** One property at a time from a drop-down that flags
  problem properties. Each property gets a histogram with a normal reference, a
  boxplot, a normal Q-Q plot, a cumulative distribution and its statistics.
  "Save All Properties" exports the whole-dataset overview.
- **Check Spectral Integrity** (was "Randomize") and **Spectral Harmonization**
  (was "Harmonize"):
  - The Mixing Applied view colours the affected spectra by their true value
    and adds a slope chart showing where each label moved.
  - The label-reassignment list is laid out in columns.
- **Faster data loading.** Every data load goes through one reader with a
  progress report:
  - Spreadsheets load about 2.5 times faster, using python-calamine when
    installed, otherwise a built-in streaming `.xlsx` reader, falling back to
    pandas.
  - The sheet list of a large workbook is read from its index.
  - The Data Converter reads on a background thread behind a progress bar.
- **Spectral configuration.** The "+ H₂O bands" and "+ Noisy edges" presets
  merge into the Omit field instead of stacking duplicates. Noisy edges follow
  the selected spectral domain (VSWIR, LWIR or both).
- **Help Assistant.** Bold and code spans are rendered, and wrapped lines stay
  indented under their bullet.
- **Hyperparameter labels** are no longer truncated, and each carries its
  explanation as a tooltip.
- **Performance:**
  - Typing in the Min/Max Wave fields no longer stalls the window.
  - Batch runs compute Target Variable Outlier Removal once per property.

### Desktop tool

- **One-click launchers:** `run_paracuda.bat` for Windows and `run_paracuda.sh`
  for Linux / Ubuntu. Each finds Conda and creates the `paracuda` environment on
  Python 3.14. Without Conda it builds a local `.venv` from any Python 3.10+.
  Without any Python, the Windows launcher installs Python 3.14 for the current
  user (no administrator rights).
- Help → About shows the creator, a link to the source code and contact
  details.

### QGIS plugin (first release)

- The full 7-step wizard as a native, dockable Qt6 panel for QGIS 3.30+ and
  QGIS 4, with the live Model Development Flow diagram (exportable at 300 DPI).
- Apply a trained model to a loaded QGIS raster layer and add the prediction
  back as a new layer with a matching colour map.
- Training runs on a background thread with a threading backend that never
  spawns extra QGIS processes.
- First-run installation of the Python packages QGIS does not ship:
  scikit-learn, joblib, optuna, xgboost, rasterio and spectral.
- All five themes: Ocean, Slate, Forest, Light-Contrast and Dark.

### Python package (first release)

- `import paracuda_ng` opens the window with `paracuda_ng.launch()` or by
  calling the module. `load_sample()`, `sample_path()` and `list_samples()` give
  the bundled example data.
- The whole backend (preprocessing, models, validation and utils) is importable
  for scripting.

## Before PARACUDA-NG: Paracuda (desktop only)

### 2026-07-14

- Wavelength exclusion: drop noisy regions with custom ranges or one-click
  presets (water-absorption bands, noisy detector edges). The exclusion is
  honoured by Find Best Preprocessing.
- Find Best Preprocessing works with several properties selected at once. Each
  property gets its own winning preprocessing + model and a summary table.
- A What's New dialog in the Help menu.

### 2026-07-13

- Training-data scatter plots next to the test scatter, in the Visualization
  tab and the PDF, titled by split.
- **Reflectance Spectra viewer:**
  - choose how many spectra to show, drawn at random or from a sample range
  - discrete colours
  - no legend above 20 spectra
- All plots draw the full box.
- Starting a run switches to the Status & Log tab. The log explains why Save
  Model is disabled for multi-property runs.

### 2026-07-08 - Paracuda III major upgrade

- **Target Variable Outlier Removal** (z-score or IQR) in Step 3.
- The single script was split into packages: `gui`, `preprocessing`, `models`,
  `validation` and `utils`.
- The interface became a **7-step wizard** (Data → Configuration → Preprocess →
  Model → Validate → Execution → Apply) with a live Model Development Flow
  diagram.
- **Data Converter** for arbitrary instrument layouts (row-wise or transposed,
  nm or µm, optional separate properties file).
- Data checks and statistics, missing-data handling and multi-property runs.
- **Band resampling with seven methods:** linear, nearest-neighbour, quadratic
  and cubic-spline interpolation, Gaussian SRF, empirical SRF and band
  averaging. Supported targets:
  - sensor presets: Sentinel-2, Landsat 5/7/8/9, EnMAP, EMIT, PRISMA, DESIS,
    PlanetScope and VENUS
  - custom FWHM / SRF uploads
  - band binning
- **Eleven regression models:** PLS-R, SVM, Ridge, Lasso, Multiple Linear
  Regression, Elastic Net, Huber Regressor, Gradient Boosting, Gaussian
  Process, Random Forest and XGBoost. Optional PCA is available in the
  pipeline.
- **Compositional modelling** with ALR, CLR and ILR transforms, so predictions
  of parts such as sand + silt + clay add up to 100 %.
- Optuna hyperparameter tuning.
- **Batch mode:**
  - multi-model comparison
  - a best-model recommendation
  - scatter, reflectance and feature-importance plots
  - Excel and PDF reports that share one run timestamp
- **Image prediction** in GeoTIFF, ENVI, ERDAS Imagine, NITF and PCIDSK:
  - wavelengths and FWHM are read from ENVI headers
  - gain / offset scaling
  - no-data and bad-band masking
  - chunked processing for large scenes
  - optional export of the resampled cube
- Spectral integrity tests (label permutation, spectral mixing) and spectral
  harmonisation with transfer functions.
- Prediction on unknown tabular data.
- Searchable Help Assistant; five colour themes.
- One-click Windows launcher.
- Bundled `sample.xlsx` and `unknown_test.xlsx`.

### 2025-07-16 - Paracuda (first public release)

- A single-window Tkinter tool for spectral data analysis and prediction
  models, licensed CC BY-NC 4.0 and developed at the Helmholtz Centre for
  Environmental Research (UFZ), Leipzig.
- Models: PLS-R, SVM, Ridge, Lasso, Random Forest, XGBoost and PCA.
- Preprocessing: Continuum Removal, First and Second Derivative, Absorbance.
- K-Fold, Leave-One-Out and Leave-P-Out cross-validation, spectral resampling,
  multi-core training, and prediction on image cubes.
- A sample dataset was added on 2025-09-16.
