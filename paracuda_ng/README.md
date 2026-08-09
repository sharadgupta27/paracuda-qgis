# PARACUDA-NG - QGIS Plugin

*PARAmetric CUbe Data Analysis, Next Generation*

[![PyPI](https://img.shields.io/pypi/v/paracuda-ng.svg?color=0073b7&label=pypi)](https://pypi.org/project/paracuda-ng/)
[![Downloads](https://img.shields.io/pepy/dt/paracuda-ng?label=downloads&color=1f9d55)](https://pepy.tech/project/paracuda-ng)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/paracuda-ng.svg?color=fb8c00&label=conda-forge)](https://anaconda.org/conda-forge/paracuda-ng)
[![conda downloads](https://img.shields.io/conda/dn/conda-forge/paracuda-ng.svg?label=conda%20downloads)](https://anaconda.org/conda-forge/paracuda-ng)
[![QGIS plugin](https://img.shields.io/badge/QGIS-plugin-589632?logo=qgis&logoColor=white)](https://plugins.qgis.org/plugins/paracuda_ng/)
[![Python](https://img.shields.io/pypi/pyversions/paracuda-ng.svg?label=python)](https://pypi.org/project/paracuda-ng/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-brightgreen)](https://paracuda-ng.github.io/)
[![Stars](https://img.shields.io/github/stars/sharadgupta27/paracuda-qgis?style=flat&color=blueviolet)](https://github.com/sharadgupta27/paracuda-qgis/stargazers)

**Documentation:** <https://paracuda-ng.github.io/>

PARACUDA-NG brings the PARACUDA-NG spectral machine-learning workflow into QGIS as a
native, dockable panel. A 7-step wizard - **Data → Configuration → Preprocess →
Model → Validate → Execution → Apply** - takes you from loading spectra to
applying a trained model directly on a QGIS raster layer, with the prediction
written back as a new layer.

## Features

- **7-step wizard** with a live *Model Development Flow* diagram (exportable at 300 DPI).
- **Data**: load Excel/CSV spectra; auto-detect nm/µm units and spectral domain;
  multi-property selection; a built-in **Data Converter** for arbitrary instrument layouts.
- **Spectral configuration**: wavelength range, exclusion presets (H₂O bands,
  noisy edges), and 7 resampling methods (interpolation + Gaussian/Empirical SRF
  + band averaging) with FWHM/SRF upload and binning.
- **Preprocessing**: smoothing, continuum removal, derivatives, absorbance,
  baseline correction; missing-data strategies; target-outlier removal.
- **Models**: PLS-R, SVM, Ridge, Lasso, MLR, Elastic Net, Huber, Gradient
  Boosting, Gaussian Process, Random Forest, XGBoost; single or **batch** with
  best-model recommendation; **Optuna** hyperparameter tuning; component
  optimization; **Find Best Preprocessing**; **compositional (CLR/ALR/ILR)**
  modelling for parts that sum to 100 %.
- **Validation**: K-Fold / Leave-One-Out / Leave-P-Out cross-validation.
- **Apply**: save/load/view models; predict on unknown tables; predict on a
  **QGIS raster layer** (or file) and add the result back as a new QGIS layer.
- **Tools**: label-permutation & mixing-integrity tests; spectral-harmonization
  transfer functions.
- **Themes**: Ocean, Slate, Forest, Light-Contrast, Dark.

## Requirements

QGIS **3.22+** (works on QGIS 4 / Qt6). PARACUDA-NG needs a few Python packages
that QGIS does not ship:

    scikit-learn, joblib, optuna, xgboost, rasterio, spectral

The first time you run an analysis, PARACUDA-NG offers to install the missing ones
into QGIS's Python (`pip --user`). You can also trigger it any time via
**Tools → Install Python dependencies…**.

## Installation

**From ZIP (recommended)**

1. Build the ZIP from the repo root: `python tools/make_zip.py` → `dist/paracuda_ng.zip`.
2. In QGIS: **Plugins → Manage and Install Plugins → Install from ZIP**, choose
   `dist/paracuda_ng.zip`, then enable **PARACUDA-NG** under *Installed*.

**For development**

Copy or symlink the `paracuda_ng/` folder into your QGIS plugin directory:

    %APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\   (QGIS 3)
    %APPDATA%\QGIS\QGIS4\profiles\default\python\plugins\   (QGIS 4)

Run `python tools/sync_backend.py` first so the vendored backend
(`preprocessing/ models/ validation/ utils/ paracuda_theme.py`) is current; it is
copied from the PARACUDA-NG desktop checkout, expected as a sibling
`../paracuda-ng` directory (override with an argument or `PARACUDA_DESKTOP`).
Restart QGIS and enable the plugin; the toolbar icon opens the dock.

## Usage

1. **Data** - Load an Excel/CSV of spectra, then *Select Properties*.
2. **Configuration / Preprocess** - set domain, resampling, exclusions and preprocessing.
3. **Model / Validate** - pick a model (or batch), tuning and cross-validation.
4. **Execution** - Run to produce an Excel report + PDF plots; the best model is saveable.
5. **Apply** - Save the model, then predict on a loaded QGIS raster layer; the
   prediction is added back to the map.

## Notes

- Long tasks run on a background thread with a **threading** parallel backend, so
  QGIS stays responsive and worker parallelism never spawns extra QGIS processes.
- Model files use the same `.joblib` format as the PARACUDA-NG desktop tool, so
  models are interchangeable between the two.

## License

MIT License.
Based on the PARACUDA-NG desktop tool by Sharad Kumar Gupta.

## Related Work

The methodology behind PARACUDA-NG builds on doctoral research in reflectance
spectroscopy of soils carried out at Tel Aviv University:

> Schwartz, G. (2013). *Reflectance Spectroscopy as a Rapid Tool for Quantitative
> Mapping of Hydrocarbons Soil Contamination* (PhD dissertation). The Porter
> School of Environmental Studies, Tel Aviv University. Supervised by
> Prof. Eyal Ben-Dor and Dr. Gil Eshel.

```bibtex
@phdthesis{Schwartz2013,
  author  = {Schwartz, Guy},
  title   = {Reflectance Spectroscopy as a Rapid Tool for Quantitative Mapping
             of Hydrocarbons Soil Contamination},
  school  = {Tel Aviv University},
  address = {The Porter School of Environmental Studies},
  type    = {PhD dissertation},
  year    = {2013},
  month   = {February}
}
```
