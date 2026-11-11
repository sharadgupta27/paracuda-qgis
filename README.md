# PARACUDA-NG - QGIS Plugin

*PARAmetric CUbe Data Analysis - Next Generation*

[![PyPI](https://img.shields.io/pypi/v/paracuda-ng.svg?color=0073b7&label=pypi)](https://pypi.org/project/paracuda-ng/)
[![Downloads](https://img.shields.io/pepy/dt/paracuda-ng?label=downloads&color=1f9d55)](https://pepy.tech/project/paracuda-ng)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/paracuda-ng.svg?color=fb8c00&label=conda-forge)](https://anaconda.org/conda-forge/paracuda-ng)
[![conda downloads](<https://img.shields.io/conda/dn/conda-forge/paracuda-ng.svg?label=conda%20downloads>)](https://anaconda.org/conda-forge/paracuda-ng)
[![QGIS plugin](https://img.shields.io/badge/QGIS-plugin-589632?logo=qgis&logoColor=white)](https://plugins.qgis.org/plugins/paracuda_ng/)
[![Python](https://img.shields.io/pypi/pyversions/paracuda-ng.svg?label=python)](https://pypi.org/project/paracuda-ng/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-brightgreen)](https://paracuda-ng.github.io/)
[![Stars](https://img.shields.io/github/stars/sharadgupta27/paracuda-qgis?style=flat&color=blueviolet)](https://github.com/sharadgupta27/paracuda-qgis/stargazers)

**Documentation:** [https://paracuda-ng.github.io/](https://paracuda-ng.github.io/)

This repository packages **PARACUDA-NG** as a native, dockable QGIS plugin: a 7-step spectral machine-learning wizard (**Data → Configuration → Preprocess →
Model → Validate → Execution → Apply**) that takes you from loading spectra to applying a trained model directly on a QGIS raster layer, with the prediction
written back as a new layer.

For the plugin's own feature list, requirements and usage guide, see [paracuda_ng/README.md](paracuda_ng/README.md) - that file ships inside the installable plugin.

## Repository layout

| Path                      | Purpose                                                                                                           |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `paracuda_ng/`          | The installable QGIS plugin. Self-contained: Qt GUI (`gui_qt/`) plus a vendored copy of the scientific backend. |
| `docs/`                 | The project website and documentation, published with GitHub Pages.                                               |
| `tools/sync_backend.py` | Refreshes the vendored backend from the desktop checkout.                                                         |
| `tools/make_zip.py`     | Builds`dist/paracuda_ng.zip` for **Install from ZIP**.                                                    |
| `Sample Data/`          | Example spectral workbooks.                                                                                       |

## Relationship to the other PARACUDA-NG versions

PARACUDA-NG ships through three channels that share one scientific backend:

- **Desktop** (Tkinter) - the main code base
- **QGIS plugin** - this repository
- **Python package** - `pip install paracuda-ng`

All three are described, with installation instructions for each, on the
documentation site: [https://paracuda-ng.github.io/](https://paracuda-ng.github.io/)

The plugin reuses the desktop tool's backend (`preprocessing/`, `models/`,
`validation/`, `utils/`, `paracuda_theme.py`) **unchanged** - only the GUI is
rewritten in Qt. Those packages are *vendored* into `paracuda_ng/` so the plugin
installs standalone, because QGIS copies the plugin folder into the user profile.

Model files use the same `.joblib` format across all three, so models are
interchangeable.

## Building the plugin ZIP

The backend is vendored from the desktop checkout, expected as a sibling
directory (`../paracuda-ng`) by default:

```text
Github/
  paracuda-ng/     <- desktop checkout (backend source)
  paracuda-qgis/   <- this repository
```

```bash
python tools/make_zip.py                     # sibling ../paracuda-ng
python tools/make_zip.py /path/to/paracuda-ng  # explicit source
python tools/make_zip.py --no-sync           # paracuda_ng/ already current
```

`PARACUDA_DESKTOP=/path/to/paracuda-ng` works too. The result is
`dist/paracuda_ng.zip`; install it via **Plugins → Manage and Install Plugins →
Install from ZIP**.

To refresh the vendored backend without building a ZIP:

```bash
python tools/sync_backend.py
```

## Changelog

Version 2.0.0 adds uncertainty analysis and corrects several preprocessing, validation and integrity-test methods, so results can differ from 1.x. The desktop tool, the Python package and the QGIS plugin give bit-identical results on the same data. See [CHANGELOG.md](CHANGELOG.md) for the full list.

## License

MIT License - see [LICENSE](LICENSE).

## Acknowledgement

PARACUDA-NG takes its inspiration from the PARACUDA tool (based on Excel)
developed by Schwartz et al. (2013) and PARACUDA II (MATLAB) by Carmon and
Ben-Dor (2017).

1. Schwartz, G. (2013). *Reflectance Spectroscopy as a Rapid Tool for
   Quantitative Mapping of Hydrocarbons Soil Contamination* (PhD dissertation).
   The Porter School of Environmental Studies, Tel Aviv University. Supervised
   by Prof. Eyal Ben-Dor and Dr. Gil Eshel.

2. Carmon, N., and Ben-Dor, E. (2017). An advanced analytical approach for
   spectral-based modelling of soil properties. *International Journal of
   Emerging Technologies and Advanced Engineering*, 7, 90-97.
