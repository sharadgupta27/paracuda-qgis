"""
controller.py
=============
Toolkit-agnostic data logic for PARACUDA-NG, ported from the desktop tool's
``gui/data_io_mixin`` (``load_excel``, ``check_excel``, ``_build_reflectance_
spectra_plot``, missing-data reporting).  These functions call only the vendored
backend (``preprocessing`` / ``models``) and return plain values, so the Qt
widgets stay thin.

Phase 3 will extend this module with the analysis/training orchestration.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ..preprocessing.data_processing import (
    detect_wavelength_unit, infer_spectral_domain, analyze_missing_data,
    calculate_statistics,
)
from ..models.batch_processing import create_reflectance_spectra_plot


DOMAIN_LABELS = {
    "VSWIR": "VSWIR (350–2500 nm)",
    "LWIR": "LWIR (7500–14000 nm)",
    "VSWIR+LWIR": "VSWIR+LWIR (350–14000 nm)",
}
DOMAIN_FROM_LABEL = {v: k for k, v in DOMAIN_LABELS.items()}


def read_dataframe(path: str, progress=None) -> pd.DataFrame:
    """Read a CSV/Excel workbook into a DataFrame.

    Goes through the shared ``utils.data_converter.load_file``, which picks the
    fastest reader available (python-calamine, else a streaming .xlsx reader for
    plain grids, else pandas) and reports how far it has got through the
    optional ``progress(fraction, message)`` callback.  Extensions it does not
    claim still go straight to pandas.
    """
    from ..utils.data_converter import load_file, _EXCEL_EXTS

    if path.lower().endswith((".csv",) + _EXCEL_EXTS):
        return load_file(path, progress=progress)
    reader = pd.read_csv if path.lower().endswith(".csv") else pd.read_excel
    return reader(path)


class ParsedDataset:
    """Result of :func:`parse_dataset` - the fields the desktop stored on ``self``."""

    def __init__(self, df, wavelengths, wavelength_unit, spectral_domain,
                 soil_properties, missing_summary, input_filename):
        self.df = df
        self.wavelengths = wavelengths            # list[str] of nm column names
        self.wavelength_unit = wavelength_unit    # "nm" | "μm"
        self.spectral_domain = spectral_domain    # "VSWIR" | "LWIR" | "VSWIR+LWIR"
        self.soil_properties = soil_properties
        self.missing_summary = missing_summary
        self.input_filename = input_filename


def parse_dataset(df: pd.DataFrame, path: str) -> ParsedDataset:
    """Identify wavelength/property columns, units and domain.

    Faithful port of ``gui/data_io_mixin.load_excel`` (lines that build
    ``self.wavelengths`` / ``self.soil_properties`` / units / domain / missing).
    The returned ``df`` has its spectral columns coerced to numeric.
    """
    input_filename = os.path.splitext(os.path.basename(path))[0]

    numeric_cols = [col for col in df.columns
                    if str(col).replace('.', '', 1).replace('-', '', 1).isdigit()]

    if numeric_cols:
        raw_wl = [float(c) for c in numeric_cols]
        unit, wl_nm = detect_wavelength_unit(raw_wl)
        wavelength_unit = unit
        if unit == "μm":
            rename_map = {col: str(w_nm) for col, w_nm in zip(numeric_cols, wl_nm)}
            df.rename(columns=rename_map, inplace=True)
            numeric_cols = list(rename_map.values())
        wavelengths = [col for col in numeric_cols if 350 <= float(col) <= 14500]
    else:
        wavelengths = []
        wavelength_unit = "nm"

    if wavelengths:
        wl_floats = [float(w) for w in wavelengths]
        spectral_domain = infer_spectral_domain(wl_floats)
    else:
        spectral_domain = "VSWIR"

    soil_properties = [col for col in df.columns
                       if not str(col).replace('.', '').isdigit()]
    soil_properties = [p for p in soil_properties if p != 'Names']

    if wavelengths:
        df[wavelengths] = df[wavelengths].apply(pd.to_numeric, errors='coerce')

    missing_summary = analyze_missing_data(df, wavelengths, soil_properties)

    return ParsedDataset(df, wavelengths, wavelength_unit, spectral_domain,
                         soil_properties, missing_summary, input_filename)


def format_missing_data_line(summary) -> str:
    """One-line missing-data summary (desktop ``_format_missing_data_line``)."""
    if not summary:
        return "Missing data: none detected"
    total = summary.get("total_missing", 0)
    if not total:
        return "Missing data: none detected"
    rows = summary.get("rows_with_missing", 0)
    return f"Missing data: {total} cell(s) across {rows} row(s)"


def data_view_text(ds: ParsedDataset, max_cols: int = 20, max_rows: int = 100) -> str:
    """Build the Data-View text block (desktop load_excel display)."""
    if ds.wavelengths:
        wl_floats = [float(w) for w in ds.wavelengths]
        wl_range = f"{min(wl_floats):g} - {max(wl_floats):g} nm"
    else:
        wl_range = "n/a"
    total_cols = len(ds.df.columns)
    col_note = (f" (showing first {max_cols} of {total_cols} columns)"
                if total_cols > max_cols else "")
    display_df = ds.df.head(max_rows).iloc[:, :max_cols]
    return (
        f"Dataset: {ds.input_filename}\n"
        f"Samples: {len(ds.df)}\n"
        f"Wavelengths: {len(ds.wavelengths)} ({wl_range}) "
        f"[detected unit: {ds.wavelength_unit}]\n"
        f"Spectral domain: {ds.spectral_domain}\n"
        f"Properties: {', '.join(ds.soil_properties)}\n"
        f"{format_missing_data_line(ds.missing_summary)}\n"
        f"First {max_rows} rows{col_note}:\n{'=' * 80}\n{display_df.to_string()}\n"
    )


def check_info_text(ds: ParsedDataset) -> str:
    """The 'Check Data' info box text (desktop ``check_excel``)."""
    if ds.wavelengths:
        wl_floats = [float(w) for w in ds.wavelengths]
        wl_range = f"{min(wl_floats):g} - {max(wl_floats):g}"
    else:
        wl_range = "n/a"
    return (
        "Dataset Info:\n"
        f"Number of samples: {len(ds.df)}\n"
        f"Wavelength range: {wl_range} nm\n"
        f"Wavelength unit (detected): {ds.wavelength_unit}\n"
        f"Spectral domain (detected): {ds.spectral_domain}\n"
        f"Available properties: {', '.join(ds.soil_properties)}\n"
    )


def statistics_text(ds: ParsedDataset) -> str:
    """Per-property descriptive statistics (uses backend ``calculate_statistics``)."""
    lines = ["Property Statistics", "=" * 60]
    for prop in ds.soil_properties:
        series = pd.to_numeric(ds.df[prop], errors='coerce').dropna().values
        if series.size == 0:
            lines.append(f"\n{prop}: (no numeric values)")
            continue
        stats = calculate_statistics(series)
        lines.append(f"\n{prop}:")
        if isinstance(stats, dict):
            for k, val in stats.items():
                try:
                    lines.append(f"    {k:<10}: {float(val):.4g}")
                except (TypeError, ValueError):
                    lines.append(f"    {k:<10}: {val}")
    return "\n".join(lines)


def build_reflectance_figure(ds: ParsedDataset, n_samples=10, row_pool=None,
                             seed=42, note=""):
    """Build the reflectance-spectra Figure (desktop ``_build_reflectance_spectra_plot``).

    Returns ``(fig, n_rows)`` or ``(None, 0)`` when there is no spectral data.
    """
    if ds.df is None or not ds.wavelengths:
        return None, 0
    X = ds.df[ds.wavelengths].apply(pd.to_numeric, errors='coerce').values.astype(float)
    valid = ~np.all(np.isnan(X), axis=1)
    X = X[valid]
    if X.shape[0] == 0:
        return None, 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    names = None
    if 'Names' in ds.df.columns:
        names = list(ds.df['Names'].values[valid])

    n_rows = X.shape[0]
    n_samples = max(1, min(int(n_samples), n_rows))
    if not note:
        note = f"{n_samples} random of {n_rows} samples"
    fig = create_reflectance_spectra_plot(
        X, ds.wavelengths, sample_names=names, n_samples=n_samples,
        wavelength_unit=ds.wavelength_unit, seed=seed, row_pool=row_pool,
        title=f"Reflectance Spectra - {ds.input_filename}\n{note}")
    return fig, n_rows
