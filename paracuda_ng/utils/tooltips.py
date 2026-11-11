"""
Tooltip texts for the whole PARACUDA-NG interface (desktop Tk, QGIS Qt and PyPI).

Tooltips are looked up by a control's *visible text* - the label of a button,
checkbox or radio button, or the field label that precedes an entry / drop-down -
optionally qualified by the title of the group box it sits in
(``"Group > Text"``) when the same label means different things in different
groups (e.g. "Load" for a model vs. an image).  Keeping the table here, outside
both toolkits, means every version explains its controls identically.

@author: Sharad Kumar Gupta
"""
import re

from ..validation.uncertainty import METHODS as _UNC_METHODS, METHOD_HELP as _UNC_HELP

_LEAD = re.compile(r"^[^0-9A-Za-zµΔσρ(]+")


def normalize(text):
    """'📂 Load Excel' → 'Load Excel', '② b Exclude ranges' → 'b Exclude ranges',
    'Test Size:' → 'Test Size'; Qt mnemonics ('&&') are removed."""
    if not text:
        return ""
    t = str(text).replace("&&", "&").replace("\n", " ").strip()
    t = _LEAD.sub("", t)
    t = re.sub(r"\s+", " ", t).rstrip(" :?▶◀").strip()
    return t


TIPS = {
    # ── navigation / header ──────────────────────────────────────────────
    "Back": "Go to the previous wizard step.",
    "Next": "Go to the next wizard step.",

    # ── ① Data ───────────────────────────────────────────────────────────
    "Data > Load Excel": "Load the TRAINING data: an Excel or CSV file with one row per "
                         "sample, the measured properties (e.g. Clay, OC) as columns and "
                         "one column per wavelength (numeric headers, nm or µm).",
    "Check Data": "Summary of the loaded file - samples, wavelengths, properties and "
                  "missing values.",
    "Show Data Distribution": "Histogram, boxplot and Q-Q plot of each property. Look for "
                              "strong skew, outliers or near-constant values before "
                              "modelling.",
    "Export Statistics": "Also write descriptive statistics of the property and the "
                         "spectra to the results workbook.",
    "Select Properties": "Choose the property (target variable) to predict. Selecting "
                         "several trains one model per property.",
    "Compositional (log-ratio)": "For parts that must add up to 100 % (sand + silt + "
                                 "clay): model them as CLR / ALR / ILR log-ratios so the "
                                 "predictions always sum to 100 %. Select 2+ parts.",

    # ── ② Configuration ──────────────────────────────────────────────────
    "Spectral domain": "Which part of the spectrum the data cover.",
    "Domain": "VSWIR reflectance (350-2500 nm), LWIR thermal emissivity "
              "(7500-14000 nm) or both. Sets the default wavelength range.",
    "Wavelength unit": "Unit detected from the column headers; µm headers are "
                       "converted to nm.",
    "Wavelength range": "Restrict modelling to part of the spectrum.",
    "Min Wave (nm)": "Shortest wavelength used for modelling.",
    "Max Wave (nm)": "Longest wavelength used for modelling.",
    "b Exclude ranges (optional)": "Remove wavelength intervals that carry noise rather "
                                   "than information.",
    "Omit (nm)": "Wavelength intervals to drop, as comma-separated lo-hi pairs, e.g. "
                 "1350-1450, 1800-1960 (water-vapour bands).",
    "H₂O bands": "Add the atmospheric water-vapour absorption bands to the Omit list.",
    "Noisy edges": "Add the noisy detector edges of the selected domain to the Omit list.",
    "Spectral Configuration > Clear": "Empty the Omit list.",
    "Resampling": "Optionally convert the spectra to another band grid - e.g. to "
                  "simulate a satellite sensor before predicting its images.",
    "Resample bands": "Yes = resample the spectra onto the target sensor's bands (or a "
                      "uniform grid) before modelling. The same resampling is saved with "
                      "the model and re-applied to prediction data.",
    "Target sensor": "Sensor whose band centres and widths are simulated, or Custom for "
                     "a uniform grid with the spacing below.",
    "Spectral Configuration > Method": "How spectra are resampled: interpolation, or "
                                       "band-width-aware methods (Gaussian SRF, empirical "
                                       "SRF, band averaging) that integrate over each "
                                       "band's response.",
    "Load FWHM CSV": "Band widths of a custom sensor: CSV with columns centre_nm, fwhm_nm.",
    "Load SRF CSV": "Measured spectral-response curves for 'Empirical SRF' (CSV columns: "
                    "center, wavelength, response).",
    "Spacing (nm)": "Band spacing of the uniform grid (Custom sensor only).",
    "Binning": "Thin a dense grid by keeping one band out of every 'Bin size' bands.",
    "Bin size": "Keep 1 band out of every N.",

    # ── ③ Preprocess ─────────────────────────────────────────────────────
    "Preprocessing > Method": "Spectral preprocessing applied to every spectrum before "
                              "modelling (smoothing, derivatives, continuum removal, "
                              "SNV / MSC …). It is saved with the model and re-applied "
                              "when predicting.",
    "Window Length": "Savitzky-Golay window, in bands (odd number).",
    "Poly Order": "Savitzky-Golay polynomial order (smaller than the window).",
    "Degree (poly)": "Degree of the polynomial baseline.",
    "Threshold": "Outlier cut-off: standard deviations from the mean (z-score) or the "
                 "IQR multiplier of the Tukey fence.",
    "Find Best Preprocessing": "Try every preprocessing method with the chosen "
                               "algorithm(s) and keep the combination with the best test "
                               "R². Slower.",
    "Missing data": "What to do with empty or non-numeric spectral cells: drop the "
                    "samples, or fill them by interpolation / mean.",
    "Target Variable Outlier Removal": "Drop samples whose PROPERTY value is extreme "
                                       "(z-score or IQR rule) before the train/test split.",

    # ── ④ Model ──────────────────────────────────────────────────────────
    "Mode": "Single = one algorithm with your parameters; Batch = several algorithms "
            "compared in one report.",
    "Single": "Train one algorithm with the parameters below.",
    "Model Selection > Batch": "Train several algorithms (choose them with 'Select "
                               "Algorithms') and compare them in one report.",
    "Auto-Select Best": "In Batch mode, recommend the best model per property (test R², "
                        "RMSE and an overfitting check).",
    "Select Algorithms": "Pick the algorithms to compare in Batch mode.",
    "Select Algorithm": "Regression algorithm for Single mode. Its parameters appear "
                        "below - hover a field for its meaning.",
    "Optimize Components": "PLS-R: choose the number of latent components automatically "
                           "(lowest RMSE).",
    "Tune Hyperparameters (Optuna)": "Search the algorithm's settings automatically "
                                     "(Optuna, inner cross-validation). Slower; the best "
                                     "settings are reported and used.",
    "Trials": "Number of parameter combinations Optuna tries.",
    "Model Selection > CV folds": "Folds of the inner cross-validation that scores each "
                                  "Optuna trial.",

    # ── ⑤ Validate ───────────────────────────────────────────────────────
    "Test Size": "Share of samples held out as an independent TEST set (0.2 = 20 %). "
                 "They are never used for training and give the honest error estimate.",
    "CV Method": "Cross-validation on the training set (K-Fold, Leave-One-Out, "
                 "Leave-P-Out): every training sample is predicted by a model that did "
                 "not see it. Gives a stable error estimate.",
    "K (folds)": "Number of folds; more folds = more training data per fold, slower.",
    "Shuffle": "Shuffle the samples before splitting them into folds.",
    "P (samples)": "Samples left out per Leave-P-Out round (rounds grow very quickly).",
    "CPU Cores": "Parallel workers for training and cross-validation.",

    # Uncertainty panel (method rows are added from validation.uncertainty below)
    "Estimate prediction uncertainty": "Give every prediction a range (prediction "
                                       "interval) and check those ranges on the training, "
                                       "cross-validation and test sets. The fitted "
                                       "uncertainty model is saved with the model for "
                                       "use in step 7 (Apply).",
    "Confidence level": "Probability that the true value lies inside a prediction "
                        "interval (95 % = 19 times out of 20). Higher = wider ranges.",
    "Bootstrap refits": "How many times the model is refitted for the bootstrap method "
                        "(more = smoother estimate, slower, larger model file).",
    "Lab (reference) error σ": "Standard deviation of repeated laboratory measurements "
                               "of the property, in the property's units (from lab "
                               "replicates or ring trials). Removes lab noise from the "
                               "reported error and enters Faber-Kowalski. Leave blank "
                               "if unknown.",
    "Instrument noise σ": "Noise of the spectrometer / sensor in reflectance units, used "
                          "by Faber-Kowalski. 'Auto' estimates it from dense "
                          "(hyperspectral) spectra; 0 ignores it; or type a known value.",
    "Noise draws": "Monte Carlo repetitions used to push the instrument noise through "
                   "preprocessing and the model.",
    "How does this work": "Plain-language explanation of what is computed for training "
                          "data and for new spectra / images.",

    # ── ⑥ Execution ──────────────────────────────────────────────────────
    "Analysis > Run": "Train and validate with the current settings. Writes the Excel "
                      "results, the PDF report and the figures.",
    "Analysis > Batch": "Run the multi-algorithm comparison (Batch mode).",
    "Reset": "Return every control to its default and clear loaded data and models.",
    "Check Spectral Integrity": "Sanity checks: does the model beat randomly shuffled "
                                "labels (permutation test), and how does it react to "
                                "mixed spectra?",
    "Spectral Harmonization": "Build or apply a transfer function so spectra from two "
                              "instruments / sensors match.",

    # ── step 7 (Apply) ──────────────────────────────────────────────────────────
    "Model Management > Save": "Save the trained model - with its preprocessing, "
                               "resampling and uncertainty model - to a .joblib file.",
    "Model Management > Load": "Load a saved .joblib model to predict new data.",
    "Model Management > View": "Show the model's algorithm, parameters, preprocessing "
                               "and uncertainty settings.",
    "Apply on Tabular Data": "Predict a new spreadsheet of spectra.",
    "Export resampled data (to validate resampling)": "Also save the spectra after "
                                                      "resampling so you can inspect them.",
    "Tabular Prediction > Load Excel": "Load the spectra to predict (same layout as the "
                                       "training file; property columns optional - if "
                                       "present, the predictions are checked against "
                                       "them).",
    "Check Excel": "Summary of the loaded prediction file.",
    "Tabular Prediction > Predict": "Predict the property for every row and save the "
                                    "results to Excel.",
    "Add prediction intervals (uncertainty)": "Add a lower / upper bound, σ, leverage and "
                                              "an 'outside calibration domain' flag for "
                                              "every row (sheet 'Uncertainty' + PDF "
                                              "report). Needs a model trained with "
                                              "uncertainty analysis.",
    "Apply on Image": "Predict a multispectral or hyperspectral image.",
    "Mask background / no-data pixels (skip NaN, zero & extreme)":
        "Leave no-data, all-zero and saturated pixels unpredicted.",
    "Export resampled cube (to validate resampling)": "Also write the image after "
                                                      "resampling to the model's bands.",
    "Image Processing > Load": "Load a georeferenced image (GeoTIFF, ENVI, ERDAS …).",
    "Image Processing > Predict": "Predict every pixel and save the map in the input "
                                  "format.",
    "Image Processing > View": "Show the predicted map in the Visualization tab.",
    "Create uncertainty maps": "Write a second raster with the interval bounds, σ, "
                               "leverage and an 'outside calibration domain' mask per "
                               "pixel, plus a PDF report. Needs a model trained with "
                               "uncertainty analysis.",
    "Colormap": "Colour scale of the predicted map (display only).",
    "Add prediction result to QGIS as a new layer": "Load the prediction (and the "
                                                    "uncertainty raster) into the QGIS "
                                                    "project.",
    "QGIS layer": "Use a raster already open in QGIS, or leave empty to browse for a file.",
    "Convert SOC to stock (GUM + Monte Carlo)": "Turn predicted SOC (%) into stock "
                                                "(Mg C/ha) = SOC × bulk density × depth × "
                                                "(1 − coarse fraction) and propagate all "
                                                "uncertainties (GUM law, Monte Carlo "
                                                "check, uncertainty budget). Applies to "
                                                "tabular and image predictions.",
    "Bulk density": "Soil bulk density (g/cm³) and its standard uncertainty.",
    "Depth": "Thickness of the soil layer (cm) and its standard uncertainty.",
    "Coarse fraction": "Volume fraction of stones / gravel > 2 mm (0-1) and its "
                       "standard uncertainty.",

    # ── flow chart / visualization ───────────────────────────────────────
    "Refresh": "Redraw the model-development flow chart.",
    "Enlarge": "Open the flow chart in a larger window.",
    "Save Model Flow": "Save the flow chart as a 300-DPI image.",
    "Save": "Save this figure / flow chart to an image file.",
    "Select Model/Image": "Choose which figure to display.",
    "Spectra to show": "How many spectra to draw (display only).",
    "Random (all samples)": "Draw a random selection from all samples.",
    "Within sample range": "Draw only samples between 'From' and 'To'.",
    "From": "First sample number of the range.",
    "To": "Last sample number of the range.",
    "Update Plot": "Redraw the spectra with these options.",

    # ── common dialog buttons ────────────────────────────────────────────
    "Select All": "Select every item in the list.",
    "Clear All": "Deselect every item.",
    "Confirm Selection": "Use the selected items.",
}

TIPS.update({
    "Interval methods (choose one or more)": "Each method builds the prediction ranges "
        "differently; tick several to compare them side by side in the report.",
    "Known error sources (optional)": "Errors you already know from outside the model "
        "(lab repeatability, instrument noise). They make the Faber-Kowalski ranges more "
        "realistic and correct the reported error for lab noise.",
    "SOC Stock (optional)": "Turns an SOC (%) prediction into a stock (Mg C/ha) with its "
        "uncertainty.",
})
for _key, _name in _UNC_METHODS.items():
    TIPS[_name] = _UNC_HELP[_key][1]
    TIPS[normalize(_UNC_HELP[_key][0])] = _UNC_HELP[_key][1]   # the caption line


def lookup(text, group=None):
    """Tooltip for a control with visible ``text`` inside group ``group``."""
    t = normalize(text)
    if not t:
        return None
    g = normalize(group) if group else None
    if g and f"{g} > {t}" in TIPS:
        return TIPS[f"{g} > {t}"]
    return TIPS.get(t)
