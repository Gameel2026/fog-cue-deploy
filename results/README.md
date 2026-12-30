# Versions of the DeFOG event times in this folder

DeFOG (`defog`) **detection** results in this folder refer to the **archived** event times (Zenodo, doi:10.5281/zenodo.12565292). They are kept as first published. This concerns

- `cv_candidates.csv`, `cv_selected.csv`, `cv_grid_*_defog.csv`, the DeFOG rows of `patient_level.csv` and `patient_level_summary.csv`, the event-level columns of the DeFOG rows of `precision_variants.csv`, and `../figures/`,
- in `posthoc/`: `timing_defog.csv`, `no_fog_*.csv`, `table2_check_defog.json`, `ap_direction_defog.csv`, `axes_defog.csv` and the event-level columns of `flips_defog.csv`.

The model and the thresholds in `frozen.json` were also derived with the archived times.

DeFOG detection results with the **corrected** event times are in `corrected_times/` (see `../corrected_event_times/README.md`).
Agreement, probability differences, timing and energy results do not use the labels and are the same in every version.
