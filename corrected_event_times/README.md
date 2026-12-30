# Corrected DeFOG event times

30 December 2026

The public DeFOG archive (Salomon et al., Zenodo, doi:10.5281/zenodo.12565292) holds the first version of the event times. In part of the recordings these times are late by one constant per recording. The difference was reported and corrected on the contest platform in 2023, and the corrected files are the current contest files:
R. Holbrook, "Data update and rescore", Kaggle, 2023, https://www.kaggle.com/competitions/tlvmc-parkinsons-freezing-gait-prediction/discussion/406700.

In the 46 recordings without FoG types (`notype`) the archived `Event` column was written with times in seconds in place of row numbers. `fd_prepare.py` reads this column, so most episodes of these recordings were not marked in the first analysis.

## What was repeated

`fd_corrected_times.py` re-evaluates the stored cross-validation predictions with the corrected event list and the corrected `Valid` and `Task` marks. The analysis is post hoc.

| Item | Status |
|---|---|
| Model, thresholds and their selection | unchanged, derived with the archived times |
| Fidelity, runtime, precision, fault and device tests | unchanged, they do not use the labels |
| tDCS-FoG and external results | unchanged |
| DeFOG detection results | new values in `results/corrected_times/` |

## Results

`results/corrected_times/` holds `defog_precision.csv` (coverage with reduced weight precision), `defog_event_level.csv` (event-level and pooled patient results, archived and corrected side by side), `defog_patient_level.csv` (one row per patient), `defog_threshold_grid.csv` and `tradeoff.png`. All other DeFOG detection results in `results/` refer to the archived event times (list in `results/README.md`).

## How to obtain the corrected files

The contest files are not redistributed here, and neither are labels or time shifts derived from them.
1. Accept the rules of the contest on Kaggle (`tlvmc-parkinsons-freezing-gait-prediction`).
2. Download `events.csv`, the 91 files of `train/defog/` and the 46 files of `train/notype/`.
3. Place them as `<folder>/events.csv`, `<folder>/train/defog/<Id>.csv` and `<folder>/train/notype/<Id>.csv`, and set `FD_OFFICIAL_ROOT` to `<folder>`.
4. Follow the steps in the header of `fd_corrected_times.py`.

The signals in both versions are identical. Only the event times and part of the `Valid` marks differ.
