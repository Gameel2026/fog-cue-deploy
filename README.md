# fog-cue-deploy
[![DOI](https://zenodo.org/badge/1437535749.svg)](https://doi.org/10.5281/zenodo.23791272)

Decision fidelity of a freezing-of-gait cue controller from training to Android devices.

The analysis plan is in `PLAN.md`. Amendments are in `AMENDMENT_1.md` to `AMENDMENT_5.md`, each committed before the analysis it affects. Device labels follow Amendment 4. All device runs are listed in `phone_results/RUNS.md`.

## Requirements

Python 3.10+ with the packages in `requirements.txt`. A C compiler (clang in Termux) for `edge/`. Android Studio for the application.

## How to run

```
python fd_prepare.py
python tools/inspect_episodes.py > data_review.txt
python tools/compare_datasets.py >> data_review.txt

python fd_develop.py --quick
python fd_external.py --quick
python fd_precision.py --quick --datasets FoG-STAR --max-stretches 5
python fd_faults.py --quick --datasets FoG-STAR
python fd_export.py --quick

python fd_develop.py
python fd_external.py
python fd_precision.py
python fd_faults.py
python fd_export.py
```

Paths to the raw data are set in `fd_config.py`. `--quick` writes to `results_quick/` and is only a code check.

## Files

| File | Role |
|---|---|
| `fd_prepare.py` | raw tDCS-FoG, DeFOG, Daphnet, Multimodal and FoG-STAR files to 100 Hz recordings in g |
| `fd_data.py` | reference batch features (SciPy), labels, windows |
| `fd_core.py` | independent streaming implementation (NumPy) |
| `fd_model.py` | PyTorch model, training, export |
| `fd_metrics.py` | event metrics and circular-shift surrogate |
| `fd_develop.py` | cross-validation, operating point, selection, final model |
| `fd_external.py` | external tests on Daphnet, Multimodal and FoG-STAR |
| `fd_precision.py` | streaming fidelity and precision variants |
| `fd_faults.py` | fault injection |
| `fd_export.py` | model, replay and stream files for the phone |
| `edge/` | C controller and command-line runner |
| `fd_phone.sh` | Termux runs |
| `fd_stream_sender.py` | laptop side of the Wi-Fi streaming run |
| `fd_summarize.py` | summary of Termux outputs |
| `fd_live.py` | live sensor and energy runs from the Android application (`--capacity`, `--current-unit ua\|ma`) |
| `fd_type_chance.py` | post hoc: FoG-STAR coverage by FoG type against circular-shift chance |
| `fd_margins.py` | post hoc: distance of probabilities from the active threshold |
| `fd_runtime.py` | post hoc: ONNX Runtime and TensorFlow Lite check (needs `onnx`, `onnxruntime`, `tensorflow`) |
| `fd_tilt.py` | post hoc: sensor-tilt sensitivity on the external datasets |
| `fd_patient_level.py` | post hoc: patient-level coverage, chance and false alarms |
| `fd_walk.py` | on-body walking test of Amendment 5 (`--setup`, `--check`) |
| `fd_check_table2.py` | reproduction check of the event-level results |
| `fd_posthoc.py` | shared helpers of the post hoc analyses |
| `fd_timing.py` | post hoc: onset-to-cue timing against circular-shift chance |
| `fd_no_fog.py` | post hoc: patients without any FoG episode |
| `fd_duration.py` | post hoc: FoG-STAR coverage by type within duration strata |
| `fd_axes.py`, `fd_axes_sts.py` | post hoc: axis direction estimated from the signals |
| `fd_ap_direction.py`, `fd_flips.py` | post hoc: effect of axis sign on the decisions |
| `fd_calibration.py` | post hoc: orientation calibration from gravity |
| `fd_tflite_cause.py` | post hoc: source of the TensorFlow Lite difference (separate environment with `tensorflow==2.13.0`) |
| `fd_corrected_times.py` | post hoc: DeFOG detection results with the corrected event times |
| `fd_tradeoff_figure.py` | coverage and false-alarm trade-off figure of the selected candidate |
| `android/` | Android application source (Java and JNI) |
| `results/` | frozen model record, cross-validation, external, precision, fault and fidelity results |
| `results/corrected_times/` | DeFOG detection results with the corrected event times |
| `results/posthoc/` | outputs of the later post hoc analyses |
| `results/edge/` | model, replay and hash files used on the devices |
| `phone_results/` | outputs of all device runs, including the on-body test of Amendment 5 in `walk/`; raw sample logs are gzip-compressed |
| `figures/` | coverage and false-alarm trade-off of the selected candidate |
The post hoc scripts were added after the planned analyses and were not pre-registered. They do not change the frozen model, thresholds or criteria. Run them from the repository root after the planned scripts, for example `python fd_patient_level.py`.

## Versions of the DeFOG event times

The model and the thresholds were derived with the event times of the public DeFOG archive. Corrected event times were released on the contest platform in 2023. The DeFOG detection results with the corrected times are in `results/corrected_times/`, and `corrected_event_times/README.md` describes how they were obtained. The first results are kept and labelled in `results/README.md`. The model, the thresholds and all fidelity and device results are unchanged.

## Data

All datasets are public: tDCS-FoG and DeFOG (Zenodo, doi:10.5281/zenodo.12565292), Daphnet (UCI Machine Learning Repository), the multimodal FoG dataset of Zhang et al. (Scientific Data 2022) and FoG-STAR (Zenodo, doi:10.5281/zenodo.17838806). The large stream files `results/edge/streams_*.bin` and the cross-validation fold files are not stored here and are produced by the scripts above.

## Licence

MIT, see `LICENSE`.
