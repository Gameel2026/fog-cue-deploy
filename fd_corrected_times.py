"""Post hoc. DeFOG detection results with the corrected event times (model, thresholds and fidelity tests are unchanged).

The DeFOG archive (Zenodo, doi:10.5281/zenodo.12565292) holds the first version of the event times. A corrected
version was released on the contest platform in 2023 (see corrected_event_times/README.md). This script re-evaluates
the stored cross-validation predictions with the corrected times. Nothing is trained and no threshold is selected.

Labels: a sample at time t is FoG when Init <= t <= Completion of an event of the corrected list. This holds for the
recordings with FoG types (defog) and without them (notype). A window is FoG with at least 30 FoG samples, as before.
Scored time: Task and Valid of the corrected files. Windows that are not completely inside it are left out, and
remaining pieces shorter than three windows are left out, as in fd_data.stretches. The cue state is that of the
stretches on which the predictions were made.

Run fd_prepare.py and fd_develop.py on the archived data first (they write prepared/ and results/cv/). Then set
  FD_OFFICIAL_ROOT  folder with the corrected contest files: events.csv, train/defog/<Id>.csv, train/notype/<Id>.csv
and run from the repository root
  python fd_corrected_times.py main     Table II row, onset timing and patient-level results, archived and corrected
  python fd_corrected_times.py grid     threshold grid of the selected candidate and Fig. 2
  python fd_corrected_times.py precision   change of coverage with reduced weight precision (final model)
Outputs: results/corrected_times/ (aggregated values only).
"""
import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

import fd_config as C
import fd_common as U
import fd_data as D
from fd_metrics import Evaluator, CUE, apply_hysteresis
from fd_posthoc import episode_table, p_high, p_low

OFFICIAL = os.environ.get("FD_OFFICIAL_ROOT", "contest_corrected")
PREPARED = os.environ.get("FD_PREPARED", C.PREP)
CV = os.environ.get("FD_CV", os.path.join(C.OUT, "cv"))
DEST = os.path.join(C.OUT, "corrected_times")


def flag(x):
    return x.astype(str).str.lower().eq("true").to_numpy()


def load_pickle(name):
    with open(os.path.join(PREPARED, name), "rb") as f:
        return pickle.load(f)


def archived():
    """windows, archived labels and stored out-of-fold probabilities of DeFOG"""
    meta = load_pickle("features_defog.pkl")["meta"].reset_index(drop=True)
    n_lab = len(load_pickle("features_tdcsfog.pkl")["F"])
    frozen = json.load(open(os.path.join(C.OUT, "frozen.json")))
    p = np.load(os.path.join(CV, frozen["candidate"] + "_oof.npy"))[n_lab:]
    if len(p) != len(meta):
        raise RuntimeError("number of predictions and windows differ")
    return meta, p, tuple(frozen["thetas"]["home"])


def corrected_windows(meta):
    """FoG samples per window under the corrected list, and whether the window is completely inside the scored time"""
    events = {k: g for k, g in pd.read_csv(os.path.join(OFFICIAL, "events.csv")).groupby("Id")}
    recordings = load_pickle("defog.pkl")
    path = lambda r: os.path.join(OFFICIAL, "train", *r["recording"].split("/")[:2]) + ".csv"
    missing = [path(r) for r in recordings if not os.path.exists(path(r))]
    if missing:
        sys.exit("%d of %d corrected files are missing, for example %s" % (len(missing), len(recordings), missing[0]))
    where = meta.groupby(["recording", "seg"], sort=False).indices
    fog, inside = np.zeros(len(meta), int), np.zeros(len(meta), bool)
    for r in recordings:
        lab = r["label"].astype(int)
        q = pd.read_csv(path(r), usecols=["Valid", "Task"])
        if len(q) != len(lab):
            raise RuntimeError(r["recording"] + ": number of samples differs")
        ok, new = flag(q.Valid) & flag(q.Task), np.zeros(len(lab), bool)
        e = events.get(r["recording"].split("/")[1])
        for a, b in zip(e.Init, e.Completion) if e is not None else []:
            new[max(int(np.ceil(a * C.FS - 1e-6)), 0):int(np.floor(b * C.FS + 1e-6)) + 1] = True
        seg = 0
        for a, b in D.runs(lab != 0):
            if b - a < 3 * C.WIN:
                continue
            k = (b - a) // C.WIN
            ix = where[(r["recording"], seg)]
            if len(ix) != k:
                raise RuntimeError(r["recording"] + ": number of windows differs")
            fog[ix] = new[a:a + k * C.WIN].reshape(k, C.WIN).sum(1)
            inside[ix] = ok[a:a + k * C.WIN].reshape(k, C.WIN).all(1)
            seg += 1
    return fog, inside


def dataset(which):
    """windows to evaluate, their four-state labels and their row in the archived table"""
    meta, p, th = archived()
    full = meta.copy()
    keep = np.ones(len(meta), bool)
    meta = meta[["subject", "recording", "seg", "pos", "y2"]].copy()
    meta["row"] = np.arange(len(meta))
    if which == "corrected":
        fog, keep = corrected_windows(meta)
        meta["y2"] = np.where(fog >= C.FOG_MIN_SAMPLES, 2, 1)
        meta["seg"] = np.cumsum(~keep) * 1000 + meta["seg"].to_numpy()
        meta = meta[keep]
        size = meta.groupby(["subject", "recording", "seg"]).seg.transform("size")
        meta = meta[size >= 3].reset_index(drop=True)
        meta["pos"] = meta.groupby(["subject", "recording", "seg"]).cumcount()
    y4 = np.zeros(len(meta), int)
    for ix in D.sequences(meta):
        y4[ix] = D.relabel(meta.y2.to_numpy()[ix], len(ix))
    return meta, y4, p, th, full


def evaluate(which):
    warnings.simplefilter("ignore")
    meta, y4, p, th, full = dataset(which)
    rows = meta.row.to_numpy()
    on = apply_hysteresis(p, full, th[0], th[1])[rows]
    ev = Evaluator(meta, y4)
    r = {"event_times": which, "patients": meta.subject.nunique()}
    r.update(ev.evaluate(on))
    r.update(ev.surrogate(on))
    r["window_auc"] = roc_auc_score(np.isin(y4, CUE), p[rows])
    first, before = episode_table(ev, on)
    length = np.array([e - s for _, s, e in ev.episodes])[:, None]
    covered, at_onset, w = first < length, before > 0, C.WIN / C.FS
    x = 100 * at_onset.mean(0)
    delay = np.nanmedian(np.where(covered & ~at_onset, (first + 1) * w, np.nan), 0)
    r.update({"cue_on_at_onset_%": x[0], "cue_on_at_onset_chance_%": x[1:].mean(), "p_onset": p_high(x),
              "on_before_onset_median_s": np.nanmedian(np.where(at_onset, before * w, np.nan)[:, 0]),
              "delay_median_s": delay[0], "delay_chance_s": np.nanmean(delay[1:]),
              "p_delay_shorter": p_low(delay[np.isfinite(delay)])})
    patients = []
    for s, g in meta.groupby("subject"):
        i = g.index.to_numpy()
        q = Evaluator(meta.loc[i].reset_index(drop=True), y4[i])
        a = q.evaluate(on[i])
        if a["episodes"]:
            a.update(q.surrogate(on[i]))
        a.update(subject=s, event_times=which)
        patients.append(a)
    d = pd.DataFrame(patients)
    e, z, fa = d[d.episodes > 0], d[d.episodes == 0], d.false_alarms_per_hour
    gain = (e["coverage_%"] - e.coverage_surrogate).to_numpy()
    r.update({"patients_with_episodes": len(e), "patients_above_own_chance": int((gain > 0).sum()),
              "wilcoxon_p_gain": wilcoxon(gain, alternative="greater").pvalue, "patient_coverage_median": e["coverage_%"].median(),
              "patient_fa_median": fa.median(), "patient_fa_q1": fa.quantile(.25), "patient_fa_q3": fa.quantile(.75),
              "patients_without_episodes": len(z), "hours_without_episodes": z.hours.sum()})
    return r, d


def main():
    out = [evaluate(w) for w in ("archived", "corrected")]
    t = pd.DataFrame([a for a, _ in out]).set_index("event_times").T
    t.to_csv(os.path.join(DEST, "defog_event_level.csv"))
    pd.concat([b for _, b in out]).to_csv(os.path.join(DEST, "defog_patient_level.csv"), index=False)
    print(t.to_string(float_format=lambda v: "%.4g" % v))


def figure(home, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frozen = json.load(open(os.path.join(C.OUT, "frozen.json")))
    lab = pd.read_csv(os.path.join(C.OUT, "cv_grid_%s_tdcsfog.csv" % frozen["candidate"]))
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    fig, ax = plt.subplots(figsize=(3.4, 1.9), dpi=300)
    for d, name, color, marker, th in ((lab, "tDCS-FoG (laboratory)", "#1f4e79", "o", frozen["thetas"]["lab"]),
                                       (home, "DeFOG (home)", "#c55a11", "s", frozen["thetas"]["home"])):
        d = d.sort_values("false_alarms_per_hour")
        ax.scatter(d.false_alarms_per_hour, d["coverage_%"], s=6, color=color, alpha=.35, marker=marker, linewidths=0)
        best = d[d["coverage_%"] > d["coverage_%"].cummax().shift(fill_value=-1)]
        ax.plot(best.false_alarms_per_hour, best["coverage_%"], color=color, lw=1, label=name)
        s = d[(d.theta_on == th[0]) & (d.theta_off == th[1])].iloc[0]
        ax.scatter([s.false_alarms_per_hour], [s["coverage_%"]], s=40, color=color, marker=marker, edgecolors="black", linewidths=.8, zorder=5)
    ax.axvline(C.FA_TARGET, color="gray", ls="--", lw=.8)
    ax.text(C.FA_TARGET + .8, 80, "15 FA/h limit", fontsize=7, color="gray")
    ax.set_xlabel("False alarms per hour")
    ax.set_ylabel("Episode coverage (%)")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 85)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    fig.tight_layout(pad=.3)
    fig.savefig(target, dpi=300)
    plt.close(fig)


def grid():
    meta, y4, p, th, full = dataset("corrected")
    ev, seqs, rows = Evaluator(meta, y4), list(D.sequences(full)), []
    for a, b in C.GRID:
        r = ev.evaluate(apply_hysteresis(p, full, a, b, seqs)[meta.row.to_numpy()])
        rows.append(dict(theta_on=a, theta_off=b, **r))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(DEST, "defog_threshold_grid.csv"), index=False)
    figure(t, os.path.join(DEST, "tradeoff.png"))
    s = t[(t.theta_on == th[0]) & (t.theta_off == th[1])].iloc[0]
    print("selected point: coverage %.1f%%, %.1f FA/h" % (s["coverage_%"], s.false_alarms_per_hour))
    u = t[t.false_alarms_per_hour <= 30].sort_values("coverage_%").iloc[-1]
    print("highest coverage at or below 30 FA/h: %.1f%%, %.1f FA/h" % (u["coverage_%"], u.false_alarms_per_hour))


def precision():
    """the DeFOG rows of precision_variants.csv; the decisions are the same, only the labels differ"""
    import fd_model as M
    from fd_precision import VARIANTS, weights, batch_prob
    meta, y4, _, _, full = dataset("corrected")
    ev, seqs, rows = Evaluator(meta, y4), list(D.sequences(full)), []
    prefix = U.prefix_for("defog")
    _, mu, sd, theta, n_past = M.load(prefix)
    Zs, P = M.standardised(load_pickle("features_defog.pkl")["F"], mu, sd), D.past_index(full, n_past)
    for name, (bits, act) in VARIANTS.items():
        layers, w, b = weights(prefix + "_fp32.npz", bits)
        on = apply_hysteresis(batch_prob(layers, w, b, Zs, P, act), full, theta[0], theta[1], seqs)
        r = ev.evaluate(on[meta.row.to_numpy()])
        reference = (on, r["coverage_%"]) if name == "fp32" else reference
        rows.append({"variant": name, "decision_agreement_%": 100 * np.mean(on == reference[0]), "coverage_%": r["coverage_%"],
                     "delta_coverage_%": r["coverage_%"] - reference[1], "false_alarms_per_hour": r["false_alarms_per_hour"]})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(DEST, "defog_precision.csv"), index=False)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("main", "grid", "precision"):
        sys.exit(__doc__)
    os.makedirs(DEST, exist_ok=True)
    {"main": main, "grid": grid, "precision": precision}[sys.argv[1]]()
