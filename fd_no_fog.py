"""Analysis C: patients without any FoG episode (post hoc, not pre-registered).

Run from the repository root:  python fd_no_fog.py
Outputs: results/posthoc/no_fog_patients.csv, no_fog_summary.csv and no_fog_defog_by_activity.csv
"""
import os
import numpy as np
import pandas as pd

import fd_config as C
from fd_data import recordings, runs
from fd_metrics import Evaluator
from fd_posthoc import DEST, ALL, decisions


def activity(meta):
    """DeFOG task of each window, from the task table of the source dataset"""
    t = pd.read_csv(os.path.join(C.KAGGLE_ROOT, "tasks.csv")); start = {}
    for subj, rec, acc, lab, _ in recordings("defog"):
        seg = 0
        for a, b in runs(lab != 0):
            if b - a >= 3 * C.WIN:
                start[(rec, seg)] = a; seg += 1
    out = np.full(len(meta), "", object); by = {k: g for k, g in t.groupby("Id")}
    for (rec, seg), g in meta.groupby(["recording", "seg"]):
        _, rid, part = rec.split("/")
        if part != "0" or rid not in by:
            continue
        mid = (start[(rec, seg)] + (g["pos"].to_numpy() + 0.5) * C.WIN) / C.FS
        for _, r in by[rid].iterrows():
            out[g.index[(mid >= r["Begin"]) & (mid < r["End"])]] = r["Task"]
    return out


def main():
    rows, summ, act = [], [], None
    for name in ALL:
        ev, meta, y4, on = decisions(name)
        for s, g in meta.groupby("subject", sort=True):
            i = g.index.to_numpy(); r = Evaluator(meta.loc[i].reset_index(drop=True), y4[i]).evaluate(on[i])
            rows.append({"dataset": name, "subject": str(s), **{k: r[k] for k in ["episodes", "hours", "false_alarms_per_hour", "cue_on_%"]},
                         "false_alarms": int(round(r["false_alarms_per_hour"] * r["hours"]))})
        if name == "defog":
            d = meta.copy(); d["on"] = on; d["task"] = activity(meta); d["start"] = False
            for idx in ev.seqs:
                d.loc[[idx[a] for a, _ in runs(on[idx])], "start"] = True
            free = [str(x["subject"]) for x in rows if x["dataset"] == name and x["episodes"] == 0]
            d = d[d["subject"].astype(str).isin(free)]
            act = d.groupby("task").agg(patients=("subject", "nunique"), windows=("on", "size"), activations=("start", "sum"), cue_on=("on", "mean")).reset_index()
            act["hours"] = act["windows"] * C.WIN / C.FS / 3600; act["activations_per_hour"] = act["activations"] / act["hours"]; act["cue_on"] *= 100
            act.sort_values("hours", ascending=False).to_csv(os.path.join(DEST, "no_fog_defog_by_activity.csv"), index=False)
    d = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(C.OUT, "patient_level.csv"), dtype={"subject": str}).sort_values(["dataset", "subject"])
    if not np.allclose(old["false_alarms_per_hour"], d.sort_values(["dataset", "subject"])["false_alarms_per_hour"]):
        raise RuntimeError("differs from patient_level.csv")
    nf = d[d["episodes"] == 0]; nf.to_csv(os.path.join(DEST, "no_fog_patients.csv"), index=False)
    for grp, x in [("without FoG", nf), ("with FoG", d[d["episodes"] > 0])]:
        for n, g in list(x.groupby("dataset", sort=False)) + [("all", x)]:
            f = g["false_alarms_per_hour"]
            summ.append({"group": grp, "dataset": n, "patients": len(g), "hours": g["hours"].sum(), "false_alarms": g["false_alarms"].sum(),
                         "false_alarms_per_hour": g["false_alarms"].sum() / g["hours"].sum(), "cue_on_%": np.average(g["cue_on_%"], weights=g["hours"]),
                         "patients_with_no_false_alarm": int((g["false_alarms"] == 0).sum()), "per_patient_median": f.median(), "per_patient_q1": f.quantile(.25),
                         "per_patient_q3": f.quantile(.75), "per_patient_max": f.max(), "minutes_per_patient_median": 60 * g["hours"].median()})
    s = pd.DataFrame(summ); s.to_csv(os.path.join(DEST, "no_fog_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(s.round(2).to_string(index=False)); print(act.sort_values("hours", ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
