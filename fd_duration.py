"""Analysis B: episode duration and FoG type in FoG-STAR (post hoc, not pre-registered).

Coverage and its circular-shift chance by type within duration strata, and the gain of every
episode over its own chance. The strata are the tertiles of episode duration over all episodes.

Run from the repository root:  python fd_duration.py
Outputs: results/posthoc/duration_type_strata.csv and duration_type_episodes.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import fd_config as C
from fd_posthoc import DEST, decisions, episode_table, p_high

TYPES = {1: "shuffling", 2: "trembling", 3: "akinesia"}


def main():
    ev, meta, y4, on = decisions("FoG-STAR")
    first, _ = episode_table(ev, on); dur = np.array([e - s for _, s, e in ev.episodes]); cov = first < dur[:, None]
    sev = meta["severity"].to_numpy(); sub = meta["subject"].to_numpy(); kind, who = [], []
    for q, s, e in ev.episodes:
        i = ev.seqs[q][s:e]; v = sev[i]; v = v[v > 0]
        kind.append(TYPES[int(np.bincount(v).argmax())]); who.append(sub[i[0]])
    d = pd.DataFrame({"subject": who, "type": kind, "duration_s": dur * C.WIN / C.FS, "covered": cov[:, 0].astype(int), "chance_%": 100 * cov[:, 1:].mean(1)})
    d["gain_points"] = 100 * d["covered"] - d["chance_%"]
    a, b = np.floor(2 * np.quantile(d["duration_s"], [1 / 3, 2 / 3])) / 2; names = [f"up to {a:g} s", f"{a:g} to {b:g} s", f"over {b:g} s"]
    d["stratum"] = np.select([d["duration_s"] <= a, d["duration_s"] <= b], names[:2], names[2])
    d.to_csv(os.path.join(DEST, "duration_type_episodes.csv"), index=False)
    rows = []
    for st in ["all"] + names:
        for t in ["all"] + list(TYPES.values()):
            m = ((d["stratum"] == st) | (st == "all")) & ((d["type"] == t) | (t == "all"))
            if not m.any():
                continue
            v = 100 * cov[m.to_numpy()].mean(0); g = d[m]
            rows.append({"stratum": st, "type": t, "episodes": len(g), "patients": g["subject"].nunique(), "largest_patient_share_%": 100 * g["subject"].value_counts().iloc[0] / len(g),
                         "median_duration_s": g["duration_s"].median(), "coverage_%": v[0], "chance_%": v[1:].mean(), "gain_points": v[0] - v[1:].mean(), "p": p_high(v)})
    r = pd.DataFrame(rows); r.to_csv(os.path.join(DEST, "duration_type_strata.csv"), index=False)
    pd.set_option("display.width", 220); print(r.round(3).to_string(index=False))
    print("patients per type:", pd.crosstab(d["subject"], d["type"]).to_string())
    for t in ["all"] + list(TYPES.values()):
        g = d if t == "all" else d[d["type"] == t]
        print(t, "Spearman duration vs covered, vs gain:", *[f"{spearmanr(g['duration_s'], g[c])[0]:+.2f}" for c in ("covered", "gain_points")])


if __name__ == "__main__":
    main()
