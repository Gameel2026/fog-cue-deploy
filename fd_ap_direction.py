"""Analysis D, part 1: AP direction of each dataset and the effect of matching it to DeFOG
(post hoc, not pre-registered).

The direction of a patient is taken from the walking phase in fd_axes.py (at least 3 segments and
a consistency of at least 0.9). AP is then sign-inverted where it points backwards: in the whole
dataset when all or most patients are backwards, or only in the backward patients when the dataset
is mixed. The frozen final model is used, so tDCS-FoG and DeFOG results are in-sample.

Run from the repository root, after fd_axes.py:  python fd_ap_direction.py DATASET
Output: results/posthoc/ap_direction_DATASET.csv
"""
import os
import sys
from multiprocessing import Pool as Workers
import numpy as np
import pandas as pd

import fd_config as C
import fd_common as U
import fd_model as M
from fd_data import stretches, filter_design
from fd_tilt import run
from fd_posthoc import DEST


def directions(name):
    d = pd.read_csv(os.path.join(DEST, f"axes_{name}.csv"), dtype={"subject": str})
    ok = d["phase_deg"].notna() & (d["phase_consistency"] >= 0.9)
    return set(d.loc[ok & (d["phase_deg"] > 0), "subject"]), set(d.loc[ok & (d["phase_deg"] < 0), "subject"]), len(d)


def chain(job):
    name, flipped = job
    sos, zi = filter_design(); model, mu, sd, theta, n_past = M.load(U.prefix_for(name))
    r = [run(model, mu, sd, theta, n_past, s[3] * np.array([1, 1, -1.0 if str(s[0]) in flipped else 1.0]), sos, zi)[1] for s in stretches(name)]
    return np.concatenate(r)


def main(name):
    fwd, bwd, n = directions(name); pool = U.Pool([name]); ev = pool.evaluator(name); meta = pool.metas[name]
    everyone = set(meta["subject"].astype(str)); share = len(bwd) / max(len(fwd) + len(bwd), 1)
    direction = "backwards" if share >= 0.8 else "forwards" if share <= 0.2 else "mixed"
    flip = {"backwards": everyone, "forwards": set(), "mixed": bwd}[direction]
    jobs = [set(), flip] if flip else [set()]
    with Workers(len(jobs)) as w:
        ons = w.map(chain, [(name, f) for f in jobs])
    rows = []
    for k, on in zip(["as recorded", "AP matched to DeFOG"], ons):
        m = {**ev.evaluate(on), **ev.surrogate(on)}
        rows.append({"dataset": name, "patients": n, "patients_forwards": len(fwd), "patients_backwards": len(bwd), "undetermined": n - len(fwd) - len(bwd),
                     "estimated_direction": direction, "model_data": "in-sample" if name in C.DEVELOPMENT else "external", "condition": k,
                     "patients_inverted": 0 if k == "as recorded" else len(flip), "decision_agreement_%": 100 * float(np.mean(on == ons[0])),
                     **{q: m[q] for q in ["coverage_%", "coverage_surrogate", "p_coverage", "false_alarms_per_hour", "cue_on_%"]}})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(DEST, f"ap_direction_{name}.csv"), index=False)
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
