"""Axis sign flips (post hoc, not pre-registered).

The mediolateral (ML) and anteroposterior (AP) signals are sign-inverted, separately and
together, before the reference chain. Inverting both is the same as wearing the device with
the screen facing the opposite way. The frozen model and thresholds are unchanged.

Run from the repository root:  python fd_flips.py DATASET
Output: results/posthoc/flips_DATASET.csv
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

FLIPS = {"none": (1, 1, 1), "ML": (1, -1, 1), "AP": (1, 1, -1), "ML and AP": (1, -1, -1)}


def chain(job):
    name, sign = job
    sos, zi = filter_design()
    model, mu, sd, theta, n_past = M.load(U.prefix_for(name))
    r = [run(model, mu, sd, theta, n_past, s[3] * np.array(sign, float), sos, zi) for s in stretches(name)]
    return np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r])


def main(name):
    pool = U.Pool([name]); ev = pool.evaluator(name); meta = pool.metas[name]
    with Workers(len(FLIPS)) as w:
        res = dict(zip(FLIPS, w.map(chain, [(name, s) for s in FLIPS.values()])))
    if any(len(r[0]) != len(meta) for r in res.values()):
        raise RuntimeError("window count mismatch")
    p0, on0 = res["none"]; rows = []
    for k, (p, on) in res.items():
        m = ev.evaluate(on)
        pa = [100 * float(np.mean(on[g.index] == on0[g.index])) for _, g in meta.groupby("subject")]
        rows.append({"dataset": name, "inverted": k, "decision_agreement_%": 100 * float(np.mean(on == on0)),
                     "min_patient_agreement_%": min(pa), "max_abs_dp": float(np.abs(p - p0).max()),
                     **{q: m[q] for q in ["coverage_%", "false_alarms_per_hour", "cue_on_%"]}})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(C.OUT, "posthoc", f"flips_{name}.csv"), index=False)
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
