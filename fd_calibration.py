"""Analysis D, part 2: orientation calibration from gravity (post hoc, not pre-registered).

The fd_tilt.py rotations are applied to the external signals. For every recording, gravity is
estimated from its quietest 2-s block, and the smallest rotation that moves this estimate onto a
target direction is applied before the reference chain. Two targets are used:
  own       gravity of the same block before the rotation (upper bound: original placement known);
  vertical  V = -1, which needs no earlier recording.
The frozen model and thresholds are unchanged.

Run from the repository root:  python fd_calibration.py DATASET
Output: results/posthoc/calibration_DATASET.csv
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
from fd_faults import windows, causal
from fd_core import features_batch
from fd_tilt import rotate, AXES
from fd_posthoc import DEST

ANGLES = [5, 10, 20]
BLOCK = 200


def align(g, target):
    """smallest rotation matrix that turns g onto target"""
    a, b = g / np.linalg.norm(g), target / np.linalg.norm(target)
    v = np.cross(a, b); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + a @ b)


def quiet_blocks(st):
    """per recording: stretch and block with the lowest total variance and a plausible magnitude"""
    best = {}
    for i, (subj, rec, seg, acc, _) in enumerate(st):
        w = acc[:len(acc) // BLOCK * BLOCK].reshape(-1, BLOCK, 3)
        if len(w) == 0:
            continue
        v = w.var(1).sum(1); v[np.abs(np.linalg.norm(w.mean(1), axis=1) - 1) > 0.15] = np.inf; k = int(v.argmin())
        if np.isfinite(v[k]) and v[k] < best.get((subj, rec), (np.inf,))[0]:
            best[(subj, rec)] = (v[k], i, k)
    return best


def features(job):
    """standardised features of all stretches for one rotation and correction"""
    name, axis, deg, target = job
    st = list(stretches(name)); best = quiet_blocks(st); sos, zi = filter_design(); out = []
    turn = lambda x: x if deg == 0 else rotate(x, AXES[axis], deg)
    for subj, rec, seg, acc, _ in st:
        x = turn(acc)
        if target != "none" and (subj, rec) in best:
            _, i, k = best[(subj, rec)]; b = st[i][3][k * BLOCK:(k + 1) * BLOCK]
            x = x @ align(turn(b).mean(0), b.mean(0) if target == "own" else np.array([-1.0, 0, 0])).T
        out.append(features_batch(windows(causal(x, sos, zi), C.WIN), C.FS, C.NFFT, C.MODE_RES, np.float64))
    return np.vstack(out)


def main(name):
    jobs = [("none", 0, "none"), ("none", 0, "vertical")] + [(a, d, t) for a in AXES for d in ANGLES for t in ("none", "own", "vertical")]
    pool = U.Pool([name]); ev = pool.evaluator(name); rows, ons = [], []
    model, mu, sd, theta, n_past = M.load(U.prefix_for(name)); P = pool.P(n_past)
    with Workers(4 if name == "Daphnet" else 1) as w:
        for F in w.imap(features, [(name,) + j for j in jobs]):
            ons.append(ev.on(M.prob(model, M.standardised(F, mu, sd), P, np.arange(len(F))), theta))
    for (a, d, t), on in zip(jobs, ons):
        m = ev.evaluate(on)
        rows.append({"dataset": name, "axis": a, "degrees": d, "correction": t, "decision_agreement_%": 100 * float(np.mean(on == ons[0])),
                     "agreement_with_vertical_reference_%": 100 * float(np.mean(on == ons[1])), "coverage_%": m["coverage_%"], "false_alarms_per_hour": m["false_alarms_per_hour"]})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(DEST, f"calibration_{name}.csv"), index=False)
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
