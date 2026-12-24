"""Axis direction of the lower-back signals (post hoc, not pre-registered).

Two properties are measured per patient on recordings outside FoG:
1. mean acceleration in low-motion 2-s windows, which gives the direction of gravity;
2. phase of AP relative to the upward vertical signal at step frequency in regular walking,
   after each segment is aligned with gravity about the ML axis.
In normal walking the anterior acceleration leads the upward acceleration by about a
quarter of a step cycle (positive phase). A negative phase indicates that AP points backwards.

Run from the repository root:  python fd_axes.py DATASET
Output: results/posthoc/axes_DATASET.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import signal

import fd_config as C
from fd_data import stretches

SEG = 1000


def main(name):
    b = signal.butter(4, [0.5, 10], btype="bandpass", fs=C.FS, output="sos")
    rest, ph, up_dir = {}, {}, {}
    for subj, rec, seg, acc, lab in stretches(name):
        w = acc[:len(acc) // 200 * 200].reshape(-1, 200, 3); l = lab[:len(w) * 200].reshape(-1, 200)
        still = (w.std(1).max(1) < 0.03) & (l == 1).all(1)
        rest.setdefault(subj, []).append(w[still].mean(1))
        if len(acc) < SEG:
            continue
        x = signal.sosfiltfilt(b, acc, axis=0)
        for k in range(0, len(acc) - SEG + 1, SEG // 2):
            if (lab[k:k + SEG] != 1).any():
                continue
            m0 = acc[k:k + SEG].mean(0); t = np.arctan2(-m0[2], -m0[0])
            r = x[k:k + SEG].copy()
            r[:, 0] = np.cos(t) * x[k:k + SEG, 0] + np.sin(t) * x[k:k + SEG, 2]
            r[:, 2] = -np.sin(t) * x[k:k + SEG, 0] + np.cos(t) * x[k:k + SEG, 2]
            s = r * np.hanning(SEG)[:, None]
            if s[:, 0].std() < 0.05:
                continue
            X = np.fft.rfft(s, 4096, axis=0); f = np.fft.rfftfreq(4096, 1 / C.FS)
            P = np.abs(X[:, 0]) ** 2; m = (f > 1.2) & (f < 2.6); i = np.flatnonzero(m)[P[m].argmax()]
            near = np.abs(f - f[i]) < 0.15
            if P[near].sum() / P[(f > 0.5) & (f < 10)].sum() < 0.35:
                continue
            up, ap = -X[near, 0], X[near, 2]
            c = np.sum(ap * np.conj(up))
            coh = np.abs(c) / np.sqrt(np.sum(np.abs(ap) ** 2) * np.sum(np.abs(up) ** 2))
            if coh > 0.8:
                ph.setdefault(subj, []).append(c / np.abs(c)); up_dir.setdefault(subj, []).append(m0)
    rows = []
    for s in sorted(rest):
        r = np.concatenate(rest[s]); q = np.array(ph.get(s, []))
        g = np.median(r, 0) if len(r) >= 3 else [np.nan] * 3
        u = np.median(up_dir[s], 0) if len(q) >= 3 else [np.nan] * 3
        rows.append({"dataset": name, "subject": s, "still_windows": len(r), "V": g[0], "ML": g[1], "AP": g[2],
                     "walk_V": u[0], "walk_ML": u[1], "walk_AP": u[2],
                     "walking_segments": len(q), "phase_deg": np.degrees(np.angle(q.mean())) if len(q) >= 3 else np.nan,
                     "phase_consistency": np.abs(q.mean()) if len(q) >= 3 else np.nan})
    d = pd.DataFrame(rows); os.makedirs(os.path.join(C.OUT, "posthoc"), exist_ok=True)
    d.to_csv(os.path.join(C.OUT, "posthoc", f"axes_{name}.csv"), index=False)
    g = d.dropna(subset=["V"]); p = d.dropna(subset=["phase_deg"])
    print(f"{name}: still n={len(g)} median V {g.V.median():+.2f} ML {g.ML.median():+.2f} AP {g.AP.median():+.2f} "
          f"[AP IQR {g.AP.quantile(.25):+.2f} {g.AP.quantile(.75):+.2f}] share AP<0 {(g.AP < 0).mean():.2f} | "
          f"walking patients {len(p)}, phase>0 in {(p.phase_deg > 0).sum()}, median {p.phase_deg.median():+.0f} deg, "
          f"IQR {p.phase_deg.quantile(.25):+.0f} {p.phase_deg.quantile(.75):+.0f}, consistency {p.phase_consistency.median():.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
