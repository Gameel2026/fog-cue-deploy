"""Independent check of the AP direction in FoG-STAR (post hoc, not pre-registered).

The trunk leans forwards during sit-to-stand. With V pointing down and AP pointing forwards,
a forward lean moves the mean AP value in the negative direction.
Run from the repository root:  python fd_axes_sts.py
Output: results/posthoc/axes_sit_to_stand.csv
"""
import os
import numpy as np
import pandas as pd
import fd_config as C

d = pd.read_csv(C.FOGSTAR_CSV, usecols=["subjectID", "sessionID", "taskID", "timestamp", "activity", "back_acc_x", "back_acc_y", "back_acc_z"])
rows = []
for (s, ss, t), g in d.groupby(["subjectID", "sessionID", "taskID"]):
    g = g.sort_values("timestamp"); a = g["activity"].to_numpy(); ap = g["back_acc_z"].to_numpy()
    e = np.flatnonzero(np.diff(np.r_[0, (a == 4).astype(int), 0]))
    lp = pd.Series(ap).rolling(30, center=True, min_periods=10).mean().to_numpy()
    for i, j in zip(e[::2], e[1::2]):
        if i < 60 or j - i < 30 or (a[i - 60:i] != 2).any() or np.isnan(lp[i - 60:j]).any():
            continue
        base = np.median(lp[i - 60:i]); q = lp[i:j] - base
        rows.append({"subject": s, "task": t, "mean_change_g": q.mean(), "largest_change_g": q[np.abs(q).argmax()]})
r = pd.DataFrame(rows); r.to_csv(os.path.join(C.OUT, "posthoc", "axes_sit_to_stand.csv"), index=False)
p = r.groupby("subject")[["mean_change_g", "largest_change_g"]].median()
print(f"FoG-STAR sit-to-stand: {len(r)} transitions, {len(p)} patients; AP change negative in {(p.largest_change_g < 0).sum()} patients; "
      f"median largest change {p.largest_change_g.median():+.2f} g, mean change {p.mean_change_g.median():+.2f} g")
