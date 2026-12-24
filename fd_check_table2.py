"""Reproduction check of the event-level results (manuscript Table II). Not a new analysis.

Development datasets use the stored out-of-fold probabilities of the selected candidate.
External datasets are recomputed from the frozen model and compared with the logged windows.
Definitions come from fd_metrics.Evaluator with 2,000 circular shifts and seed 42.

Run from the repository root:  python fd_check_table2.py DATASET
Output: results/posthoc/table2_check_DATASET.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fd_config as C
import fd_common as U
import fd_data


def main(name):
    for n in (C.DEVELOPMENT if name in C.DEVELOPMENT else [name]):
        with open(os.path.join(C.PREP, f"features_{n}.pkl"), "rb") as f:
            if fd_data.pickle.load(f)["params"] != fd_data._params(n):
                raise RuntimeError(f"{n}: feature cache does not match the configuration")
    frozen = json.load(open(os.path.join(C.OUT, "frozen.json")))
    th = tuple(frozen["thetas"][C.CONTEXT_OF[name]])
    extra = {}
    if name in C.DEVELOPMENT:
        pool = U.Pool(C.DEVELOPMENT); s = pool.slices[name]
        p = np.load(os.path.join(C.OUT, "cv", f"{frozen['candidate']}_oof.npy"))[s]
        y = pool.y[s]; stored = frozen["cv"][name]
    else:
        from fd_external import reference_probabilities
        pool = U.Pool([name]); y = pool.y
        p, th_m = reference_probabilities(pool, U.prefix_for(name))
        assert tuple(th_m) == th
        w = pd.read_csv(os.path.join(C.OUT, f"external_{name}_windows.csv"))
        on_new = pool.evaluator(name).on(p, th).astype(int)
        extra = {"max_abs_dp_vs_logged": float(np.max(np.abs(p - w["p"].to_numpy()))),
                 "decisions_differing_from_logged": int(np.sum(on_new != w["cue_on"].to_numpy()))}
        stored = json.load(open(os.path.join(C.OUT, f"external_{name}_summary.json")))
    ev = pool.evaluator(name); on = ev.on(p, th)
    r = {**ev.evaluate(on), **ev.surrogate(on), "auc": float(roc_auc_score(y, p)),
         "patients": int(pool.metas[name]["subject"].nunique()), "windows": len(p)}
    keys = [k for k in r if k in stored]
    extra["max_abs_difference_from_stored"] = float(max(abs(r[k] - stored[k]) for k in keys))
    extra["keys_compared"] = len(keys)
    U.write_json({"dataset": name, **r, **extra}, os.path.join(C.OUT, "posthoc", f"table2_check_{name}.json"))
    print(json.dumps({"dataset": name, **r, **extra}, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
