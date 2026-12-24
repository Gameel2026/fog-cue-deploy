"""Analysis A: onset-to-cue timing (post hoc, not pre-registered).

Cue on at onset: the last decision before onset was on, as in the timely-activation metric.
Cue on within 2 s: the cue was on in at least one of the first four windows of the episode.
Delay: from onset to the end of the first cue-on window, for cues that started after onset
and before the end of the episode. "onset_window" and "alt_delay" count the window that contains
the onset as onset and measure the delay to the start of the first cue-on window. All measures are compared with the 2,000 circular shifts.

Run from the repository root:  python fd_timing.py DATASET
Output: results/posthoc/timing_DATASET.csv
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd

import fd_config as C
from fd_posthoc import DEST, decisions, episode_table, p_high, p_low

W = C.WIN / C.FS


def main(name):
    warnings.simplefilter("ignore")
    ev, meta, y4, on = decisions(name)
    first, before = episode_table(ev, on)
    dur = np.array([e - s for _, s, e in ev.episodes])[:, None]
    cov = first < dur
    det, _ = ev.surrogate(on, samples=True)
    if not np.allclose(100 * cov[:, 1:].mean(0), det) or not np.isclose(100 * cov[:, 0].mean(), ev.evaluate(on)["coverage_%"]):
        raise RuntimeError("shifts differ from Evaluator.surrogate")
    onset = before > 0; within = cov & (first < 4); long_ = dur[:, 0] >= 4
    late = np.where(cov & ~onset, (first + 1) * W, np.nan); prior = np.where(onset, before * W, np.nan)
    r = {"dataset": name, "episodes": len(dur), "episodes_2s_or_longer": int(long_.sum())}
    for k, x in {"onset": onset, "within2s_all": within, "within2s_long": within[long_], "started_in_episode": cov & ~onset, "onset_window": first == 0, "onset_long": onset[long_], "coverage": cov}.items():
        v = 100 * x.mean(0)
        r.update({f"{k}_%": v[0], f"{k}_chance_%": v[1:].mean(), f"{k}_p": p_high(v)})
    v = np.nanmedian(late, 0); q = np.nanpercentile(late[:, 0], [25, 75])
    r.update({"delay_n": int(np.isfinite(late[:, 0]).sum()), "delay_median_s": v[0], "delay_q1_s": q[0], "delay_q3_s": q[1],
              "delay_chance_n": np.isfinite(late[:, 1:]).sum(0).mean(), "delay_chance_median_s": np.nanmean(v[1:]),
              "delay_chance_2.5_s": np.nanpercentile(v[1:], 2.5), "delay_chance_97.5_s": np.nanpercentile(v[1:], 97.5),
              "delay_p_shorter": p_low(v[np.isfinite(v)])})
    alt = np.where(cov & (first > 0), first * W, np.nan)[:, 0]
    r.update({"alt_delay_n": int(np.isfinite(alt).sum()), "alt_delay_median_s": np.nanmedian(alt), "onset_p_lower": p_low(100 * onset.mean(0))})
    b = np.nanmedian(prior, 0); q = np.nanpercentile(prior[:, 0], [25, 75])
    r.update({"already_on_n": int(onset[:, 0].sum()), "already_on_median_s": b[0], "already_on_q1_s": q[0], "already_on_q3_s": q[1],
              "already_on_chance_median_s": np.nanmean(b[1:]), "already_on_4s_or_less_n": int(((before[:, 0] > 0) & (before[:, 0] <= C.PRE_W)).sum())})
    pd.DataFrame([r]).to_csv(os.path.join(DEST, f"timing_{name}.csv"), index=False)
    print(name, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()})


if __name__ == "__main__":
    main(sys.argv[1])
