"""Shared helpers of the post hoc analyses: frozen decisions and circular shifts per episode."""
import os
import json
import numpy as np
import pandas as pd

import fd_config as C
import fd_common as U

DEST = os.path.join(C.OUT, "posthoc")
ALL = C.DEVELOPMENT + C.EXTERNAL


def decisions(name):
    """evaluator, meta, y4 and the decisions behind Table II"""
    frozen = json.load(open(os.path.join(C.OUT, "frozen.json")))
    if name in C.DEVELOPMENT:
        pool = U.Pool(C.DEVELOPMENT); s = pool.slices[name]
        p = np.load(os.path.join(C.OUT, "cv", f"{frozen['candidate']}_oof.npy"))[s]
        ev = pool.evaluator(name)
        return ev, pool.metas[name], pool.y4[s], ev.on(p, tuple(frozen["thetas"][C.CONTEXT_OF[name]]))
    pool = U.Pool([name]); w = pd.read_csv(os.path.join(C.OUT, f"external_{name}_windows.csv"))
    if len(w) != len(pool.metas[name]):
        raise RuntimeError(f"{name}: window count mismatch")
    return pool.evaluator(name), pool.metas[name], pool.y4, w["cue_on"].to_numpy().astype(bool)


def episode_table(ev, on, n_shifts=None):
    """For every episode: windows from onset to the first cue-on window, and windows the cue had been on
    before onset. Column 0 is the observed sequence, the others are the shifts of Evaluator.surrogate
    (same generator, seed and order)."""
    n_shifts = C.N_SHIFTS if n_shifts is None else n_shifts
    rng = np.random.default_rng(C.SEED); by_q = {}
    for i, (q, s, e) in enumerate(ev.episodes):
        by_q.setdefault(q, []).append((i, s, e))
    first = np.full((len(ev.episodes), n_shifts + 1), 10 ** 6, np.int64); before = np.zeros_like(first)
    for q, idx in enumerate(ev.seqs):
        n = len(idx); k = np.zeros(n_shifts + 1, np.int64)
        if n >= 2:
            k[1:] = rng.integers(1, n, size=n_shifts)
        if q not in by_q:
            continue
        o = np.concatenate([on[idx]] * 2); nxt = np.full(2 * n + 1, 10 ** 6, np.int64); run = np.zeros(2 * n + 1, np.int64)
        for t in range(2 * n - 1, -1, -1):
            nxt[t] = 0 if o[t] else nxt[t + 1] + 1
        for t in range(1, 2 * n + 1):
            run[t] = run[t - 1] + 1 if o[t - 1] else 0
        for i, s, e in by_q[q]:
            a = (s - k) % n
            first[i] = nxt[a]; before[i] = np.minimum(run[a + n], s)
    return first, before


def p_high(x):
    """one-sided p that the observed value (column 0) is as high as the shifted values"""
    return float((1 + np.sum(x[1:] >= x[0])) / len(x))


def p_low(x):
    return float((1 + np.sum(x[1:] <= x[0])) / len(x))
