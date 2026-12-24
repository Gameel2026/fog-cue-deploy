"""On-body walking test of Amendment 5.

Setup check (reads events.csv and the raw samples only, never the decisions):
    python fd_walk.py RUN_DIR --setup
Technical check after the walking run (also never reads the decisions):
    python fd_walk.py RUN_DIR --check
Walking run:
    python fd_walk.py RUN_DIR

Primary outcomes reuse fd_live.analyse, as in the L1 runs. Descriptive outcomes are the cue
activations, the cue-on time and the trunk orientation relative to DeFOG walking.
Minute 0 is the "start" event of the application.
Outputs: walk_setup.json, walk_check.json, or walk_summary.json and walk_by_segment.csv, in RUN_DIR.
"""
import os
import re
import sys
import json
import numpy as np
import pandas as pd

import fd_config as C
import fd_common as U
from fd_data import runs
from fd_live import analyse, to_model_frame

PROTOCOL = [(0, 2, "fitting and quiet standing"), (2, 8, "walking"), (8, 11, "walking with ordinary turns"),
            (11, 14, "walking with stops"), (14, 17, "sit-to-stand"), (17, 20, "walking"), (20, 22, "quiet standing")]
WALKING = [1, 2, 3, 5]
SETUP = {"stand": (0.5, 1.0), "walk": (1.0, 2.0), "bow": (2.0, 3.0)}
GAP_MS = 100.0


def load(run_dir):
    ev = pd.read_csv(os.path.join(run_dir, "events.csv"))
    start = ev[ev["event"].astype(str).str.startswith("start ")].iloc[0]
    path = os.path.join(run_dir, "raw.csv")
    raw = pd.read_csv(path if os.path.exists(path) else path + ".gz", dtype={"x": str, "y": str, "z": str})
    raw = raw.drop_duplicates("event_ns").sort_values("event_ns")
    sha = re.search(r"model_sha256=(\w+)", start["event"]).group(1)
    return ev, int(start["elapsed_ns"]), raw, sha


def sampling(raw):
    dt = np.diff(raw["event_ns"].to_numpy(np.int64)) / 1e6
    return {"samples": len(raw), "input_rate_hz": 1000.0 / float(np.mean(dt)), "interval_median_ms": float(np.median(dt)),
            "interval_sd_ms": float(np.std(dt)), "gaps_over_1p5x_median": int(np.sum(dt > 1.5 * np.median(dt))),
            f"gaps_over_{GAP_MS:g}ms": int(np.sum(dt > GAP_MS)), "largest_gap_ms": float(dt.max())}


def orientation(t_min, a, lo, hi, still_only):
    """median direction of gravity in the training frame over 2-s blocks between two times (minutes)"""
    m = (t_min >= lo) & (t_min < hi); t, x = t_min[m], a[m]
    if len(t) == 0:
        return None
    g = [x[b] for b in np.array_split(np.arange(len(x)), max(1, int((t[-1] - t[0]) * 30)))]
    v = np.array([b.mean(0) for b in g if len(b) > 1 and (not still_only or b.std(0).max() < 0.03)])
    if len(v) == 0:
        return None
    v = np.median(v, 0); return v / np.linalg.norm(v)


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v), -1, 1))))


def describe(u, ref=None):
    if u is None:
        return None
    d = {"V": float(u[0]), "ML": float(u[1]), "AP": float(u[2]), "angle_from_vertical_deg": angle(u, np.array([-1.0, 0, 0]))}
    if ref is not None:
        d["angle_from_DeFOG_walking_deg"] = angle(u, ref)
    return d


def reference():
    """median trunk orientation of DeFOG patients in regular walking (fd_axes.py) and its spread"""
    d = pd.read_csv(os.path.join(C.OUT, "posthoc", "axes_defog.csv")).dropna(subset=["walk_V"])
    v = d[["walk_V", "walk_ML", "walk_AP"]].to_numpy(); v = v / np.linalg.norm(v, axis=1, keepdims=True)
    m = np.median(v, 0); m = m / np.linalg.norm(m); a = [angle(m, x) for x in v]
    return m, {"patients": len(d), "angle_between_patients_median_deg": float(np.median(a)), "angle_between_patients_max_deg": float(np.max(a))}


def setup(run_dir):
    _, t0, raw, sha = load(run_dir)
    a = to_model_frame(raw); t = (raw["event_ns"].to_numpy(np.int64) - t0) / 6e10
    s = sampling(raw); stand = orientation(t, a, *SETUP["stand"], True)
    m = (t >= SETUP["bow"][0]) & (t < SETUP["bow"][1])
    ap = pd.Series(a[m, 2]).rolling(max(1, int(s["input_rate_hz"] / 2)), center=True).mean().dropna().to_numpy()
    bow = float(ap[np.abs(ap - stand[2]).argmax()] - stand[2]) if stand is not None and len(ap) else np.nan
    checks = {"upright (V at or below -0.90)": bool(stand is not None and stand[0] <= -0.90),
              "not tilted sideways (|ML| at most 0.17)": bool(stand is not None and abs(stand[1]) <= 0.17),
              "screen faces away from the body (AP falls by 0.2 or more in a forward bow)": bool(bow <= -0.2),
              "input rate at least 100 Hz": bool(s["input_rate_hz"] >= 100),
              f"no gap over {GAP_MS:g} ms": bool(s["largest_gap_ms"] <= GAP_MS)}
    out = {"model_is_frozen_model": sha == U.sha256(os.path.join(C.OUT, "edge", "model.bin")), "sampling": s,
           "quiet_standing": describe(stand), "largest_AP_change_in_bow_g": bow, "checks": checks, "setup_accepted": all(checks.values())}
    U.write_json(out, os.path.join(run_dir, "walk_setup.json"))
    print(json.dumps(out, indent=2, default=float))


def check(run_dir):
    ev, t0, raw, sha = load(run_dir)
    a = to_model_frame(raw); t = (raw["event_ns"].to_numpy(np.int64) - t0) / 6e10
    s0, s1 = [orientation(t, a, *PROTOCOL[k][:2], True) for k in (0, -1)]
    turn = angle(s0, s1) if s0 is not None and s1 is not None else None
    checks = {"application finished normally": bool(ev["event"].astype(str).str.startswith("finish Done").any()),
              "full length recorded": bool(t[-1] >= PROTOCOL[-1][1] - 0.1),
              "frozen model used": sha == U.sha256(os.path.join(C.OUT, "edge", "model.bin")),
              "phone did not move in the belt (20 deg or less)": None if turn is None else bool(turn <= 20)}
    out = {"minutes_recorded": float(t[-1]), "orientation_change_start_to_end_deg": turn, "checks": checks}
    U.write_json(out, os.path.join(run_dir, "walk_check.json"))
    print(json.dumps(out, indent=2, default=float))


def activations(on):
    return len(runs(on))


def walk(run_dir):
    ev, t0, raw, sha = load(run_dir)
    if sha != U.sha256(os.path.join(C.OUT, "edge", "model.bin")):
        raise SystemExit("the run did not use the frozen model")
    fid = analyse(run_dir, os.path.join(C.OUT, "model_fp32.npz")).iloc[0]
    d = pd.read_csv(os.path.join(run_dir, "decisions.csv"))
    on = d["cue_on"].to_numpy().astype(bool); tw = (d["last_sample_ns"].to_numpy(np.int64) - t0) / 6e10
    a = to_model_frame(raw); t = (raw["event_ns"].to_numpy(np.int64) - t0) / 6e10
    ref, spread = reference()
    first = np.zeros(len(on), bool); first[[s for s, _ in runs(on)]] = True
    rows = []
    for k, (lo, hi, label) in enumerate(PROTOCOL):
        m = (tw >= lo) & (tw < hi); h = m.sum() * C.WIN / C.FS / 3600
        u = describe(orientation(t, a, lo, hi, "standing" in label), ref)
        rows.append({"minutes": f"{lo}-{hi}", "activity": label, "decisions": int(m.sum()), "cue_activations": int(first[m].sum()),
                     "cue_on_%": 100 * float(on[m].mean()) if m.any() else np.nan, "hours": h, **(u or {})})
    seg = pd.DataFrame(rows); seg.to_csv(os.path.join(run_dir, "walk_by_segment.csv"), index=False)
    w = np.zeros(len(on), bool)
    for k in WALKING:
        w |= (tw >= PROTOCOL[k][0]) & (tw < PROTOCOL[k][1])
    part = lambda m, n: {"cue_activations": n, "hours": m.sum() * C.WIN / C.FS / 3600,
                         "cue_activations_per_hour": n / max(m.sum() * C.WIN / C.FS / 3600, 1e-9), "cue_on_%": 100 * float(on[m].mean()) if m.any() else np.nan}
    s0, s1 = [orientation(t, a, *PROTOCOL[k][:2], True) for k in (0, -1)]
    primary = {k: fid[k] for k in ["windows", "decision_agreement_%", "max_abs_dp", "within_100ms_%", "delay_median_ms", "delay_p99_ms", "delay_max_ms",
                                   "source_sample_match"]}
    out = {"primary": {**primary, **sampling(raw), "expected_decisions": int((PROTOCOL[-1][1] * 60 - 10) * C.FS / C.WIN)},
           "finished": bool(ev["event"].astype(str).str.startswith("finish Done").any()),
           "descriptive": {"whole_run": part(np.ones(len(on), bool), activations(on)), "walking_parts": part(w, int(first[w].sum())),
                           "standing_start": describe(s0, ref), "standing_end": describe(s1, ref),
                           "orientation_change_start_to_end_deg": angle(s0, s1) if s0 is not None and s1 is not None else None,
                           "DeFOG_reference": {"V": ref[0], "ML": ref[1], "AP": ref[2], **spread}}}
    nf = os.path.join(C.OUT, "posthoc", "no_fog_patients.csv")
    if os.path.exists(nf):
        q = pd.read_csv(nf); q = q[q["dataset"] == "defog"]
        out["DeFOG_patients_without_FoG"] = {"patients": len(q), "false_alarms_per_hour_each": sorted(q["false_alarms_per_hour"].round(1)),
                                             "cue_on_%_each": sorted(q["cue_on_%"].round(1))}
    U.write_json(out, os.path.join(run_dir, "walk_summary.json"))
    print(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))); print(seg.round(2).to_string(index=False))


if __name__ == "__main__":
    (setup if "--setup" in sys.argv else check if "--check" in sys.argv else walk)(sys.argv[1])
