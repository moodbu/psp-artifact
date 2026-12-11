"""Experiment E9: the onset-aware offset correction running inside PX4's EKF2 (closed loop).

Each test flight with the correction on (runs *_oac) is matched by seed to the flight with the same
attack and the correction off. Scored on EKF2's own estimate, which the vehicle flies on:
safe horizon (5 m), and whether the error left 5 m inside PX4's 5 s dead-reckoning window.
The threshold comes from 60 overt flights on held-out seeds 2100-2159 (results/oac_px4_cal.json).
Writes results/closedloop.json."""
import os, sys, re, json
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, paths

N = 250


def horizon(err, C=5.0):
    b = np.where(err > C)[0]
    return (b[0] + 1) * 0.1 if len(b) else N * 0.1


def boot(x, n=2000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x)
    m = [np.median(x[r.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def score(name):
    if not run_all.ok(name):
        return None
    F = run_all.F_of(name); kc = run_all.k_of(F, F["meta"]["t_cut"])
    if kc + N >= len(F["t10"]):
        return None
    e = np.linalg.norm(F["ekf_p"][kc + 1:kc + 1 + N] - F["gt_p"][kc + 1:kc + 1 + N], axis=1)
    out = dict(h=horizon(e), fail=bool(e[:50].max() > 5.0), err_loss=float(np.linalg.norm(F["ekf_p"][kc] - F["gt_p"][kc])),
               err_1s=float(e[9]), tpre=float(F["meta"].get("tpre", 0) or 0))
    log = os.path.join(paths.RUNS, name, "px4.log")
    if os.path.exists(log):
        m = re.search(r"OAC stat ([0-9.]+) onset_age ([-0-9.na]+) step ([-0-9.]+) ([-0-9.]+) applied (\d)", open(log).read())
        if m:
            out.update(stat=float(m.group(1)), age=float(m.group(2)) if m.group(2) != "nan" else None,
                       applied=bool(int(m.group(5))))
    return out


def calibrate():
    """Threshold = 95th percentile of the statistic EKF2 logged on the calibration flights (no correction applied)."""
    v = []
    for s in range(2100, 2160):
        name = f"attack_s{s}_tp0_acc0_oaccal"; log = os.path.join(paths.RUNS, name, "px4.log")
        if run_all.ok(name) and os.path.exists(log):
            m = re.search(r"OAC stat ([0-9.]+)", open(log).read())
            if m:
                v.append(float(m.group(1)))
    out = {"n": len(v), "thr": float(np.percentile(v, 95)), "stats": v}
    json.dump(out, open(os.path.join(paths.OUT, "oac_px4_cal.json"), "w"))
    return out


def main():
    cal = calibrate()
    R = {"thr": cal["thr"], "cal_n": cal["n"]}
    conds = {"tp0": "attack_s{s}_tp0_acc0", "tp3": "attack_s{s}_tp3_acc0", "tp6": "attack_s{s}_tp6_acc0",
             "tp9": "attack_s{s}_tp9_acc0", "ramp6": "attack_s{s}_tp6_acc0_ramp"}
    for c, pat in conds.items():
        rows = []
        for s in range(2000, 2060):
            b = score(pat.format(s=s)); o = score(pat.format(s=s) + "_oac")
            if b and o and "applied" in o:
                rows.append((b, o))
        if not rows:
            continue
        hb = np.array([b["h"] for b, _ in rows]); ho = np.array([o["h"] for _, o in rows])
        d = ho - hb
        tp = {"tp0": 0, "tp3": 3, "tp6": 6, "tp9": 9, "ramp6": 6}[c]
        ages = [o["age"] for _, o in rows if o["applied"] and o["age"] is not None]
        R[c] = dict(n=len(rows), fired=float(np.mean([o["applied"] for _, o in rows])),
                    onset_within1=(float(np.mean([abs(a - (tp + 0.3)) <= 1.0 for a in ages])) if (ages and tp > 0) else None),
                    base=dict(median=float(np.median(hb)), ci=boot(hb), fail=float(np.mean([b["fail"] for b, _ in rows]))),
                    oac=dict(median=float(np.median(ho)), ci=boot(ho), fail=float(np.mean([o["fail"] for _, o in rows]))),
                    diff=dict(median=float(np.median(d)), ci=boot(d), better=float((d > 0).mean()), worse=float((d < 0).mean()),
                              p=(float(stats.wilcoxon(ho, hb).pvalue) if np.any(d != 0) else 1.0)),
                    # the correction changes nothing unless it fires, so its cost and benefit sit in the fired flights;
                    # differences in the flights where it did not fire measure run-to-run variation (gusts, noise)
                    fired_n=int(sum(o["applied"] for _, o in rows)),
                    fired_base_fail=float(np.mean([b["fail"] for b, o in rows if o["applied"]])) if any(o["applied"] for _, o in rows) else None,
                    fired_oac_fail=float(np.mean([o["fail"] for b, o in rows if o["applied"]])) if any(o["applied"] for _, o in rows) else None,
                    fired_diff=(float(np.median([o["h"] - b["h"] for b, o in rows if o["applied"]])) if any(o["applied"] for _, o in rows) else None),
                    quiet_base_fail=float(np.mean([b["fail"] for b, o in rows if not o["applied"]])) if any(not o["applied"] for _, o in rows) else None,
                    quiet_oac_fail=float(np.mean([o["fail"] for b, o in rows if not o["applied"]])) if any(not o["applied"] for _, o in rows) else None,
                    err1_base=float(np.median([b["err_1s"] for b, _ in rows])),
                    err1_oac=float(np.median([o["err_1s"] for _, o in rows])))
        print(c, R[c]["n"], "fired", round(R[c]["fired"], 2), "EKF2", R[c]["base"]["median"], "->", R[c]["oac"]["median"],
              "fail", round(R[c]["base"]["fail"], 2), "->", round(R[c]["oac"]["fail"], 2), "diff", R[c]["diff"]["median"], R[c]["diff"]["ci"],
              "| fired n", R[c]["fired_n"], "fail", R[c]["fired_base_fail"], "->", R[c]["fired_oac_fail"], "dH", R[c]["fired_diff"],
              "| quiet fail", R[c]["quiet_base_fail"], "->", R[c]["quiet_oac_fail"], flush=True)
    json.dump(R, open(os.path.join(paths.OUT, "closedloop.json"), "w"), indent=1)
    return R


if __name__ == "__main__":
    main()
