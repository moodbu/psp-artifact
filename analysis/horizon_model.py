"""Experiment E8: a two-parameter kinematic model of the safe horizon.

For a restart at the loss with position error dp and velocity error dv (estimate minus truth),
the open-loop error is modelled as

    e(t) = |dp + dv t| + a t^2 / 2,

where a is one drift acceleration per estimator, fitted on held-out overt flights (seeds 2100-2199)
and then frozen. The predicted horizon is the first t at which e(t) exceeds the corridor C. When dp
and dv point the same way this has the closed form

    H = ( sqrt(|dv|^2 + 2 a (C - |dp|)) - |dv| ) / a,     and H = 0 when |dp| >= C.

The model is scored on test flights it was not fitted on: overt, constant-rate spoofs of 3, 6 and 9 s,
the ramped-rate spoof, and the restarts corrected by the onset-aware offset correction.
Writes results/model.json and results/model_rows.json."""
import os, sys, json, pickle
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, defence, recover, paths

N = 250; DT = 0.1
T = np.arange(1, N + 1) * DT
CS = [2.0, 5.0, 10.0]


def first_exceed(e, C):
    b = np.where(e > C)[0]
    return (b[0] + 1) * DT if len(b) else N * DT


def predict(dp, dv, a, C):
    e = np.linalg.norm(dp[None, :] + dv[None, :] * T[:, None], axis=1) + 0.5 * a * T ** 2
    return first_exceed(e, C)


def flight(name):
    if not run_all.ok(name):
        return None
    F = run_all.F_of(name); kc = run_all.k_of(F, F["meta"]["t_cut"])
    return (F, kc) if kc + N < len(F["t10"]) else None


def records(names, thr, with_oac=False):
    out = []
    for nm in names:
        x = flight(nm)
        if x is None:
            continue
        F, kc = x
        gt_p, gt_v = F["gt_p"][kc], F["gt_v"][kc]
        gt = F["gt_p"][kc + 1:kc + 1 + N]
        r = dict(name=nm)
        dp = F["ekf_p"][kc] - gt_p; dv = F["ekf_v"][kc] - gt_v
        r["ekf2"] = dict(dp=dp.tolist(), dv=dv.tolist(),
                         err=np.linalg.norm(F["ekf_p"][kc + 1:kc + 1 + N] - gt, axis=1))
        r["dr"] = dict(dp=dp.tolist(), dv=dv.tolist(),
                       err=np.linalg.norm(recover.dead_reckon(F, kc, N) - gt, axis=1))
        if with_oac:
            s = defence.oac_start(F, kc, thr)
            if s["flagged"]:
                p0, v0 = s["p0"], s["v0"]
                e = np.linalg.norm(recover.dead_reckon(F, kc, N, p0=p0, v0=v0, ctx_k=s["ctx_k"]) - gt, axis=1)
                r["dr_oac"] = dict(dp=(p0 - gt_p).tolist(), dv=(v0 - gt_v).tolist(), err=e)
            else:
                r["dr_oac"] = dict(r["dr"])
        out.append(r)
    return out


def fit_a(recs, est, C=5.0):
    """a minimising the median absolute horizon error on the fitting flights (grid search)."""
    grid = np.linspace(0.005, 0.6, 600)
    act = np.array([first_exceed(r[est]["err"], C) for r in recs])
    best = None
    for a in grid:
        pr = np.array([predict(np.array(r[est]["dp"]), np.array(r[est]["dv"]), a, C) for r in recs])
        m = np.median(np.abs(pr - act))
        if best is None or m < best[0]:
            best = (m, a)
    return float(best[1])


def main():
    D = json.load(open(os.path.join(paths.OUT, "defence.json")))
    thr = D["oac_thr"]
    cal = records([f"attack_s{s}_tp0_acc0" for s in range(2100, 2200)], thr)
    A = {est: fit_a(cal, est) for est in ["ekf2", "dr"]}
    print("fitted a", A, "on", len(cal), "held-out overt flights", flush=True)
    conds = {"tp0": [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)],
             "tp3": [f"attack_s{s}_tp3_acc0" for s in range(2000, 2060)],
             "tp6": [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)],
             "tp9": [f"attack_s{s}_tp9_acc0" for s in range(2000, 2060)],
             "ramp6": [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]}
    rows = []
    for c, names in conds.items():
        for r in records(names, thr, with_oac=True):
            for est in ["ekf2", "dr", "dr_oac"]:
                aa = A["dr"] if est == "dr_oac" else A[est]
                dp, dv = np.array(r[est]["dp"]), np.array(r[est]["dv"])
                row = dict(cond=c, est=est, name=r["name"], dp=float(np.linalg.norm(dp)), dv=float(np.linalg.norm(dv)))
                for C in CS:
                    row[f"act@{C:g}"] = first_exceed(r[est]["err"], C)
                    row[f"pred@{C:g}"] = predict(dp, dv, aa, C)
                rows.append(row)
        print(c, flush=True)
    R = {"a": A, "n_cal": len(cal)}
    for est in ["ekf2", "dr", "dr_oac"]:
        for C in CS:
            sub = [x for x in rows if x["est"] == est]
            act = np.array([x[f"act@{C:g}"] for x in sub]); pr = np.array([x[f"pred@{C:g}"] for x in sub])
            rho = stats.spearmanr(pr, act).correlation
            R[f"{est}@{C:g}"] = dict(n=len(sub), spearman=float(rho), mae=float(np.median(np.abs(pr - act))),
                                     within1=float(np.mean(np.abs(pr - act) <= 1.0)))
            for c in conds:
                s2 = [x for x in sub if x["cond"] == c]
                R[f"{est}@{C:g}|{c}"] = dict(act=float(np.median([x[f"act@{C:g}"] for x in s2])),
                                            pred=float(np.median([x[f"pred@{C:g}"] for x in s2])),
                                            dp=float(np.median([x["dp"] for x in s2])),
                                            dv=float(np.median([x["dv"] for x in s2])))
    # all estimators and corridors pooled: how much of the variation across conditions do medians explain
    xs, ys = [], []
    for est in ["ekf2", "dr", "dr_oac"]:
        for C in CS:
            for c in conds:
                xs.append(R[f"{est}@{C:g}|{c}"]["pred"]); ys.append(R[f"{est}@{C:g}|{c}"]["act"])
    xs, ys = np.array(xs), np.array(ys)
    R["cells"] = len(xs)
    R["cells_r2"] = float(1 - np.sum((ys - xs) ** 2) / np.sum((ys - ys.mean()) ** 2))
    R["cells_mae"] = float(np.mean(np.abs(ys - xs)))
    json.dump(R, open(os.path.join(paths.OUT, "model.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(paths.OUT, "model_rows.json"), "w"))
    return R


if __name__ == "__main__":
    main()
