"""Experiments E5 (onset-aware offset correction), E6 (corridor threshold sensitivity) and
E7 (second spoof profile, rate ramped from zero, same 3 m offset at the loss as the 6 s
constant-rate spoof). Writes results/defence.json."""
import os, sys, json, time, pickle
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, defence

N = 250
TH = [2.0, 5.0, 10.0]
METHODS = ["ekf2", "dr", "phy", "dr_oac", "phy_oac"]


def horizon(err, thr):
    b = np.where(err > thr)[0]
    return (b[0] + 1) * 0.1 if len(b) else N * 0.1


def boot(x, n=2000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x)
    m = [np.median(x[r.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b); d = a - b
    p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return dict(median_diff=float(np.median(d)), ci=boot(d), p=p,
                better=float((d > 0).mean()), worse=float((d < 0).mean()), n=int(len(d)))


def flight(name):
    if not run_all.ok(name):
        return None
    F = run_all.F_of(name)
    kc = run_all.k_of(F, F["meta"]["t_cut"])
    if kc + N >= len(F["t10"]):
        return None
    return F, kc


def main(ramp_required=True):
    t0 = time.time()
    models = pickle.load(open(f"{run_all.OUT}/models.pkl", "rb"))
    R = {}

    # ---- threshold for OAC: 95th percentile of the step statistic at the loss on held-out overt seeds
    cal = []
    for s in range(2100, 2200):
        x = flight(f"attack_s{s}_tp0_acc0")
        if x:
            cal.append(defence.step_fit(x[0], x[1])[0])
    thr = float(np.percentile(cal, 95)); R["oac_thr"] = thr; R["oac_cal_n"] = len(cal)
    print("OAC threshold", round(thr, 3), "from", len(cal), "held-out overt flights", flush=True)

    conds = {"tp0": [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)],
             "tp3": [f"attack_s{s}_tp3_acc0" for s in range(2000, 2060)],
             "tp6": [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)],
             "tp9": [f"attack_s{s}_tp9_acc0" for s in range(2000, 2060)],
             "ramp6": [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]}
    H = {}
    for c, names in conds.items():
        rows = []
        for nm in names:
            x = flight(nm)
            if x is None:
                continue
            F, kc = x
            o = defence.run(F, kc, models, N, thr)
            t_sp = F["meta"].get("t_spoof")
            k_true = run_all.k_of(F, t_sp) if t_sp is not None else None
            row = dict(seed=F["meta"]["seed"], flagged=o["flagged"],
                       onset_err=(None if (o["onset"] is None or k_true is None) else abs(o["onset"] - k_true) * 0.1),
                       err_at_loss=float(np.linalg.norm(F["ekf_p"][kc] - F["gt_p"][kc])))
            for m in METHODS:
                for th in TH:
                    row[f"{m}@{th:g}"] = horizon(o[m], th)
            rows.append(row)
        H[c] = rows
        print(c, len(rows), round(time.time() - t0), flush=True)
    if ramp_required and len(H["ramp6"]) < 90:
        raise SystemExit(f"ABORT: only {len(H['ramp6'])} ramp flights")

    for c, rows in H.items():
        if not rows:
            continue
        S = {"n": len(rows), "flagged": float(np.mean([r["flagged"] for r in rows]))}
        oe = [r["onset_err"] for r in rows if r["onset_err"] is not None]
        S["onset_within_1s_of_flagged"] = float(np.mean(np.array(oe) <= 1.0)) if oe else None
        S["err_at_loss"] = float(np.median([r["err_at_loss"] for r in rows]))
        for m in METHODS:
            for th in TH:
                v = [r[f"{m}@{th:g}"] for r in rows]
                S[f"{m}@{th:g}"] = dict(median=float(np.median(v)), ci=boot(v))
            v5 = np.array([r[f"{m}@5"] for r in rows])
            S[f"{m}_usable5"] = float((v5 > 5.05).mean())
        for base in ["dr", "phy"]:
            S[f"{base}_oac_vs_base"] = paired([r[f"{base}_oac@5"] for r in rows], [r[f"{base}@5"] for r in rows])
        R[c] = S

    # ---- E6: seed-matched loss from a 6 s constant-rate spoof at each corridor threshold
    by = {c: {r["seed"]: r for r in H[c]} for c in H}
    common = sorted(set(by["tp0"]) & set(by["tp6"]))
    R["e6_n"] = len(common)
    for m in ["ekf2", "dr", "phy"]:
        for th in TH:
            d = [by["tp0"][s][f"{m}@{th:g}"] - by["tp6"][s][f"{m}@{th:g}"] for s in common]
            R[f"e6_{m}@{th:g}"] = dict(median_loss=float(np.median(d)), ci=boot(d),
                                       base=float(np.median([by["tp0"][s][f"{m}@{th:g}"] for s in common])),
                                       spoofed=float(np.median([by["tp6"][s][f"{m}@{th:g}"] for s in common])))
    # ---- E7: ramp vs constant-rate, seed-matched, at 5 m
    commonr = sorted(set(by["tp6"]) & set(by["ramp6"]))
    R["e7_n"] = len(commonr)
    for m in ["ekf2", "dr", "phy", "dr_oac"]:
        a = [by["ramp6"][s][f"{m}@5"] for s in commonr]; b = [by["tp6"][s][f"{m}@5"] for s in commonr]
        R[f"e7_{m}"] = paired(a, b) if commonr else None
    json.dump(R, open(f"{run_all.OUT}/defence.json", "w"), indent=1)
    json.dump(H, open(f"{run_all.OUT}/defence_rows.json", "w"))
    print("done", round(time.time() - t0), flush=True)
    return R


if __name__ == "__main__":
    main()
