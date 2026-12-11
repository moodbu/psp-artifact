# Evaluates the profile-agnostic (ramp-aware) correction. Threshold calibrated on held-out
# overt flights for a 5% false-alarm budget, then scored on the ramped spoof (the case the
# published step correction misses), the constant-rate spoof (must not regress), and overt
# flights (false alarms). Recovery horizon only. Writes results/defence_ramp.json.
import os, sys, json, time, pickle
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, defence, defence_ramp

N = 250
THR_M = 5.0


def horizon(err, thr=THR_M):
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
    F = run_all.F_of(name); kc = run_all.k_of(F, F["meta"]["t_cut"])
    if kc + N >= len(F["t10"]):
        return None
    return F, kc


def main():
    t0 = time.time()
    models = pickle.load(open(f"{run_all.OUT}/models.pkl", "rb"))
    R = {}

    # ---- ramp-detector threshold: 95th percentile of the ramp statistic at the loss on
    #      held-out overt (clean-GNSS) flights -> ~5% false alarms, matched to the step OAC.
    cal = []
    for s in range(2100, 2200):
        x = flight(f"attack_s{s}_tp0_acc0")
        if x:
            cal.append(defence_ramp.ramp_fit(x[0], x[1])[0])
    thr = float(np.percentile(cal, 95))
    R["ramp_thr"] = thr; R["ramp_cal_n"] = len(cal)
    # the published step threshold, for the combined detector below
    stepcal = [defence.step_fit(flight(f"attack_s{s}_tp0_acc0")[0], flight(f"attack_s{s}_tp0_acc0")[1])[0]
               for s in range(2100, 2200) if flight(f"attack_s{s}_tp0_acc0")]
    step_thr = float(np.percentile(stepcal, 95))
    R["step_thr"] = step_thr
    print("ramp thr", round(thr, 3), "step thr", round(step_thr, 3), "cal n", len(cal), flush=True)

    conds = {"tp0": [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)],
             "tp6": [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)],
             "ramp6": [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]}
    H = {}
    for c, names in conds.items():
        rows = []
        for nm in names:
            x = flight(nm)
            if x is None:
                continue
            F, kc = x
            o = defence_ramp.run(F, kc, models, N, thr)      # ramp-aware correction
            os_ = defence.run(F, kc, models, N, step_thr)    # published step correction
            t_sp = F["meta"].get("t_spoof")
            k_true = run_all.k_of(F, t_sp) if t_sp is not None else None
            # combined detector fires when either the step or the ramp statistic exceeds its
            # own held-out-overt threshold; the ramp correction is applied when it fires.
            combined_flag = o["flagged"] or os_["flagged"]
            row = dict(seed=F["meta"]["seed"], flagged_ramp=o["flagged"], flagged_step=os_["flagged"],
                       flagged_combined=combined_flag,
                       onset_err=(None if (o["onset"] is None or k_true is None) else abs(o["onset"] - k_true) * 0.1),
                       err_at_loss=float(np.linalg.norm(F["ekf_p"][kc] - F["gt_p"][kc])))
            for m in ["ekf2", "dr", "phy", "dr_roac", "phy_roac"]:
                row[m] = horizon(o[m])
            # step-OAC columns for the same flights (published defence)
            row["dr_oac"] = horizon(os_["dr_oac"]); row["phy_oac"] = horizon(os_["phy_oac"])
            # combined: use ramp correction if the combined detector fired, else baseline
            row["dr_comb"] = row["dr_roac"] if combined_flag else row["dr"]
            row["phy_comb"] = row["phy_roac"] if combined_flag else row["phy"]
            rows.append(row)
        H[c] = rows
        print(c, len(rows), round(time.time() - t0), "s", flush=True)

    for c, rows in H.items():
        S = {"n": len(rows),
             "flagged_ramp": float(np.mean([r["flagged_ramp"] for r in rows])),
             "flagged_step": float(np.mean([r["flagged_step"] for r in rows])),
             "flagged_combined": float(np.mean([r["flagged_combined"] for r in rows])),
             "err_at_loss": float(np.median([r["err_at_loss"] for r in rows]))}
        oe = [r["onset_err"] for r in rows if r["onset_err"] is not None]
        S["onset_within_1s"] = float(np.mean(np.array(oe) <= 1.0)) if oe else None
        for m in ["ekf2", "dr", "phy", "dr_oac", "phy_oac", "dr_roac", "phy_roac", "dr_comb", "phy_comb"]:
            v = np.array([r[m] for r in rows])
            S[m] = dict(median=float(np.median(v)), ci=boot(v), usable5=float((v > 5.05).mean()))
        # paired gains at 5 m vs the uncorrected baseline
        S["dr_roac_vs_dr"] = paired([r["dr_roac"] for r in rows], [r["dr"] for r in rows])
        S["dr_roac_vs_dr_oac"] = paired([r["dr_roac"] for r in rows], [r["dr_oac"] for r in rows])
        R[c] = S

    json.dump(R, open(f"{run_all.OUT}/defence_ramp.json", "w"), indent=1)
    print("WROTE results/defence_ramp.json", round(time.time() - t0), "s", flush=True)
    # compact console summary
    for c in ["ramp6", "tp6", "tp0"]:
        S = R[c]
        print(f"\n[{c}] n={S['n']} flag_step={S['flagged_step']:.2f} flag_ramp={S['flagged_ramp']:.2f} "
              f"flag_comb={S['flagged_combined']:.2f} err_at_loss={S['err_at_loss']:.2f}")
        for m in ["dr", "dr_oac", "dr_roac", "dr_comb", "phy", "phy_oac", "phy_roac", "phy_comb"]:
            print(f"   {m:9s} @5 median={S[m]['median']:.2f} usable5={S[m]['usable5']:.2f}")


if __name__ == "__main__":
    main()
