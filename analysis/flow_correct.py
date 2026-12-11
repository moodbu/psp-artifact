"""Closing the loop on the optical-flow cross-check (Section 5.6): feed its offset estimate into
the in-place correction of Section 5.5 and score dead reckoning restarted at the loss.

When the flow detector has fired before the loss, the defender
  * takes the velocity offset as the mean GNSS-minus-flow residual over the detector's own window
    ending at the loss,
  * takes the position offset as the residual integrated from the start of the detector's last
    sustained run (minus its averaging window) to the loss,
  * subtracts both from EKF2's state at the loss, and takes the inertial bias from a context
    window that ends before that start.
No step at onset is assumed, so the same rule applies to constant-rate and ramped-rate spoofs.
All settings are the detector's own (window, persistence) and its threshold, calibrated on
held-out overt flights in flow_defence.py; nothing is tuned on the test flights.
Flow is simulated from ground truth with the stated error model. Writes results/flow_correct.json.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, recover, flow_defence as FD
from run_defence import horizon, boot, paired, flight, N

DT, WIN, PERSIST = FD.DT, FD.WIN, FD.PERSIST
SIGMA = 0.20


def residual(F, i):
    rng = np.random.default_rng(10 + i)           # same per-flight noise stream as flow_defence.py
    return np.nan_to_num(F["gps_v"]) - FD.flow_velocity(F, SIGMA, rng)


def stat(r):
    n = r.shape[0]; c = np.cumsum(np.vstack([[0, 0], r]), axis=0); s = np.full(n, np.nan)
    s[WIN:n] = np.hypot((c[WIN:n, 0] - c[:n - WIN, 0]) / WIN, (c[WIN:n, 1] - c[:n - WIN, 1]) / WIN)
    return s


def last_run_start(s, lo, kc, thr):
    """Start index of the last run of >= PERSIST consecutive exceedances in [lo, kc), or None."""
    best, run = None, 0
    for k in range(lo, kc):
        if np.isfinite(s[k]) and s[k] > thr:
            run += 1
            if run >= PERSIST:
                best = k - run + 1
        else:
            run = 0
    return best


def flow_start(F, kc, i, thr):
    r = residual(F, i); s = stat(r)
    lo = max(int(kc - FD.SEARCH / DT), WIN + 1)
    ks = last_run_start(s, lo, kc, thr)
    if ks is None:
        return dict(flagged=False, p0=None, v0=None, ctx_k=None)
    k_on = max(ks - WIN, recover.W + 20)
    dv = r[kc - WIN:kc].mean(0)                    # velocity offset at the loss
    dp = r[k_on:kc].sum(0) * DT                    # position offset accumulated since the estimated start
    return dict(flagged=True, p0=F["ekf_p"][kc] - dp, v0=F["ekf_v"][kc] - dv, ctx_k=k_on - 2,
                dp_err=float(np.linalg.norm((F["ekf_p"][kc] - dp) - F["gt_p"][kc])),
                dv_err=float(np.linalg.norm((F["ekf_v"][kc] - dv) - F["gt_v"][kc])))


def main():
    t0 = time.time()
    thr = json.load(open(f"{run_all.OUT}/flow_defence.json"))["noise_sweep"][f"{SIGMA:.2f}"]["threshold"]
    conds = {"tp0": [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)],
             "tp3": [f"attack_s{s}_tp3_acc0" for s in range(2000, 2060)],
             "tp6": [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)],
             "tp9": [f"attack_s{s}_tp9_acc0" for s in range(2000, 2060)],
             "ramp6": [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]}
    R = {"sigma": SIGMA, "threshold": thr, "win_s": WIN * DT, "persist_s": PERSIST * DT}
    for c, names in conds.items():
        rows = []
        for i, nm in enumerate(names):
            x = flight(nm)
            if x is None:
                continue
            F, kc = x
            gt = F["gt_p"][kc + 1:kc + 1 + N]
            s = flow_start(F, kc, i, thr)
            base = horizon(np.linalg.norm(recover.dead_reckon(F, kc, N) - gt, axis=1), 5.0)
            corr = horizon(np.linalg.norm(recover.dead_reckon(F, kc, N, p0=s["p0"], v0=s["v0"], ctx_k=s["ctx_k"]) - gt, axis=1), 5.0)
            rows.append(dict(flagged=s["flagged"], base=base, corr=corr,
                             dp0=float(np.linalg.norm(F["ekf_p"][kc] - F["gt_p"][kc])),
                             dp_err=s.get("dp_err"), dv_err=s.get("dv_err")))
        b = np.array([r["base"] for r in rows]); k = np.array([r["corr"] for r in rows])
        fl = [r for r in rows if r["flagged"]]
        R[c] = dict(n=len(rows), flagged=float(np.mean([r["flagged"] for r in rows])),
                    base=dict(median=float(np.median(b)), ci=boot(b)), corr=dict(median=float(np.median(k)), ci=boot(k)),
                    base_usable5=float((b > 5.05).mean()), corr_usable5=float((k > 5.05).mean()),
                    gain=paired(k, b),
                    pos_err_before=float(np.median([r["dp0"] for r in rows])),
                    pos_err_after=float(np.median([r["dp_err"] for r in fl])) if fl else None,
                    vel_err_after=float(np.median([r["dv_err"] for r in fl])) if fl else None)
        d = R[c]; print(f"{c:6s} n={d['n']} fired={d['flagged']:.2f} DR {d['base']['median']:.1f} -> {d['corr']['median']:.1f} s  "
                        f"usable {d['base_usable5']:.2f} -> {d['corr_usable5']:.2f}  gain {d['gain']['median_diff']:.1f} {d['gain']['ci']}  "
                        f"pos err {d['pos_err_before']:.2f} -> {d['pos_err_after']}", flush=True)
    json.dump(R, open(f"{run_all.OUT}/flow_correct.json", "w"), indent=1)
    print("WROTE results/flow_correct.json", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
