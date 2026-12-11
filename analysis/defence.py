"""Onset-aware offset correction (OAC), a defence evaluated in the paper.

At the GNSS loss the defender looks back over the last 15 s for a GNSS velocity step that the
IMU does not explain (the same change-point statistic as recover.locate_onset, but keeping the
step as a vector). If the step exceeds a threshold calibrated on held-out overt flights, the
defender treats it as the onset of a constant-rate offset, and

  * subtracts the offset accumulated since the onset from the restart position and velocity,
  * takes the inertial bias and disturbance from a window that ends before the onset when the
    usual window would straddle it.

It does not roll back: the restart stays at the loss, so no open-loop drift is added.
If no step is flagged, it restarts exactly like the baseline.
"""
import numpy as np
import recover

DT, W = recover.DT, recover.W


def step_fit(F, k_cut, search_s=15.0, h=10):
    gv = F["gps_v"]; acc = F["acc10"]
    e = np.nan_to_num((gv[1:] - gv[:-1]) - acc[1:] * DT)
    c = np.concatenate([[np.zeros(2)], np.cumsum(e, 0)])
    lo = max(int(k_cut - search_s / DT), W + 20)
    best, kb, sv = 0.0, None, np.zeros(2)
    for k in range(lo, k_cut - h):
        idx = np.arange(k - h, k + h)
        A = np.stack([np.ones(len(idx)), idx - k, (idx >= k).astype(float)], 1)
        coef = np.linalg.lstsq(A, c[idx], rcond=None)[0]
        s_ = float(np.linalg.norm(coef[2]))
        if s_ > best:
            best, kb, sv = s_, k, coef[2].copy()
    return best, kb, sv


def oac_start(F, kc, thr):
    """Returns dict(p0, v0, ctx_k, flagged, step, onset)."""
    best, kb, sv = step_fit(F, kc)
    if kb is None or best < thr:
        return dict(p0=None, v0=None, ctx_k=None, flagged=False, step=best, onset=None)
    dt = (kc - kb) * DT
    p0 = F["ekf_p"][kc] - sv * dt
    v0 = F["ekf_v"][kc] - sv
    ctx = None if (kc - kb) > W + 5 else kb - 2   # usual window lies inside the spoof: keep it
    return dict(p0=p0, v0=v0, ctx_k=ctx, flagged=True, step=best, onset=kb)


def run(F, kc, models, n, thr):
    """Errors (n,) for DR and physics, baseline and OAC, restarting at the loss kc."""
    gt = F["gt_p"][kc + 1:kc + 1 + n]
    s = oac_start(F, kc, thr)
    out = {"flagged": s["flagged"], "onset": s["onset"], "step": s["step"]}
    out["dr"] = np.linalg.norm(recover.dead_reckon(F, kc, n) - gt, axis=1)
    out["phy"] = np.linalg.norm(models["phy"].rollout(F, kc, n) - gt, axis=1)
    out["dr_oac"] = np.linalg.norm(recover.dead_reckon(F, kc, n, p0=s["p0"], v0=s["v0"], ctx_k=s["ctx_k"]) - gt, axis=1)
    out["phy_oac"] = np.linalg.norm(models["phy"].rollout(F, kc, n, p0=s["p0"], v0=s["v0"], ctx_k=s["ctx_k"]) - gt, axis=1)
    out["ekf2"] = np.linalg.norm(F["ekf_p"][kc + 1:kc + 1 + n] - gt, axis=1)
    return out
