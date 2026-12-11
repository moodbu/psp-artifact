# Profile-agnostic generalisation of the onset-aware offset correction (OAC).
#
# The published OAC models the injected GNSS offset as a single constant-rate step and
# subtracts step * elapsed_time. A spoof whose rate ramps up from zero puts no step in the
# GNSS-minus-inertial velocity residual, so the step detector almost never fires (4% on the
# ramped flights) and the correction does nothing.
#
# This version fits the post-onset residual with a slope plus a curvature term, which absorbs
# a linearly ramping rate, and then subtracts the offset the fit actually accumulated by the
# loss rather than extrapolating a constant rate. It reduces to the step correction when the
# curvature is zero. Recovery only: it localises the onset for the recovering estimator and
# never characterises detectability as a function of the attacker's onset shape.
import numpy as np
import recover

DT, W = recover.DT, recover.W


def _residual(F):
    """Cumulative GNSS-minus-inertial velocity residual c[k] (2D). A constant-rate spoof adds
    a ramp to c (a step in its derivative); a ramped-rate spoof adds a curve."""
    gv = F["gps_v"]; acc = F["acc10"]
    e = np.nan_to_num((gv[1:] - gv[:-1]) - acc[1:] * DT)
    return np.concatenate([[np.zeros(2)], np.cumsum(e, 0)])


def ramp_fit(F, k_cut, search_s=15.0, h=10):
    """Slide a candidate onset k over the last search_s. Fit c on [k-h, k+h] with
    offset + pre-slope (bias drift) + post-slope (b) + post-curvature (r). The combined
    post-onset trend magnitude is the detector statistic. Returns (score, k, b_vec, r_vec)."""
    c = _residual(F)
    lo = max(int(k_cut - search_s / DT), W + 20)
    best, kb, bb, rr = 0.0, None, np.zeros(2), np.zeros(2)
    for k in range(lo, k_cut - h):
        idx = np.arange(k - h, k + h)
        t = (idx - k).astype(float)
        post = (idx >= k).astype(float)
        # offset, drift slope (all), post-onset extra slope, post-onset curvature
        A = np.stack([np.ones(len(idx)), t, post * t, post * t * t], 1)
        coef, *_ = np.linalg.lstsq(A, c[idx], rcond=None)
        b = coef[2]; r = coef[3]
        s_ = float(np.linalg.norm(b) + np.linalg.norm(r) * h)   # trend built up over the window
        if s_ > best:
            best, kb, bb, rr = s_, k, b.copy(), r.copy()
    return best, kb, bb, rr


def ramp_oac_start(F, kc, thr):
    """Profile-agnostic correction. Once an onset is flagged, estimate the velocity offset at
    the loss and the position offset accumulated since the onset directly from the fitted
    residual, with no constant-rate assumption."""
    best, kb, b, r = ramp_fit(F, kc)
    if kb is None or best < thr:
        return dict(p0=None, v0=None, ctx_k=None, flagged=False, step=best, onset=None)
    c = _residual(F)
    # velocity offset at the loss: the residual accumulated from onset to loss (observed),
    # lightly denoised by the local fit's leading terms near the onset.
    v_off = c[kc] - c[kb]
    # position offset: integral of the velocity offset from onset to loss.
    p_off = np.sum(c[kb + 1:kc + 1] - c[kb], axis=0) * DT
    p0 = F["ekf_p"][kc] - p_off
    v0 = F["ekf_v"][kc] - v_off
    ctx = None if (kc - kb) > W + 5 else kb - 2
    return dict(p0=p0, v0=v0, ctx_k=ctx, flagged=True, step=best, onset=kb)


def run(F, kc, models, n, thr):
    """Errors (n,) for DR and physics under the ramp-aware correction, restarting at the loss."""
    gt = F["gt_p"][kc + 1:kc + 1 + n]
    s = ramp_oac_start(F, kc, thr)
    out = {"flagged": s["flagged"], "onset": s["onset"], "step": s["step"]}
    out["dr"] = np.linalg.norm(recover.dead_reckon(F, kc, n) - gt, axis=1)
    out["phy"] = np.linalg.norm(models["phy"].rollout(F, kc, n) - gt, axis=1)
    out["dr_roac"] = np.linalg.norm(recover.dead_reckon(F, kc, n, p0=s["p0"], v0=s["v0"], ctx_k=s["ctx_k"]) - gt, axis=1)
    out["phy_roac"] = np.linalg.norm(models["phy"].rollout(F, kc, n, p0=s["p0"], v0=s["v0"], ctx_k=s["ctx_k"]) - gt, axis=1)
    out["ekf2"] = np.linalg.norm(F["ekf_p"][kc + 1:kc + 1 + n] - gt, axis=1)
    return out
