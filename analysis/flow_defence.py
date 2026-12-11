# A detector that uses an independent velocity reference (downward optical flow) to catch the
# slow GNSS spoof that GNSS-only detection cannot see.
#
# The spoof drifts reported GNSS position, so GNSS velocity carries the drift rate as a sustained,
# directional offset. Optical flow measures ground-relative velocity directly and is not fused
# toward GNSS, so the GNSS-minus-flow velocity residual equals the injected offset plus sensor
# noise, whatever the onset profile. This is the signal the paper's velocity-residual onset test
# lacks: it sees the offset itself, not a step in it, so it also catches the ramped-rate spoof.
#
# GNSS velocity has its own maneuver-induced transients, so a peak test is swamped by them. The
# spoof offset is distinguished by persistence: it is sustained for the whole stealth window while
# maneuver errors are brief. The detector is causal (trailing window) and fires only on a sustained
# exceedance; threshold and persistence are calibrated on held-out overt flights for ~5% false
# alarm. Flow is simulated from ground-truth velocity with a conservative noise model (per-axis
# Gaussian plus a small per-flight scale error), swept over a range of noise levels so the result
# does not rest on an optimistic sensor. Defender capability only: detection rate and latency
# against the paper's own fixed constant-rate and ramped-rate profiles, not a search over attacker
# profiles. Everything is scored on the existing flights; no re-flying.
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all

DT = 0.1
WIN = 20          # 2 s trailing average for the residual (samples)
PERSIST = 20      # 2 s of continuous exceedance to fire (samples)
SEARCH = 15.0     # seconds before the loss to watch
SCALE_SD = 0.02   # 2% per-flight flow scale error


def flow_velocity(F, sigma, rng):
    gtv = F["gt_v"]
    scale = 1.0 + rng.normal(0, SCALE_SD)
    return gtv * scale + rng.normal(0, sigma, gtv.shape)


def stat_series(F, sigma, rng):
    """Causal (trailing) windowed-mean GNSS-minus-flow velocity-residual magnitude."""
    r = np.nan_to_num(F["gps_v"]) - flow_velocity(F, sigma, rng)
    n = r.shape[0]
    c = np.cumsum(np.vstack([[0, 0], r]), axis=0)   # c[i] = sum r[0:i], length n+1
    s = np.full(n, np.nan)
    mx = (c[WIN:n, 0] - c[:n - WIN, 0]) / WIN        # k = WIN .. n-1
    my = (c[WIN:n, 1] - c[:n - WIN, 1]) / WIN
    s[WIN:n] = np.hypot(mx, my)           # s[k] = mean residual over samples (k-WIN, k]
    return s


def first_sustained(s, lo, hi, thr, persist):
    """First index in [lo,hi) at which s has been > thr for `persist` consecutive samples."""
    run = 0
    for k in range(lo, hi):
        if np.isfinite(s[k]) and s[k] > thr:
            run += 1
            if run >= persist:
                return k
        else:
            run = 0
    return None


def window(F):
    kc = run_all.k_of(F, F["meta"]["t_cut"])
    lo = max(int(kc - SEARCH / DT), WIN + 1)
    return kc, lo


def main():
    t0 = time.time()
    sigmas = [0.10, 0.20, 0.30]
    overt_cal = [f"attack_s{s}_tp0_acc0" for s in range(2100, 2200)]
    overt_test = [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)]
    const = [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)]
    ramp = [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]

    def load(names):
        out = []
        for nm in names:
            if run_all.ok(nm):
                F = run_all.F_of(nm)
                if run_all.k_of(F, F["meta"]["t_cut"]) > WIN + 5:
                    out.append(F)
        return out
    CAL, OT, CO, RA = load(overt_cal), load(overt_test), load(const), load(ramp)
    print(f"cal {len(CAL)} overt-test {len(OT)} const {len(CO)} ramp {len(RA)}", flush=True)

    res = {"win_s": WIN * DT, "persist_s": PERSIST * DT, "flow_scale_sd": SCALE_SD,
           "detector": "causal 2s trailing-mean GNSS-vs-flow velocity residual, "
                       "fired on 2s sustained exceedance; threshold set for ~5% overt false alarm",
           "noise_sweep": {}}
    rng = np.random.default_rng(0)
    for sigma in sigmas:
        # threshold: smallest value giving <=5% sustained-fire rate on held-out overt flights.
        # scan candidate thresholds; pick the one closest to 5% FA from below.
        cand = np.round(np.arange(0.12, 0.40, 0.005), 3)
        best = None
        for thr in cand:
            fa = np.mean([first_sustained(stat_series(F, sigma, np.random.default_rng(10 + i)),
                                          *window(F)[::-1], thr, PERSIST) is not None
                          for i, F in enumerate(CAL)])
            if fa <= 0.05:
                best = float(thr); best_fa_cal = float(fa)
                break
        if best is None:
            best = float(cand[-1]); best_fa_cal = 1.0
        thr = best

        def detect(F, i):
            kc, lo = window(F)
            rr = np.random.default_rng(10 + i)
            r = np.nan_to_num(F["gps_v"]) - flow_velocity(F, sigma, rr)
            rr2 = np.random.default_rng(10 + i)
            s = stat_series(F, sigma, rr2)
            k = first_sustained(s, lo, kc, thr, PERSIST)
            fired = k is not None
            t_sp = F["meta"].get("t_spoof")
            lat = oerr = None
            if fired and t_sp is not None:
                k_on = run_all.k_of(F, t_sp)
                lat = (k - k_on) * DT        # s from onset to the moment the detector fires
                # offset estimate at the loss (bridges to OAC correction): windowed-mean residual
                # vs the true GNSS-minus-truth offset there
                est = np.hypot(np.mean(r[kc - WIN:kc, 0]), np.mean(r[kc - WIN:kc, 1]))
                true_off = float(np.linalg.norm(np.nan_to_num(F["gps_v"][kc]) - F["gt_v"][kc]))
                oerr = abs(float(est) - true_off)
            return fired, lat, oerr

        def rate(F_list):
            d = [detect(F, i) for i, F in enumerate(F_list)]
            fired = np.mean([x[0] for x in d])
            lats = [x[1] for x in d if x[1] is not None]
            oerrs = [x[2] for x in d if x[2] is not None]
            return dict(n=len(d), detected=float(fired),
                        latency_median=float(np.median(lats)) if lats else None,
                        latency_p90=float(np.percentile(lats, 90)) if lats else None,
                        offset_est_err_median=float(np.median(oerrs)) if oerrs else None)
        fa_test = float(np.mean([detect(F, i)[0] for i, F in enumerate(OT)]))
        res["noise_sweep"][f"{sigma:.2f}"] = {
            "threshold": thr, "overt_false_alarm_cal": best_fa_cal,
            "overt_false_alarm": float(fa_test),
            "constant": rate(CO), "ramped": rate(RA)}
        c, r_ = res["noise_sweep"][f"{sigma:.2f}"]["constant"], res["noise_sweep"][f"{sigma:.2f}"]["ramped"]
        print(f"sigma={sigma:.2f} thr={thr:.3f} FA={fa_test:.2f} | const det={c['detected']:.2f} "
              f"lat={c['latency_median']} | ramp det={r_['detected']:.2f} lat={r_['latency_median']}", flush=True)

    mid = res["noise_sweep"]["0.20"]
    res["headline"] = {
        "flow_sigma": 0.20, "threshold": mid["threshold"],
        "overt_fa": mid["overt_false_alarm"],
        "const_detect": mid["constant"]["detected"], "const_latency": mid["constant"]["latency_median"],
        "ramp_detect": mid["ramped"]["detected"], "ramp_latency": mid["ramped"]["latency_median"],
        "offset_est_err_const": mid["constant"]["offset_est_err_median"],
    }
    json.dump(res, open(f"{run_all.OUT}/flow_defence.json", "w"), indent=2)
    print("WROTE results/flow_defence.json", round(time.time() - t0), "s", flush=True)
    print(json.dumps(res["headline"], indent=2))


if __name__ == "__main__":
    main()
