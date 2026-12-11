# Does PX4 v1.16's GPS fault detection catch the warm-start spoof?
#
# Reviewers asked whether a newer PX4, with its GPS consistency/quality checks and the
# receiver spoofing flag, would flag the slow pre-denial spoof during the stealth phase and so
# break the paper's "undetected" premise. This flies the same warm-start scenario on the v1.16
# SITL build with all nine estimator-level GPS checks enabled (EKF2_GPS_CHECK=511: bits 0-8,
# the satellite-count, DOP, accuracy, drift and speed checks). Bit 9 (MASK_GPS_SPOOFED, value
# 512) reads a spoofing flag the receiver sets; the SITL receiver never emits it and the threat
# model assumes no receiver-level anti-spoofing, so it is left out. Measures, per flight,
# whether EKF2 rejected or flagged the spoofed GPS before the loss, plus the safe horizon after
# it. Defensive detection measurement only: one fixed spoof profile (rate 0.5 m/s, no ramp, no
# onset smoothing), no search over spoof shapes.
import os, sys, json, time, subprocess, shutil
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
from pyulog import ULog

# Re-flying needs a PX4 v1.16.0 SITL build with px4_patch/px4_v1.16.0_sih_attacks.patch applied.
# PSP_PX4_V116_BUILD: its build folder (contains bin/px4)
# PSP_RUNNER_DIR:    folder holding run_flight.py (default: ../flight_runner, the artifact layout)
# PSP_RUNS_V116:     where the v1.16 flights are written (default: <runner dir>/runs_v116)
RUNNER_DIR = os.environ.get("PSP_RUNNER_DIR", os.path.join(paths.UP, "flight_runner"))
BUILD116 = os.environ.get("PSP_PX4_V116_BUILD", "")
RUNDIR = os.environ.get("PSP_RUNS_V116", os.path.join(RUNNER_DIR, "runs_v116"))
THR = 5.0
N = 250  # horizon window (samples at 10 Hz)


def fly(args):
    seed, mode, tpre, inst = args
    out = os.path.join(RUNDIR, f"{mode}_s{seed}")
    if os.path.exists(os.path.join(out, "row.json")):     # already flown and analysed
        return out
    if not os.path.exists(os.path.join(out, "flight.ulg")):
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, "run_flight.py", "--seed", str(seed), "--out", out, "--mode", mode,
               "--tpre", str(tpre), "--rate", "0.5", "--acc", "0",
               "--extra", "EKF2_GPS_CHECK=511", "--speed", "6", "--post", "28", "--inst", str(inst)]
        try:
            subprocess.run(cmd, cwd=RUNNER_DIR, capture_output=True, text=True,
                           env=dict(os.environ, PSP_PX4_BUILD=BUILD116), timeout=240)
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-9", "-f", f"bin/px4 -i {inst}"], capture_output=True)
            return None
    # analyse immediately and drop the log to keep disk bounded
    try:
        r = analyze(out)
    except Exception:
        r = None
    ulg = os.path.join(out, "flight.ulg")
    if os.path.exists(ulg):
        os.remove(ulg)
    if r is not None:
        json.dump(r, open(os.path.join(out, "row.json"), "w"))
    return out


def at10(ts, vs, t10):
    return np.interp(t10, ts, vs)


def analyze(out):
    """Per-flight detection and horizon. Returns None if the log is unusable."""
    p = os.path.join(out, "flight.ulg")
    if not os.path.exists(p):
        return None
    m = json.load(open(os.path.join(out, "meta.json")))
    tcut = m.get("t_cut")
    u = ULog(p)
    D = {d.name: d for d in u.data_list}
    gt = D.get("vehicle_local_position_groundtruth") or D.get("vehicle_local_position")
    es = D.get("estimator_status")
    lp = D.get("vehicle_local_position")
    if gt is None or es is None or lp is None or tcut is None:
        return None
    # boot-relative time base from the local-position estimate
    def tb(d):
        t = np.array(d.data["timestamp"]) / 1e6
        return t - t[0]
    t0 = tcut - 6.0   # fixed 6 s pre-loss window: the stealth phase for spoof, a matched window for overt
    # GPS quality/spoof checks and innovation rejection during the stealth window
    tes = tb(es); stealth = (tes >= t0) & (tes <= tcut)
    cf = np.array(es.data["gps_check_fail_flags"])
    flagged_check = bool(stealth.any() and np.any(cf[stealth] != 0))
    it = D.get("estimator_innovation_test_ratios")
    if it is not None:
        ti = tb(it)
        hp = np.maximum(np.abs(np.nan_to_num(it.data["gps_hpos[0]"])), np.abs(np.nan_to_num(it.data["gps_hpos[1]"])))
        sti = (ti >= t0) & (ti <= tcut)
        max_innov = float(hp[sti].max()) if sti.any() else float("nan")
        rejected = bool(sti.any() and np.any(hp[sti] > 1.0))
    else:
        max_innov, rejected = float("nan"), False
    # safe horizon after the loss: EKF2 estimate vs ground truth
    tg = tb(gt); tl = tb(lp)
    t10 = np.arange(tcut, tcut + N * 0.1, 0.1)
    gx = at10(tg, gt.data["x"], t10); gy = at10(tg, gt.data["y"], t10)
    ex = at10(tl, lp.data["x"], t10); ey = at10(tl, lp.data["y"], t10)
    err = np.hypot(ex - gx, ey - gy)
    bad = np.where(err > THR)[0]
    horizon = (bad[0] + 1) * 0.1 if len(bad) else N * 0.1
    err_at_loss = float(np.hypot(ex[0] - gx[0], ey[0] - gy[0]))
    return dict(seed=m["seed"], mode="spoof" if m.get("tpre", 0) > 0 else "overt",
                flagged_check=flagged_check, rejected_innov=rejected, max_innov=max_innov,
                horizon=float(horizon), err_at_loss=err_at_loss)


def cp_interval(k, n):
    from scipy import stats
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def main():
    t0 = time.time()
    if not os.path.isfile(os.path.join(BUILD116, "bin", "px4")):
        sys.exit("Set PSP_PX4_V116_BUILD to a PX4 v1.16.0 SITL build folder with px4_patch/px4_v1.16.0_sih_attacks.patch applied.")
    os.makedirs(RUNDIR, exist_ok=True)
    spoof = [(s, "spoof", 6.0, i % 2) for i, s in enumerate(range(2000, 2040))]
    overt = [(s, "overt", 0.0, i % 2) for i, s in enumerate(range(2000, 2020))]
    jobs = spoof + overt
    print(f"flying {len(jobs)} flights on PX4 v1.16 (EKF2_GPS_CHECK=511)", flush=True)
    outs = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for i, o in enumerate(ex.map(fly, jobs)):
            outs.append(o)
            if (i + 1) % 10 == 0:
                print(f"  flown {i + 1}/{len(jobs)}  {round(time.time() - t0)}s", flush=True)
    rows = []
    for o in outs:
        rp = os.path.join(o, "row.json") if o else None
        if rp and os.path.exists(rp):
            rows.append(json.load(open(rp)))
    sp = [r for r in rows if r["mode"] == "spoof"]
    ov = [r for r in rows if r["mode"] == "overt"]
    def rate(rs, key):
        k = sum(r[key] for r in rs); n = len(rs)
        return dict(n=n, k=k, frac=k / n if n else 0.0, ci=cp_interval(k, n))
    out = {
        "px4_version": "1.16.0", "gps_check_mask": 511,
        "spoof": {
            "n": len(sp),
            "flagged_check": rate(sp, "flagged_check"),      # any GPS quality/spoof check fired
            "rejected_innov": rate(sp, "rejected_innov"),    # any GPS innovation rejection
            "max_innov_median": float(np.median([r["max_innov"] for r in sp])),
            "max_innov_p95": float(np.percentile([r["max_innov"] for r in sp], 95)),
            "err_at_loss_median": float(np.median([r["err_at_loss"] for r in sp])),
            "horizon_median": float(np.median([r["horizon"] for r in sp])),
        },
        "overt": {
            "n": len(ov),
            "flagged_check": rate(ov, "flagged_check"),
            "horizon_median": float(np.median([r["horizon"] for r in ov])),
        },
    }
    json.dump(out, open(f"{paths.OUT}/ekf2_gps_mode.json", "w"), indent=2)
    json.dump(rows, open(f"{paths.OUT}/ekf2_gps_mode_rows.json", "w"), indent=1)
    print(json.dumps(out, indent=2), flush=True)
    print("WROTE results/ekf2_gps_mode.json", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
