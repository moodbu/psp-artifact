# Robustness of the optical-flow cross-check detector, on the existing flights:
#   (1) non-Gaussian flow noise (heavy-tailed Student-t, correlated AR(1)) at the same per-axis std;
#   (2) detector capability across the three constant-rate spoofs the paper already flies
#       (0.25, 0.5, 1.0 m/s), plus the honest sensitivity floor;
#   (3) sensitivity to the window and persistence settings.
# Defender capability and its limits only; no new spoof profile is designed here.
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all

DT = 0.1
SCALE_SD = 0.02
SEARCH = 15.0
SIGMA = 0.20


def noise(kind, shape, s, rng):
    if kind == "gaussian":
        return rng.normal(0, s, shape)
    if kind == "studentt":            # heavy-tailed, df=3, scaled to std s
        return rng.standard_t(3, shape) * (s / np.sqrt(3.0))
    if kind == "ar1":                 # correlated, rho=0.8, stationary std s
        rho = 0.8
        innov = rng.normal(0, s * np.sqrt(1 - rho**2), shape)
        out = np.empty(shape)
        out[0] = rng.normal(0, s, shape[1])
        for k in range(1, shape[0]):
            out[k] = rho * out[k - 1] + innov[k]
        return out
    raise ValueError(kind)


def flow_velocity(F, kind, s, rng):
    gtv = F["gt_v"]
    scale = 1.0 + rng.normal(0, SCALE_SD)
    return gtv * scale + noise(kind, gtv.shape, s, rng)


def stat_series(F, kind, s, rng, win):
    r = np.nan_to_num(F["gps_v"]) - flow_velocity(F, kind, s, rng)
    n = r.shape[0]
    c = np.cumsum(np.vstack([[0, 0], r]), axis=0)
    out = np.full(n, np.nan)
    mx = (c[win:n, 0] - c[:n - win, 0]) / win
    my = (c[win:n, 1] - c[:n - win, 1]) / win
    out[win:n] = np.hypot(mx, my)
    return out


def first_sustained(s, lo, hi, thr, persist):
    run = 0
    for k in range(lo, hi):
        if np.isfinite(s[k]) and s[k] > thr:
            run += 1
            if run >= persist:
                return k
        else:
            run = 0
    return None


def sustainable_level(s, lo, hi, persist):
    """Largest threshold at which a persist-length run still fires in [lo,hi):
    max over length-persist windows of the window minimum. Computed once per flight."""
    seg = s[lo:hi]
    seg = np.where(np.isfinite(seg), seg, -np.inf)
    if len(seg) < persist:
        return -np.inf
    # sliding-window minimum via a simple O(n*persist) pass (persist<=30, n<=150)
    best = -np.inf
    for i in range(len(seg) - persist + 1):
        m = seg[i:i + persist].min()
        if m > best:
            best = m
    return float(best)


def window(F, win):
    kc = run_all.k_of(F, F["meta"]["t_cut"])
    return kc, max(int(kc - SEARCH / DT), win + 1)


def load(names, win):
    out = []
    for nm in names:
        if run_all.ok(nm):
            F = run_all.F_of(nm)
            if run_all.k_of(F, F["meta"]["t_cut"]) > win + 5:
                out.append(F)
    return out


def calibrate(CAL, kind, win, persist):
    # 95th percentile of per-flight sustainable level => ~5% of overt flights fire above it
    levels = []
    for i, F in enumerate(CAL):
        kc, lo = window(F, win)
        levels.append(sustainable_level(stat_series(F, kind, SIGMA, np.random.default_rng(10 + i), win),
                                        lo, kc, persist))
    return float(np.percentile([x for x in levels if np.isfinite(x)], 95))


def evaluate(F_list, kind, win, persist, thr):
    fired, lats = [], []
    for i, F in enumerate(F_list):
        kc, lo = window(F, win)
        k = first_sustained(stat_series(F, kind, SIGMA, np.random.default_rng(10 + i), win), lo, kc, thr, persist)
        fired.append(k is not None)
        t_sp = F["meta"].get("t_spoof")
        if k is not None and t_sp is not None:
            lats.append((k - run_all.k_of(F, t_sp)) * DT)
    return dict(n=len(F_list), detected=float(np.mean(fired)),
                latency_median=float(np.median(lats)) if lats else None)


def main():
    t0 = time.time()
    WIN, PERSIST = 20, 20
    overt_cal = [f"attack_s{s}_tp0_acc0" for s in range(2100, 2200)]
    overt_test = [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)]
    const = [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)]
    ramp = [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]
    r025 = [f"attack_s{s}_tp6_acc0_r0.25" for s in range(2000, 2100)]
    r1 = [f"attack_s{s}_tp6_acc0_r1" for s in range(2000, 2100)]
    CAL, OT, CO, RA = load(overt_cal, WIN), load(overt_test, WIN), load(const, WIN), load(ramp, WIN)
    R025, R1 = load(r025, WIN), load(r1, WIN)
    print(f"cal {len(CAL)} ot {len(OT)} const {len(CO)} ramp {len(RA)} r0.25 {len(R025)} r1 {len(R1)}", flush=True)

    res = {"sigma": SIGMA, "win_s": WIN * DT, "persist_s": PERSIST * DT}

    # (1) noise models
    res["noise_model"] = {}
    for kind in ["gaussian", "studentt", "ar1"]:
        thr = calibrate(CAL, kind, WIN, PERSIST)
        res["noise_model"][kind] = {
            "threshold": thr,
            "overt_fa": evaluate(OT, kind, WIN, PERSIST, thr)["detected"],
            "constant": evaluate(CO, kind, WIN, PERSIST, thr),
            "ramped": evaluate(RA, kind, WIN, PERSIST, thr)}
        d = res["noise_model"][kind]
        print(f"[noise {kind}] thr={thr:.3f} FA={d['overt_fa']:.2f} const={d['constant']['detected']:.2f} "
              f"ramp={d['ramped']['detected']:.2f}", flush=True)

    # (2) capability across the paper's spoof rates (gaussian), threshold from gaussian cal
    thr_g = res["noise_model"]["gaussian"]["threshold"]
    res["rate_capability"] = {"threshold": thr_g, "floor_note": "offset must stay above threshold for persist window"}
    for label, L in [("0.25", R025), ("0.50", CO), ("1.00", R1)]:
        if L:
            res["rate_capability"][label] = evaluate(L, "gaussian", WIN, PERSIST, thr_g)
            e = res["rate_capability"][label]
            print(f"[rate {label}] n={e['n']} det={e['detected']:.2f} lat={e['latency_median']}", flush=True)

    # (3) window/persistence sensitivity (gaussian)
    res["setting_sensitivity"] = {}
    for win in [10, 20, 30]:
        for persist in [10, 20, 30]:
            CALw = load(overt_cal, win) if win != WIN else CAL
            OTw = load(overt_test, win) if win != WIN else OT
            COw = load(const, win) if win != WIN else CO
            thr = calibrate(CALw, "gaussian", win, persist)
            res["setting_sensitivity"][f"w{win}_p{persist}"] = {
                "win_s": win * DT, "persist_s": persist * DT, "threshold": thr,
                "overt_fa": evaluate(OTw, "gaussian", win, persist, thr)["detected"],
                "const_detect": evaluate(COw, "gaussian", win, persist, thr)["detected"]}
    for k, v in res["setting_sensitivity"].items():
        print(f"[set {k}] thr={v['threshold']:.3f} FA={v['overt_fa']:.2f} const={v['const_detect']:.2f}", flush=True)

    json.dump(res, open(f"{run_all.OUT}/flow_robust.json", "w"), indent=2)
    print("WROTE results/flow_robust.json", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
