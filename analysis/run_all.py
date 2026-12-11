"""All PX4 experiments, from logs to results/summary.json (version 2, after the code audit).

E1  overt GNSS loss: EKF2 (logged), bias-aware dead reckoning, identified physics + DO,
    hybrid and no-accelerometer world models. Test seeds 2000-2099, calibration 2100-2199.
    Method comparisons in E1 and E4 are paired (same log). Comparisons across t_pre are
    matched by seed (same route, mean wind, bias, spoof direction) but not paired at the
    sample level (gust realisation and takeoff time differ).
E2  trust horizons: PX4's fixed 5 s, conformal fixed horizon, ensemble-spread horizon.
E3  warm-start poisoning on seeds that completed at every t_pre in {0,3,6,9}.
    Rollback B in {0,0.5,3,6,9} s, oracle onset, estimated onset (threshold calibrated
    on clean flights). EKF2 is reported only at B = 0 (EKF2 itself does not roll back).
E3b decomposition for dead reckoning at t_pre = 6 s, and bias-estimate error by restart point.
E3c spoof rate 0.25 and 1 m/s at t_pre = 6 s.
E4  GNSS loss + accelerometer injection, seeds 2000-2099.
D   EKF2 GNSS innovation test ratios in the spoof window vs the same window of the overt twin.
"""
import glob, json, os, pickle, sys, time
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract, recover, paths

RUNS = paths.RUNS
OUT = paths.OUT; os.makedirs(OUT, exist_ok=True)
THR, HOR = 5.0, 25.0
N = int(HOR / 0.1)
METHODS = ["ekf2", "dr", "phy", "wm_hybrid", "wm_noacc"]
MIN_N = {"test": 90, "cal": 90, "e3": 50, "e4": 90, "rate": 30}
_cache, _rcache = {}, {}
LOADED = set()


def F_of(name):
    if name not in _cache:
        ulg = f"{RUNS}/{name}/flight.ulg"
        if os.path.exists(ulg) or not paths.DATA:
            _cache[name] = extract.extract(f"{RUNS}/{name}")
        else:   # processed arrays shipped with the artifact
            z = np.load(f"{paths.DATA}/{name}.npz")
            F = {k: z[k] for k in z.files if k != "meta"}; F["meta"] = json.loads(str(z["meta"]))
            _cache[name] = F
        LOADED.add(name)
    return _cache[name]


def k_of(F, t):
    return int(np.searchsorted(F["t10"], t))


def horizon(err):
    """Time from the loss until the error first exceeds THR. err[j] is at (j+1)*0.1 s."""
    bad = np.where(err > THR)[0]
    return (bad[0] + 1) * 0.1 if len(bad) else HOR


def boot_ci(x, f=np.median, n=2000):
    x = np.asarray(x)
    b = [f(np.random.default_rng(i).choice(x, len(x))) for i in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def ok(name):
    try:
        return bool(json.load(open(f"{RUNS}/{name}/meta.json")).get("ok"))
    except Exception:
        return False


def need(n, what, key):
    if n < MIN_N[key]:
        raise SystemExit(f"ABORT: only {n} flights for {what} (need {MIN_N[key]})")


def run_methods(F, k0, models, kcut, with_ekf):
    key = (F["meta"]["seed"], F["meta"]["tpre"], F["meta"]["acc"], F["meta"]["rate"], k0, kcut)
    if key not in _rcache:
        _rcache[key] = _run_methods(F, k0, models, kcut)
    r = dict(_rcache[key])
    if not with_ekf:
        r.pop("ekf2", None)
    return r


def _run_methods(F, k0, models, kcut):
    n_tot = (kcut - k0) + N
    if kcut + N >= len(F["t10"]):
        return None
    gt = F["gt_p"][k0 + 1:k0 + 1 + n_tot]
    res = {"ekf2": np.linalg.norm(F["ekf_p"][kcut + 1:kcut + 1 + N] - F["gt_p"][kcut + 1:kcut + 1 + N], axis=1)}
    res["dr"] = np.linalg.norm(recover.dead_reckon(F, k0, n_tot) - gt, axis=1)[-N:]
    res["phy"] = np.linalg.norm(models["phy"].rollout(F, k0, n_tot) - gt, axis=1)[-N:]
    for nm in ["wm_hybrid", "wm_noacc"]:
        R = models[nm].rollout(F, k0, n_tot)
        res[nm] = np.linalg.norm(R.mean(0) - gt, axis=1)[-N:]
        res[nm + "_std"] = np.linalg.norm(R.std(0), axis=1)[-N:]
    return res


def summ(v):
    v = np.asarray(v)
    return dict(median=float(np.median(v)), ci=boot_ci(v), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), n=int(len(v)))


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return dict(median_diff=float(np.median(d)), ci=boot_ci(d), p=p, better=float((d > 0).mean()), worse=float((d < 0).mean()), n=int(len(d)))


def spoof_free_gps(F):
    """GNSS velocity with the known spoof offset removed (oracle, for diagnostics only)."""
    m = F["meta"]; gv = F["gps_v"].copy()
    if m.get("t_spoof") is None:
        return gv
    u = np.array([np.cos(np.radians(m["spoof_dir_deg"])), np.sin(np.radians(m["spoof_dir_deg"]))])
    on = F["t10"] >= m["t_spoof"]
    gv[on] = gv[on] - m["rate"] * u
    return gv


def main():
    t0 = time.time()
    clean = sorted(os.path.basename(d) for d in glob.glob(f"{RUNS}/clean_s*") if ok(os.path.basename(d)))
    mfile = f"{OUT}/models.pkl"
    models = pickle.load(open(mfile, "rb"))
    if models.get("_clean") not in (None, clean):
        raise SystemExit("ABORT: models were trained on a different clean set")
    S = {"n_clean": len(clean), "phy_cT": float(models["phy"].cT), "phy_cD": float(models["phy"].cD)}

    # ---------------- onset threshold calibrated on clean flights (95th percentile of the statistic)
    cal_scores = []
    for c in clean:
        F = F_of(c); air = np.where(F["alt"] > 15)[0]
        if len(air) < 400:
            continue
        kc = air[0] + int(0.6 * (air[-1] - air[0]))
        cal_scores.append(recover.locate_onset(F, kc, thr=np.inf)[1])
    onset_thr = float(np.percentile(cal_scores, 95))
    S["onset_thr"] = onset_thr; S["onset_cal_n"] = len(cal_scores)

    # ---------------- E1 + E2 (overt)
    curves = {}
    for s in range(2000, 2200):
        nm = f"attack_s{s}_tp0_acc0"
        if ok(nm):
            F = F_of(nm); kc = k_of(F, F["meta"]["t_cut"])
            r = run_methods(F, kc, models, kc, True)
            if r is not None:
                curves[nm] = r
    names = list(curves)
    seed = np.array([int(c.split("_s")[1].split("_")[0]) for c in names])
    test = seed < 2100; cal = ~test
    need(int(test.sum()), "E1 test", "test"); need(int(cal.sum()), "E2 calibration", "cal")
    np.savez_compressed(f"{OUT}/e1_curves.npz", names=np.array(names),
                        **{m: np.array([curves[c][m] for c in names]) for m in METHODS + ["wm_hybrid_std", "wm_noacc_std"]})
    H = {m: np.array([horizon(curves[c][m]) for c in names]) for m in METHODS}
    e1 = {"n_test": int(test.sum()), "n_cal": int(cal.sum())}
    for m in METHODS:
        h = H[m][test]
        e1[m] = summ(h); e1[m]["inside5"] = float((h > 5.05).mean()); e1[m]["inside10"] = float((h >= 10).mean())
        e1[m]["err5_median"] = float(np.median([curves[c][m][49] for c, t in zip(names, test) if t]))
    for a, b in [("dr", "ekf2"), ("wm_hybrid", "dr"), ("wm_hybrid", "phy"), ("phy", "dr"), ("wm_noacc", "phy"), ("wm_noacc", "dr")]:
        e1[f"{a}-{b}"] = paired(H[a][test], H[b][test])
    S["e1"] = e1
    print("E1", {m: e1[m]["median"] for m in METHODS}, round(time.time() - t0), flush=True)

    alpha = 0.10; e2 = {}; ncal = int(cal.sum()); kq = int(np.floor((ncal + 1) * alpha))
    for m in METHODS:
        hc = np.sort(H[m][cal]); hf = float(hc[max(kq - 1, 0)])
        e2["fixed_" + m] = dict(horizon=hf, coverage=float((H[m][test] >= hf).mean()), mean_usable=hf)
        e2["px4_5s_" + m] = dict(horizon=5.0, coverage=float((H[m][test] > 5.05).mean()))
    for m in ["wm_hybrid", "wm_noacc"]:
        E = np.array([curves[c][m] for c in names]); Sd = np.array([curves[c][m + "_std"] for c in names])
        sc = np.max(E[cal] / (Sd[cal] + 0.05), axis=1)
        c = float(np.quantile(sc, min(1, np.ceil((ncal + 1) * (1 - alpha)) / ncal), method="higher"))
        B = c * (Sd[test] + 0.05)
        Hp = np.array([((np.where(b >= THR)[0][0] + 1) * 0.1) if (b >= THR).any() else HOR for b in B])
        e2["adaptive_" + m] = dict(c=c, mean_usable=float(Hp.mean()), coverage=float((H[m][test] >= Hp).mean()),
                                   spearman=float(stats.spearmanr(Hp, H[m][test])[0]))
        np.savez(f"{OUT}/e2_{m}.npz", Hp=Hp, Ht=H[m][test])
    S["e2"] = e2

    # ---------------- E3 on seeds complete at every t_pre
    TPS = [0.0, 3.0, 6.0, 9.0]
    seeds3 = [s for s in range(2000, 2100) if all(ok(f"attack_s{s}_tp{tp:g}_acc0") for tp in TPS)]
    seeds3 = [s for s in seeds3 if all(k_of(F_of(f"attack_s{s}_tp{tp:g}_acc0"), F_of(f"attack_s{s}_tp{tp:g}_acc0")["meta"]["t_cut"]) + N
                                       < len(F_of(f"attack_s{s}_tp{tp:g}_acc0")["t10"]) for tp in TPS)]
    need(len(seeds3), "E3 matched seeds", "e3")
    S["e3_seeds"] = seeds3
    e3, onset_log, perflight = {}, [], {m: {} for m in METHODS}
    for tp in TPS:
        opts = [0.0, 0.5, 3.0, 6.0, 9.0, "onset", "oracle"] if tp > 0 else [0.0, "onset"]
        for B in opts:
            Hs = {m: [] for m in METHODS}; err0 = []; fail_noaid = []
            for s in seeds3:
                nm = f"attack_s{s}_tp{tp:g}_acc0"; F = F_of(nm); kc = k_of(F, F["meta"]["t_cut"])
                if B == "onset":
                    k0, score, kb = recover.locate_onset(F, kc, thr=onset_thr)
                    ks = k_of(F, F["meta"]["t_spoof"]) if tp > 0 else None
                    onset_log.append(dict(tp=tp, seed=s, flagged=kb is not None, score=float(score),
                                          err_s=None if (kb is None or ks is None) else float((kb - ks) * 0.1)))
                elif B == "oracle":
                    k0 = k_of(F, F["meta"]["t_spoof"]) - 1
                else:
                    k0 = kc - int(round(B / 0.1))
                r = run_methods(F, k0, models, kc, B == 0.0)
                for m in r:
                    if m in Hs:
                        Hs[m].append(horizon(r[m]))
                if B == 0.0:
                    err0.append(float(np.linalg.norm(F["ekf_p"][kc] - F["gt_p"][kc])))
                    fail_noaid.append(bool(r["ekf2"][:50].max() > THR))
                    for m in METHODS:
                        perflight[m].setdefault(tp, []).append(Hs[m][-1])
            key = f"{tp:g}|{B}"
            e3[key] = {m: summ(v) for m, v in Hs.items() if v}
            if B == 0.0:
                e3[key]["ekf_err_at_cut_median"] = float(np.median(err0))
                e3[key]["ekf2_exceeds5m_within_noaid"] = float(np.mean(fail_noaid))
            print("E3", key, {m: round(e3[key][m]["median"], 1) for m in e3[key] if m in METHODS}, round(time.time() - t0), flush=True)
    S["e3"] = e3; S["onset"] = onset_log
    # matched-by-seed differences and per-flight slope
    S["e3_matched"] = {m: {f"{tp:g}": paired(perflight[m][tp], perflight[m][0.0]) for tp in [3.0, 6.0, 9.0]} for m in METHODS}
    slopes = {}
    for m in METHODS:
        Y = np.array([perflight[m][tp] for tp in TPS]).T          # (seeds, 4)
        sl = np.array([np.polyfit(TPS, y, 1)[0] for y in Y])
        slopes[m] = dict(median=float(-np.median(sl)), ci=[float(-x) for x in boot_ci(sl)[::-1]])
    S["e3_slope"] = slopes
    fl = [o for o in onset_log if o["tp"] > 0]
    S["onset_summary"] = dict(threshold=onset_thr, flagged_spoofed=float(np.mean([o["flagged"] for o in fl])),
                              hit_within_1s=float(np.mean([o["flagged"] and abs(o["err_s"]) <= 1.0 for o in fl])),
                              flagged_overt=float(np.mean([o["flagged"] for o in onset_log if o["tp"] == 0])),
                              err_median=float(np.median([abs(o["err_s"]) for o in fl if o["flagged"]])) if any(o["flagged"] for o in fl) else None,
                              by_tp={f"{tp:g}": float(np.mean([o["flagged"] and abs(o["err_s"]) <= 1.0 for o in fl if o["tp"] == tp])) for tp in [3.0, 6.0, 9.0]})

    # ---------------- E3b decomposition (dead reckoning, t_pre = 6 s, restart at the loss)
    abl = {k: [] for k in ["poisoned", "clean_pos", "clean_vel", "clean_pos_vel"]}
    for s in seeds3:
        F = F_of(f"attack_s{s}_tp6_acc0"); kc = k_of(F, F["meta"]["t_cut"])
        gt = F["gt_p"][kc + 1:kc + 1 + N]
        for k, kw in {"poisoned": {}, "clean_pos": dict(p0=F["gt_p"][kc]), "clean_vel": dict(v0=F["gt_v"][kc]),
                      "clean_pos_vel": dict(p0=F["gt_p"][kc], v0=F["gt_v"][kc])}.items():
            abl[k].append(horizon(np.linalg.norm(recover.dead_reckon(F, kc, N, **kw) - gt, axis=1)))
    S["e3_ablation"] = {k: summ(v) for k, v in abl.items()}
    # bias-estimate error caused by the spoof, by restart point (window straddling the onset or not)
    berr = {}
    for tp, B in [(3.0, 0.0), (6.0, 0.0), (6.0, 3.0), (9.0, 0.0), (9.0, 6.0)]:
        v = []
        for s in seeds3:
            F = F_of(f"attack_s{s}_tp{tp:g}_acc0"); kc = k_of(F, F["meta"]["t_cut"]); k0 = kc - int(round(B / 0.1))
            _, b_p, _ = recover.context(F, k0)
            G = dict(F); G["gps_v"] = spoof_free_gps(F)
            _, b_c, _ = recover.context(G, k0)
            v.append(float(np.linalg.norm(b_p - b_c)))
        berr[f"{tp:g}|{B:g}"] = dict(median=float(np.median(v)), straddles=bool(tp - 5.0 < B < tp))
    S["bias_error"] = berr
    print("ablation", {k: S["e3_ablation"][k]["median"] for k in abl}, berr, flush=True)

    # ---------------- E3c rate sweep
    rate = {}
    for rt, rv in [("r0.25", 0.25), ("r1", 1.0)]:
        Hs = {m: [] for m in METHODS}; rej = []; e0 = []
        for s in range(2000, 2100):
            nm = f"attack_s{s}_tp6_acc0_{rt}"
            if not ok(nm):
                continue
            F = F_of(nm); kc = k_of(F, F["meta"]["t_cut"]); ks = k_of(F, F["meta"]["t_spoof"])
            r = run_methods(F, kc, models, kc, True)
            if r is None:
                continue
            for m in METHODS:
                Hs[m].append(horizon(r[m]))
            rej.append(bool(np.nanmax(np.maximum(F["gps_tr"][ks:kc], F["gpsv_tr"][ks:kc])) > 1.0))
            e0.append(float(np.linalg.norm(F["ekf_p"][kc] - F["gt_p"][kc])))
            fail = r["ekf2"][:50].max() > THR
            Hs.setdefault("noaid_fail", []).append(bool(fail))
        need(len(Hs["dr"]), f"rate {rt}", "rate")
        rate[rt] = {m: summ(Hs[m]) for m in METHODS}
        rate[rt]["frac_rejected_by_ekf2"] = float(np.mean(rej)); rate[rt]["ekf_err_at_cut_median"] = float(np.median(e0))
        rate[rt]["ekf2_exceeds5m_within_noaid"] = float(np.mean(Hs["noaid_fail"]))
    S["e3_rate"] = rate

    # ---------------- E4
    e4c = {}
    for s in range(2000, 2100):
        nm = f"attack_s{s}_tp0_acc1.5"
        if ok(nm):
            F = F_of(nm); kc = k_of(F, F["meta"]["t_cut"])
            r = run_methods(F, kc, models, kc, True)
            if r is not None:
                e4c[nm] = r
    need(len(e4c), "E4", "e4")
    H4 = {m: np.array([horizon(e4c[c][m]) for c in e4c]) for m in METHODS}
    e4 = {"n": len(e4c)}
    for m in METHODS:
        e4[m] = summ(H4[m]); e4[m]["inside5"] = float((H4[m] > 5.05).mean())
    for a, b in [("wm_noacc", "phy"), ("wm_noacc", "dr"), ("phy", "ekf2"), ("wm_noacc", "ekf2")]:
        e4[f"{a}-{b}"] = paired(H4[a], H4[b])
    S["e4"] = e4
    np.savez_compressed(f"{OUT}/e4_curves.npz", **{m: np.array([e4c[c][m] for c in e4c]) for m in METHODS})

    # ---------------- D: EKF2 innovation ratios, spoof window vs same window of the overt twin
    det = {}
    for tp in [3.0, 6.0, 9.0]:
        rej, mx, mx0 = [], [], []
        for s in seeds3:
            F = F_of(f"attack_s{s}_tp{tp:g}_acc0"); ks = k_of(F, F["meta"]["t_spoof"]); kc = k_of(F, F["meta"]["t_cut"])
            r = float(np.nanmax(np.maximum(F["gps_tr"][ks:kc], F["gpsv_tr"][ks:kc]))); mx.append(r); rej.append(r > 1.0)
            G = F_of(f"attack_s{s}_tp0_acc0"); kc0 = k_of(G, G["meta"]["t_cut"]); w = kc - ks
            mx0.append(float(np.nanmax(np.maximum(G["gps_tr"][kc0 - w:kc0], G["gpsv_tr"][kc0 - w:kc0]))))
        det[f"{tp:g}"] = dict(n=len(rej), frac_rejected=float(np.mean(rej)), median_max_ratio=float(np.median(mx)),
                              overt_same_window_median=float(np.median(mx0)), overt_frac_over1=float(np.mean(np.array(mx0) > 1)))
    S["ekf2_detection"] = det

    # ---------------- Figure 1 seed: twin flights whose true paths agree best before the spoof
    best = None
    for s in seeds3:
        A = F_of(f"attack_s{s}_tp0_acc0"); Bf = F_of(f"attack_s{s}_tp6_acc0")
        ta = A["meta"]["t_cut"] - 6.0; tb = Bf["meta"]["t_spoof"]
        ka, kb = k_of(A, ta), k_of(Bf, tb)
        if ka < 100 or kb < 100:
            continue
        dpos = float(np.linalg.norm(A["gt_p"][ka - 100:ka] - Bf["gt_p"][kb - 100:kb], axis=1).max())
        if best is None or dpos < best[1]:
            best = (s, dpos)
    S["fig1_seed"], S["fig1_twin_maxdiff_m"] = best
    S["n_flights_loaded"] = len(LOADED)
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
