"""Experiment E10: confirmation of the in-EKF2 correction on fresh seeds, with both arms flown
in the same batch and binary. Seeds 2200-2319 (overt) and 2200-2259 (6 s spoof) were never used
in developing or calibrating the correction. In the "off" arm the correction runs with an
unreachable threshold, so it logs its statistic but never applies a reset. Each seed is flown once
per arm, so pairs share route, mean wind, bias and cut delay but not the gust realisation.
Writes results/fresh.json."""
import os, sys, json
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, paths
from run_closedloop import score

B = 5000


def cp_ci(k, n, a=0.05):
    lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def main():
    # the threshold the "on" flights were actually flown with, as recorded in their metadata
    thr = float(json.load(open(os.path.join(paths.RUNS, "attack_s2200_tp6_acc0_freshon", "meta.json")))["oac_thr"])
    R = {"thr": thr}
    pairs = {}
    for c, tp, seeds in [("overt", 0, range(2200, 2320)), ("tp6", 6, range(2200, 2260))]:
        rows = []
        for s in seeds:
            off = score(f"attack_s{s}_tp{tp}_acc0_freshoff"); on = score(f"attack_s{s}_tp{tp}_acc0_freshon")
            if off and on and "applied" in on and "stat" in off:
                rows.append((off, on))
        pairs[c] = rows
        n = len(rows)
        f_off = np.array([o["fail"] for o, _ in rows], float); f_on = np.array([x["fail"] for _, x in rows], float)
        h_off = np.array([o["h"] for o, _ in rows]); h_on = np.array([x["h"] for _, x in rows])
        fired = np.array([x["applied"] for _, x in rows]); would = np.array([o["stat"] >= thr for o, _ in rows])
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, (B, n))
        dfail = (f_on[idx].mean(1) - f_off[idx].mean(1))
        dh = h_on - h_off
        R[c] = dict(n=n, fired=float(fired.mean()), fired_k=int(fired.sum()), fired_ci=cp_ci(int(fired.sum()), n),
                    would_fire_off=float(would.mean()),
                    fail_off=float(f_off.mean()), fail_on=float(f_on.mean()),
                    fail_diff=float(f_on.mean() - f_off.mean()),
                    fail_diff_ci=[float(np.percentile(dfail, 2.5)), float(np.percentile(dfail, 97.5))],
                    h_off=float(np.median(h_off)), h_on=float(np.median(h_on)),
                    dh=float(np.median(dh)), dh_ci=[float(np.percentile(np.median(dh[idx], 1), 2.5)), float(np.percentile(np.median(dh[idx], 1), 97.5))],
                    dh_p=float(stats.wilcoxon(h_on, h_off).pvalue) if np.any(dh != 0) else 1.0,
                    fail_on_fired=(float(f_on[fired].mean()) if fired.any() else None),
                    fail_off_matched_to_fired=(float(f_off[fired].mean()) if fired.any() else None))
        print(c, R[c], flush=True)
    # break-even share of losses preceded by a 6 s spoof, with a bootstrap over both conditions
    o, t = pairs["overt"], pairs["tp6"]
    fo_off = np.array([a["fail"] for a, _ in o], float); fo_on = np.array([b["fail"] for _, b in o], float)
    ft_off = np.array([a["fail"] for a, _ in t], float); ft_on = np.array([b["fail"] for _, b in t], float)
    rng = np.random.default_rng(1); bes = []
    for _ in range(B):
        i = rng.integers(0, len(o), len(o)); j = rng.integers(0, len(t), len(t))
        cost = fo_on[i].mean() - fo_off[i].mean(); gain = ft_off[j].mean() - ft_on[j].mean()
        bes.append(0.0 if cost <= 0 else (cost / (cost + gain) if gain > 0 else 1.0))
    cost = fo_on.mean() - fo_off.mean(); gain = ft_off.mean() - ft_on.mean()
    R["break_even"] = float(0.0 if cost <= 0 else cost / (cost + gain))
    R["break_even_ci"] = [float(np.percentile(bes, 2.5)), float(np.percentile(bes, 97.5))]
    print("break-even", R["break_even"], R["break_even_ci"], flush=True)
    json.dump(R, open(os.path.join(paths.OUT, "fresh.json"), "w"), indent=1)
    return R


if __name__ == "__main__":
    main()
