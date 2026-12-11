"""Second airframe (2 kg, KDV 2.0). Re-fits the physics model on this
vehicle's clean flights and reproduces the dose-response: EKF2, bias-aware dead reckoning and
identified physics across 0/3/6/9 s spoofs. Writes results/v2.json."""
import os, sys, glob, json
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, recover, paths

N = 250
def trim(F):
    air = np.where(F["alt"] > 5)[0]; sl = slice(air[0] + 50, air[-1])
    return {k: (v[sl] if isinstance(v, np.ndarray) and len(v) == len(F["t10"]) else v) for k, v in F.items()}
def boot(x, n=2000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x)
    return [float(np.percentile([np.median(x[r.integers(0,len(x),len(x))]) for _ in range(n)], q)) for q in (2.5, 97.5)]

def score(name, phy):
    if not run_all.ok(name): return None
    F = run_all.F_of(name); kc = run_all.k_of(F, F["meta"]["t_cut"])
    if kc + N >= len(F["t10"]): return None
    gt = F["gt_p"][kc+1:kc+1+N]
    e = {"ekf2": np.linalg.norm(F["ekf_p"][kc+1:kc+1+N]-gt, axis=1),
         "dr": np.linalg.norm(recover.dead_reckon(F, kc, N)-gt, axis=1),
         "phy": np.linalg.norm(phy.rollout(F, kc, N)-gt, axis=1)}
    out = {"seed": F["meta"]["seed"], "err_loss": float(np.linalg.norm(F["ekf_p"][kc]-F["gt_p"][kc]))}
    for m, ev in e.items():
        b = np.where(ev > 5)[0]; out[m] = (b[0]+1)*0.1 if len(b) else N*0.1
        out[m+"_fail"] = bool(ev[:50].max() > 5)
    return out

def main():
    # fit physics on the clean, GNSS-aided segment before the cut in the overt flights
    CL = []
    for s_ in range(3000, 3040):
        nm = f"attack_s{s_}_tp0_acc0_v2"
        if not run_all.ok(nm): continue
        F = run_all.F_of(nm); kc = run_all.k_of(F, F["meta"]["t_cut"])
        air = np.where(F["alt"] > 5)[0]
        lo = air[0] + 50 if len(air) else 50
        sl = slice(lo, kc - 5)
        if sl.stop - sl.start < 50: continue
        CL.append({k: (v[sl] if isinstance(v, np.ndarray) and len(v) == len(F["t10"]) else v) for k, v in F.items()})
    phy = recover.Physics().fit(CL)
    R = {"n_fit": len(CL), "cT": phy.cT, "cD": phy.cD}
    print("v2 physics fit on", len(CL), "pre-cut segments, cT %.3f cD %.3f" % (phy.cT, phy.cD), flush=True)
    rows = {}
    for tp in [0, 3, 6, 9]:
        rr = [score(f"attack_s{s}_tp{tp}_acc0_v2", phy) for s in range(3000, 3060)]
        rr = [r for r in rr if r]; rows[tp] = rr
        R[f"tp{tp}"] = {"n": len(rr), "err_loss": float(np.median([r["err_loss"] for r in rr]))}
        for m in ["ekf2", "dr", "phy"]:
            h = np.array([r[m] for r in rr])
            R[f"tp{tp}"][m] = {"median": float(np.median(h)), "ci": boot(h), "fail": float(np.mean([r[m+"_fail"] for r in rr]))}
        print(tp, R[f"tp{tp}"]["n"], {m: R[f"tp{tp}"][m]["median"] for m in ["ekf2","dr","phy"]},
              "errloss", round(R[f"tp{tp}"]["err_loss"],2), flush=True)
    # matched overt -> 6 s loss, by seed
    by = {tp: {r["seed"]: r for r in rows[tp]} for tp in rows}
    common = sorted(set(by[0]) & set(by[6]))
    R["matched_n"] = len(common)
    for m in ["ekf2", "dr", "phy"]:
        d = np.array([by[6][s][m] - by[0][s][m] for s in common])
        R[f"match6_{m}"] = {"median": float(np.median(d)), "ci": boot(d),
                            "p": float(stats.wilcoxon(d).pvalue) if np.any(d!=0) else 1.0}
    json.dump(R, open(os.path.join(paths.OUT, "v2.json"), "w"), indent=1)
    print("matched6 EKF2", R["match6_ekf2"]["median"], R["match6_ekf2"]["ci"], flush=True)
    return R

if __name__ == "__main__":
    main()
