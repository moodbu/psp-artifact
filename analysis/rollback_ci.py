"""Paired per-seed bootstrap CIs for the rollback comparisons quoted in the text:
oracle restart minus no rollback, and 3 s rollback minus no rollback, after 3 and 6 s spoofs.
Writes results/rollback_ci.json."""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, paths

METHODS = ["dr", "phy", "wm_hybrid", "wm_noacc"]


def main():
    S = json.load(open(os.path.join(paths.OUT, "summary.json")))
    models = pickle.load(open(os.path.join(paths.OUT, "models.pkl"), "rb"))
    seeds = S["e3_seeds"]; R = {"n": len(seeds)}
    for tp in [3.0, 6.0]:
        H = {opt: {m: [] for m in METHODS} for opt in ["0", "3", "oracle"]}
        for s in seeds:
            F = run_all.F_of(f"attack_s{s}_tp{tp:g}_acc0"); kc = run_all.k_of(F, F["meta"]["t_cut"])
            for opt in H:
                k0 = kc if opt == "0" else (kc - 30 if opt == "3" else run_all.k_of(F, F["meta"]["t_spoof"]) - 1)
                r = run_all.run_methods(F, k0, models, kc, opt == "0")
                for m in METHODS:
                    H[opt][m].append(run_all.horizon(r[m]))
        for m in METHODS:
            for opt in ["3", "oracle"]:
                d = np.array(H[opt][m]) - np.array(H["0"][m])
                R[f"{tp:g}|{opt}|{m}"] = dict(median_diff=float(np.median(d)), ci=run_all.boot_ci(d),
                                              better=float((d > 0).mean()), worse=float((d < 0).mean()))
        print(tp, {k: (round(v["median_diff"], 2), [round(x, 2) for x in v["ci"]]) for k, v in R.items() if k.startswith(f"{tp:g}|")}, flush=True)
    json.dump(R, open(os.path.join(paths.OUT, "rollback_ci.json"), "w"), indent=1)
    return R


if __name__ == "__main__":
    main()
