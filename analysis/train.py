# Trains the models used in the paper: identified physics and two GRU world-model ensembles.
# Reproduces the training run that produced results/models.pkl (150 clean flights, seeds 1000-1149).
# Airborne part: from 5 s after the vehicle first exceeds 5 m altitude to its last sample above 5 m.
import sys, os, glob, time, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract, recover, run_all

def trim(F):
    air = np.where(F["alt"] > 5)[0]; sl = slice(air[0] + 50, air[-1])
    return {k: (v[sl] if isinstance(v, np.ndarray) and len(v) == len(F["t10"]) else v) for k, v in F.items()}

if __name__ == "__main__":
    t0 = time.time()
    clean = sorted(os.path.basename(d) for d in glob.glob(f"{run_all.RUNS}/clean_s*") if run_all.ok(os.path.basename(d)))
    CL = [trim(run_all.F_of(c)) for c in clean]   # ULog if present, else the processed arrays
    print("clean flights", len(CL), "airborne steps", sum(len(F["t10"]) for F in CL))
    models = {"phy": recover.Physics().fit(CL)}            # per-flight intercepts, cT and cD shared
    print("physics cT %.3f cD %.3f" % (models["phy"].cT, models["phy"].cD))
    for kind in ["hybrid", "noacc"]:                       # K = 5 members, GRU 96, seed 0
        models["wm_" + kind] = recover.WorldModel(kind).fit(CL, iters=500, seed=0,
                                                            log=lambda m: print(m, round(time.time() - t0), flush=True))
    models["_clean"] = clean
    pickle.dump(models, open(f"{run_all.OUT}/models.pkl", "wb"))
    print("saved", round(time.time() - t0), "s")
