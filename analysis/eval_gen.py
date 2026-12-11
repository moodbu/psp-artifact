# Scores whatever larger/deeper world models are checkpointed in results/genmodels.pkl against
# the paper baselines (dead reckoning, identified physics, the paper's own HID=96 world models)
# in the same E1 (healthy IMU) and E4 (accel injection) harness. Writes results/generality.json.
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, genmodels as G
from genmodels import BigWM, BigCell  # make these resolvable for unpickling genmodels.pkl

OUT = run_all.OUT


def summ(h):
    h = np.asarray(h)
    return dict(median=float(np.median(h)), q25=float(np.percentile(h, 25)),
                q75=float(np.percentile(h, 75)), inside5=float((h > 5.05).mean()), n=int(len(h)))


def eval_set(names, wms):
    base = pickle.load(open(f"{OUT}/models.pkl", "rb"))
    rows = {m: [] for m in ["dr", "phy", "wm_hybrid", "wm_noacc"]}
    big = {t: [] for t in wms}
    for nm in names:
        F = run_all.F_of(nm); kc = run_all.k_of(F, F["meta"]["t_cut"])
        r = run_all.run_methods(F, kc, base, kc, False)
        if r is None:
            continue
        for m in rows:
            rows[m].append(G.horizon(r[m]))
        for t, wm in wms.items():
            c = G.curve_big(F, kc, wm)
            big[t].append(G.horizon(c) if c is not None else G.HOR)
    H = {m: np.array(v) for m, v in rows.items()}
    H.update({t: np.array(v) for t, v in big.items()})
    return H


def med_diff(a, b):
    n = min(len(a), len(b)); d = np.asarray(a[:n]) - np.asarray(b[:n])
    return dict(median_diff=float(np.median(d)), better=float((d > 0).mean()), n=int(n))


def main():
    wms = pickle.load(open(f"{OUT}/genmodels.pkl", "rb"))
    print("checkpointed ensembles:", list(wms), flush=True)
    base = pickle.load(open(f"{OUT}/models.pkl", "rb"))
    paper_params = int(sum(p.numel() for p in base["wm_noacc"].nets[0].parameters()))

    e1_names = [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100) if run_all.ok(f"attack_s{s}_tp0_acc0")]
    e4_names = [f"attack_s{s}_tp0_acc1.5" for s in range(2000, 2100) if run_all.ok(f"attack_s{s}_tp0_acc1.5")]
    H1 = eval_set(e1_names, wms)
    print("E1 done", flush=True)
    H4 = eval_set(e4_names, wms)
    print("E4 done", flush=True)

    out = {"paper_params_per_member": paper_params,
           "iters": 700,
           "params_per_member": {t: int(G.nparams(wms[t].nets[0])) for t in wms},
           "e1": {m: summ(H1[m]) for m in H1},
           "e4": {m: summ(H4[m]) for m in H4},
           "e1_vs_dr": {t: med_diff(H1[t], H1["dr"]) for t in list(wms) + ["wm_hybrid", "wm_noacc"]},
           "e4_vs_phy": {t: med_diff(H4[t], H4["phy"]) for t in list(wms) + ["wm_hybrid", "wm_noacc"]}}
    json.dump(out, open(f"{OUT}/generality.json", "w"), indent=2)
    print("WROTE results/generality.json", flush=True)

    print(f"\npaper world model: {paper_params} params/member")
    print("E1 (healthy IMU) safe-horizon median @5m, higher=better:")
    order = ["dr", "phy", "wm_hybrid", "wm_noacc"] + list(wms)
    for m in order:
        p = f" ({out['params_per_member'][m]} params)" if m in wms else ""
        vs = out["e1_vs_dr"].get(m)
        vs_s = f"  vs dr: {vs['median_diff']:+.2f}s better={vs['better']:.2f}" if vs else ""
        print(f"   {m:14s} {out['e1'][m]['median']:.2f}s  usable5={out['e1'][m]['inside5']:.2f}{p}{vs_s}")
    print("E4 (accel injection) safe-horizon median @5m:")
    for m in order:
        vs = out["e4_vs_phy"].get(m)
        vs_s = f"  vs phy: {vs['median_diff']:+.2f}s" if vs else ""
        print(f"   {m:14s} {out['e4'][m]['median']:.2f}s  usable5={out['e4'][m]['inside5']:.2f}{vs_s}")


if __name__ == "__main__":
    main()
