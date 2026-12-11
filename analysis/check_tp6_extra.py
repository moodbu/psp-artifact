# Replication check: EKF2 after a 6 s spoof on seeds 2060-2099, which are not part of the matched set.
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import run_all, paths
def H(err):
    b = np.where(err > 5)[0]; return (b[0] + 1) * 0.1 if len(b) else 25.0
h, f = [], []
for s in range(2060, 2100):
    d = f"{paths.RUNS}/attack_s{s}_tp6_acc0"
    if not run_all.ok(os.path.basename(d)): continue
    F = run_all.F_of(os.path.basename(d)); kc = int(np.searchsorted(F["t10"], F["meta"]["t_cut"]))
    e = np.linalg.norm(F["ekf_p"][kc+1:kc+251, :2] - F["gt_p"][kc+1:kc+251, :2], axis=1)
    h.append(H(e)); f.append(bool(e[:50].max() > 5))
json.dump({"n": len(h), "median": float(np.median(h)), "fail_noaid": float(np.mean(f))}, open(os.path.join(paths.OUT, "tp6_extra.json"), "w"))
