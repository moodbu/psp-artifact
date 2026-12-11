"""Choose the in-EKF2 detector threshold from a ROC on a large held-out overt set,
instead of the 95th percentile of 60 flights. Statistic is logged in each flight's px4.log.
Calibration overt: fresh seeds 2200-2279 (tp0, both arms). Test overt: fresh 2280-2319 + oaccal 2100-2159.
Spoofed: 2000-2059 (oac tp3/6/9) and 2200-2259 (fresh tp6). Writes results/roc.json."""
import os, sys, re, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths

def stat(d):
    p = os.path.join(d, "px4.log")
    if not os.path.exists(p): return None
    m = re.search(r"OAC stat ([0-9.]+)", open(p).read())
    return float(m.group(1)) if m else None

def collect(pats):
    out = []
    for pat in pats:
        for d in glob.glob(os.path.join(paths.RUNS, pat)):
            s = stat(d)
            if s is not None: out.append(s)
    return np.array(out)

# calibration overt (held out, never used as test)
# calibration: fresh overt seeds 2200-2279 (both arms are overt tp0)
cal_overt = collect(["attack_s220*_tp0_acc0_fresh*", "attack_s221*_tp0_acc0_fresh*",
                     "attack_s222*_tp0_acc0_fresh*", "attack_s223*_tp0_acc0_fresh*",
                     "attack_s224*_tp0_acc0_fresh*", "attack_s225*_tp0_acc0_fresh*",
                     "attack_s226*_tp0_acc0_fresh*", "attack_s227*_tp0_acc0_fresh*"])
# test overt: fresh seeds 2200-2319, both arms are tp0 overt
test_overt = collect(["attack_s228*_tp0_acc0_fresh*", "attack_s229*_tp0_acc0_fresh*",
                      "attack_s230*_tp0_acc0_fresh*", "attack_s231*_tp0_acc0_fresh*",
                      "attack_s21[0-5]*_tp0_acc0_oaccal"])
# spoofed (6 s) test
test_spoof6 = collect(["attack_s200*_tp6_acc0_oac", "attack_s201*_tp6_acc0_oac", "attack_s202*_tp6_acc0_oac",
                        "attack_s203*_tp6_acc0_oac", "attack_s204*_tp6_acc0_oac", "attack_s205*_tp6_acc0_oac",
                        "attack_s22[0-5]*_tp6_acc0_freshon", "attack_s22[0-5]*_tp6_acc0_freshoff"])
test_spoof3 = collect(["attack_s20*_tp3_acc0_oac"])
test_spoof9 = collect(["attack_s20*_tp9_acc0_oac"])

R = {"n_cal_overt": len(cal_overt), "n_test_overt": len(test_overt),
     "n_spoof6": len(test_spoof6), "n_spoof3": len(test_spoof3), "n_spoof9": len(test_spoof9)}

# threshold at target false-alarm rate on the CALIBRATION overt set
for target in [0.05, 0.10]:
    thr = float(np.quantile(cal_overt, 1 - target))
    R[f"thr_fa{int(target*100)}"] = thr
    R[f"test_fa{int(target*100)}"] = float((test_overt >= thr).mean())
    R[f"det6_fa{int(target*100)}"] = float((test_spoof6 >= thr).mean())
    R[f"det3_fa{int(target*100)}"] = float((test_spoof3 >= thr).mean())
    R[f"det9_fa{int(target*100)}"] = float((test_spoof9 >= thr).mean())

# full ROC (on test overt vs test 6 s spoof)
ths = np.linspace(0.2, 0.8, 121)
fa = [float((test_overt >= t).mean()) for t in ths]
det = [float((test_spoof6 >= t).mean()) for t in ths]
# AUC by trapezoid over fa
R["auc6"] = float((test_spoof6[:, None] > test_overt[None, :]).mean())  # Mann-Whitney U, matches the CI
R["roc"] = {"thr": ths.tolist(), "fa": fa, "det6": det}
R["cal_overt_stats"] = dict(median=float(np.median(cal_overt)), p95=float(np.quantile(cal_overt, .95)), p90=float(np.quantile(cal_overt, .90)))

# operating point at exactly 5% false alarms on the held-out test overt set (detector's intrinsic point)
thr_grid = np.linspace(0.25, 0.7, 901)
fa_t = np.array([(test_overt >= t).mean() for t in thr_grid])
k = int(np.argmin(np.abs(fa_t - 0.05)))
R["thr_testfa5"] = float(thr_grid[k]); R["det6_testfa5"] = float((test_spoof6 >= thr_grid[k]).mean())
R["det3_testfa5"] = float((test_spoof3 >= thr_grid[k]).mean()); R["det9_testfa5"] = float((test_spoof9 >= thr_grid[k]).mean())
# bootstrap CI on AUC
rng = np.random.default_rng(0); aucs = []
for _ in range(2000):
    o = test_overt[rng.integers(0,len(test_overt),len(test_overt))]
    sp = test_spoof6[rng.integers(0,len(test_spoof6),len(test_spoof6))]
    aucs.append((sp[:,None] > o[None,:]).mean())
R["auc6_ci"] = [float(np.percentile(aucs,2.5)), float(np.percentile(aucs,97.5))]

json.dump(R, open(os.path.join(paths.OUT, "roc.json"), "w"), indent=1)
for k in ["n_cal_overt","n_test_overt","n_spoof6","thr_fa5","test_fa5","det6_fa5","thr_fa10","test_fa10","det6_fa10","auc6","auc6_ci","thr_testfa5","det6_testfa5","det3_testfa5","det9_testfa5"]:
    print(k, round(R[k],4) if isinstance(R[k],float) else R[k])
