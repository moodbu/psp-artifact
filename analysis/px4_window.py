"""PX4's actual dead-reckoning trust window, read from the logs (needs the ULog files).

For each flight: the time from the GNSS cut until EKF2 publishes xy_valid = false
(vehicle_local_position), and until commander switches to the blind-land failsafe (nav_state 12).
Then the share of flights whose EKF2 error left 5 m while PX4 still reported a valid position.
Writes results/px4_window.json."""
import os, sys, json
import numpy as np
from pyulog import ULog
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all, paths


def window(name):
    d = os.path.join(paths.RUNS, name)
    if not run_all.ok(name) or not os.path.exists(os.path.join(d, "flight.ulg")):
        return None
    u = ULog(os.path.join(d, "flight.ulg"), ["vehicle_local_position", "vehicle_status"])
    t_cut = json.load(open(os.path.join(d, "meta.json")))["t_cut"]
    out = {}
    for ds in u.data_list:
        t = ds.data["timestamp"] / 1e6          # boot time, the same time base as t_cut and extract.py
        if ds.name == "vehicle_local_position":
            bad = np.where((t > t_cut) & (ds.data["xy_valid"] == 0))[0]
            out["invalid"] = float(t[bad[0]] - t_cut) if len(bad) else None
        if ds.name == "vehicle_status":
            bl = np.where((t > t_cut) & (ds.data["nav_state"] == 12))[0]
            out["blind_land"] = float(t[bl[0]] - t_cut) if len(bl) else None
    F = run_all.F_of(name); kc = run_all.k_of(F, t_cut)
    e = np.linalg.norm(F["ekf_p"][kc + 1:kc + 251] - F["gt_p"][kc + 1:kc + 251], axis=1)
    w = out.get("invalid")
    if w is not None:
        n = int(round(w / 0.1))
        out["left_in_window"] = bool(e[:max(n, 1)].max() > 5.0)
    out["left_in_5s"] = bool(e[:50].max() > 5.0)
    return out


def main():
    groups = {"overt": [f"attack_s{s}_tp0_acc0" for s in range(2000, 2100)],
              "tp3": [f"attack_s{s}_tp3_acc0" for s in range(2000, 2060)],
              "tp6": [f"attack_s{s}_tp6_acc0" for s in range(2000, 2100)],
              "tp9": [f"attack_s{s}_tp9_acc0" for s in range(2000, 2060)],
              "ramp6": [f"attack_s{s}_tp6_acc0_ramp" for s in range(2000, 2100)]}
    R = {}
    for g, names in groups.items():
        rows = [x for x in (window(n) for n in names) if x and x.get("invalid") is not None]
        R[g] = dict(n=len(rows), invalid_median=float(np.median([r["invalid"] for r in rows])),
                    invalid_iqr=[float(np.percentile([r["invalid"] for r in rows], q)) for q in (25, 75)],
                    blind_land_median=float(np.median([r["blind_land"] for r in rows if r.get("blind_land") is not None])),
                    left_in_window=float(np.mean([r["left_in_window"] for r in rows])),
                    left_in_5s=float(np.mean([r["left_in_5s"] for r in rows])))
        print(g, R[g], flush=True)
    json.dump(R, open(os.path.join(paths.OUT, "px4_window.json"), "w"), indent=1)
    return R


if __name__ == "__main__":
    main()
