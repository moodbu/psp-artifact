"""Extract one PX4 SITL flight log into compact numpy arrays.

Grids: 250 Hz (IMU rate, for dead reckoning) and 10 Hz (models, metrics).
Frames: PX4 local NED. Horizontal only for recovery (altitude stays on the baro).
"""
import json
import numpy as np
from pyulog import ULog

G = 9.80665


def quat_to_R(q):
    """q (n,4) w,x,y,z body->NED  ->  R (n,3,3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def load(path):
    u = ULog(path + "/flight.ulg")
    m = json.load(open(path + "/meta.json"))
    D = {}
    for d in u.data_list:
        if d.multi_id == 0:
            D[d.name] = d.data
    return u, D, m


def interp(t, ts, y):
    return np.interp(t, ts, y)


def extract(path):
    u, D, m = load(path)
    sc = D["sensor_combined"]
    t_imu = sc["timestamp"] / 1e6
    gt = D["vehicle_local_position_groundtruth"]; tg = gt["timestamp"] / 1e6
    lp = D["vehicle_local_position"]; tl = lp["timestamp"] / 1e6
    att = D["vehicle_attitude"]; ta = att["timestamp"] / 1e6
    mot = D["actuator_motors"]; tm = mot["timestamp"] / 1e6
    gps = D["sensor_gps"]; tgp = gps["timestamp"] / 1e6
    # 250 Hz grid on IMU timestamps
    q = np.stack([interp(t_imu, ta, att[f"q[{i}]"]) for i in range(4)], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    R = quat_to_R(q)
    f_b = np.stack([sc[f"accelerometer_m_s2[{i}]"] for i in range(3)], 1)
    a_ned = np.einsum("nij,nj->ni", R, f_b) + np.array([0, 0, G])
    dt_imu = np.diff(t_imu, prepend=t_imu[0])
    # 10 Hz grid
    t10 = np.arange(np.ceil(t_imu[0] * 10) / 10 + 0.1, t_imu[-1] - 0.1, 0.1)
    def at10(ts, y):
        return np.interp(t10, ts, y)
    gt_p = np.stack([at10(tg, gt["x"]), at10(tg, gt["y"])], 1)
    gt_v = np.stack([at10(tg, gt["vx"]), at10(tg, gt["vy"])], 1)
    ekf_p = np.stack([at10(tl, lp["x"]), at10(tl, lp["y"])], 1)
    ekf_v = np.stack([at10(tl, lp["vx"]), at10(tl, lp["vy"])], 1)
    ekf_valid = at10(tl, lp["xy_valid"].astype(float)) > 0.5
    # mean IMU-derived horizontal acceleration over each 0.1 s step (ending at t10)
    k1 = np.searchsorted(t_imu, t10, side="right"); k0 = np.searchsorted(t_imu, t10 - 0.1, side="right")
    cs = np.concatenate([[np.zeros(3)], np.cumsum(a_ned, 0)])
    acc10 = (cs[k1] - cs[k0]) / np.maximum(k1 - k0, 1)[:, None]
    acc10 = acc10[:, :2]
    # thrust feature: sum of motor commands times horizontal part of thrust direction (-R[:,2])
    S = sum(mot[f"control[{i}]"] for i in range(4))
    S10 = at10(tm, np.nan_to_num(S))
    R10 = quat_to_R(np.stack([at10(ta, att[f"q[{i}]"]) for i in range(4)], 1) /
                    np.linalg.norm(np.stack([at10(ta, att[f"q[{i}]"]) for i in range(4)], 1), axis=1, keepdims=True))
    thr_dir = -R10[:, :2, 2]                              # horizontal components of the thrust axis
    thrust_xy = S10[:, None] * thr_dir
    # raw GPS velocity (spoofed when spoofed), held between fixes, NaN after the cut
    gv = np.stack([gps["vel_n_m_s"], gps["vel_e_m_s"]], 1)
    gidx = np.searchsorted(tgp, t10) - 1
    gps_v = np.where((gidx >= 0)[:, None], gv[np.clip(gidx, 0, None)], np.nan)
    gps_age = np.where(gidx >= 0, t10 - tgp[np.clip(gidx, 0, None)], np.inf)
    gps_v[gps_age > 0.5] = np.nan
    # EKF2 GPS innovation test ratios (>1 means EKF2 rejected the GPS sample)
    it = D.get("estimator_innovation_test_ratios")
    if it is not None:
        ti = it["timestamp"] / 1e6
        gps_tr = np.maximum(at10(ti, np.nan_to_num(it["gps_hpos[0]"])), at10(ti, np.nan_to_num(it["gps_hpos[1]"])))
        gpsv_tr = np.maximum(at10(ti, np.nan_to_num(it["gps_hvel[0]"])), at10(ti, np.nan_to_num(it["gps_hvel[1]"])))
    else:
        gps_tr = gpsv_tr = np.full(len(t10), np.nan)
    alt = -np.interp(t10, tg, gt["z"])
    return dict(meta=m, t_imu=t_imu, a_imu=a_ned[:, :2], dt_imu=dt_imu, t10=t10, gt_p=gt_p, gt_v=gt_v,
                ekf_p=ekf_p, ekf_v=ekf_v, ekf_valid=ekf_valid, acc10=acc10, thrust_xy=thrust_xy, S10=S10,
                gps_v=gps_v, gps_tr=gps_tr, gpsv_tr=gpsv_tr, alt=alt)
