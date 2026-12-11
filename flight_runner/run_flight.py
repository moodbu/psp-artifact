"""Run one PX4 SITL (SIH quadrotor) flight with optional GPS spoof / cut and
accelerometer injection. Writes the ulog and a meta.json into out_dir.

usage: python3 run_flight.py --inst 0 --seed 5 --out runs/x --mode clean|attack
       [--tpre 6] [--rate 0.5] [--acc 0] [--speed 4]
"""
import argparse, json, math, os, random, shutil, signal, subprocess, sys, time
from pymavlink import mavutil

BUILD = os.environ.get("PSP_PX4_BUILD", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "px4", "build", "px4_sitl_default"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="clean")
    ap.add_argument("--tpre", type=float, default=0.0)
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--acc", type=float, default=0.0)
    ap.add_argument("--oac", type=int, default=0, help="enable in-EKF2 offset correction")
    ap.add_argument("--oac_thr", type=float, default=1000.0)
    ap.add_argument("--gacc", type=float, default=0.0, help="spoof offset rate change (m/s^2)")
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--extra", default="", help="extra start-up parameters, NAME=VALUE,NAME=VALUE (e.g. the second airframe)")
    ap.add_argument("--post", type=float, default=28.0, help="seconds to fly after the GPS cut")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = os.path.abspath(a.out)
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    wdir = os.path.join(out, "wd"); os.makedirs(wdir)

    wmag = rng.uniform(0, 4); wang = rng.uniform(0, 2 * math.pi)
    meta = dict(seed=a.seed, mode=a.mode, tpre=a.tpre, rate=a.rate, acc=a.acc, gacc=a.gacc, oac=a.oac, oac_thr=a.oac_thr, extra=a.extra,
                wind_n=wmag * math.cos(wang), wind_e=wmag * math.sin(wang), wind_sig=1.0, acc_bsd=0.10,
                spoof_dir_deg=rng.uniform(0, 360))
    params = {
        "SIH_SEED": a.seed, "SIH_WIND_N": meta["wind_n"], "SIH_WIND_E": meta["wind_e"],
        "SIH_WIND_SIG": meta["wind_sig"], "SIH_ACC_BSD": meta["acc_bsd"],
        "COM_RC_IN_MODE": 4, "NAV_RCL_ACT": 0, "NAV_DLL_ACT": 0, "COM_ARM_WO_GPS": 0,
        "SDLOG_MODE": 1, "SDLOG_PROFILE": 0, "MPC_XY_CRUISE": 4.0, "MIS_TAKEOFF_ALT": 20.0,
        "COM_DISARM_PRFLT": -1, "SIM_BAT_DRAIN": 1200, "COM_LOW_BAT_ACT": 0, "SIM_BAT_MIN_PCT": 80, "EKF2_REQ_GPS_H": 2.0, "ATK_GPS_DIR": meta["spoof_dir_deg"], "ATK_GPS_RATE": a.rate, "ATK_GPS_ACC": a.gacc, "OAC_EN": a.oac, "OAC_THR": a.oac_thr,
    }
    for kv in filter(None, a.extra.split(",")):
        name, val = kv.split("="); params[name] = float(val)
    pf = os.path.join(out, "params.sh")
    with open(pf, "w") as f:
        for k, v in params.items():
            f.write(f"param set {k} {v}\n")
    env = dict(os.environ, PX4_SYS_AUTOSTART="10040", PX4_SIMULATOR="sihsim", PX4_SIM_MODEL="sihsim_quadx",
               PX4_SIM_SPEED_FACTOR=str(a.speed), RUN_PARAMS=pf, HEADLESS="1")
    log = open(os.path.join(out, "px4.log"), "w")
    proc = subprocess.Popen([f"{BUILD}/bin/px4", "-i", str(a.inst), "-d", "-w", wdir,
                             "-s", f"{BUILD}/etc/init.d-posix/rcS", f"{BUILD}/etc"],
                            stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    ok = False
    try:
        m = mavutil.mavlink_connection(f"udpin:127.0.0.1:{14540 + a.inst}", source_system=255)
        m.wait_heartbeat(timeout=60)
        tsys = m.target_system

        def boot_s():
            msg = m.recv_match(type="SYSTEM_TIME", blocking=True, timeout=10)
            return msg.time_boot_ms / 1000.0

        def setp(name, val):
            for _ in range(5):
                m.mav.param_set_send(tsys, 1, name.encode(), float(val), mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
                r = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=3)
                if r and r.param_id.strip("\x00") == name:
                    return True
            return False

        # wait for EKF / GPS ready (home position)
        t_wait = time.time()
        while time.time() - t_wait < 120:
            hb = m.recv_match(type="HOME_POSITION", blocking=True, timeout=2)
            if hb:
                break
            m.mav.command_long_send(tsys, 1, mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE, 0, 242, 0, 0, 0, 0, 0, 0)
        # mission: takeoff + 6 random waypoints in an 80 m box at 20 m
        home = None
        for _ in range(12):
            home = m.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=5)
            if home is not None and home.lat != 0:
                break
        if home is None:
            raise RuntimeError("no GLOBAL_POSITION_INT")
        lat0, lon0 = home.lat / 1e7, home.lon / 1e7
        R = 6371000.0
        wps = [(0.0, 0.0)] + [(rng.uniform(-40, 40), rng.uniform(-40, 40)) for _ in range(6)]
        items = []
        for i, (n, e) in enumerate(wps):
            lat = lat0 + math.degrees(n / R); lon = lon0 + math.degrees(e / (R * math.cos(math.radians(lat0))))
            cmd = mavutil.mavlink.MAV_CMD_NAV_TAKEOFF if i == 0 else mavutil.mavlink.MAV_CMD_NAV_WAYPOINT
            items.append((cmd, int(lat * 1e7), int(lon * 1e7)))
        meta["waypoints_ne"] = wps
        m.mav.mission_count_send(tsys, 1, len(items), 0)
        sent = 0
        t_m = time.time()
        while time.time() - t_m < 30:
            req = m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"], blocking=True, timeout=5)
            if req is None:
                continue
            if req.get_type() == "MISSION_ACK":
                break
            s = req.seq
            cmd, la, lo = items[s]
            m.mav.mission_item_int_send(tsys, 1, s, mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, cmd,
                                        0, 1, 0, 0, 0, float("nan"), la, lo, 20.0, 0)
        # arm + mission
        for _ in range(20):
            m.mav.command_long_send(tsys, 1, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0, 1, 4, 4, 0, 0, 0, 0)  # AUTO.MISSION
            m.mav.command_long_send(tsys, 1, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
            hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=3)
            if hb and hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED:
                break
            time.sleep(0.5)
        t_arm = boot_s(); meta["t_arm"] = t_arm
        # wait until airborne high enough
        while True:
            gp = m.recv_match(type="GLOBAL_POSITION_INT", blocking=True, timeout=10)
            if gp and gp.relative_alt > 15000:
                break
        t_now = boot_s()
        if a.mode == "clean":
            t_end = t_now + 75
        else:
            t_cut = t_now + rng.uniform(20, 30)
            meta["t_cut"] = t_cut
            if a.tpre > 0:
                meta["t_spoof"] = t_cut - a.tpre
                setp("ATK_GPS_T0", t_cut - a.tpre)
            setp("ATK_GPS_TCUT", t_cut)
            if a.acc > 0:
                setp("ATK_ACC_AMP", a.acc); setp("ATK_ACC_T0", t_cut)
            t_end = t_cut + a.post
        while boot_s() < t_end:
            m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        ok = True
    except Exception as ex:
        meta["error"] = repr(ex)
    finally:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        try:
            proc.wait(timeout=15)
        except Exception:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    logs = []
    for root, _, fs in os.walk(os.path.join(wdir, "log")):
        logs += [os.path.join(root, f) for f in fs if f.endswith(".ulg")]
    if logs:
        shutil.move(sorted(logs)[-1], os.path.join(out, "flight.ulg"))
    meta["ok"] = ok and bool(logs)
    shutil.rmtree(wdir, ignore_errors=True)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps({k: meta.get(k) for k in ["ok", "t_cut", "error"]}))


if __name__ == "__main__":
    main()
