import subprocess, os, json, sys, time
from concurrent.futures import ThreadPoolExecutor
# Second airframe: a 2 kg, draggier quad (KDV 2.0 vs 1.0), larger arms and inertia, T_max scaled to keep
# thrust-to-weight ~2.4. Tests whether warm-start poisoning and the recovery results hold on a different
# vehicle, and in particular whether the identified-physics result survives a different drag coefficient.
V2 = "SIH_MASS=2.0,SIH_IXX=0.08,SIH_IYY=0.08,SIH_IZZ=0.12,SIH_T_MAX=12.0,SIH_L_ROLL=0.35,SIH_L_PITCH=0.35,SIH_KDV=2.0,SIH_KDW=0.05"
jobs  = [("attack", s, 0.0) for s in range(3000, 3040)]   # overt and 6 s first (the headline comparison)
jobs += [("attack", s, 6.0) for s in range(3000, 3040)]
jobs += [("attack", s, 3.0) for s in range(3000, 3030)]   # smaller dose-curve points
jobs += [("attack", s, 9.0) for s in range(3000, 3030)]
INSTS = [2, 3]

def name(j):
    m, s, tp = j
    return (f"runs/clean_s{s}_v2" if m == "clean" else f"runs/attack_s{s}_tp{tp:g}_acc0_v2")

def one(inst, j):
    m, s, tp = j; out = name(j)
    if os.path.exists(out + "/meta.json"):
        try:
            if json.load(open(out + "/meta.json")).get("ok"): return True
        except Exception: pass
    args = ["python3", "run_flight.py", "--inst", str(inst), "--seed", str(s), "--out", out,
            "--mode", m, "--tpre", str(tp), "--acc", "0", "--rate", "0.5", "--speed", "6", "--extra", V2]
    for _ in range(3):
        try:
            subprocess.run(args, timeout=200, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(out + "/meta.json") and json.load(open(out + "/meta.json")).get("ok"): return True
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-9", "-f", f"bin/px4 -i {inst}"], stderr=subprocess.DEVNULL)
        time.sleep(1)
    return False

def worker(inst, chunk):
    for j in chunk: one(inst, j)

n = len(jobs); done = 0
chunks = {i: jobs[k::len(INSTS)] for k, i in enumerate(INSTS)}
with ThreadPoolExecutor(len(INSTS)) as ex:
    futs = [ex.submit(worker, i, chunks[i]) for i in INSTS]
    for f in futs: f.result()
ok = sum(1 for j in jobs if os.path.exists(name(j)+"/meta.json") and json.load(open(name(j)+"/meta.json")).get("ok"))
print("done", ok, "/", n)
