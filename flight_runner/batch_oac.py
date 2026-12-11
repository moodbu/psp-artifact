import subprocess, os, json, sys, time, re, glob
import numpy as np
from concurrent.futures import ThreadPoolExecutor
# Closed-loop test of the in-EKF2 onset-aware offset correction (OAC).
# phase cal : overt flights on held-out seeds 2100-2159, statistic logged, no correction applied
# phase test: seeds 2000-2059 at tp 0/3/6/9 (constant rate) and the ramped profile, correction on
PHASE = sys.argv[1]
thr = float(open("runs_oac_thr.txt").read()) if PHASE != "cal" else None
if PHASE == "cal":
    jobs = [("attack", s, 0.0, 0.0, 0.5, 0.0, 1000.0) for s in range(2100, 2160)]
elif PHASE == "bigcal":
    # large held-out overt calibration set for the ROC threshold (log statistic, never apply)
    jobs = [("attack", s, 0.0, 0.0, 0.5, 0.0, 1000.0) for s in range(2400, 2600)]
elif PHASE == "test2":
    # clean held-out test at the ROC threshold: overt 2320-2399, 6 s spoof 2320-2379, both arms
    thr2 = float(open("runs_oac_thr2.txt").read())
    jobs = []
    for s in range(2320, 2400):
        jobs += [("attack", s, 0.0, 0.0, 0.5, 0.0, 1000.0), ("attack", s, 0.0, 0.0, 0.5, 0.0, thr2)]
    for s in range(2320, 2380):
        jobs += [("attack", s, 6.0, 0.0, 0.5, 0.0, 1000.0), ("attack", s, 6.0, 0.0, 0.5, 0.0, thr2)]
elif PHASE == "fresh":
    # confirmation on fresh seeds, both arms flown now with the same binary; the "off" arm logs the
    # statistic (threshold 1000, never applied), so each pair differs only in whether the reset is applied
    jobs = []
    for s in range(2200, 2320):
        jobs += [("attack", s, 0.0, 0.0, 0.5, 0.0, 1000.0), ("attack", s, 0.0, 0.0, 0.5, 0.0, thr)]
    for s in range(2200, 2260):
        jobs += [("attack", s, 6.0, 0.0, 0.5, 0.0, 1000.0), ("attack", s, 6.0, 0.0, 0.5, 0.0, thr)]
else:
    jobs = [("attack", s, tp, 0.0, 0.5, 0.0, thr) for tp in (0.0, 3.0, 6.0, 9.0) for s in range(2000, 2060)]
    jobs += [("attack", s, 6.0, 0.0, 0.0, 1/6, thr) for s in range(2000, 2060)]
GACC = None
def name(j):
    m,s,tp,acc,rt=j[:5]
    sfx = {"cal": "_oaccal", "test": "_oac", "bigcal": "_bigcal"}.get(PHASE)
    if sfx is None:
        off = j[6] >= 999
        sfx = ("_test2off" if off else "_test2on") if PHASE == "test2" else ("_freshoff" if off else "_freshon")
    return f"runs/{m}_s{s}_tp{tp:g}_acc{acc:g}" + ("_ramp" if j[5] else "") + sfx
free=[0,1]
import threading; lock=threading.Lock()
def work(j):
    with lock: inst=free.pop()
    try:
        out=name(j)
        if os.path.exists(out+"/meta.json") and json.load(open(out+"/meta.json")).get("ok"): return
        for attempt in range(3):
            try:
              subprocess.run([sys.executable,"run_flight.py","--inst",str(inst),"--seed",str(j[1]),"--out",out,"--mode",j[0],
                            "--tpre",str(j[2]),"--acc",str(j[3]),"--rate",str(j[4]),"--gacc",str(j[5]),"--oac","1","--oac_thr",str(j[6]),"--speed","6"],capture_output=True,timeout=150)
            except subprocess.TimeoutExpired:
              subprocess.run(["pkill","-9","-f",out+"/wd"])
            if os.path.exists(out+"/meta.json") and json.load(open(out+"/meta.json")).get("ok"): break
    except Exception as e: print("ERR",j,e,flush=True)
    finally:
        with lock: free.append(inst)
t=time.time()
with ThreadPoolExecutor(2) as ex:
    for i,_ in enumerate(ex.map(work,jobs)):
        if i%25==0: print(i,len(jobs),round(time.time()-t),flush=True)
print("done",round(time.time()-t),flush=True)
