import subprocess, os, json, sys, time
from concurrent.futures import ThreadPoolExecutor
# Second spoof profile: offset rate grows from 0 at 1/6 m/s^2, so the offset at the GNSS loss (3 m)
# matches the 6 s constant-rate spoof on the same seeds.
jobs=[("attack",s,6.0,0.0,0.0) for s in range(2000,2100)]
GACC=1/6
def name(j):
    m,s,tp,acc,rt=j
    return f"runs/{m}_s{s}_tp{tp:g}_acc{acc:g}_ramp"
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
                            "--tpre",str(j[2]),"--acc",str(j[3]),"--rate",str(j[4]),"--gacc",str(GACC),"--speed","6"],capture_output=True,timeout=150)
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
