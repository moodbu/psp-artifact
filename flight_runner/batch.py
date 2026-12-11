import subprocess, os, json, sys, time
from concurrent.futures import ThreadPoolExecutor
jobs=[]
for s in range(1000,1150): jobs.append(("clean",s,0.0,0.0,0.5))
for s in range(2000,2100):
    jobs.append(("attack",s,0.0,0.0,0.5)); jobs.append(("attack",s,6.0,0.0,0.5))
for s in range(2100,2200): jobs.append(("attack",s,0.0,0.0,0.5))
for s in range(2000,2060): jobs.append(("attack",s,3.0,0.0,0.5)); jobs.append(("attack",s,9.0,0.0,0.5))
for s in range(2000,2100): jobs.append(("attack",s,0.0,1.5,0.5))
for s in range(2000,2040): jobs.append(("attack",s,6.0,0.0,0.25)); jobs.append(("attack",s,6.0,0.0,1.0))
def name(j):
    m,s,tp,acc,rt=j
    return f"runs/{m}_s{s}_tp{tp:g}_acc{acc:g}" + ("" if rt == 0.5 else f"_r{rt:g}")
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
                            "--tpre",str(j[2]),"--acc",str(j[3]),"--rate",str(j[4]),"--speed","6"],capture_output=True,timeout=150)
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
