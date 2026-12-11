# Generality check for the paper's "world models do not beat dead reckoning with a healthy IMU"
# conclusion. Trains larger and deeper recurrent world models than the HID=96, single-layer,
# K=5 GRUs used in the paper, then scores them in the same E1 (overt loss) and E4 (accel
# injection) harness. No new flights: reuses the 154 clean flights for training and the same
# test seeds the paper uses. Recovery evaluation only.
import sys, os, glob, time, json, pickle
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recover, run_all, train
from recover import DT, W_WARM, F_FREE, feats

torch.set_num_threads(2)


class BigCell(nn.Module):
    """Same shape as recover.Cell but with a configurable hidden width and a configurable
    number of stacked GRU layers. layers=1, h=96 reproduces the paper's Cell."""

    def __init__(self, din=7, h=96, layers=1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, h), nn.SiLU())
        self.grus = nn.ModuleList([nn.GRUCell(h, h) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
        self.h = h
        self.layers = layers

    def forward(self, x, hs):
        # hs: (layers, B, h)
        z = self.inp(x)
        new = []
        for li, gru in enumerate(self.grus):
            z = gru(z, hs[li])
            new.append(z)
        return self.out(z), torch.stack(new, 0)


class BigWM:
    """recover.WorldModel with a BigCell. Identical training objective, warm-up, bootstrap,
    optimiser, schedule and free-run loss; only the network capacity changes."""

    def __init__(self, kind, K=5, hid=96, layers=1, bias_in=False):
        self.kind, self.K, self.hid, self.layers = kind, K, hid, layers
        self.use_acc = kind != "noacc"
        self.res = kind == "hybrid"
        # bias_in gives the network the same context-window accelerometer-bias estimate that
        # bias-aware dead reckoning uses, as two extra input features, so the learned model is
        # not handicapped relative to DR when the IMU is healthy.
        self.bias_in = bias_in
        self.din = 9 if bias_in else 7

    def fit(self, flights, iters=700, seed=0, log=print):
        X = [feats(F, self.use_acc) for F in flights]
        V = [F["ekf_v"] for F in flights]
        A = [F["acc10"] for F in flights]
        allx = np.concatenate([np.concatenate([x, v], 1) for x, v in zip(X, V)])
        self.mx, self.sx = allx.mean(0), allx.std(0) + 1e-6
        dv = np.concatenate([(v[1:] - v[:-1]) - (DT * a[1:] if self.res else 0) for v, a in zip(V, A)])
        self.sdv = dv.std(0) + 1e-6
        L = W_WARM + F_FREE
        lens = np.array([len(x) for x in X])
        lo = (W_WARM + 6) if self.bias_in else 1       # context needs a window before the start
        if self.bias_in:                                # standardise the bias feature
            gb = np.random.default_rng(seed)
            samp = []
            for _ in range(600):
                f = gb.integers(0, len(flights)); s = gb.integers(lo, lens[f] - L)
                samp.append(np.nan_to_num(recover.context(flights[f], int(s))[1]))
            samp = np.array(samp); self.mb, self.sb = samp.mean(0), samp.std(0) + 1e-6
        mxv = torch.tensor(self.mx[5:], dtype=torch.float32)
        sxv = torch.tensor(self.sx[5:], dtype=torch.float32)
        sdv = torch.tensor(self.sdv, dtype=torch.float32)
        self.nets = []
        for k in range(self.K):
            torch.manual_seed(seed * 100 + k)
            g = np.random.default_rng(seed * 100 + k)
            boot = g.integers(0, len(X), len(X))
            net = BigCell(din=self.din, h=self.hid, layers=self.layers)
            opt = torch.optim.Adam(net.parameters(), 2e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
            for it in range(iters):
                fi = boot[g.integers(0, len(X), 96)]
                st = np.array([g.integers(lo, lens[f] - L) for f in fi])
                xb = torch.tensor(np.stack([(X[f][s:s + L] - self.mx[:5]) / self.sx[:5] for f, s in zip(fi, st)]).astype(np.float32))
                vb = torch.tensor(np.stack([V[f][s:s + L] for f, s in zip(fi, st)]).astype(np.float32))
                ab = torch.tensor(np.stack([A[f][s:s + L] for f, s in zip(fi, st)]).astype(np.float32)) * (DT if self.res else 0.0)
                vp = torch.tensor(np.stack([V[f][s - 1] for f, s in zip(fi, st)]).astype(np.float32))
                if self.bias_in:
                    bb = np.stack([(np.nan_to_num(recover.context(flights[f], int(s))[1]) - self.mb) / self.sb for f, s in zip(fi, st)]).astype(np.float32)
                    bb = torch.tensor(bb)
                h = torch.zeros(net.layers, len(fi), net.h)
                ltf = 0.0; lfr = 0.0
                for j in range(L):
                    inp = [xb[:, j], (vp - mxv) / sxv] + ([bb] if self.bias_in else [])
                    d, h = net(torch.cat(inp, 1), h)
                    vn = vp + ab[:, j] + d * sdv
                    if j < W_WARM:
                        ltf = ltf + (((vn - vb[:, j]) / sdv) ** 2).mean(); vp = vb[:, j]
                    else:
                        lfr = lfr + ((vn - vb[:, j]) ** 2).mean(); vp = vn
                loss = ltf / W_WARM + 4.0 * lfr / F_FREE
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            log(f"{self.kind} h{self.hid} L{self.layers} bias{int(self.bias_in)} member {k}: free-run MSE {lfr.item() / F_FREE:.4f}")
            net.eval(); self.nets.append(net)
        return self

    @torch.no_grad()
    def rollout(self, F, k0, n):
        X = (feats(F, self.use_acc) - self.mx[:5]) / self.sx[:5]
        V = F["ekf_v"]; Acc = F["acc10"] * (DT if self.res else 0.0)
        bias_std = None
        if self.bias_in:
            bias_std = ((np.nan_to_num(recover.context(F, k0)[1]) - self.mb) / self.sb).astype(np.float32)
        out = np.empty((self.K, n, 2))
        for k, net in enumerate(self.nets):
            h = torch.zeros(net.layers, 1, net.h)
            for j in range(k0 - W_WARM + 1, k0 + 1):
                x = np.concatenate([X[j], (V[j - 1] - self.mx[5:]) / self.sx[5:]] + ([bias_std] if self.bias_in else []))
                _, h = net(torch.tensor(x[None], dtype=torch.float32), h)
            v = V[k0].copy(); p = F["ekf_p"][k0].copy()
            for j in range(n):
                i = k0 + 1 + j
                x = np.concatenate([X[i], (v - self.mx[5:]) / self.sx[5:]] + ([bias_std] if self.bias_in else []))
                d, h = net(torch.tensor(x[None], dtype=torch.float32), h)
                vn = v + Acc[i] + d.numpy()[0] * self.sdv
                p = p + 0.5 * (v + vn) * DT; v = vn
                out[k, j] = p
        return out


def nparams(net):
    return sum(p.numel() for p in net.parameters())


THR, HOR = run_all.THR, run_all.HOR
Nh = run_all.N


def horizon(err):
    bad = np.where(err > THR)[0]
    return (bad[0] + 1) * 0.1 if len(bad) else HOR


def curve_big(F, k0, wm):
    """Safe-horizon error curve (||mean rollout - ground truth||) for one big world model."""
    n_tot = (k0 - k0) + Nh
    if k0 + Nh >= len(F["t10"]):
        return None
    gt = F["gt_p"][k0 + 1:k0 + 1 + n_tot]
    R = wm.rollout(F, k0, n_tot)
    return np.linalg.norm(R.mean(0) - gt, axis=1)[-Nh:]


if __name__ == "__main__":
    t0 = time.time()
    clean = sorted(os.path.basename(d) for d in glob.glob(f"{run_all.RUNS}/clean_s*") if run_all.ok(os.path.basename(d)))
    CL = [train.trim(run_all.F_of(c)) for c in clean]
    log = lambda m: print(m, round(time.time() - t0), "s", flush=True)
    print("clean flights", len(CL), flush=True)

    # (name, hidden, layers, bias_in, kinds). iters=700 matches the paper's own models (train.py).
    # biasin: the best-effort baseline (explicit accelerometer-bias input, like dead reckoning).
    # big / deep: the capacity check. Trained for 700 iterations, more than the paper's own
    # world models (train.py uses 500), so the larger models are if anything favoured.
    configs = [("biasin", 96, 1, True, ["hybrid"]),
               ("big", 256, 1, False, ["hybrid", "noacc"]),
               ("deep", 160, 2, False, ["hybrid", "noacc"])]
    ckpt = f"{run_all.OUT}/genmodels.pkl"
    wms = pickle.load(open(ckpt, "rb")) if os.path.exists(ckpt) else {}
    for cname, hid, layers, bias_in, kinds in configs:
        for kind in kinds:
            tag = f"{cname}_{kind}"
            if tag in wms:                      # resume: skip ensembles already trained
                print("skip (cached)", tag, flush=True); continue
            wm = BigWM(kind, K=5, hid=hid, layers=layers, bias_in=bias_in).fit(CL, iters=700, seed=0, log=log)
            wms[tag] = wm
            pickle.dump(wms, open(ckpt, "wb"))  # checkpoint after each ensemble
            print(tag, "params/member", nparams(wm.nets[0]), "CHECKPOINTED", flush=True)
    print("all ensembles trained; run eval_gen.py to score", round(time.time() - t0), "s", flush=True)
