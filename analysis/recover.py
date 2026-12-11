"""Recovery estimators replayed on PX4 SITL logs (horizontal plane, 10 Hz).

Every method starts at a restart index k0 from the EKF2 state logged there and then
runs without GPS. All context (IMU bias, disturbance) is estimated from the 5 s of raw
GPS velocity that end at k0, exactly what a defender has at that moment.
"""
import numpy as np
import torch
import torch.nn as nn

DT = 0.1
W = 50          # 5 s context window
torch.set_num_threads(2)


def context(F, k0, w=W):
    gv = F["gps_v"]
    v_end = np.nanmean(gv[k0 - 4:k0 + 1], 0); v_st = np.nanmean(gv[k0 - w - 4:k0 - w + 1], 0)
    a_gps = (v_end - v_st) / (w * DT)
    sl = slice(k0 - w - 1, k0 - 1)
    bias = F["acc10"][sl].mean(0) - a_gps
    return a_gps, bias, sl


# ---------------------------------------------------------------- dead reckoning
def dead_reckon(F, k0, n, bias=None, p0=None, v0=None, ctx_k=None):
    if bias is None:
        _, bias, _ = context(F, k0 if ctx_k is None else ctx_k)
    p = (F["ekf_p"][k0] if p0 is None else p0).copy(); v = (F["ekf_v"][k0] if v0 is None else v0).copy()
    out = np.empty((n, 2))
    for j in range(n):
        a = F["acc10"][k0 + 1 + j] - bias
        vn = v + a * DT; p = p + 0.5 * (v + vn) * DT; v = vn
        out[j] = p
    return out


# ---------------------------------------------------------------- identified physics
class Physics:
    """a_xy = cT * thrust_xy - cD * v_xy + d, with (cT, cD) identified by least squares on
    clean flights (target: derivative of the GPS-aided EKF2 velocity) and d a disturbance
    observer frozen from the 5 s context window."""

    def fit(self, flights):
        """Least squares with a per-flight, per-axis intercept, so that each flight's mean
        wind does not bias the drag coefficient."""
        A, y = [], []
        nf = len(flights)
        for i, F in enumerate(flights):
            v = F["ekf_v"]; dv = (v[1:] - v[:-1]) / DT
            for ax in range(2):
                X = np.zeros((len(dv), 2 + 2 * nf))
                X[:, 0] = F["thrust_xy"][1:, ax]; X[:, 1] = -v[:-1, ax]; X[:, 2 + 2 * i + ax] = 1
                A.append(X); y.append(dv[:, ax])
        coef = np.linalg.lstsq(np.concatenate(A), np.concatenate(y), rcond=None)[0]
        self.cT, self.cD = float(coef[0]), float(coef[1])
        return self

    def model(self, F, idx, v):
        return self.cT * F["thrust_xy"][idx] - self.cD * v

    def rollout(self, F, k0, n, p0=None, v0=None, ctx_k=None):
        a_gps, _, sl = context(F, k0 if ctx_k is None else ctx_k)
        idx = np.arange(sl.start, sl.stop)
        d = a_gps - self.model(F, idx, F["ekf_v"][idx - 1]).mean(0)
        p = (F["ekf_p"][k0] if p0 is None else p0).copy(); v = (F["ekf_v"][k0] if v0 is None else v0).copy()
        out = np.empty((n, 2))
        for j in range(n):
            a = self.model(F, k0 + 1 + j, v) + d
            vn = v + a * DT; p = p + 0.5 * (v + vn) * DT; v = vn
            out[j] = p
        return out


# ---------------------------------------------------------------- recurrent world model
W_WARM, F_FREE, HID = 50, 100, 96


class Cell(nn.Module):
    def __init__(self, din=7, h=HID):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, h), nn.SiLU())
        self.gru = nn.GRUCell(h, h)
        self.out = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
        self.h = h

    def forward(self, x, h):
        h = self.gru(self.inp(x), h)
        return self.out(h), h


def feats(F, use_acc):
    acc = F["acc10"] if use_acc else np.zeros_like(F["acc10"])
    return np.concatenate([F["thrust_xy"], F["S10"][:, None], acc], 1)  # (n,5), velocity appended live


class WorldModel:
    """kind: 'pure' (reads IMU), 'hybrid' (IMU prior + learned residual), 'noacc' (no IMU)."""

    def __init__(self, kind, K=5):
        self.kind, self.K = kind, K
        self.use_acc = kind != "noacc"; self.res = kind == "hybrid"

    def fit(self, flights, iters=700, seed=0, log=print):
        X = [feats(F, self.use_acc) for F in flights]; V = [F["ekf_v"] for F in flights]; A = [F["acc10"] for F in flights]
        allx = np.concatenate([np.concatenate([x, v], 1) for x, v in zip(X, V)])
        self.mx, self.sx = allx.mean(0), allx.std(0) + 1e-6
        dv = np.concatenate([(v[1:] - v[:-1]) - (DT * a[1:] if self.res else 0) for v, a in zip(V, A)])
        self.sdv = dv.std(0) + 1e-6
        L = W_WARM + F_FREE
        lens = np.array([len(x) for x in X])
        mxv = torch.tensor(self.mx[5:], dtype=torch.float32); sxv = torch.tensor(self.sx[5:], dtype=torch.float32)
        sdv = torch.tensor(self.sdv, dtype=torch.float32)
        self.nets = []
        for k in range(self.K):
            torch.manual_seed(seed * 100 + k); g = np.random.default_rng(seed * 100 + k)
            boot = g.integers(0, len(X), len(X))
            net = Cell(); opt = torch.optim.Adam(net.parameters(), 2e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
            for it in range(iters):
                fi = boot[g.integers(0, len(X), 96)]
                st = np.array([g.integers(1, lens[f] - L) for f in fi])
                xb = torch.tensor(np.stack([(X[f][s:s + L] - self.mx[:5]) / self.sx[:5] for f, s in zip(fi, st)]).astype(np.float32))
                vb = torch.tensor(np.stack([V[f][s:s + L] for f, s in zip(fi, st)]).astype(np.float32))
                ab = torch.tensor(np.stack([A[f][s:s + L] for f, s in zip(fi, st)]).astype(np.float32)) * (DT if self.res else 0.0)
                vp = torch.tensor(np.stack([V[f][s - 1] for f, s in zip(fi, st)]).astype(np.float32))
                h = torch.zeros(len(fi), net.h); ltf = 0.0; lfr = 0.0
                for j in range(L):
                    d, h = net(torch.cat([xb[:, j], (vp - mxv) / sxv], 1), h)
                    vn = vp + ab[:, j] + d * sdv
                    if j < W_WARM:
                        ltf = ltf + (((vn - vb[:, j]) / sdv) ** 2).mean(); vp = vb[:, j]
                    else:
                        lfr = lfr + ((vn - vb[:, j]) ** 2).mean(); vp = vn
                loss = ltf / W_WARM + 4.0 * lfr / F_FREE
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            log(f"{self.kind} member {k}: free-run velocity MSE {lfr.item() / F_FREE:.4f}")
            net.eval(); self.nets.append(net)
        return self

    @torch.no_grad()
    def rollout(self, F, k0, n):
        """Returns (K, n, 2) positions, one rollout per member."""
        X = (feats(F, self.use_acc) - self.mx[:5]) / self.sx[:5]
        V = F["ekf_v"]; Acc = F["acc10"] * (DT if self.res else 0.0)
        out = np.empty((self.K, n, 2))
        for k, net in enumerate(self.nets):
            h = torch.zeros(1, net.h)
            for j in range(k0 - W_WARM + 1, k0 + 1):            # teacher-forced warm-up on logged history
                x = np.concatenate([X[j], (V[j - 1] - self.mx[5:]) / self.sx[5:]])
                _, h = net(torch.tensor(x[None], dtype=torch.float32), h)
            v = V[k0].copy(); p = F["ekf_p"][k0].copy()
            for j in range(n):
                i = k0 + 1 + j
                x = np.concatenate([X[i], (v - self.mx[5:]) / self.sx[5:]])
                d, h = net(torch.tensor(x[None], dtype=torch.float32), h)
                vn = v + Acc[i] + d.numpy()[0] * self.sdv
                p = p + 0.5 * (v + vn) * DT; v = vn
                out[k, j] = p
        return out


# ---------------------------------------------------------------- onset-localised rollback (defence)
def locate_onset(F, k_cut, search_s=15.0, h=10, thr=0.45):
    """Change-point test for a GNSS velocity step that the IMU does not explain.
    r = cumsum((gps_v_j - gps_v_{j-1}) - acc_j * DT) is the GNSS-minus-inertial velocity
    residual. Around each candidate k we fit offset + slope (bias drift) + step over +-1 s
    and take the step size. A constant-rate spoof adds a step equal to its rate.
    Threshold 0.45 m/s gives about 5% alarms on clean histories in our data.
    Returns (restart index 1 s before the onset, best step, onset index or None)."""
    gv = F["gps_v"]; acc = F["acc10"]
    e = np.nan_to_num((gv[1:] - gv[:-1]) - acc[1:] * DT)
    c = np.concatenate([[np.zeros(2)], np.cumsum(e, 0)])
    lo = max(int(k_cut - search_s / DT), W + 20); best, kb = 0.0, None
    for k in range(lo, k_cut - h):
        idx = np.arange(k - h, k + h)
        A = np.stack([np.ones(len(idx)), idx - k, (idx >= k).astype(float)], 1)
        coef = np.linalg.lstsq(A, c[idx], rcond=None)[0]
        s_ = float(np.linalg.norm(coef[2]))
        if s_ > best:
            best, kb = s_, k
    if kb is None or best < thr:
        return k_cut, best, None
    return max(kb - int(1.0 / DT), W + 10), best, kb
