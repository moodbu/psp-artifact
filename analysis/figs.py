import re
# Paper figures from results/summary.json, results/*.npz and the flight logs.
import glob as _glob, os, pathlib, sys, json
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.environ.get("PSP_CODE", os.getcwd()))
import paths, run_all
import extract

apply_figure_style(sizes=(8, 7, 7))
S = json.load(open(os.path.join(paths.OUT, "summary.json")))
FIG = os.path.join(paths.PAPER, "figs"); os.makedirs(FIG, exist_ok=True)
COL = {"ekf2": "#1f3b73", "dr": "#d08a1f", "phy": "#b03a48", "wm_hybrid": "#3c8d7a", "wm_noacc": "#7a5ea8"}
NAME = {"ekf2": "PX4 EKF2", "dr": "IMU dead reckoning", "phy": "Identified physics", "wm_hybrid": "Hybrid world model", "wm_noacc": "World model, no accel."}
M = ["ekf2", "dr", "phy", "wm_hybrid"]
checks = {}


def check(fig, path, w):
    fig.savefig(path)
    found = render_check(fig, final_width_in=w, min_pt=6.5)
    checks[os.path.basename(path)] = {k: v for k, v in found.items() if v}
    plt.close(fig)


# ---------- Figure 1: one flight, overt vs stealthy
seed = S["fig1_seed"]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=[1, 1.35]))
for tp, ls, lab in [(0, "-", "overt GNSS loss"), (6, "-", "6 s stealthy spoof first")]:
    F = run_all.F_of(f"attack_s{seed}_tp{tp}_acc0")
    kc = int(np.searchsorted(F["t10"], F["meta"]["t_cut"])); k0 = kc - 120; k1 = kc + 100
    c = COL["ekf2"] if tp == 0 else COL["phy"]
    ax[0].plot(F["gt_p"][k0:k1, 1], F["gt_p"][k0:k1, 0], color=c, lw=1.6)
    ax[0].plot(F["ekf_p"][k0:k1, 1], F["ekf_p"][k0:k1, 0], color=c, lw=1.0, ls="--")
    ax[0].plot(F["gt_p"][kc, 1], F["gt_p"][kc, 0], "o", color=c, ms=4)
    t = (F["t10"][k0:k1] - F["t10"][kc])
    ax[1].plot(t, np.linalg.norm(F["ekf_p"][k0:k1] - F["gt_p"][k0:k1], axis=1), color=c, lw=1.4, label=lab)
ax[0].set_xlabel("east (m)"); ax[0].set_ylabel("north (m)"); ax[0].set_aspect("equal", adjustable="datalim")
ax[0].set_title("solid: true path, dashed: EKF2")
ax[1].axhline(5, color="0.5", lw=0.8, ls=":"); ax[1].axvspan(0, 5, color="0.9", zorder=0)
ax[1].text(0.2, 0.93, "PX4 still trusts\nthe estimate (5 s)", transform=ax[1].get_xaxis_transform(), va="top", fontsize=7, color="0.35")
ax[1].set_xlabel("time from GNSS loss (s)"); ax[1].set_ylabel("EKF2 position error (m)")
ax[1].set_title("same seed: route, mean wind, IMU bias"); ax[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.78))
ax[1].set_ylim(0, 20); ax[1].margins(x=0.02)
panel_letter(ax[0], "a"); panel_letter(ax[1], "b")
# Methods:
# 1. Two PX4 SITL flights with the same seed: same route, mean wind, bias and cut delay (gusts differ).
# 2. Overt run: GNSS removed at t = 0. Stealthy run: 0.5 m/s position spoof for 6 s, then GNSS removed.
# 3. EKF2 position is the logged vehicle_local_position, truth is the SIH ground truth.
# 4. The shaded band is EKF2_NOAID_TOUT (5 s), the time PX4 keeps flying on the estimate.
check(fig, f"{FIG}/fig1_example.png", 7.0)

# ---------- Figure 2: dose-response
fig, ax = plt.subplots(figsize=(3.4, 2.5))
tps = [0, 3, 6, 9]
for m in M:
    md = [S["e3"][f"{tp}|0.0"][m]["median"] for tp in tps]
    lo = [S["e3"][f"{tp}|0.0"][m]["ci"][0] for tp in tps]; hi = [S["e3"][f"{tp}|0.0"][m]["ci"][1] for tp in tps]
    ax.errorbar(np.array(tps) + {"ekf2": -0.24, "dr": -0.08, "phy": 0.08, "wm_hybrid": 0.24}[m], md,
                yerr=[np.array(md) - lo, np.array(hi) - md], color=COL[m], marker="o", ms=3.5, lw=1.2, capsize=2, label=NAME[m])
ax.axhline(5, color="0.5", lw=0.8, ls=":"); ax.text(9.4, 5.2, "PX4 trust window", ha="right", va="bottom", fontsize=7, color="0.35")
ax.set_xticks(tps); ax.set_xlabel("undetected spoof before GNSS loss, $t_\\mathrm{pre}$ (s)")
ax.set_ylabel("median safe horizon (s)"); ax.set_ylim(0, None); ax.margins(x=0.06)
ax.legend(loc="upper right", fontsize=7)
# Methods:
# 1. Seeds flown at every t_pre (matched, not sample-paired), spoof rate 0.5 m/s.
# 2. Safe horizon: time from GNSS loss until horizontal error first exceeds 5 m (capped at 25 s).
# 3. Each estimator restarts from EKF2's state at the moment GNSS is lost (no rollback).
# 4. Points are medians, bars are 95% bootstrap intervals over flights.
check(fig, f"{FIG}/fig2_dose.png", 3.4)

# ---------- Figure 3: rollback depth
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
for ax, m in zip(axs, ["dr", "phy", "wm_hybrid"]):
    for tp, shade in [(3, 0.65), (6, 0.35), (9, 0.0)]:
        Bs = [0.0, 0.5, 3.0, 6.0, 9.0]
        y = [S["e3"][f"{tp}|{B}"][m]["median"] for B in Bs]
        c = plt.matplotlib.colors.to_rgb(COL[m]); c = tuple(ci + (1 - ci) * shade for ci in c)
        ax.plot(Bs, y, "-o", ms=3, color=c, lw=1.2, label=f"$t_\\mathrm{{pre}}$ = {tp} s")
        orc = S["e3"].get(f"{tp}|oracle", {}).get(m)
        if orc:
            ax.plot([tp + 1.0], [orc["median"]], marker="*", ms=8, color=c, ls="")
        ons = S["e3"].get(f"{tp}|onset", {}).get(m)
        if ons:
            ax.plot([-0.9], [ons["median"]], marker="s", ms=4, color=c, ls="")
    base = S["e3"]["0|0.0"][m]["median"]
    ax.axhline(base, color="0.5", lw=0.8, ls=":")
    ax.set_title(NAME[m]); ax.set_xlabel("rollback depth B (s)")
    ax.set_xticks([0, 3, 6, 9]); ax.margins(x=0.08)
axs[0].set_ylabel("median safe horizon (s)")
axs[0].legend(loc="upper left", fontsize=6.5)
axs[2].text(0.98, 0.88, "dotted: no spoof\nstar: oracle onset\nsquare: estimated onset", transform=axs[2].transAxes, ha="right", va="top", fontsize=6.5, color="0.3")
for a, l in zip(axs, "abc"):
    panel_letter(a, l)
# Methods:
# 1. Same matched seeds as Figure 2. Each estimator restarts B seconds before GNSS loss and rolls forward without GNSS.
# 2. Its bias and disturbance context comes from the 5 s of GNSS data ending at the restart point.
# 3. Oracle (star, drawn at B = t_pre + 1 s): restart 0.1 s before the true spoof onset.
# 4. Estimated onset (square, drawn left of B = 0): restart 1 s before a change point in GNSS-vs-IMU velocity.
check(fig, f"{FIG}/fig3_rollback.png", 7.0)

# ---------- Figure 4: decomposition (dead reckoning)
fig, ax = plt.subplots(figsize=(3.4, 2.1))
keys = ["poisoned", "clean_pos", "clean_vel", "clean_pos_vel"]
labs = ["both\npoisoned", "clean\nposition", "clean\nvelocity", "both\nclean"]
vals = [S["e3_ablation"][k]["median"] for k in keys]
lo = [S["e3_ablation"][k]["ci"][0] for k in keys]; hi = [S["e3_ablation"][k]["ci"][1] for k in keys]
x = np.arange(len(keys))
ax.bar(x, vals, 0.6, color=COL["dr"], yerr=[np.array(vals) - lo, np.array(hi) - vals], capsize=2, error_kw=dict(lw=0.8))
ax.set_xticks(x); ax.set_xticklabels(labs)
ax.set_ylabel("median safe horizon (s)")
ax.axhline(S["e3"]["0|0.0"]["dr"]["median"], color="0.4", lw=0.8, ls=":")
ax.set_xlim(-0.5, 4.3)
ax.text(4.25, S["e3"]["0|0.0"]["dr"]["median"], "no\nspoof", ha="right", va="bottom", fontsize=7, color="0.35")
# Methods:
# 1. Matched seeds with a 6 s, 0.5 m/s spoof before GNSS loss, dead reckoning restarted at the loss.
# 2. The poisoned EKF2 position and/or velocity at the loss is replaced by the ground-truth value.
# 3. Bias estimate unchanged (it is unaffected by a constant-rate spoof when the window lies inside the spoof).
# 4. Bars are medians over flights, error bars 95% bootstrap intervals. Dotted line: same seeds, overt loss.
check(fig, f"{FIG}/fig4_ablation.png", 3.4)

# ---------- Figure 5: survival, E1 and E4
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
E1 = np.load(os.path.join(paths.OUT, "e1_curves.npz")); names = E1["names"]
test = np.array([int(n.split("_s")[1].split("_")[0]) < 2100 for n in names])
E4 = np.load(os.path.join(paths.OUT, "e4_curves.npz"))
tt = np.arange(0, 25.01, 0.1)
def H(E):
    return np.array([((np.where(e > 5)[0][0] + 1) * 0.1) if (e > 5).any() else 25.0 for e in E])
for ax, (D, sel, title, ms) in zip(axs, [(E1, test, "GNSS loss, IMU healthy", M), (E4, None, "GNSS loss + accelerometer injection", M + ["wm_noacc"])]):
    for m in ms:
        h = H(D[m] if sel is None else D[m][sel])
        ax.plot(tt, [(h > t).mean() for t in tt], color=COL[m], lw=1.3, label=NAME[m])
    ax.axvline(5, color="0.5", lw=0.8, ls=":"); ax.set_title(title); ax.set_xlabel("time from GNSS loss (s)")
    ax.set_xlim(0, 25)
axs[0].set_ylabel("flights still within 5 m"); axs[1].legend(loc="upper right", fontsize=6.5)
panel_letter(axs[0], "a"); panel_letter(axs[1], "b")
# Methods:
# 1. (a) test flights with overt GNSS loss (seeds 2000-2099), (b) flights with GNSS loss plus a 1.5 m/s^2 accelerometer injection.
# 2. Each curve is the fraction of flights whose horizontal error has not yet exceeded 5 m.
# 3. Dotted line: PX4's 5 s dead-reckoning window.
check(fig, f"{FIG}/fig5_survival.png", 7.0)
print(json.dumps(checks, indent=1))

# ---------------------------------------------------------------- Fig. 6: onset-aware offset correction
D = json.load(open(os.path.join(paths.OUT, "defence.json")))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw=dict(width_ratios=[1.1, 1.3], wspace=0.35))
tps = [0, 3, 6, 9]; cs = ["tp0", "tp3", "tp6", "tp9"]
SHORT = {"dr": "DR", "phy": "physics"}
for m, base in [("dr", "dr"), ("phy", "phy")]:
    for suf, ls, mk, lab in [("", "-", "o", SHORT[base]), ("_oac", "--", "s", SHORT[base] + " + correction")]:
        md = [D[c][f"{m}{suf}@5"]["median"] for c in cs]
        lo = [D[c][f"{m}{suf}@5"]["ci"][0] for c in cs]; hi = [D[c][f"{m}{suf}@5"]["ci"][1] for c in cs]
        ax[0].errorbar(np.array(tps) + (0.12 if suf else -0.12), md, yerr=[np.array(md) - lo, np.array(hi) - md],
                       color=COL[base], ls=ls, marker=mk, ms=3.5, lw=1.2, capsize=2,
                       mfc=("white" if suf else COL[base]), label=lab)
ax[0].set_xticks(tps); ax[0].set_xlabel("undetected spoof before GNSS loss (s)")
ax[0].set_ylabel("median safe horizon (s)"); ax[0].set_ylim(0, 12); ax[0].set_yticks([0, 2, 4, 6, 8])
ax[0].legend(loc="upper left", bbox_to_anchor=(0.03, 1.0), fontsize=6.5, handlelength=2.4, ncol=2, columnspacing=0.8)
panel_letter(ax[0], "a")
labs = ["overt", "3 s", "6 s", "9 s", "6 s\nramped rate"]; cc = cs + ["ramp6"]
x = np.arange(len(cc))
b0 = [100 * D[c]["dr_usable5"] for c in cc]; b1 = [100 * D[c]["dr_oac_usable5"] for c in cc]
ax[1].bar(x - 0.19, b0, 0.36, color=COL["dr"], label="dead reckoning")
ax[1].bar(x + 0.19, b1, 0.36, color="white", edgecolor=COL["dr"], hatch="////", lw=0.8, label="+ correction")
ax[1].set_xticks(x); ax[1].set_xticklabels(labs)
ax[1].set_ylabel("flights within 5 m for 5 s (%)"); ax[1].set_ylim(0, 105)
ax[1].legend(loc="upper right", fontsize=6.5)
panel_letter(ax[1], "b")
check(fig, f"{FIG}/fig6_defence.png", 7.0)
print(json.dumps(checks, default=str))

# ---------------------------------------------------------------- Fig. 7: kinematic horizon model
M = json.load(open(os.path.join(paths.OUT, "model.json")))
rows = json.load(open(os.path.join(paths.OUT, "model_rows.json")))
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.35))
CC = {"tp0": ("overt", "#4d4d4d"), "tp3": ("3 s", "#9ecae1"), "tp6": ("6 s", "#3182bd"),
      "tp9": ("9 s", "#08306b"), "ramp6": ("6 s ramped", "#d95f02")}
rng = np.random.default_rng(0)
for c, (lab, col) in CC.items():
    sub = [r for r in rows if r["est"] == "dr" and r["cond"] == c]
    x = np.array([r["pred@5"] for r in sub]) + rng.uniform(-0.04, 0.04, len(sub))
    y = np.array([r["act@5"] for r in sub]) + rng.uniform(-0.04, 0.04, len(sub))
    ax[0].scatter(x, y, s=6, color=col, alpha=0.7, lw=0, label=lab)
ax[0].plot([0, 26], [0, 26], color="0.6", lw=0.8, ls=":")
ax[0].set_xlim(0, 26); ax[0].set_ylim(0, 26)
ax[0].set_xlabel("predicted horizon (s)"); ax[0].set_ylabel("measured horizon (s)")
ax[0].legend(loc="lower right", fontsize=6.5, markerscale=2, handletextpad=0.2)
ax[0].set_title("dead reckoning, 5 m corridor, per flight", fontsize=7.5)
panel_letter(ax[0], "a")
MK = {"2": "v", "5": "o", "10": "s"}; EC = {"ekf2": COL["ekf2"], "dr": COL["dr"], "dr_oac": "#7a4a00"}
EL = {"ekf2": "EKF2", "dr": "DR", "dr_oac": "DR + correction"}
for e in ["ekf2", "dr", "dr_oac"]:
    for t in ["2", "5", "10"]:
        xs = [M[f"{e}@{t}|{c}"]["pred"] for c in CC]; ys = [M[f"{e}@{t}|{c}"]["act"] for c in CC]
        ax[1].scatter(xs, ys, s=14, marker=MK[t], facecolor=(EC[e] if t != "10" else "white"), edgecolor=EC[e], lw=0.8)
ax[1].plot([0, 14], [0, 14], color="0.6", lw=0.8, ls=":")
ax[1].set_xlim(0, 14); ax[1].set_ylim(0, 14)
ax[1].set_xlabel("predicted median horizon (s)"); ax[1].set_ylabel("measured median horizon (s)")
from matplotlib.lines import Line2D
hs = [Line2D([], [], ls="", marker="o", color=EC[e], ms=4, label=EL[e]) for e in EC]
hs += [Line2D([], [], ls="", marker=MK[t], mfc=("0.4" if t != "10" else "white"), mec="0.4", ms=4, label=f"{t} m") for t in MK]
ax[1].legend(handles=hs, loc="upper left", fontsize=6.5, ncol=2, handletextpad=0.2, columnspacing=0.8)
_core = float(re.search(r"ModCoreRsq\}\{([0-9.]+)", open(os.path.join(paths.PAPER, "numbers.tex")).read()).group(1))
ax[1].text(13.6, 0.6, f"$R^2$ = {_core:.2f} (26 non-redundant cells)\n$R^2$ = {M['cells_r2']:.2f} (all 45 cells)", ha="right", fontsize=6.5)
ax[1].set_title("all conditions, medians", fontsize=7.5)
panel_letter(ax[1], "b")
check(fig, f"{FIG}/fig7_model.png", 7.0)
print(json.dumps(checks, default=str))
