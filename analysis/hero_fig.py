# Figure 1 (hero / overview): the whole warm-start-poisoning episode on one time axis.
# Top strip: the GNSS innovation test ratio stays far below EKF2's rejection gate through the
# spoof, so the drift is never flagged. Main panel: EKF2's horizontal error for a spoofed loss
# (red) against an overt loss of the same seed (blue), with the three phases marked, the poisoned
# start at the loss, and the safe horizon shrinking from the overt case to a few seconds.
# Style matches figs.py (same palette, same sci-core-figure-style helpers and render check).
import glob as _glob, os, pathlib, sys, json
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd())
import paths, run_all

apply_figure_style(sizes=(8, 7, 7))
S = json.load(open(os.path.join(paths.OUT, "summary.json")))
FIG = os.path.join(paths.PAPER, "figs"); os.makedirs(FIG, exist_ok=True)
C_EKF, C_SPOOF, C_GATE = "#1f3b73", "#b03a48", "#555555"
META = "#555555"
seed = S.get("fig1_seed", 2000)


def err_series(tp):
    F = run_all.F_of(f"attack_s{seed}_tp{tp}_acc0")
    kc = int(np.searchsorted(F["t10"], F["meta"]["t_cut"]))
    t = (F["t10"] - F["t10"][kc])            # time relative to the loss
    e = np.linalg.norm(F["ekf_p"] - F["gt_p"], axis=1)
    return F, kc, t, e


Fs, kc, ts, es = err_series(6)               # spoofed
Fo, kco, to, eo = err_series(0)              # overt, same seed
t_on = Fs["t10"][kc] - Fs["meta"]["t_spoof"]  # seconds of spoof before loss (positive)
x0, x1 = -(t_on + 3.0), 11.0                  # show 3 s of normal flight before onset

fig = plt.figure(figsize=(7.1, 3.5))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 3.2], hspace=0.12)
axg = fig.add_subplot(gs[0])                  # innovation ratio strip
ax = fig.add_subplot(gs[1], sharex=axg)       # error timeline

# ---- phase bands (drawn behind everything)
for a in (axg, ax):
    a.axvspan(x0, -t_on, color="#000000", alpha=0.035, lw=0)          # normal
    a.axvspan(-t_on, 0.0, color=C_SPOOF, alpha=0.07, lw=0)            # stealthy spoof
    a.axvspan(0.0, x1, color="#000000", alpha=0.06, lw=0)            # recovery / GNSS denied

# ---- top: GNSS innovation test ratio stays under the gate
m = (ts >= x0) & (ts <= 0.02)
axg.plot(ts[m], np.nan_to_num(Fs["gps_tr"])[m], color=C_SPOOF, lw=1.4)
axg.axhline(1.0, color=C_GATE, lw=1.0, ls=(0, (4, 3)))
axg.text(x0 + 0.2, 1.0, "rejection gate", color=C_GATE, va="bottom", ha="left", fontsize=7)
axg.text(-t_on / 2, 0.52, "spoof stays under the gate — never flagged", color=C_SPOOF,
         ha="center", va="center", fontsize=7)
axg.set_ylim(0, 1.25); axg.set_yticks([0, 1])
axg.set_ylabel("innov.\nratio", fontsize=7)
plt.setp(axg.get_xticklabels(), visible=False)
set_frame(axg, "open")

# ---- main: EKF2 error, spoofed vs overt
mo = (to >= x0) & (to <= x1)
ax.plot(to[mo], eo[mo], color=C_EKF, lw=1.6, label="overt GNSS loss")
ms = (ts >= x0) & (ts <= x1)
ax.plot(ts[ms], es[ms], color=C_SPOOF, lw=1.8, label="6 s undetected spoof, then loss")
ax.axhline(5.0, color=META, lw=1.0, ls=":")
ax.text(x0 + 0.3, 5.15, "5 m corridor", color=META, ha="left", va="bottom", fontsize=7)
ax.axvline(0.0, color="#000000", lw=0.9)
ax.axvspan(0.0, 5.0, color=C_EKF, alpha=0.05, lw=0)                   # trust window (5 s)

# poisoned start marker
e_loss = es[np.searchsorted(ts, 0.0)]
ax.plot([0], [e_loss], "o", color=C_SPOOF, ms=5, zorder=5)
ax.annotate("poisoned start\n(≈ 3 m off at loss)", xy=(0, e_loss), xytext=(-t_on + 0.1, 6.4),
            color=C_SPOOF, fontsize=7, ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-", color=C_SPOOF, lw=0.7))

# safe-horizon spans: time from loss to crossing 5 m, for each case
def cross(t, e):
    seg = (t >= 0) & (e > 5.0)
    return t[seg][0] if seg.any() else None
hs, ho = cross(ts, es), cross(to, eo)
if hs is not None:
    ax.annotate("", xy=(hs, 2.15), xytext=(0, 2.15),
                arrowprops=dict(arrowstyle="<->", color=C_SPOOF, lw=1.1))
    ax.text(hs / 2, 2.35, f"safe horizon ≈{hs:.1f} s", color=C_SPOOF, ha="center", va="bottom", fontsize=7)
if ho is not None:
    ax.annotate("", xy=(ho, 3.4), xytext=(0, 3.4),
                arrowprops=dict(arrowstyle="<->", color=C_EKF, lw=1.1))
    ax.text(ho / 2, 3.6, f"overt safe horizon ≈{ho:.1f} s", color=C_EKF, ha="center", va="bottom", fontsize=7)

# phase labels along the top of the main panel
yl = 9.0
ax.text((x0 - t_on) / 2, yl, "normal flight", color=META, ha="center", va="top", fontsize=7)
ax.text(-t_on / 2, yl, "GPS drifts, filter follows", color=C_SPOOF, ha="center", va="top", fontsize=7)
ax.text(x1 * 0.5, yl, "GNSS denied → recovery", color="#000000", ha="center", va="top", fontsize=7)
ax.text(0, yl + 0.9, "GNSS lost", color="#000000", ha="center", va="bottom", fontsize=7)

ax.set_xlim(x0, x1); ax.set_ylim(0, 10)
ax.set_xlabel("time from GNSS loss (s)")
ax.set_ylabel("EKF2 horizontal error (m)")
ax.legend(loc="center left", bbox_to_anchor=(0.012, 0.30), frameon=False, fontsize=7, handlelength=1.6)
set_frame(ax, "open")

fig.savefig(os.path.join(FIG, "fig0_overview.png"))
chk = render_check(fig, final_width_in=7.1, min_pt=6.5)
print("fig1_seed", seed, "spoof horizon", None if hs is None else round(hs, 1),
      "overt horizon", None if ho is None else round(ho, 1), "err_at_loss", round(e_loss, 2))
print("render_check:", {k: v for k, v in chk.items() if v})
plt.close(fig)
