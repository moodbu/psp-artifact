"""Write every number the paper quotes as a LaTeX macro from results/summary.json, and fail
if the paper uses a macro that is not generated."""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths
import numpy as np
S = json.load(open(os.path.join(paths.OUT, "summary.json")))
out = {}


from decimal import Decimal, ROUND_HALF_UP


def f1(x):   # half-up rounding to 0.1 (binary floats would round 4.25 down and 2.95 up)
    return str(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)).replace("-0.0", "0.0")


def pc(x):
    return str(Decimal(repr(round(100 * float(x), 9))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def pv(p):   # p-value for use inside math mode
    m, e = f"{p:.2g}", None
    if "e" in m:
        m, e = m.split("e")
        return f"{m}\\times 10^{{{int(e)}}}"
    return m


def mac(name, val):
    name = re.sub(r"[^A-Za-z]", "", name)
    if name in out:
        raise SystemExit(f"duplicate macro {name}")
    out[name] = str(val)


L = {"ekf2": "Ekf", "dr": "Dr", "phy": "Phy", "wm_hybrid": "Hyb", "wm_noacc": "Noacc"}
mac("NTotal", S["n_flights_loaded"]); mac("NClean", S["n_clean"]); mac("NTest", S["e1"]["n_test"]); mac("NCal", S["e1"]["n_cal"])
mac("PhyCT", f"{S['phy_cT']:.2f}"); mac("PhyCD", f"{S['phy_cD']:.2f}")
mac("NEThree", len(S["e3_seeds"])); mac("OnsetThr", f"{S['onset_thr']:.2f}"); mac("OnsetCalN", S["onset_cal_n"])
mac("FigOneSeed", S["fig1_seed"]); mac("FigOneTwinDiff", f1(S["fig1_twin_maxdiff_m"]))
for m, l in L.items():
    e = S["e1"][m]
    mac(f"EOne{l}Med", f1(e["median"])); mac(f"EOne{l}Lo", f1(e["ci"][0])); mac(f"EOne{l}Hi", f1(e["ci"][1]))
    mac(f"EOne{l}InFive", pc(e["inside5"])); mac(f"EOne{l}ErrFive", f1(e["err5_median"]))
for k, v in S["e1"].items():
    if "-" in k:
        a, b = k.split("-"); nm = "EOne" + L[a] + "vs" + L[b]
        mac(nm + "Diff", f1(v["median_diff"])); mac(nm + "Lo", f1(v["ci"][0])); mac(nm + "Hi", f1(v["ci"][1]))
        mac(nm + "P", pv(v['p'])); mac(nm + "Better", pc(v["better"])); mac(nm + "Worse", pc(v["worse"]))
for k, v in S["e2"].items():
    kind, m = ("pxfive", k[len("px4_5s_"):]) if k.startswith("px4_5s") else k.split("_", 1)
    l = L[m]
    for kk, vv in v.items():
        if kk == "c":
            mac(f"ETwo{kind}{l}C", f1(vv))
        elif kk == "spearman":
            mac(f"ETwo{kind}{l}Rho", f"{vv:.2f}")
        elif kk == "coverage":
            mac(f"ETwo{kind}{l}Cov", pc(vv))
        elif kk == "horizon":
            mac(f"ETwo{kind}{l}H", f1(vv))
        elif kk == "mean_usable" and kind == "adaptive":
            mac(f"ETwo{kind}{l}Use", f1(vv))
TPN = {"0": "Zero", "3": "Three", "6": "Six", "9": "Nine"}
BN = {"0.0": "BZero", "0.5": "BHalf", "3.0": "BThree", "6.0": "BSix", "9.0": "BNine", "onset": "BOnset", "oracle": "BOracle"}
for key, d in S["e3"].items():
    tp, B = key.split("|")
    for m, l in L.items():
        if m in d:
            mac(f"EThree{TPN[tp]}{BN[B]}{l}", f1(d[m]["median"]))
            if B == "0.0":
                mac(f"EThree{TPN[tp]}{l}Lo", f1(d[m]["ci"][0])); mac(f"EThree{TPN[tp]}{l}Hi", f1(d[m]["ci"][1]))
    if B == "0.0":
        mac(f"EThree{TPN[tp]}ErrCut", f1(d["ekf_err_at_cut_median"]))
        mac(f"EThree{TPN[tp]}EkfFailNoaid", pc(d["ekf2_exceeds5m_within_noaid"]))
for m, l in L.items():
    mac(f"Slope{l}", f"{S['e3_slope'][m]['median']:.2f}")
    mac(f"Slope{l}Lo", f"{S['e3_slope'][m]['ci'][0]:.2f}"); mac(f"Slope{l}Hi", f"{S['e3_slope'][m]['ci'][1]:.2f}")
    d6 = S["e3_matched"][m]["6"]
    mac(f"MatchSix{l}Diff", f1(-d6["median_diff"])); mac(f"MatchSix{l}Worse", pc(d6["worse"])); mac(f"MatchSix{l}P", pv(d6['p']))
    d3 = S["e3_matched"][m]["3"]
    mac(f"MatchThree{l}Diff", f1(-d3["median_diff"])); mac(f"MatchThree{l}Lo", f1(-d3["ci"][1])); mac(f"MatchThree{l}Hi", f1(-d3["ci"][0]))
    mac(f"MatchThree{l}Worse", pc(d3["worse"])); mac(f"MatchThree{l}P", pv(d3['p']))
AB = {"poisoned": "Pois", "clean_pos": "CPos", "clean_vel": "CVel", "clean_pos_vel": "CPosVel"}
for k, d in S["e3_ablation"].items():
    mac(f"Abl{AB[k]}Dr", f1(d["median"]))
BE = {"3|0": "TpThreeBZero", "6|0": "TpSixBZero", "6|3": "TpSixBThree", "9|0": "TpNineBZero", "9|6": "TpNineBSix"}
for k, d in S["bias_error"].items():
    mac(f"BiasErr{BE[k]}", f"{d['median']:.3f}")
o = S["onset_summary"]
mac("OnsetFlagged", pc(o["flagged_spoofed"])); mac("OnsetHit", pc(o["hit_within_1s"])); mac("OnsetFalse", pc(o["flagged_overt"]))
mac("OnsetErrMed", f1(o["err_median"]) if o["err_median"] is not None else "n/a")
for tp, v in o["by_tp"].items():
    mac(f"OnsetHit{TPN[tp]}", pc(v))
RT = {"r0.25": "Quarter", "r1": "One"}
for k, d in S["e3_rate"].items():
    for m, l in L.items():
        mac(f"Rate{RT[k]}{l}", f1(d[m]["median"]))
    mac(f"Rate{RT[k]}Rej", pc(d["frac_rejected_by_ekf2"])); mac(f"Rate{RT[k]}ErrCut", f1(d["ekf_err_at_cut_median"]))
    mac(f"Rate{RT[k]}N", d["dr"]["n"]); mac(f"Rate{RT[k]}EkfFailNoaid", pc(d["ekf2_exceeds5m_within_noaid"]))
e4 = S["e4"]; mac("EFourN", e4["n"])
for m, l in L.items():
    mac(f"EFour{l}Med", f1(e4[m]["median"])); mac(f"EFour{l}Lo", f1(e4[m]["ci"][0])); mac(f"EFour{l}Hi", f1(e4[m]["ci"][1]))
for k, v in e4.items():
    if "-" in k:
        a, b = k.split("-"); nm = "EFour" + L[a] + "vs" + L[b]
        mac(nm + "Diff", f1(v["median_diff"])); mac(nm + "Lo", f"{v['ci'][0]:.1f}"); mac(nm + "Hi", f"{v['ci'][1]:.1f}")
        mac(nm + "P", pv(v['p'])); mac(nm + "Better", pc(v["better"]))
for tp, d in S["ekf2_detection"].items():
    mac(f"Det{TPN[tp]}Rej", pc(d["frac_rejected"])); mac(f"Det{TPN[tp]}Ratio", f"{d['median_max_ratio']:.2f}")
    mac(f"Det{TPN[tp]}OvertRatio", f"{d['overt_same_window_median']:.2f}"); mac(f"Det{TPN[tp]}N", d["n"])
X = json.load(open(os.path.join(paths.OUT, "tp6_extra.json")))
mac("ExtraSixN", str(X["n"])); mac("ExtraSixEkf", f1(X["median"])); mac("ExtraSixEkfFailNoaid", pc(X["fail_noaid"]))
# ---- defence (E5), corridor thresholds (E6), second spoof profile (E7)
D = json.load(open(os.path.join(paths.OUT, "defence.json")))
CW = {"tp0": "Overt", "tp3": "Three", "tp6": "Six", "tp9": "Nine", "ramp6": "Ramp"}
TW = {"2": "Two", "5": "Five", "10": "Ten"}
DM = {"ekf2": "Ekf", "dr": "Dr", "phy": "Phy", "dr_oac": "DrOac", "phy_oac": "PhyOac"}
mac("OacThr", f"{D['oac_thr']:.2f}"); mac("OacCalN", D["oac_cal_n"])
for c, cw in CW.items():
    X = D[c]; mac(f"Def{cw}N", X["n"]); mac(f"Def{cw}Flag", pc(X["flagged"]))
    if X["onset_within_1s_of_flagged"] is not None:
        mac(f"Def{cw}OnsetHit", pc(X["onset_within_1s_of_flagged"]))
    mac(f"Def{cw}ErrLoss", f1(X["err_at_loss"]))
    for m, ml in DM.items():
        for t, tw in TW.items():
            mac(f"Def{cw}{ml}{tw}", f1(X[f"{m}@{t}"]["median"]))
        mac(f"Def{cw}{ml}Lo", f1(X[f"{m}@5"]["ci"][0])); mac(f"Def{cw}{ml}Hi", f1(X[f"{m}@5"]["ci"][1]))
        mac(f"Def{cw}{ml}Usable", pc(X[f"{m}_usable5"]))
    for b, bl in [("dr", "Dr"), ("phy", "Phy")]:
        P = X[f"{b}_oac_vs_base"]
        mac(f"Def{cw}{bl}Gain", f1(P["median_diff"])); mac(f"Def{cw}{bl}GainLo", f1(P["ci"][0])); mac(f"Def{cw}{bl}GainHi", f1(P["ci"][1]))
        mac(f"Def{cw}{bl}Better", pc(P["better"])); mac(f"Def{cw}{bl}Worse", pc(P["worse"])); mac(f"Def{cw}{bl}P", pv(P['p']))
mac("ESixN", D["e6_n"])
for m, ml in [("ekf2", "Ekf"), ("dr", "Dr"), ("phy", "Phy")]:
    for t, tw in TW.items():
        X = D[f"e6_{m}@{t}"]
        mac(f"ESix{ml}{tw}Base", f1(X["base"])); mac(f"ESix{ml}{tw}Spoof", f1(X["spoofed"]))
        mac(f"ESix{ml}{tw}Loss", f1(X["median_loss"])); mac(f"ESix{ml}{tw}LossLo", f1(X["ci"][0])); mac(f"ESix{ml}{tw}LossHi", f1(X["ci"][1]))
mac("ESevenN", D["e7_n"])
for m, ml in [("ekf2", "Ekf"), ("dr", "Dr"), ("phy", "Phy"), ("dr_oac", "DrOac")]:
    P = D[f"e7_{m}"]
    mac(f"ESeven{ml}Diff", f1(P["median_diff"])); mac(f"ESeven{ml}Lo", f1(P["ci"][0])); mac(f"ESeven{ml}Hi", f1(P["ci"][1])); mac(f"ESeven{ml}P", pv(P['p']))
import numpy as _np
# ---- E8: kinematic horizon model
M = json.load(open(os.path.join(paths.OUT, "model.json")))
mac("ModAEkf", f"{M['a']['ekf2']:.2f}"); mac("ModADr", f"{M['a']['dr']:.2f}"); mac("ModCalN", M["n_cal"])
mac("ModCells", M["cells"]); mac("ModRsq", f"{M['cells_r2']:.2f}"); mac("ModCellMae", f"{M['cells_mae']:.2f}")
# non-redundant cells: 5 and 10 m only (at 2 m spoofed cells sit at the floor), and the corrected
# estimator only where the correction changes the start (constant-rate spoofs)
_xs, _ys = [], []
for _e in ["ekf2", "dr", "dr_oac"]:
    for _t in ["5", "10"]:
        for _c in (["tp3", "tp6", "tp9"] if _e == "dr_oac" else ["tp0", "tp3", "tp6", "tp9", "ramp6"]):
            _xs.append(M[f"{_e}@{_t}|{_c}"]["pred"]); _ys.append(M[f"{_e}@{_t}|{_c}"]["act"])
_xs, _ys = _np.array(_xs), _np.array(_ys)
mac("ModCoreCells", len(_xs)); mac("ModCoreRsq", f"{1 - _np.sum((_ys - _xs) ** 2) / _np.sum((_ys - _ys.mean()) ** 2):.2f}")
MR = json.load(open(os.path.join(paths.OUT, "model_rows.json")))
def _perfect(r, C=5.0):   # horizon with zero drift (a = 0): (C - |dp|) / |dv|, capped at 25 s
    return 0.0 if r["dp"] >= C else min(25.0, (C - r["dp"]) / max(r["dv"], 1e-6))
from scipy import stats as _st
for c, cw in CW.items():
    _s = [r for r in MR if r["est"] == "dr" and r["cond"] == c]
    mac(f"ModRho{cw}", f"{_st.spearmanr([r['pred@5'] for r in _s], [r['act@5'] for r in _s]).correlation:.2f}")
for c, cw in CW.items():
    sub = [r for r in MR if r["est"] == "dr" and r["cond"] == c]
    mac(f"ModPerfect{cw}", f1(_np.median([_perfect(r) for r in sub])))
EW = {"ekf2": "Ekf", "dr": "Dr", "dr_oac": "DrOac"}
for e, ew in EW.items():
    for t, tw in TW.items():
        X = M[f"{e}@{t}"]
        mac(f"Mod{ew}{tw}Rho", f"{X['spearman']:.2f}"); mac(f"Mod{ew}{tw}Mae", f1(X["mae"])); mac(f"Mod{ew}{tw}Within", pc(X["within1"]))
    for c, cw in CW.items():
        X = M[f"{e}@5|{c}"]
        mac(f"Mod{ew}{cw}Act", f1(X["act"])); mac(f"Mod{ew}{cw}Pred", f1(X["pred"]))
        mac(f"Mod{ew}{cw}Dp", f1(X["dp"])); mac(f"Mod{ew}{cw}Dv", f"{X['dv']:.2f}")
# ---- E9: correction inside PX4 EKF2, closed loop
L = json.load(open(os.path.join(paths.OUT, "closedloop.json")))
mac("ClThr", f"{L['thr']:.3f}"); mac("ClCalN", L["cal_n"])
for c, cw in CW.items():
    X = L[c]
    mac(f"Cl{cw}N", X["n"]); mac(f"Cl{cw}Fired", pc(X["fired"])); mac(f"Cl{cw}FiredN", X["fired_n"])
    mac(f"Cl{cw}Base", f1(X["base"]["median"])); mac(f"Cl{cw}Oac", f1(X["oac"]["median"]))
    mac(f"Cl{cw}BaseFail", pc(X["base"]["fail"])); mac(f"Cl{cw}OacFail", pc(X["oac"]["fail"]))
    mac(f"Cl{cw}Diff", f1(X["diff"]["median"])); mac(f"Cl{cw}DiffLo", f1(X["diff"]["ci"][0])); mac(f"Cl{cw}DiffHi", f1(X["diff"]["ci"][1]))
    mac(f"Cl{cw}DiffP", pv(X["diff"]["p"])); mac(f"Cl{cw}Better", pc(X["diff"]["better"]))
    if X["fired_base_fail"] is not None:
        mac(f"Cl{cw}FiredBaseFail", pc(X["fired_base_fail"])); mac(f"Cl{cw}FiredOacFail", pc(X["fired_oac_fail"]))
    if X["quiet_base_fail"] is not None:
        mac(f"Cl{cw}QuietBaseFail", pc(X["quiet_base_fail"])); mac(f"Cl{cw}QuietOacFail", pc(X["quiet_oac_fail"]))
    if X["onset_within1"] is not None:
        mac(f"Cl{cw}OnsetHit", pc(X["onset_within1"]))
# ---- PX4's actual trust window, from the logs
W = json.load(open(os.path.join(paths.OUT, "px4_window.json")))
for g, gw in [("overt", "Overt"), ("tp3", "Three"), ("tp6", "Six"), ("tp9", "Nine"), ("ramp6", "Ramp")]:
    X = W[g]; mac(f"Win{gw}N", X["n"]); mac(f"Win{gw}Med", f1(X["invalid_median"]))
    mac(f"Win{gw}Lo", f1(X["invalid_iqr"][0])); mac(f"Win{gw}Hi", f1(X["invalid_iqr"][1]))
    mac(f"Win{gw}Left", pc(X["left_in_window"])); mac(f"Win{gw}LeftFive", pc(X["left_in_5s"]))
    mac(f"Win{gw}Blind", f1(X["blind_land_median"]))
# ---- paired rollback intervals
RB = json.load(open(os.path.join(paths.OUT, "rollback_ci.json")))
for tp, tw in [("3", "Three"), ("6", "Six")]:
    for opt, ow in [("3", "BThree"), ("oracle", "Oracle")]:
        for m, ml in [("dr", "Dr"), ("phy", "Phy"), ("wm_hybrid", "Hyb"), ("wm_noacc", "Noacc")]:
            X = RB[f"{tp}|{opt}|{m}"]
            mac(f"Rb{tw}{ow}{ml}", f1(X["median_diff"])); mac(f"Rb{tw}{ow}{ml}Lo", f1(X["ci"][0])); mac(f"Rb{tw}{ow}{ml}Hi", f1(X["ci"][1]))
# ---- E10: fresh-seed confirmation, both arms flown together
FR = json.load(open(os.path.join(paths.OUT, "fresh.json")))
for c, cw in [("overt", "Overt"), ("tp6", "Six")]:
    X = FR[c]
    mac(f"Fr{cw}N", X["n"]); mac(f"Fr{cw}Fired", pc(X["fired"])); mac(f"Fr{cw}FiredK", X["fired_k"])
    mac(f"Fr{cw}FiredLo", pc(X["fired_ci"][0])); mac(f"Fr{cw}FiredHi", pc(X["fired_ci"][1]))
    mac(f"Fr{cw}FailOff", pc(X["fail_off"])); mac(f"Fr{cw}FailOn", pc(X["fail_on"]))
    mac(f"Fr{cw}FailDiff", pc(X["fail_diff"])); mac(f"Fr{cw}FailDiffLo", pc(X["fail_diff_ci"][0])); mac(f"Fr{cw}FailDiffHi", pc(X["fail_diff_ci"][1]))
    mac(f"Fr{cw}HOff", f1(X["h_off"])); mac(f"Fr{cw}HOn", f1(X["h_on"]))
    mac(f"Fr{cw}Dh", f1(X["dh"])); mac(f"Fr{cw}DhLo", f1(X["dh_ci"][0])); mac(f"Fr{cw}DhHi", f1(X["dh_ci"][1])); mac(f"Fr{cw}DhP", pv(X["dh_p"]))
    mac(f"Fr{cw}FailOnFired", pc(X["fail_on_fired"])); mac(f"Fr{cw}FailOffFired", pc(X["fail_off_matched_to_fired"]))
# expected cost of false alarms, from the flights where the correction fired: rate x extra failures per false alarm
_cost = FR["overt"]["fired"] * (FR["overt"]["fail_on_fired"] - FR["overt"]["fail_off_matched_to_fired"])
_gain = -FR["tp6"]["fail_diff"]
mac("FrCostPts", pc(_cost)); mac("FrBreakEven", pc(_cost / (_cost + _gain)))
mac("FrBreakEvenDirectHi", pc(FR["break_even_ci"][1]))
# ---- detector ROC and operating points (from logged statistics on existing flights)
RC = json.load(open(os.path.join(paths.OUT, "roc.json")))
mac("RocCalN", RC["n_cal_overt"]); mac("RocTestN", RC["n_test_overt"]); mac("RocSpoofN", RC["n_spoof6"])
mac("RocAuc", f"{RC['auc6']:.2f}"); mac("RocAucLo", f"{RC['auc6_ci'][0]:.2f}"); mac("RocAucHi", f"{RC['auc6_ci'][1]:.2f}")
mac("RocThrFive", f"{RC['thr_fa5']:.2f}"); mac("RocTestFaFive", pc(RC["test_fa5"])); mac("RocDetSixFive", pc(RC["det6_fa5"]))
mac("RocThrTen", f"{RC['thr_fa10']:.2f}"); mac("RocTestFaTen", pc(RC["test_fa10"])); mac("RocDetSixTen", pc(RC["det6_fa10"]))
mac("RocOpThr", f"{RC['thr_testfa5']:.2f}"); mac("RocOpDetSix", pc(RC["det6_testfa5"]))
mac("RocOpDetThree", pc(RC["det3_testfa5"])); mac("RocOpDetNine", pc(RC["det9_testfa5"]))
# ---- second airframe (2 kg draggier quad)
V = json.load(open(os.path.join(paths.OUT, "v2.json")))
mac("VtwoFitN", V["n_fit"]); mac("VtwoCT", f"{V['cT']:.2f}"); mac("VtwoCD", f"{V['cD']:.2f}")
TPW = {"tp0": "Overt", "tp3": "Three", "tp6": "Six", "tp9": "Nine"}
MW = {"ekf2": "Ekf", "dr": "Dr", "phy": "Phy"}
for tp, tw in TPW.items():
    if tp not in V or V[tp]["n"] == 0: continue
    mac(f"Vtwo{tw}N", V[tp]["n"]); mac(f"Vtwo{tw}ErrLoss", f1(V[tp]["err_loss"]))
    for m, mw in MW.items():
        mac(f"Vtwo{tw}{mw}", f1(V[tp][m]["median"]))
        mac(f"Vtwo{tw}{mw}Lo", f1(V[tp][m]["ci"][0])); mac(f"Vtwo{tw}{mw}Hi", f1(V[tp][m]["ci"][1]))
        mac(f"Vtwo{tw}{mw}Fail", pc(V[tp][m]["fail"]))
mac("VtwoMatchN", V["matched_n"])
for m, mw in MW.items():
    X = V[f"match6_{m}"]  # store as positive horizon lost (negate), like MatchSix
    mac(f"VtwoMatch{mw}", f1(-X["median"])); mac(f"VtwoMatch{mw}Lo", f1(-X["ci"][1])); mac(f"VtwoMatch{mw}Hi", f1(-X["ci"][0]))
# ---- generality: larger and deeper recovery models (same E1/E4 harness)
G = json.load(open(os.path.join(paths.OUT, "generality.json")))
mac("GenPaperParamsK", int(round(G["paper_params_per_member"] / 1000)))
mac("GenBigParamsK", int(round(G["params_per_member"]["big_hybrid"] / 1000)))
mac("GenDeepParamsK", int(round(G["params_per_member"]["deep_hybrid"] / 1000)))
mac("GenBigX", int(round(G["params_per_member"]["big_hybrid"] / G["paper_params_per_member"])))
mac("GenDeepX", int(round(G["params_per_member"]["deep_hybrid"] / G["paper_params_per_member"])))
GL = {"dr": "Dr", "phy": "Phy", "wm_hybrid": "Hyb", "wm_noacc": "Noacc",
      "big_hybrid": "BigHyb", "big_noacc": "BigNoacc", "deep_hybrid": "DeepHyb", "deep_noacc": "DeepNoacc",
      "biasin_hybrid": "BiasHyb"}
mac("GenTrainIters", G.get("iters", 700))
for m, l in GL.items():
    mac(f"Gen{l}EOne", f1(G["e1"][m]["median"])); mac(f"Gen{l}EFour", f1(G["e4"][m]["median"]))

# ---- PX4 v1.16 cross-version detection test (does a newer PX4 flag the spoof?)
EV = json.load(open(os.path.join(paths.OUT, "ekf2_gps_mode.json")))
mac("EkfVN", EV["spoof"]["n"]); mac("EkfVOvertN", EV["overt"]["n"])
mac("EkfVFlag", pc(EV["spoof"]["flagged_check"]["frac"]))
mac("EkfVFlagHi", pc(EV["spoof"]["flagged_check"]["ci"][1]))
mac("EkfVInnovMed", f"{EV['spoof']['max_innov_median']:.2f}")
mac("EkfVInnovHi", f"{EV['spoof']['max_innov_p95']:.2f}")  # 95th percentile; letters-only name (mac strips digits)
mac("EkfVErrLoss", f1(EV["spoof"]["err_at_loss_median"]))
mac("EkfVHorizon", f1(EV["spoof"]["horizon_median"]))
mac("EkfVOvertHorizon", f1(EV["overt"]["horizon_median"]))

# ---- ramp-aware detector (defensive generalisation of the onset test)
DRMP = json.load(open(os.path.join(paths.OUT, "defence_ramp.json")))
mac("RampKinkDet", pc(DRMP["ramp6"]["flagged_ramp"])); mac("RampStepDet", pc(DRMP["ramp6"]["flagged_step"]))
mac("RampKinkFa", pc(DRMP["tp0"]["flagged_ramp"]))

# ---- optical-flow cross-check: an independent velocity reference recovers detection
FL = json.load(open(os.path.join(paths.OUT, "flow_defence.json")))
H = FL["headline"]; SW = FL["noise_sweep"]
mac("FlowSigma", f"{H['flow_sigma']:.2f}"); mac("FlowThr", f"{H['threshold']:.3f}")
mac("FlowWin", f"{FL['win_s']:.0f}"); mac("FlowPersist", f"{FL['persist_s']:.0f}")
mac("FlowFa", pc(H["overt_fa"]))
mac("FlowConstDet", pc(H["const_detect"])); mac("FlowRampDet", pc(H["ramp_detect"]))
mac("FlowConstLat", f1(H["const_latency"])); mac("FlowRampLat", f1(H["ramp_latency"]))
mac("FlowOffErr", f"{H['offset_est_err_const']:.2f}")
_fa = [SW[k]["overt_false_alarm"] for k in SW]
mac("FlowFaLo", pc(min(_fa))); mac("FlowFaHi", pc(max(_fa)))
mac("FlowNoiseLo", f"{min(float(k) for k in SW):.2f}"); mac("FlowNoiseHi", f"{max(float(k) for k in SW):.2f}")
mac("FlowSweepN", SW["0.20"]["constant"]["n"])

# ---- flow detector robustness: non-Gaussian noise, spoof-rate capability, setting sensitivity
FR = json.load(open(os.path.join(paths.OUT, "flow_robust.json")))
NM = FR["noise_model"]
mac("FlowRobTDet", pc(NM["studentt"]["constant"]["detected"])); mac("FlowRobTRampDet", pc(NM["studentt"]["ramped"]["detected"]))
mac("FlowRobTFa", pc(NM["studentt"]["overt_fa"]))
mac("FlowRobArDet", pc(NM["ar1"]["constant"]["detected"])); mac("FlowRobArRampDet", pc(NM["ar1"]["ramped"]["detected"]))
mac("FlowRobArThr", f"{NM['ar1']['threshold']:.2f}"); mac("FlowRobArFa", pc(NM["ar1"]["overt_fa"]))
RCAP = FR["rate_capability"]
mac("FlowRQuarterDet", pc(RCAP["0.25"]["detected"])); mac("FlowRQuarterLat", f1(RCAP["0.25"]["latency_median"])); mac("FlowRQuarterN", RCAP["0.25"]["n"])
mac("FlowROneDet", pc(RCAP["1.00"]["detected"])); mac("FlowROneLat", f1(RCAP["1.00"]["latency_median"]))
mac("FlowFloor", f"{FR['noise_model']['gaussian']['threshold']:.2f}")
SS = FR["setting_sensitivity"]
mac("FlowSetCells", len(SS))
mac("FlowSetConstMin", pc(min(v["const_detect"] for v in SS.values())))
mac("FlowSetFaLo", pc(min(v["overt_fa"] for v in SS.values()))); mac("FlowSetFaHi", pc(max(v["overt_fa"] for v in SS.values())))
mac("FlowSetWinLo", f"{min(v['win_s'] for v in SS.values()):.0f}"); mac("FlowSetWinHi", f"{max(v['win_s'] for v in SS.values()):.0f}")
mac("FlowSetPerLo", f"{min(v['persist_s'] for v in SS.values()):.0f}"); mac("FlowSetPerHi", f"{max(v['persist_s'] for v in SS.values()):.0f}")

# ---- flow-fed correction: the flow offset estimate drives the in-place correction
FC = json.load(open(os.path.join(paths.OUT, "flow_correct.json")))
for tag, key in [("Overt", "tp0"), ("Three", "tp3"), ("Six", "tp6"), ("Nine", "tp9"), ("Ramp", "ramp6")]:
    c = FC[key]
    mac(f"Fc{tag}Fired", pc(c["flagged"])); mac(f"Fc{tag}Base", f1(c["base"]["median"])); mac(f"Fc{tag}Corr", f1(c["corr"]["median"]))
    mac(f"Fc{tag}UseBase", pc(c["base_usable5"])); mac(f"Fc{tag}UseCorr", pc(c["corr_usable5"]))
    mac(f"Fc{tag}Gain", f1(c["gain"]["median_diff"])); mac(f"Fc{tag}GainLo", f1(c["gain"]["ci"][0])); mac(f"Fc{tag}GainHi", f1(c["gain"]["ci"][1]))
    mac(f"Fc{tag}N", c["n"])
mac("FcSixPosBefore", f1(FC["tp6"]["pos_err_before"])); mac("FcSixPosAfter", f1(FC["tp6"]["pos_err_after"]))
mac("FcRampPosAfter", f1(FC["ramp6"]["pos_err_after"])); mac("FcRampVelAfter", f"{FC['ramp6']['vel_err_after']:.2f}"); mac("FcSixVelAfter", f"{FC['tp6']['vel_err_after']:.2f}")

open(os.path.join(paths.PAPER, "numbers.tex"), "w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()) + "\n")
# every macro used in the paper must exist
used = set()
for f in glob.glob(os.path.join(paths.PAPER, "sections", "*.tex")) + [os.path.join(paths.PAPER, "main.tex")]:
    used |= set(re.findall(r"\\([A-Z][A-Za-z]+)", open(f).read()))
known_latex = {"Description", "Delta"}
# any capitalised command that is not a LaTeX/acmart command must be a generated number
missing = sorted(u for u in used if u not in out and u not in known_latex)
print(len(out), "macros")
if missing:
    print("MISSING:", missing); sys.exit(1)
