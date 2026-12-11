# Artifact: Poisoned Starting Points

This artifact reproduces every number, table and figure in the paper.

## Contents

- `px4_patch/`: patch against PX4 v1.15.4 (`BASE_COMMIT`), and its port to PX4 v1.16.0 (`px4_v1.16.0_sih_attacks.patch`, `BASE_COMMIT_v1.16.0`), used only for the v1.16 cross-version check.
  - It changes the SIH simulator and the GPS simulator to add OU wind gusts, a per-flight accelerometer bias, a GNSS spoof and cut, and an accelerometer injection.
  - It also has a one-line fix to `px_update_git_header.py` so that PX4 builds from a shallow clone.
  - It adds the onset-aware offset correction to EKF2 (`EKF2::OacStep` in `EKF2.cpp`, and `Ekf::applyHorizontalOffsetCorrection` in `ekf.h`). It runs once at GNSS loss when `OAC_EN` = 1, and it is off by default.
  - New parameters: `SIH_WIND_N`, `SIH_WIND_E`, `SIH_WIND_SIG`, `SIH_ACC_BSD`, `SIH_SEED`, `ATK_GPS_T0`, `ATK_GPS_TCUT`, `ATK_GPS_RATE`, `ATK_GPS_ACC`, `ATK_GPS_DIR`, `ATK_ACC_T0`, `ATK_ACC_AMP`, `OAC_EN`, `OAC_THR`.
- `flight_runner/`:
  - `run_flight.py` flies one SITL mission through pymavlink and writes `flight.ulg` and `meta.json`. `--extra NAME=VALUE,...` sets further start-up parameters (the second airframe, `EKF2_GPS_CHECK` for v1.16).
  - `batch_v2.py` flies the second-airframe campaign.
  - `batch.py` runs the main flight set on two PX4 instances.
  - `batch_ramp.py` runs the 100 flights with the ramped-rate spoof.
  - `batch_oac.py cal`, `batch_oac.py test` and `batch_oac.py fresh` run the 60 calibration flights, the 300 test flights, and the 360 fresh-seed confirmation flights (both arms) with the correction inside EKF2. One confirmation flight (seed 2227, overt, correction on) failed to start in three attempts. `runs_oac_thr.txt` holds the threshold set from the calibration flights.
- `meta/`: `meta.json` and `params.sh` for each of the 1709 completed flights, and, for closed-loop flights, the line that EKF2 printed when the correction ran (`px4.log`). These hold the seed, cut time, spoof start, wind, spoof direction, waypoints and success flag.
- `analysis/`:
  - `paths.py`: every file location, set through environment variables (see below).
  - `extract.py`: ULog to arrays.
  - `recover.py`: dead reckoning, identified physics, GRU world models and the onset test.
  - `defence.py`: the onset-aware offset correction (Section 5.5).
  - `flow_defence.py`: the optical-flow cross-check (Section 5.6). Simulates a downward flow sensor from ground-truth velocity with a stated noise model and scores a persistence test on the GNSS-minus-flow velocity residual. Writes `results/flow_defence.json`.
  - `flow_correct.py`: feeds the flow offset estimate into the in-place correction and scores dead reckoning (Appendix C.2). Writes `results/flow_correct.json` (about 4 min).
  - `flow_robust.py`: its robustness (Appendix C.1): heavy-tailed and correlated flow noise, the three spoof rates, and the window and persistence settings. Writes `results/flow_robust.json`.
  - `train.py`: trains the physics model and the two world-model ensembles on the 150 clean flights.
  - `run_all.py`: experiments E1 to E4. It writes `results/summary.json`.
  - `run_defence.py`: the defence, corridor-width sensitivity and second spoof profile experiments. It writes `results/defence.json`.
  - `horizon_model.py`: the kinematic horizon model (Section 5.8). It writes `results/model.json`.
  - `run_closedloop.py`: calibrates the in-EKF2 threshold and scores the closed-loop flights. It writes `results/oac_px4_cal.json` and `results/closedloop.json`.
  - `run_fresh.py`: the fresh-seed confirmation. It writes `results/fresh.json`.
  - `roc.py`: detector ROC and operating points (Appendix C.4), from the logged statistics.
  - `v2_analysis.py`: the second-airframe measurement (heavier, draggier quad); writes `results/v2.json`.
  - `genmodels.py`: trains the capacity-check and best-effort world models on the 150 clean flights, for 700 iterations, more than the paper's own world models (train.py uses 500), so the larger models are if anything favoured (Appendix C.9, Table 4): larger (256-unit) and deeper (two-layer, 160-unit) ensembles, and a hybrid model given dead reckoning's explicit accelerometer-bias estimate as an extra input. `eval_gen.py` scores the checkpointed models in the E1/E4 harness and writes `results/generality.json`.
  - `defence_ramp.py`, `run_defence_ramp.py`: a curvature-aware generalisation of the onset test, scored on the ramped-rate spoof (recovery only). Writes `results/defence_ramp.json`.
  - `hero_fig.py`: draws Figure 1 (the warm-start-poisoning overview) into `paper_source/figs/fig0_overview.png` from one flight's log; run it alongside `figs.py`.
  - `ekf2_gps_mode.py`: cross-version detection test (Section 5.2). Flies the warm-start scenario on PX4 v1.16 with all nine GNSS consistency checks enabled (`EKF2_GPS_CHECK=511`) and measures whether EKF2 flags the spoof during the stealth phase. It analyses each flight as it lands and keeps only a summary row, so these flights are not in the data deposit; re-flying gives close but not identical numbers, because run-to-run timing shifts the gusts. Needs a v1.16.0 build with `px4_v1.16.0_sih_attacks.patch` applied: set `PSP_PX4_V116_BUILD` to its build folder (and `PSP_RUNNER_DIR` if `run_flight.py` is not in `../flight_runner`). Writes `results/ekf2_gps_mode.json`.
  - `rollback_ci.py`: paired intervals for the rollback comparisons. It writes `results/rollback_ci.json`.
  - `px4_window.py`: PX4's measured trust window. It needs the ULog files and writes `results/px4_window.json`.
  - `check_tp6_extra.py`: replication check on the 40 extra 6 s seeds.
  - `gen_numbers.py`: writes `numbers.tex`. It fails if any capitalised command in the paper is neither a LaTeX command nor a generated number.
  - `figs.py`: the seven figures.
- `results/`: `summary.json`, `defence.json`, the trained `models.pkl` and the curve files.
- `paper_source/`: LaTeX source, ACM class and figures.

The flight data are deposited separately because of their size:

- `psp_flights_processed_part1.zip` to `_part3.zip` (about 1 GB in all) hold one `.npz` per flight, for each of the 1709 flights, holding the arrays that `extract.py` produces from the ULog. These are 10 Hz ground truth, EKF2 state, motor commands, thrust axis and GNSS, plus 250 Hz navigation-frame IMU acceleration.
- The raw PX4 ULog files (about 4 GB) are not part of the review deposit and will be released with the final artifact. Only `px4_window.py` (PX4's measured trust window) needs them; every other number reproduces from the processed arrays.

## Reproduce

Unzip the three `psp_flights_processed_part*.zip` files into the artifact folder, so that `data/` sits next to `meta/`. The scripts then find everything without configuration. `analysis/paths.py` lists environment variables to point elsewhere: `PSP_RUNS`, `PSP_DATA`, `PSP_OUT`, `PSP_PAPER`, `PSP_PX4_BUILD`, and for the v1.16 check `PSP_PX4_V116_BUILD` and `PSP_RUNNER_DIR`.

With the processed arrays, start at step 3. The scripts load the `.npz` files when no ULog is present. We checked that `run_defence.py` gives a `defence.json` identical to the ULog-based one this way. `run_all.py` reproduced `summary.json` exactly from the shipped code and models, and `flow_defence.py` and `flow_robust.py` reproduce their results files exactly from the processed arrays.

1. Build PX4 v1.15.4 with the patch:
   `git apply px4_v1.15.4_sih_attacks.patch && make px4_sitl_default`
2. Fly the missions with `python3 batch.py`, `python3 batch_ramp.py`, `python3 batch_oac.py cal`, then write the 95th percentile of the logged statistic to `runs_oac_thr.txt`, then `python3 batch_oac.py test` and `python3 batch_oac.py fresh`. This takes several hours on two instances at 6x real time.
3. Train the models with `python3 train.py`. This takes about 100 min on CPU. To skip it, use `results/models.pkl`.
4. Run the experiments: `python3 run_all.py` (about 12 min), `python3 run_defence.py` (1 min), `python3 horizon_model.py` (5 min), `python3 run_closedloop.py` (5 min), `python3 run_fresh.py` (3 min), `python3 rollback_ci.py` (20 min), `python3 run_defence_ramp.py` (2 min), `python3 flow_defence.py` and `python3 flow_robust.py` (about 1 min each), `python3 flow_correct.py` (4 min) and, with the ULog files, `python3 px4_window.py`.
5. For the model-capacity check, `python3 genmodels.py` (trains the larger and deeper ensembles, about 75 min on two CPU cores; it writes `results/genmodels.pkl` and `results/generality.json`). To skip training, use the shipped `results/genmodels.pkl` and run `python3 eval_gen.py`.
6. Run `python3 check_tp6_extra.py`, then `python3 gen_numbers.py`, then `python3 figs.py`.
7. Build the paper in `paper_source/` (set `SOURCE_DATE_EPOCH`, `FORCE_SOURCE_DATE=1` and `TZ=UTC` to keep the local time zone out of the PDF): `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Software

Python 3.13, numpy 2.5, scipy 1.18, torch 2.15 (CPU), pyulog and pymavlink. Figures use matplotlib. The second airframe (`batch_v2.py`) overrides the SIH mass, inertia, arm length, drag and thrust parameters at runtime; the physics model is re-identified on its clean pre-loss flight. `figs.py` applies an optional style helper when one is installed, and otherwise draws with matplotlib defaults.
