# Tennessee Eastman Process: fault detection and plantwide control

SCE520 project on the Tennessee Eastman Process (TEP), using the [jkitchin Python TEP simulator](https://github.com/jkitchin/tennessee-eastman-profbraatz) for both activities:

* **Activity 1, fault detection.** A general detector, FCVA (fused canonical variate analysis), is fitted on fault-free data only and tested blind on all 20 simulator faults. It is compared with PCA, dynamic PCA, CVA and an autoencoder, with an optional fault-identification step.
* **Activity 2, plantwide control.** Ricker's (1996) decentralized control structure is re-implemented in Python and tested on normal operation, setpoint changes and all 20 disturbances, then compared with Ricker's published results.

The combined report covers methodology, results and discussion for both activities.

## Contents

1. [Quick start](#quick-start)
2. [Repository layout](#repository-layout)
3. [Activity 1: fault detection](#activity-1-fault-detection)
4. [Activity 2: Ricker plantwide decentralized control](#activity-2-ricker-plantwide-decentralized-control)
5. [Reproduce the results](#reproduce-the-results)
6. [References](#references)

## Quick start

Needs Python 3.9 or newer, plus numpy, scipy, scikit-learn and matplotlib. The simulated data and all results are included, so the analysis runs in a couple of minutes without simulating anything.

```bash
git clone https://github.com/AH-GitTesting/FaultDetection4TEP && cd FaultDetection4TEP
python -m pip install numpy scipy scikit-learn matplotlib
python src/run_detection.py --data sim          # Activity 1: blind test of the five detectors
python activity2/make_figures.py                # Activity 2: figures and comparison with Ricker
```

The simulator is needed only to generate new data: `src/generate_data.py`, `activity2/run_scenarios.py` and the Colab notebook.

* **Linux, macOS, Colab:** `python -m pip install -r requirements.txt` installs it from GitHub.
* **Windows without a C compiler:** the simulator's build asks for one, even though the simulator itself is pure Python. Download the [simulator source](https://github.com/jkitchin/tennessee-eastman-profbraatz/archive/refs/heads/master.zip), unzip it, and point Python at its `src` folder before running the scripts:
  ```bat
  set PYTHONPATH=C:\path\to\tennessee-eastman-profbraatz-master\src
  ```
* **Windows "Application Control policy has blocked this file":** Windows Smart App Control, or an IT policy, is blocking scikit-learn. The detection script then skips the autoencoder and writes to `results/<data>_noAE/`; everything else runs. The Colab notebook runs everything.

## Repository layout

```
src/                        Activity 1
  generate_data.py          simulate all runs with the tep package (Python backend)
  select_fcva.py            fault-blind design of FCVA (cross-validation on fault-free runs only)
  run_detection.py          fit -> limits -> blind test for PCA, DPCA, CVA, AE, FCVA (--data sim | benchmark)
  run_diagnosis.py          optional: contribution-based localisation + random-forest identification
  far_warmup.py             false-alarm sensitivity check (start-up hour excluded)
  make_figures.py           figures/ from results/
  tepfdd/monitors.py        the detectors and the limit/fusion logic
  tepfdd/metrics.py         detection rate, detection delay, false-alarm events
data/
  sim/                      88 simulated runs (gzip CSV, 52 variables + time) + manifest.csv
  benchmark/                original Braatz d00..d21 files (from the jkitchin repository, BSD-3 licence)
results/sim, results/benchmark   Activity 1 tables; scores/*.npz = monitoring statistics of every test run
figures/                    Activity 1 figures
notebooks/                  Colab notebook for Activity 1 (saved with outputs) + its builder
activity2/                  Activity 2
  ricker_control.py         RickerController: Ricker's loops as a tep controller plugin
  run_scenarios.py          32 scenarios (normal, setpoint changes, IDV 1-20, override/analyser cases) + metrics
  make_figures.py           figures + comparison with Ricker's reported numbers
  make_diagram.py           control-structure diagram
  results/                  metrics.csv, ricker_comparison.csv, runs/<scenario>.npz (time series every 0.01 h)
  figures/                  Activity 2 figures
run_all.sh                  reproduces both activities end to end
logs/                       console log of the data generation
```

## Activity 1: fault detection

FCVA extends CVA state-space monitoring (Russell, Chiang and Braatz, 2000) with MEWMA memory channels. It fuses all channels into one index with one threshold. Every detector uses the same data, limits and metrics. The results are checked again on the original Braatz benchmark files, which include IDV21.

![Detection rate per fault](figures/fig1_fdr_sim.png)

### Headline results (blind test, 3 runs per fault)

| | PCA | DPCA | CVA | Autoencoder | **FCVA** |
|---|---|---|---|---|---|
| Mean detection rate, 17 detectable faults | 76.3 % | 78.5 % | 92.1 % | 74.7 % | **97.5 %** |
| Same at equal 1 % false-alarm rate | 74.0 % | 75.9 % | 91.2 % | 71.1 % | **97.3 %** |
| Per-sample false-alarm rate (fault-free test data) | 2.9 % | 3.2 % | 2.0 % | 4.3 % | 4.4 % |
| Confirmed false alarms (6 in a row) in about 620 h | 1 | 2 | 0 | 1 | 11 |

* FCVA detected 17 of the 20 faults in all 3 test runs. Its median delay was 27 min, and 0–4 min for the step faults.
* **Missed by every method: IDV3, IDV9 and IDV15.** Their post-onset alarm rate is no higher than the false-alarm rate.
* FCVA's extra sensitivity costs false alarms, mostly in the first hour after simulator start-up. See `results/sim/far.csv` and `results/sim/far_warmup.csv`, and the report for details.

### Results for each fault

Detection rate (FDR, % of post-onset samples in alarm) of each method's combined index, mean of 3 blind test runs. Delay is from fault onset to the first of 6 consecutive alarms, averaged over the runs that detected the fault.

| IDV | Fault | FCVA FDR % | FCVA delay (min) | Runs detected | CVA | DPCA | PCA | AE | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A/C feed ratio (step) | 99.9 | 3 | 3/3 | 99.8 | 99.7 | 99.8 | 99.6 | Detected |
| 2 | B composition (step) | 98.8 | 28 | 3/3 | 98.4 | 98.4 | 98.6 | 98.6 | Detected |
| 3 | D feed temperature (step) | 1.3 | – | 0/3 | 1.2 | 1.5 | 0.8 | 1.0 | **Missed by all methods** |
| 4 | Reactor CW inlet T (step) | 100.0 | 0 | 3/3 | 100.0 | 100.0 | 99.8 | 100.0 | Detected |
| 5 | Condenser CW inlet T (step) | 99.9 | 2 | 3/3 | 50.9 | 24.1 | 23.0 | 22.4 | Detected |
| 6 | A feed loss (step) | 100.0 | 0 | 3/3 | 100.0 | 100.0 | 100.0 | 100.0 | Detected |
| 7 | C header pressure loss (step) | 100.0 | 0 | 3/3 | 100.0 | 100.0 | 100.0 | 100.0 | Detected |
| 8 | A, B, C feed composition (random) | 98.5 | 37 | 3/3 | 98.3 | 98.0 | 98.0 | 97.9 | Detected |
| 9 | D feed temperature (random) | 1.5 | – | 0/3 | 1.3 | 2.3 | 2.0 | 1.5 | **Missed by all methods** |
| 10 | C feed temperature (random) | 96.9 | 40 | 3/3 | 89.8 | 38.5 | 39.2 | 25.8 | Detected |
| 11 | Reactor CW inlet T (random) | 96.5 | 38 | 3/3 | 87.8 | 92.2 | 79.6 | 80.8 | Detected |
| 12 | Condenser CW inlet T (random) | 98.9 | 27 | 3/3 | 98.7 | 98.3 | 98.2 | 98.4 | Detected |
| 13 | Reaction kinetics (slow drift) | 97.5 | 66 | 3/3 | 96.9 | 96.7 | 96.8 | 96.6 | Detected |
| 14 | Reactor CW valve (sticking) | 100.0 | 0 | 3/3 | 100.0 | 100.0 | 100.0 | 100.0 | Detected |
| 15 | Condenser CW valve (sticking) | 1.0 | – | 0/3 | 1.2 | 2.0 | 0.9 | 1.5 | **Missed by all methods** |
| 16 | Unknown | 98.2 | 25 | 3/3 | 92.7 | 31.6 | 28.1 | 18.3 | Detected |
| 17 | Unknown | 96.0 | 97 | 3/3 | 95.1 | 94.2 | 92.6 | 89.8 | Detected |
| 18 | Unknown | 79.6 | 152 | 3/3 | 79.0 | 78.3 | 78.2 | 77.6 | Detected, slow |
| 19 | Unknown | 99.8 | 4 | 3/3 | 99.1 | 27.8 | 12.2 | 17.7 | Detected |
| 20 | Unknown | 97.3 | 66 | 3/3 | 79.4 | 56.0 | 52.3 | 46.1 | Detected |

**Missed detections.** IDV3, IDV9 and IDV15 were not detected by any method in any run. Their alarm rate after onset (about 1–2 %) equals the false-alarm rate, because the control loops remove their effect from the 52 recorded variables.

![FCVA monitoring charts](figures/fig2_fcva_charts.png)

![Detection delay per fault](figures/fig3_delays.png)

### Check on the original Braatz benchmark data (IDV1–21)

| | PCA | DPCA | CVA | Autoencoder | **FCVA** |
|---|---|---|---|---|---|
| Mean FDR, 18 detectable faults | 77.4 % | 80.3 % | 95.1 % | 78.3 % | **96.7 %** |
| Per-sample false-alarm rate | 1.6 % | 2.2 % | 2.4 % | 2.3 % | 3.7 % |
| IDV21 FDR | 49.2 % | 46.6 % | 74.8 % | 44.8 % | **79.5 %** |

![Benchmark detection rates](figures/fig5_fdr_benchmark.png)

### Fault identification (optional extension)

After FCVA alarms, a random forest trained on separate fault runs named the correct fault in 39 of 51 detected test runs (83 % of post-alarm samples correct). IDV10, 16 and 18 were the hardest to identify.

![Identification confusion matrix](figures/fig4_confusion.png)

All tables: `results/sim/per_fault.csv` (every statistic, every method), `results/sim/per_run.csv`, `results/sim/far.csv`, and `results/benchmark/`.

### Validation protocol

Detectors are fitted on 3 normal runs. Control limits are the 99th percentiles on 2 other normal runs, and the fused index gets one more 99th-percentile threshold. The detectors are then applied to 63 test runs (3 normal + 60 faulty) without any fault label. Labels are used only for scoring:

* **Detection rate:** the share of post-onset samples in alarm.
* **False-alarm rate:** the share of fault-free test samples in alarm, counting the 3 normal runs and the first 8 h of every fault run.
* **Detection delay:** the time from onset to the first of 6 consecutive alarms, as in Russell et al. (2000).

The equal-FAR comparison, with thresholds set on the fault-free test samples, is reported separately and only as a secondary check.


### Data format

`data/sim/<run>.csv.gz` has one row every 3 min. The columns are `time_h, XMEAS1..XMEAS41, XMV1..XMV11`.

* `normal_train_r1-3`, `normal_valid_r1-2`, `normal_test_r1-3`: 48 h, fault-free.
* `idvXX_test_r1-3`: 48 h, fault XX switched on at 8 h (sample 160). Used only for the blind test.
* `idvXX_train_r1`: 25 h, fault at 1 h. Used only for the optional identification classifier.
* `manifest.csv` lists seed, onset and safety-shutdown time. Runs with IDV6 and IDV18, and one IDV12 run, shut down early.


## Activity 2: Ricker plantwide decentralized control

Ricker's decentralized control structure is re-implemented as a Python controller for the same simulator. All 17 loops, their tunings, the rate limiters and the feedforward polynomials come from Ricker's own Simulink model (`MultiLoop_mode1.mdl`).

![Ricker control structure](activity2/figures/ricker_structure.png)

### Main results (48 h runs, change at t = 2 h)

* All 32 runs complete 48 h without a safety shutdown: normal operation, 6 setpoint changes, IDV(1)–IDV(20), and the override and analyser variants.
* Base-case operating cost is $170.6/h (Ricker: $171/h). Production −15 % and %G −10 mol% are tracked to 19.50 m3/h and 43.70 mol%.
* For every disturbance except IDV(6), production stays within 2.4 % and %G within 2.6 mol% of setpoint.
* **Loss of A feed (IDV 6):** Ricker's published Mode 1 loops alone shut the plant down 7.4 h after the fault. A high-pressure override re-built from the paper, plus a new anti-windup on the yA trim, keep it running at 2950 kPa with 5.5 % less production. Ricker reports about −15 %.
* 7 of the 12 quantities Ricker reports are reproduced closely; see `activity2/results/ricker_comparison.csv`.

| Figure | Content |
|---|---|
| ![](activity2/figures/a2_setpoint_changes.png) | Setpoint changes: production, pressure, %G, reactor level |
| ![](activity2/figures/a2_disturbances.png) | Disturbance rejection for IDV(1)–IDV(20) |
| ![](activity2/figures/a2_idv6_overrides.png) | Loss of A feed with and without the overrides |
| ![](activity2/figures/a2_analysers.png) | IDV(8)+IDV(13) with and without the reactor-feed analysers |

### Differences from Ricker's implementation

Listed in full in `activity2/ricker_control.py` (`DIFFERENCES`) and in the report. In short:

1. Python simulator with a 1 s Euler step instead of the C S-function with ode45.
2. PI sample time of 2 s instead of 1.8 s.
3. Start at the Downs and Vogel base case with base-case setpoints; agitator at 100 %; recycle and steam valves fixed at base values.
4. Bumpless initial ratios.
5. High-pressure override re-built from the paper (not in the published Simulink file).
6. yA anti-windup added (needed for IDV 6).
7. No Mode 3 cases.


## Reproduce the results

Everything, both activities, on Linux or macOS:

```bash
./run_all.sh          # set WORKERS=4 to use more cores
```

**Activity 1**, step by step:

```bash
python src/generate_data.py --workers 2 --test-reps 3   # about 55 min on 2 cores; skips runs already in data/sim
python src/select_fcva.py                               # chooses lambda and channels from fault-free runs only
python src/run_detection.py --data sim
python src/run_detection.py --data benchmark
python src/run_diagnosis.py
python src/far_warmup.py
python src/make_figures.py
```

**Activity 2**, step by step:

```bash
python activity2/run_scenarios.py --workers 2   # about 20 min on 2 cores; runs already in results/runs are skipped
python activity2/make_figures.py
python activity2/make_diagram.py
```

**Reproducibility.** Every simulation's seed is fixed:

* **Activity 1:** each seed is a hash of the run name (`seed_for()` in `generate_data.py`), so regenerating the data gives the same files on the same simulator version (`tep` 2.5.0, Python backend).
* **Activity 2:** all scenarios use one seed, and reruns are bit-for-bit identical. To rerun one scenario, delete its file in `activity2/results/runs/` and pass `--only <name>`, for example `--only idv06`.
* **Regenerating Activity 1 data:** move `data/sim` aside first; the generator skips runs that already exist.

**Google Colab.** `notebooks/TEP_fault_detection_colab.ipynb` runs Activity 1 in Colab. Open it at
`https://colab.research.google.com/github/AH-GitTesting/FaultDetection4TEP/blob/main/notebooks/TEP_fault_detection_colab.ipynb`.

* `MODE = "load"` downloads the stored 88 runs in about a minute and reproduces the report exactly.
* `MODE = "quick"` simulates 8 runs (faults 1, 3, 5, 11) in about 40 min on free Colab.
* `MODE = "full"` simulates all 88 runs, about 6 h on free Colab. Mount Google Drive and set `DATA_DIR` there, so finished runs survive a disconnect.

The notebook in the repository is saved with its outputs. `notebooks/build_notebook.py` rebuilds it from `src/` without outputs, so don't run the builder unless you mean to replace the saved notebook.

## References

* Downs, J.J., Vogel, E.F. (1993). A plant-wide industrial process control problem. *Comput. Chem. Eng.* 17, 245–255.
* Ricker, N.L. (1996). Decentralized control of the Tennessee Eastman Challenge Process. *J. Process Control* 6, 205–221. https://doi.org/10.1016/0959-1524(96)00031-5
* Larsson, T., Hestetun, K., Hovland, E., Skogestad, S. (2001). Self-optimizing control of a large-scale plant: the Tennessee Eastman process. *Ind. Eng. Chem. Res.* 40, 4889–4901.
* Russell, E.L., Chiang, L.H., Braatz, R.D. (2000). Fault detection in industrial processes using canonical variate analysis and dynamic principal component analysis. *Chemom. Intell. Lab. Syst.* 51, 81–93.
* Ku, W., Storer, R.H., Georgakis, C. (1995). Disturbance detection and isolation by dynamic principal component analysis. *Chemom. Intell. Lab. Syst.* 30, 179–196.
* Larimore, W.E. (1990). Canonical variate analysis in identification, filtering and adaptive control. *Proc. 29th IEEE CDC*, 596–604.
* Lowry, C.A., Woodall, W.H., Champ, C.W., Rigdon, S.E. (1992). A multivariate exponentially weighted moving average control chart. *Technometrics* 34, 46–53.
* Alcala, C.F., Qin, S.J. (2009). Reconstruction-based contribution for process monitoring. *Automatica* 45, 1593–1600.
* Rato, T.J., Reis, M.S. (2013). Fault detection in the Tennessee Eastman benchmark process using dynamic principal components analysis based on decorrelated residuals (DPCA-DR). *Chemom. Intell. Lab. Syst.* 125, 101–108.
* Rieth, C.A., Amsel, B.D., Tran, R., Cook, M.B. (2017). Additional Tennessee Eastman process simulation data for anomaly detection evaluation. Harvard Dataverse.
* Kitchin, J. Tennessee Eastman Process simulator (Python). https://github.com/jkitchin/tennessee-eastman-profbraatz

The simulator and the benchmark data keep their original licence (`data/benchmark/LICENSE_tep_simulator.txt`). The code in `src/`, `activity2/` and `notebooks/` is released under the MIT licence (`LICENSE`).
