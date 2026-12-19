# Blind fault detection on the Tennessee Eastman Process (TEP)

This repository holds the code, data and results for a general fault detector for the Tennessee Eastman Process. The detector is fitted on fault-free data only and then tested blind on all 20 faults of the [jkitchin Python TEP simulator](https://github.com/jkitchin/tennessee-eastman-profbraatz). It is checked again on the original Braatz benchmark files, which include IDV21.

The proposed detector is **FCVA (fused canonical variate analysis)**. It extends CVA state-space monitoring (Russell, Chiang and Braatz, 2000) with MEWMA memory channels and fuses all channels into one index with one threshold. It is compared with PCA, dynamic PCA, CVA and an autoencoder. Every detector uses the same data, limits and metrics.

![Detection rate per fault](figures/fig1_fdr_sim.png)

## Headline results (blind test, 3 runs per fault, simulated data)

| | PCA | DPCA | CVA | Autoencoder | **FCVA** |
|---|---|---|---|---|---|
| Mean detection rate, 17 detectable faults | 76.3 % | 78.5 % | 92.1 % | 74.7 % | **97.5 %** |
| Same at equal 1 % false-alarm rate | 74.0 % | 75.9 % | 91.2 % | 71.1 % | **97.3 %** |
| Per-sample false-alarm rate (fault-free test data) | 2.9 % | 3.2 % | 2.0 % | 4.3 % | 4.4 % |
| Confirmed false alarms (6 in a row) in about 620 h | 1 | 2 | 0 | 1 | 11 |

* FCVA detected 17 of the 20 faults in all 3 test runs. Its median delay was 27 min, and 0–4 min for the step faults.
* **Missed by every method: IDV3, IDV9 and IDV15.** Their post-onset alarm rate is no higher than the false-alarm rate.
* FCVA's extra sensitivity costs false alarms, mostly in the first hour after simulator start-up. See `results/sim/far.csv` and `results/sim/far_warmup.csv`, and the report for details.

## Results for each fault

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

## Check on the original Braatz benchmark data (IDV1–21)

| | PCA | DPCA | CVA | Autoencoder | **FCVA** |
|---|---|---|---|---|---|
| Mean FDR, 18 detectable faults | 77.4 % | 80.3 % | 95.1 % | 78.3 % | **96.7 %** |
| Per-sample false-alarm rate | 1.6 % | 2.2 % | 2.4 % | 2.3 % | 3.7 % |
| IDV21 FDR | 49.2 % | 46.6 % | 74.8 % | 44.8 % | **79.5 %** |

![Benchmark detection rates](figures/fig5_fdr_benchmark.png)

## Fault identification (optional extension)

After FCVA alarms, a random forest trained on separate fault runs named the correct fault in 39 of 51 detected test runs (83 % of post-alarm samples correct). IDV10, 16 and 18 were the hardest to identify.

![Identification confusion matrix](figures/fig4_confusion.png)

All tables: `results/sim/per_fault.csv` (every statistic, every method), `results/sim/per_run.csv`, `results/sim/far.csv`, and `results/benchmark/`.

## Repository layout

```
src/
  generate_data.py     simulate all runs with the tep package (Python backend)
  select_fcva.py       fault-blind design of FCVA (cross-validation on fault-free runs only)
  run_detection.py     fit -> limits -> blind test for PCA, DPCA, CVA, AE, FCVA (--data sim | benchmark)
  run_diagnosis.py     optional: contribution-based localisation + random-forest identification
  far_warmup.py        false-alarm sensitivity check (start-up hour excluded)
  make_figures.py      figures/ from results/
  tepfdd/monitors.py   the detectors and the limit/fusion logic
  tepfdd/metrics.py    detection rate, detection delay, false-alarm events
data/
  sim/                 88 simulated runs (gzip CSV, 52 variables + time) + manifest.csv (seed, onset, shutdown)
  benchmark/           original Braatz d00..d21 files (from the jkitchin repository, BSD-3 licence)
results/sim, results/benchmark   all tables; scores/*.npz = monitoring statistics of every test run
figures/               report figures
logs/                  console log of the data generation
```

## Run in Google Colab

`notebooks/TEP_fault_detection_colab.ipynb` runs the whole study in Colab: it installs the simulator, generates the data, runs the five detectors, and draws the figures. After pushing, open it at
`https://colab.research.google.com/github/AH-GitTesting/FaultDetection4TEP/blob/main/notebooks/TEP_fault_detection_colab.ipynb`
or upload it in Colab (*File → Upload notebook*).

* `MODE = "quick"` runs 8 simulations (faults 1, 3, 5, 11) in about 40 min on free Colab.
* `MODE = "full"` runs the report's 88 simulations; about 7 h on free Colab, so run it locally instead.
* `MODE = "load"` downloads `data/sim` from the repository in about a minute and reproduces the report exactly (repository must be public).

`notebooks/build_notebook.py` rebuilds the notebook from `src/`, so both always use the same detector code.

## Reproduce

Needs Python 3.9 or newer.

```bash
git clone https://github.com/AH-GitTesting/FaultDetection4TEP && cd FaultDetection4TEP
python -m pip install -r requirements.txt      # installs the tep simulator from GitHub
./run_all.sh                                   # or the steps below
```

Step by step:

```bash
python src/generate_data.py --workers 2 --test-reps 3   # about 55 min on 2 cores; skips runs already in data/sim
python src/select_fcva.py                               # chooses lambda and channels from fault-free runs only
python src/run_detection.py --data sim
python src/run_detection.py --data benchmark
python src/run_diagnosis.py
python src/far_warmup.py
python src/make_figures.py
```

The simulated data are included, so you can skip the first step. Every run's seed is a hash of its name (`seed_for()` in `generate_data.py`), so regenerating the data gives the same files on the same simulator version (`tep` 2.5.0, Python backend). With gfortran installed, `pip install -e . --config-settings=setup-args=-Dfortran=enabled` in the simulator repository is 5–10 times faster. The Fortran backend may not reproduce the Python backend's random numbers exactly.

## Data format

`data/sim/<run>.csv.gz` has one row every 3 min. The columns are `time_h, XMEAS1..XMEAS41, XMV1..XMV11`.

* `normal_train_r1-3`, `normal_valid_r1-2`, `normal_test_r1-3`: 48 h, fault-free.
* `idvXX_test_r1-3`: 48 h, fault XX switched on at 8 h (sample 160). Used only for the blind test.
* `idvXX_train_r1`: 25 h, fault at 1 h. Used only for the optional identification classifier.
* `manifest.csv` lists seed, onset and safety-shutdown time. Runs with IDV6 and IDV18, and one IDV12 run, shut down early.

## Protocol in one paragraph

Detectors are fitted on 3 normal runs. Control limits are the 99th percentiles on 2 other normal runs, and the fused index gets one more 99th-percentile threshold. The detectors are then applied to 63 test runs (3 normal + 60 faulty) without any fault label. Labels are used only for scoring:

* **Detection rate:** the share of post-onset samples in alarm.
* **False-alarm rate:** the share of fault-free test samples in alarm, counting the 3 normal runs and the first 8 h of every fault run.
* **Detection delay:** the time from onset to the first of 6 consecutive alarms, as in Russell et al. (2000).

The equal-FAR comparison, with thresholds set on the fault-free test samples, is reported separately and only as a secondary check.

## References

* Downs, J.J., Vogel, E.F. (1993). A plant-wide industrial process control problem. *Comput. Chem. Eng.* 17, 245–255.
* Russell, E.L., Chiang, L.H., Braatz, R.D. (2000). Fault detection in industrial processes using canonical variate analysis and dynamic principal component analysis. *Chemom. Intell. Lab. Syst.* 51, 81–93.
* Ku, W., Storer, R.H., Georgakis, C. (1995). Disturbance detection and isolation by dynamic principal component analysis. *Chemom. Intell. Lab. Syst.* 30, 179–196.
* Larimore, W.E. (1990). Canonical variate analysis in identification, filtering and adaptive control. *Proc. 29th IEEE CDC*, 596–604.
* Lowry, C.A., Woodall, W.H., Champ, C.W., Rigdon, S.E. (1992). A multivariate exponentially weighted moving average control chart. *Technometrics* 34, 46–53.
* Alcala, C.F., Qin, S.J. (2009). Reconstruction-based contribution for process monitoring. *Automatica* 45, 1593–1600.
* Rato, T.J., Reis, M.S. (2013). Fault detection in the Tennessee Eastman benchmark process using dynamic principal components analysis based on decorrelated residuals (DPCA-DR). *Chemom. Intell. Lab. Syst.* 125, 101–108.
* Rieth, C.A., Amsel, B.D., Tran, R., Cook, M.B. (2017). Additional Tennessee Eastman process simulation data for anomaly detection evaluation. Harvard Dataverse.
* Kitchin, J. Tennessee Eastman Process simulator (Python). https://github.com/jkitchin/tennessee-eastman-profbraatz

The simulator and the benchmark data keep their original licence (`data/benchmark/LICENSE_tep_simulator.txt`). The code in `src/` is released under the MIT licence (`LICENSE`).
