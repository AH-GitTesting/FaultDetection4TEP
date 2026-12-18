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

Per-fault tables: `results/sim/per_fault.csv`, which covers every statistic and every method. The benchmark check is in `results/benchmark/`.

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
`https://colab.research.google.com/github/<your-account>/tep-fdd/blob/main/notebooks/TEP_fault_detection_colab.ipynb`
or upload it in Colab (*File → Upload notebook*).

* `MODE = "quick"` runs 24 simulations in about 15 min.
* `MODE = "full"` runs the report's 88 simulations in about 55 min.
* `MODE = "load"` downloads `data/sim` from the repository instead of simulating.

`notebooks/build_notebook.py` rebuilds the notebook from `src/`, so both always use the same detector code.

## Reproduce

Needs Python 3.9 or newer.

```bash
git clone <this repo> && cd tep-fdd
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
