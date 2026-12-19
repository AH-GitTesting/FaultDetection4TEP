#!/usr/bin/env bash
# Full reproduction: data (about 55 min on 2 cores with the Python backend), design, detection, diagnosis, figures.
set -euo pipefail
cd "$(dirname "$0")"
python src/generate_data.py --workers "${WORKERS:-2}" --test-reps 3   # skips runs already in data/sim
python src/select_fcva.py            # fault-blind FCVA design (normal runs only)
python src/run_detection.py --data sim
python src/run_detection.py --data benchmark
python src/run_diagnosis.py
python src/far_warmup.py
python src/make_figures.py
# Activity 2: Ricker (1996) decentralized control
python activity2/run_scenarios.py --workers "${WORKERS:-2}"
python activity2/make_figures.py
python activity2/make_diagram.py
