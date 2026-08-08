#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "[1/4] Building the offline resume index..."
python resume_rag.py --offline build --reset
echo
echo "[2/4] Matching the senior machine learning engineer job..."
python job_matcher.py --offline --job data/job_descriptions/senior_machine_learning_engineer.txt --top-k 10 --output outputs/demo_ml_matches.json
echo
echo "[3/4] Evaluating retrieval quality and latency..."
python evaluate.py --offline
echo
echo "[4/4] Running automated tests..."
python -m pytest
