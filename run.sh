#!/usr/bin/env bash
# PatientTriage.ai -- one-click launcher (macOS / Linux / Git-Bash).
# Windows users can just double-click run.bat instead.
set -uo pipefail
cd "$(dirname "$0")"

echo "================================================================"
echo "  PatientTriage.ai -- one-click launcher"
echo "================================================================"

# ---- 1. venv ----
PY=".venv/bin/python"
if [ -x "$PY" ]; then
    echo "[1/8] Virtual environment already present."
elif [ -x ".venv/Scripts/python.exe" ]; then
    PY=".venv/Scripts/python.exe"
    echo "[1/8] Virtual environment already present."
else
    echo "[1/8] Creating virtual environment in .venv ..."
    if command -v python3 >/dev/null 2>&1; then PYBIN=python3; else PYBIN=python; fi
    "$PYBIN" -m venv .venv || { echo "ERROR: failed to create the virtual environment."; exit 1; }
    PY=".venv/bin/python"
    [ -x "$PY" ] || PY=".venv/Scripts/python.exe"
fi

# ---- 2. dependencies ----
echo "[2/8] Installing/updating dependencies (quiet, skips what's already met)..."
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt || { echo "ERROR: pip install failed."; exit 1; }

# ---- 3. dataset check ----
echo "[3/8] Checking for the provided dataset in data/ ..."
missing=0
for f in train.csv test.csv patient_history.csv chief_complaints.csv; do
    if [ ! -f "data/$f" ]; then
        echo "  MISSING: data/$f"
        missing=1
    fi
done
if [ "$missing" -eq 1 ]; then
    echo
    echo "ERROR: place train.csv, test.csv, patient_history.csv and"
    echo "       chief_complaints.csv into data/, then re-run."
    exit 1
fi
echo "  all 4 files present."

# ---- 4. train the operational model (idempotent) ----
if [ ! -f "models/real_model.joblib" ]; then
    echo "[4/8] Training the model on the real dataset -- one-time, about 90s..."
    "$PY" engine/train_and_persist.py || { echo "ERROR: model training failed."; exit 1; }
else
    echo "[4/8] Trained model already present in models/."
fi

# ---- 5. dashboard sample ----
if [ ! -f "data/dashboard_sample.csv" ]; then
    echo "[5/8] Building the 50-patient dashboard sample..."
    "$PY" data/make_dashboard_sample.py
else
    echo "[5/8] Dashboard sample already present."
fi

# ---- 6. test suite (sanity check) ----
echo "[6/8] Running the test suite (sanity check)..."
"$PY" -m pytest -q || true

# ---- 7. CLI walkthrough ----
echo "[7/8] Running the CLI walkthrough (demo.py)..."
"$PY" demo.py

# ---- 8. launch the live dashboard ----
echo "[8/8] Launching the live dashboard..."
# start with an empty queue so the mass-casualty replay can be watched arriving live
rm -f data/live_feed.jsonl
"$PY" -m streamlit run app.py --server.headless true > streamlit.log 2>&1 &
DASH_PID=$!
sleep 6

( command -v xdg-open >/dev/null 2>&1 && xdg-open http://localhost:8501 >/dev/null 2>&1 ) \
    || ( command -v open >/dev/null 2>&1 && open http://localhost:8501 ) \
    || echo "  (open http://localhost:8501 in your browser)"

echo
echo "================================================================"
echo "  Dashboard:  http://localhost:8501   (PID $DASH_PID, log: streamlit.log)"
echo "  Stop it with:  kill $DASH_PID"
echo
echo "  The queue starts EMPTY. Open the \"Mass-casualty demo\" tab,"
echo "  pick 10-40 casualties and press \"Start replay\" to watch them"
echo "  arrive one at a time on the \"Live board\" tab -- each scored on"
echo "  arrival, queue re-projected every 2 seconds. Walk-ins are added"
echo "  on the \"New patient\" tab."
echo
echo "  Also available any time:"
echo "    $PY demo.py                              CLI walkthrough"
echo "    $PY -m pytest                             test suite"
echo "    $PY engine/validate.py --cv               full validation report"
echo "    $PY engine/train_final_submission.py      retrain on all 80k rows -> submission.csv"
echo "================================================================"
