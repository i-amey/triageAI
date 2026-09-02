@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title PatientTriage.ai -- one-click launcher

echo ================================================================
echo   PatientTriage.ai -- one-click launcher
echo ================================================================
echo.

REM ---- 1. venv ----
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo ERROR: "python" was not found on PATH. Install Python 3.10+ and re-run.
        pause
        exit /b 1
    )
    echo [1/8] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: failed to create the virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/8] Virtual environment already present.
)

REM ---- 2. dependencies ----
echo [2/8] Installing/updating dependencies (quiet, skips what's already met)...
"%PY%" -m pip install -q --upgrade pip
"%PY%" -m pip install -q -r requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed -- see the output above.
    pause
    exit /b 1
)

REM ---- 3. dataset check ----
echo [3/8] Checking for the provided dataset in data\ ...
set MISSING=0
for %%F in (train.csv test.csv patient_history.csv chief_complaints.csv) do (
    if not exist "data\%%F" (
        echo   MISSING: data\%%F
        set MISSING=1
    )
)
if "%MISSING%"=="1" (
    echo.
    echo ERROR: place train.csv, test.csv, patient_history.csv and
    echo        chief_complaints.csv into the data\ folder, then re-run.
    pause
    exit /b 1
)
echo   all 4 files present.

REM ---- 4. train the operational model (idempotent -- train_and_persist.py skips if present) ----
if not exist "models\real_model.joblib" (
    echo [4/8] Training the model on the real dataset -- one-time, about 90s...
    "%PY%" engine\train_and_persist.py
    if errorlevel 1 (
        echo ERROR: model training failed -- see the output above.
        pause
        exit /b 1
    )
) else (
    echo [4/8] Trained model already present in models\.
)

REM ---- 5. dashboard sample ----
if not exist "data\dashboard_sample.csv" (
    echo [5/8] Building the 50-patient dashboard sample...
    "%PY%" data\make_dashboard_sample.py
) else (
    echo [5/8] Dashboard sample already present.
)

REM ---- 6. test suite (sanity check) ----
echo [6/8] Running the test suite (sanity check)...
"%PY%" -m pytest -q
echo.

REM ---- 7. CLI walkthrough ----
echo [7/8] Running the CLI walkthrough (demo.py)...
"%PY%" demo.py
echo.

REM ---- 8. launch the live dashboard + stream the bus-accident demo into it ----
echo [8/8] Launching the live dashboard...
REM start with an empty queue so the mass-casualty replay can be watched arriving live
if exist "data\live_feed.jsonl" del /q "data\live_feed.jsonl"
start "PatientTriage.ai -- dashboard (close this window to stop it)" "%PY%" -m streamlit run app.py

REM give the server a few seconds to come up before opening the browser
ping -n 7 127.0.0.1 >nul
start "" http://localhost:8501

echo.
echo ================================================================
echo   Dashboard:  http://localhost:8501
echo.
echo   The queue starts EMPTY. Open the "Mass-casualty demo" tab,
echo   pick 10-40 casualties and press "Start replay" to watch them
echo   arrive one at a time on the "Live board" tab -- each scored on
echo   arrival, queue re-projected every 2 seconds. Walk-ins are added
echo   on the "New patient" tab.
echo.
echo   (One extra window opened: the Streamlit server. Close it to stop.)
echo.
echo   Also available any time:
echo     %PY% demo.py                       CLI walkthrough
echo     %PY% -m pytest                     test suite
echo     %PY% engine\validate.py --cv       full validation report
REM NB: the caret escapes the ">" -- unescaped, cmd treats it as a redirect and
REM overwrites submission.csv with this line of help text.
echo     %PY% engine\train_final_submission.py   retrain on all 80k rows -^> submission.csv
echo.
echo   Re-run run.bat any time -- it skips steps that are already done.
echo ================================================================
pause
