@echo off
setlocal
cd /d "%~dp0"

if exist ".venv_tf_test\Scripts\python.exe" (
    set "PY_EXE=.venv_tf_test\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    echo [ERROR] No virtual environment found ^(.venv_tf_test or .venv^).
    echo Create one and install dependencies:
    echo   py -m venv .venv_tf_test
    echo   .venv_tf_test\Scripts\Activate.ps1
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)

echo Launching Adaptive Hybrid NIDS Dashboard using %PY_EXE% ...
"%PY_EXE%" -m streamlit run app.py
endlocal
