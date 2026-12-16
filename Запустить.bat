@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHON_CMD=python"
if exist "..\.venv\Scripts\python.exe" set "PYTHON_CMD=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PYTHON_CMD=.venv\Scripts\python.exe"
echo Road Scanner: http://127.0.0.1:7861
"%PYTHON_CMD%" -B app.py
set "result=%errorlevel%"
popd
if not "%result%"=="0" (
    echo Launch failed with exit code %result%.
    pause
)
exit /b %result%
