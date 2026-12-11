@echo off
rem Launch the agent from this folder, preferring the project virtualenv.
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" agent_step28.py %*
) else (
  python agent_step28.py %*
)

if errorlevel 1 (
  echo.
  echo The agent exited with an error. Press any key to close.
  pause >nul
)
