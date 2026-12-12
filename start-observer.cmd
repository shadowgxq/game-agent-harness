@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment not found. See docs\WINDOWS_LOCAL_RUNBOOK.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m game_agent_harness.observe_desktop %*
if errorlevel 1 (
    pause
    exit /b 1
)
