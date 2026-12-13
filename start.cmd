@echo off
setlocal
cd /d "%~dp0"
if exist "bin\input-py313\PIL" (
    where.exe pyw.exe >nul 2>&1
    if errorlevel 1 goto fallback
    py.exe -3.13 -I -S -B -c "import sys; sys.path.insert(0, 'bin/input-py313'); import tkinter, PIL.ImageTk, yaml, httpx" >nul 2>&1
    if not errorlevel 1 (
        start "" pyw.exe -3.13 -I -S -B -X utf8 scripts\workbench.py
        if not errorlevel 1 exit /b 0
    )
)
:fallback
if not exist ".venv\Scripts\pythonw.exe" (
    echo Project Python environment not found. See docs\WINDOWS_LOCAL_RUNBOOK.md.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -X utf8 scripts\workbench.py
