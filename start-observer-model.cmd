@echo off
setlocal
cd /d "%~dp0"
for /f "tokens=1 delims==" %%V in ('set LLAMA_ARG_ 2^>nul') do set "%%V="
if not exist "bin\llama-b12977-cuda124\llama-server.exe" goto missing
if not exist "models\qwen35-2b\Qwen3.5-2B-Q4_K_M.gguf" goto missing
if not exist "models\qwen35-2b\mmproj-F16.gguf" goto missing
"bin\llama-b12977-cuda124\llama-server.exe" -m "models\qwen35-2b\Qwen3.5-2B-Q4_K_M.gguf" --mmproj "models\qwen35-2b\mmproj-F16.gguf" --host 127.0.0.1 --port 8080 --alias game-worker --reasoning off --no-agent --no-ui --no-ui-mcp-proxy --cors-origins localhost --no-cors-credentials -ngl 99 -c 4096 -np 1
if errorlevel 1 (
    pause
    exit /b 1
)
exit /b 0
:missing
echo Local model or server not found. See docs\WINDOWS_LOCAL_RUNBOOK.md.
pause
exit /b 1
