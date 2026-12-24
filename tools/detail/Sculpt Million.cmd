@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if "%~1"=="" (
  ".\RozzModeling.exe" sculpt --sphere 1024 --out "Sculpt.ply"
) else (
  ".\RozzModeling.exe" sculpt --mesh "%~1" --out "Sculpt.ply"
)
if errorlevel 1 pause
