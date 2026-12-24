@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if "%~1"=="" (
  ".\RozzModeling.exe" window-gi --scene "examples\studio.scene.json" --backend auto
) else (
  ".\RozzModeling.exe" window-gi --scene "%~1" --backend auto
)
if errorlevel 1 pause
