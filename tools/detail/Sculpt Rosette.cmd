@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
".\RozzModeling.exe" sculpt --sphere 1024 --strokes "examples\rosette-strokes.json" --out "Rosette.ply"
if errorlevel 1 pause
