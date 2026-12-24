@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if not "%~1"=="" goto custom
if exist "Demo-Rosette.rzvg" goto view
echo Building the indexed mesh and cluster tree. The first run writes about 121 MB.
if not exist "Demo-Rosette.ply" ".\RozzModeling.exe" sculpt-batch --sphere 1024 --strokes "examples\rosette-strokes.json" --out "Demo-Rosette.ply"
if errorlevel 1 goto failed
".\RozzModeling.exe" pack-virtual --mesh "Demo-Rosette.ply" --out "Demo-Rosette.rzvg"
if errorlevel 1 goto failed
:view
".\RozzModeling.exe" window-virtual --store "Demo-Rosette.rzvg" --cache-mib 16
if errorlevel 1 goto failed
exit /b 0
:custom
if /I "%~x1"==".rzvg" (
  ".\RozzModeling.exe" window-virtual --store "%~1"
) else (
  ".\RozzModeling.exe" pack-virtual --mesh "%~1" --out "%~1.rzvg"
  if errorlevel 1 goto failed
  ".\RozzModeling.exe" window-virtual --store "%~1.rzvg"
)
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
