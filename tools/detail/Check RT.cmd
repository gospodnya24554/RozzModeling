@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
".\RozzModeling.exe" rt-info
set "report=RT-check-%RANDOM%-%RANDOM%"
mkdir "%report%" || goto failed
".\RozzModeling.exe" rt-info > "%report%\adapters.json"
for %%B in (dx12 vulkan auto) do (
  echo Testing %%B
  ".\RozzModeling.exe" trace-gi --backend %%B --scene "examples\studio.scene.json" --width 320 --height 180 --samples 8 --out "%report%\%%B.png" > "%report%\%%B.json" 2>&1
  type "%report%\%%B.json"
)
echo Results in %report%. A strict hardware check can fail if ray queries are unavailable.
echo For auto, check hardware_rt and traversal in auto.json.
pause
exit /b 0
:failed
echo Could not create the result folder.
pause
exit /b 1
