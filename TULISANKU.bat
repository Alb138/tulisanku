@echo off
rem TULISANKU: double-click to start the app; the page opens by itself once the models are loaded.
rem Keep this window open while you use the app; close it to stop the app.
rem Extra options are passed on, e.g. a shortcut to "TULISANKU.bat --share" for a public link.
cd /d "%~dp0"
title TULISANKU app

rem already running? just open the page
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://localhost:8001/api/config | Out-Null; exit 0 } catch { exit 1 }"
if %errorlevel%==0 (
  echo TULISANKU is already running: opening http://localhost:8001
  start "" http://localhost:8001
  timeout /t 5 >nul
  exit /b
)

rem open the page as soon as the app answers (loading the models takes about a minute)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 150; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://localhost:8001/api/config | Out-Null; Start-Process 'http://localhost:8001'; break } catch { Start-Sleep 2 } }"
".venv\Scripts\python.exe" webapp\server.py %*
echo.
echo The app has stopped. Press any key to close this window.
pause >nul
