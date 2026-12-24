@echo off
title Volleyball Highlights setup
if not exist "%~dp0app\start.py" (
  echo Please unzip the whole folder first:
  echo right-click the zip file, choose "Extract All", then run Install from the new folder.
  echo.
  pause
  exit /b 1
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
echo.
pause
