@echo off
title Volleyball Highlights
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" "%~dp0start.py"
if errorlevel 1 pause
