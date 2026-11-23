@echo off
rem save odds snapshots. e.g. run_odds.bat odds-snapshot --label prev / run_odds.bat odds-watch
set PYTHONIOENCODING=utf-8
cd /d "%~dp0\..\.."
if not exist data\logs mkdir data\logs
call .venv\Scripts\activate.bat
python -m keiba %* >> data\logs\%1.log 2>&1
