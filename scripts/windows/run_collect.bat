@echo off
rem see README.md
set PYTHONIOENCODING=utf-8
cd /d "%~dp0\..\.."
if not exist data\logs mkdir data\logs
call .venv\Scripts\activate.bat
python -c "import pandas, lightgbm, sqlalchemy" 2>nul || (echo [%date% %time%] ERROR: packages missing in .venv. Run: .venv\Scripts\pip install -r requirements.txt >> data\logs\collect.log & exit /b 1)
python -m keiba collect %* >> data\logs\collect.log 2>&1
