@echo off
cd /d "%~dp0"
if not exist .venv py -3.11 -m venv .venv || goto :fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
.venv\Scripts\python -m streamlit run app.py
:fail
pause
