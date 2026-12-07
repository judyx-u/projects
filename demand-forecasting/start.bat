@echo off
chcp 65001 >nul
rem Запуск API та інтерфейсу однією командою (Windows)
cd /d "%~dp0"

set PY=C:\Users\uzimi\.venvs\house-price\Scripts
if not exist "%PY%\python.exe" set PY=.venv\Scripts

start "Demand forecast API" "%PY%\python.exe" app.py
timeout /t 4 /nobreak >nul
"%PY%\streamlit.exe" run ui\streamlit_app.py --server.port 8502
