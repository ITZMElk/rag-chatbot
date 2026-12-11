@echo off
cd /d "%~dp0"
call "%~dp0venv\Scripts\activate.bat"
python -m streamlit run app.py
pause