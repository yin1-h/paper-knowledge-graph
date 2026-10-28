@echo off
REM Starts Paper Knowledge Graph from the source code (no exe needed): double-click this file.
REM Needs Python 3.11 with the packages in requirements.txt:  python -m pip install -r requirements.txt
cd /d "%~dp0"
python app.py
if errorlevel 1 pause
