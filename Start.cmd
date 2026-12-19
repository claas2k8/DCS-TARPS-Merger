@echo off
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto deps
py -3.12 -m venv .venv || python -m venv .venv || goto fail
:deps
.venv\Scripts\python.exe -c "import cv2,numpy,scipy,tkinter" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
.venv\Scripts\python.exe merge.py || goto fail
exit /b
:fail
echo Check Python 3.12 with Tcl/Tk and internet access for first setup.
pause
