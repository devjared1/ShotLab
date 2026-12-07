@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install "opencv-python>=4.10,<5" "Pillow>=10,<13" || goto fail
echo Setup complete. Run Launch.bat.
pause
exit /b 0
:fail
echo Setup failed. Install Python 3.12 64-bit and retry.
pause
exit /b 1
