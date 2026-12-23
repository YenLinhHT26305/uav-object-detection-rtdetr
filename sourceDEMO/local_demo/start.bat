@echo off
cd /d "%~dp0"
if exist "..\..\.venv\Scripts\python.exe" (
  "..\..\.venv\Scripts\python.exe" server.py
) else if exist "..\..\local_demo\.venv\Scripts\python.exe" (
  "..\..\local_demo\.venv\Scripts\python.exe" server.py
) else (
  python server.py
)
pause
