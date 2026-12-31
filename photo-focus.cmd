@echo off
rem Improve photos on Windows: .\photo-focus.cmd "photo.jpg"
setlocal
set "PY=%USERPROFILE%\.cache\photo-focus\venv-v1\Scripts\python.exe"
if not exist "%PY%" (
  echo Photo Focus is not set up yet. Follow the one-time setup in "%~dp0README.md". 1>&2
  exit /b 1
)
"%PY%" "%~dp0skills\photo-focus\scripts\improve.py" %*
exit /b %errorlevel%
