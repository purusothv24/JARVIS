@echo off
setlocal

set "JARVIS_ROOT=%~dp0"
set "JARVIS_PYTHON=%LOCALAPPDATA%\JARVIS\venvs\prototype\Scripts\python.exe"

if not exist "%JARVIS_PYTHON%" (
    echo JARVIS virtual environment not found. See README.md for setup instructions. 1>&2
    exit /b 1
)

pushd "%JARVIS_ROOT%"
"%JARVIS_PYTHON%" "main.py" --wake-word %*
set "JARVIS_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %JARVIS_EXIT_CODE%
