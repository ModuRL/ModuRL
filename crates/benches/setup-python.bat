@echo off
setlocal
set "VENV=%~dp0.venv"
if not exist "%VENV%\Scripts\python.exe" (
    for %%V in (3.13 3.12 3.11 3.10) do (
        py -%%V -c "import sys" >nul 2>&1
        if not errorlevel 1 (
            py -%%V -m venv "%VENV%"
            if errorlevel 1 exit /b 1
            goto install
        )
    )
    echo Install Python 3.10 through 3.13 and the Windows Python Launcher first. 1>&2
    exit /b 1
)

:install
if not defined PYTORCH_INDEX_URL set "PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu"
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" --extra-index-url "%PYTORCH_INDEX_URL%"
if errorlevel 1 exit /b 1
echo Pass --python "%VENV%\Scripts\python.exe" to modurl-benches.
