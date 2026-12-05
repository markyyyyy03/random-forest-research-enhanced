@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "RF_PACKAGE_ROOT=%~dp0"
set "RF_PACKAGE_EXIT=0"
set "RF_PACKAGE_PAUSE=1"
if /I "%~1"=="--no-pause" set "RF_PACKAGE_PAUSE=0"
if "%RF_PACKAGE_NO_PAUSE%"=="1" set "RF_PACKAGE_PAUSE=0"

if not exist "%RF_PACKAGE_ROOT%requirements.txt" goto missing_requirements
if exist "%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" goto install_dependencies

echo Checking for 64-bit Python 3.12 or newer...
py -3 -c "import struct,sys; raise SystemExit(0 if sys.version_info >= (3,12) and struct.calcsize('P') == 8 and sys.platform == 'win32' else 1)" >nul 2>&1
if not errorlevel 1 goto create_with_py
python -c "import struct,sys; raise SystemExit(0 if sys.version_info >= (3,12) and struct.calcsize('P') == 8 and sys.platform == 'win32' else 1)" >nul 2>&1
if not errorlevel 1 goto create_with_python
goto missing_python

:create_with_py
echo Creating the project's local Python environment...
py -3 -m venv "%RF_PACKAGE_ROOT%.venv"
if errorlevel 1 goto environment_failed
goto install_dependencies

:create_with_python
echo Creating the project's local Python environment...
python -m venv "%RF_PACKAGE_ROOT%.venv"
if errorlevel 1 goto environment_failed
goto install_dependencies

:install_dependencies
"%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" -c "import struct,sys; raise SystemExit(0 if sys.version_info >= (3,12) and struct.calcsize('P') == 8 and sys.platform == 'win32' else 1)" >nul 2>&1
if errorlevel 1 goto invalid_environment
"%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" -m pip --version >nul 2>&1
if errorlevel 1 goto missing_pip
if exist "%RF_PACKAGE_ROOT%wheels\*.whl" goto install_offline

echo Installing the required packages. Internet access is needed for this step.
"%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" -m pip install --disable-pip-version-check --prefer-binary -r "%RF_PACKAGE_ROOT%requirements.txt"
if errorlevel 1 goto installation_failed
goto verify_dependencies

:install_offline
echo Installing packages from the included wheels folder...
"%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-index --find-links "%RF_PACKAGE_ROOT%wheels" -r "%RF_PACKAGE_ROOT%requirements.txt"
if errorlevel 1 goto installation_failed
goto verify_dependencies

:verify_dependencies
echo Checking the installed libraries...
"%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" -c "import importlib,sys; [importlib.import_module(name) for name in ('numpy','pandas','scipy','sklearn','imblearn','openpyxl','shap','matplotlib','threadpoolctl','psutil')]; print('Dependencies are ready. Python:',sys.version.split()[0])"
if errorlevel 1 goto verification_failed
echo.
echo Setup complete. Double-click run_windows.cmd to run all six datasets.
goto finish

:missing_requirements
echo ERROR: requirements.txt is missing. Extract the whole ZIP before running setup.
set "RF_PACKAGE_EXIT=1"
goto finish

:missing_python
echo ERROR: A 64-bit Windows installation of Python 3.12 or newer is required.
echo Install Python from https://www.python.org/downloads/windows/
echo Enable the Python launcher or the Add Python to PATH option, then rerun setup.
set "RF_PACKAGE_EXIT=1"
goto finish

:environment_failed
echo ERROR: Python could not create the local .venv environment.
echo Extract the package to a writable folder and rerun setup.
set "RF_PACKAGE_EXIT=1"
goto finish

:invalid_environment
echo ERROR: The existing .venv is not a usable 64-bit Windows Python 3.12+ environment.
echo Rename that .venv folder and run setup again to create a new environment.
set "RF_PACKAGE_EXIT=1"
goto finish

:missing_pip
echo ERROR: pip is unavailable in the local environment.
echo Rename .venv, repair your Python installation with pip enabled, then rerun setup.
set "RF_PACKAGE_EXIT=1"
goto finish

:installation_failed
echo ERROR: Package installation failed. Read the pip error above.
echo For online setup, check your Internet connection and rerun setup_windows.cmd.
echo If a wheels folder is included, its wheels must match your Python version and platform.
set "RF_PACKAGE_EXIT=1"
goto finish

:verification_failed
echo ERROR: A required library failed to import. Read the error above and rerun setup.
set "RF_PACKAGE_EXIT=1"
goto finish

:finish
if "%RF_PACKAGE_PAUSE%"=="1" pause
exit /b %RF_PACKAGE_EXIT%
