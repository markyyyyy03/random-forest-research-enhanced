@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "RF_PACKAGE_ROOT=%~dp0"
set "RF_PACKAGE_EXIT=0"
set "RF_PACKAGE_PAUSE=1"
set "RF_PACKAGE_PUSHED=0"
if "%RF_PACKAGE_NO_PAUSE%"=="1" set "RF_PACKAGE_PAUSE=0"
if not "%~1"=="" set "RF_PACKAGE_PAUSE=0"

if not exist "%RF_PACKAGE_ROOT%random_forest_smote_shap_security_recall_advanced.py" goto missing_program
if not exist "%RF_PACKAGE_ROOT%data\Data Privacy form.xlsx" goto missing_data
if exist "%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" goto run_program

echo Setting up the local Python environment first...
call "%RF_PACKAGE_ROOT%setup_windows.cmd" --no-pause
if errorlevel 1 goto setup_failed
if not exist "%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" goto setup_failed

:run_program
pushd "%RF_PACKAGE_ROOT%"
if errorlevel 1 goto folder_failed
set "RF_PACKAGE_PUSHED=1"
echo Running training-only Random Forest optimization and SHAP on six datasets...
echo The results will be saved under outputs\random_forest_advanced.
echo.
"%RF_PACKAGE_ROOT%.venv\Scripts\python.exe" -u "%RF_PACKAGE_ROOT%random_forest_smote_shap_security_recall_advanced.py" --data-dir "%RF_PACKAGE_ROOT%data" %*
set "RF_PACKAGE_EXIT=%ERRORLEVEL%"
echo.
if "%RF_PACKAGE_EXIT%"=="0" goto run_succeeded
echo The run reported an error. Read the messages above.
echo Successful results, when available, are retained in the HTML report.
goto finish

:run_succeeded
echo Run completed. Ctrl+click the HTML report link in a supported terminal.
echo You can also copy the file:/// link into a browser. Opening is manual.
goto finish

:missing_program
echo ERROR: The main Python file is missing. Extract the whole ZIP before running it.
set "RF_PACKAGE_EXIT=1"
goto finish

:missing_data
echo ERROR: The data folder is missing or incomplete. Extract the whole ZIP first.
set "RF_PACKAGE_EXIT=1"
goto finish

:setup_failed
echo ERROR: Setup did not finish. Run setup_windows.cmd and read its error message.
set "RF_PACKAGE_EXIT=1"
goto finish

:folder_failed
echo ERROR: The extracted project folder could not be opened.
set "RF_PACKAGE_EXIT=1"
goto finish

:finish
if "%RF_PACKAGE_PUSHED%"=="1" popd
if "%RF_PACKAGE_PAUSE%"=="1" pause
exit /b %RF_PACKAGE_EXIT%
