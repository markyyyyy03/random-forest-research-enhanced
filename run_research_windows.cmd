@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo Running all 12 analyses with research visuals, paired ablation, and training-size tests.
echo This takes longer than the standard model run.
call "%~dp0run_windows.cmd" --research-benchmarks %*
set "RF_RESEARCH_EXIT=%ERRORLEVEL%"
if not "%RF_PACKAGE_NO_PAUSE%"=="1" pause
exit /b %RF_RESEARCH_EXIT%
