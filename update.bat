@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

set "ENV_DIR="
set "ENV_MODE="
set "IS_PORTABLE=0"

REM 1. Приоритет: локальная портативная среда .\env\ (после conda-pack)
if exist "%APP_DIR%env\python.exe" (
    set "ENV_DIR=%APP_DIR%env"
    set "ENV_MODE=локальная портативная среда (.\env)"
    set "IS_PORTABLE=1"
    goto :env_ready
)

REM 2. Поиск установленной conda-среды rietveld_app
for %%R in (
    "%USERPROFILE%\miniforge3"
    "%USERPROFILE%\miniconda3"
    "%USERPROFILE%\anaconda3"
    "%LOCALAPPDATA%\miniforge3"
    "%LOCALAPPDATA%\miniconda3"
    "%LOCALAPPDATA%\anaconda3"
    "C:\miniforge3"
    "C:\miniconda3"
    "C:\anaconda3"
    "C:\ProgramData\miniforge3"
    "C:\ProgramData\miniconda3"
    "C:\ProgramData\anaconda3"
) do (
    if exist "%%~R\envs\rietveld_app\python.exe" (
        set "ENV_DIR=%%~R\envs\rietveld_app"
        set "ENV_MODE=conda-среда rietveld_app (%%~R)"
        goto :env_ready
    )
)

REM 3. Запасной вариант: уже активированная среда в текущем терминале
if /I "%CONDA_DEFAULT_ENV%"=="rietveld_app" (
    if exist "%CONDA_PREFIX%\python.exe" (
        set "ENV_DIR=%CONDA_PREFIX%"
        set "ENV_MODE=активная conda-среда (%CONDA_PREFIX%)"
        goto :env_ready
    )
)

echo.
echo ============================================================================
echo [ОШИБКА] Не найдена рабочая среда Python для обновления Diffracta!
echo ============================================================================
echo.
echo Проверьте наличие локальной папки ".\env\python.exe" или conda-среды "rietveld_app".
echo.
if "%~1"=="" pause
exit /b 1

:env_ready
if "%IS_PORTABLE%"=="1" (
    set "PATH=%~dp0env;%~dp0env\Library\bin;%~dp0env\Scripts;%PATH%"
    set "CONDA_PREFIX=%~dp0env"
    set "PYTHONNOUSERSITE=1"
    set "PYTHONPATH="
) else (
    set "PATH=%ENV_DIR%;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%PATH%"
)
set "PYTHONIOENCODING=utf-8"

echo.
echo ============================================================================
echo   Diffracta — Безопасное обновление кода приложения
echo   Среда: %ENV_MODE%
echo   (Папки env\, workspace\ и data\ не затрагиваются)
echo ============================================================================
echo.

set "DIFFRACTA_RUNNING_IN_UPDATE_BAT=1"
"%ENV_DIR%\python.exe" "%APP_DIR%scripts\apply_update.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if exist "%APP_DIR%update.bat.new" (
    if "%EXIT_CODE%"=="0" (
        move /y "%APP_DIR%update.bat.new" "%APP_DIR%update.bat" >nul 2>&1
        echo [Diffracta] Сценарий update.bat обновлён.
    ) else (
        del /f /q "%APP_DIR%update.bat.new" >nul 2>&1
    )
    if "%~1"=="" pause
    exit /b %EXIT_CODE%
)
if "%~1"=="" pause
exit /b %EXIT_CODE%
