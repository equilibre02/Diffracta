@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

call "%APP_DIR%scripts\find_env.bat" "%APP_DIR%"
set "FIND_RC=%ERRORLEVEL%"
if "%FIND_RC%"=="2" (
    if "%~1"=="" pause
    exit /b 1
)
if not "%FIND_RC%"=="0" (
    echo.
    echo ============================================================================
    echo [ОШИБКА] Не найдена рабочая среда Python для обновления Diffracta!
    echo ============================================================================
    echo.
    echo Проверьте наличие локальной папки ".\env\python.exe" или conda-среды "rietveld_app".
    echo.
    if "%~1"=="" pause
    exit /b 1
)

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
