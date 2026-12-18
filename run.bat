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
echo [ОШИБКА] Не найдена рабочая среда Python для запуска Diffracta!
echo ============================================================================
echo.
echo Проверены варианты:
echo   1. Локальная портативная среда: "%APP_DIR%env\python.exe"
echo   2. Conda-среда "rietveld_app" в miniforge3 / miniconda3 / anaconda3
echo      (каталоги %%USERPROFILE%%, %%LOCALAPPDATA%%, C:\, C:\ProgramData\).
echo.
echo Как исправить:
echo   - Без установки Python: скачайте готовый архив Diffracta-v1.0.0-Windows-Portable.zip
echo     из GitHub Releases и распакуйте его в папку без кириллицы (например, D:\Diffracta\).
echo   - Из исходников: запустите install.bat (создаст среду rietveld_app из environment.yml).
echo.
pause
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

if "%IS_PORTABLE%"=="1" (
    if not exist "%ENV_DIR%\.unpacked" (
        if exist "%ENV_DIR%\Scripts\conda-unpack.exe" (
            echo.
            echo [Diffracta] Первичная настройка портативной среды ^(15-30 сек^)...
            "%ENV_DIR%\Scripts\conda-unpack.exe"
            if errorlevel 1 (
                echo.
                echo [ОШИБКА] Не удалось выполнить conda-unpack.exe.
                echo Убедитесь, что путь к папке не содержит русских букв и пробелов.
                pause
                exit /b 1
            )
            >"%ENV_DIR%\.unpacked" echo unpacked
        ) else if exist "%ENV_DIR%\_conda-unpack.exe" (
            echo.
            echo [Diffracta] Первичная настройка портативной среды ^(15-30 сек^)...
            "%ENV_DIR%\_conda-unpack.exe"
            if errorlevel 1 (
                echo.
                echo [ОШИБКА] Не удалось выполнить _conda-unpack.exe.
                echo Убедитесь, что путь к папке не содержит русских букв и пробелов.
                pause
                exit /b 1
            )
            >"%ENV_DIR%\.unpacked" echo unpacked
        )
    )
)

echo.
echo ============================================================================
echo   Diffracta — Запуск веб-интерфейса (GSAS-II + Streamlit)
echo   Среда: %ENV_MODE%
echo   Путь:  %ENV_DIR%
echo   Откройте в браузере: http://localhost:8501
echo ============================================================================
echo.

"%ENV_DIR%\python.exe" -m streamlit run "%APP_DIR%app.py" --server.headless false
set "EXIT_CODE=%errorlevel%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo ============================================================================
    echo [ОШИБКА] Приложение завершилось с кодом %EXIT_CODE%.
    echo Проверьте сообщения выше или запустите автопроверку:
    echo   "%ENV_DIR%\python.exe" tests\test_stage1.py
    echo ============================================================================
    pause
    exit /b %EXIT_CODE%
)

exit /b 0
