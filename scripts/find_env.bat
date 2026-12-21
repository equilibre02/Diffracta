@echo off
REM ============================================================================
REM Diffracta — Единый помощник поиска рабочей среды Python (портативной / Conda)
REM Использование: call "%~dp0scripts\find_env.bat" "%APP_DIR%" [--no-unpack]
REM Экспортирует: ENV_DIR, ENV_MODE, IS_PORTABLE, PATH, PYTHONIOENCODING
REM Коды возврата: 0 = среда готова, 1 = среда не найдена, 2 = ошибка conda-unpack
REM ============================================================================

set "FIND_APP_DIR=%~1"
if "%FIND_APP_DIR%"=="" (
    for %%I in ("%~dp0..") do set "FIND_APP_DIR=%%~fI\"
)
if not "%FIND_APP_DIR:~-1%"=="\" set "FIND_APP_DIR=%FIND_APP_DIR%\"

set "FIND_NO_UNPACK=0"
if /I "%~2"=="--no-unpack" set "FIND_NO_UNPACK=1"

set "ENV_DIR="
set "ENV_MODE="
set "IS_PORTABLE=0"

REM 1. Приоритет: локальная портативная среда .\env\ (после conda-pack)
if exist "%FIND_APP_DIR%env\python.exe" (
    set "ENV_DIR=%FIND_APP_DIR%env"
    set "ENV_MODE=локальная портативная среда (.\env)"
    set "IS_PORTABLE=1"
    goto :env_ready
)

REM 2. Поиск установленной conda-среды rietveld_app в стандартных путях Windows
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

REM 3. Уже активированная среда rietveld_app в текущем терминале
if /I "%CONDA_DEFAULT_ENV%"=="rietveld_app" (
    if exist "%CONDA_PREFIX%\python.exe" (
        set "ENV_DIR=%CONDA_PREFIX%"
        set "ENV_MODE=активная conda-среда (%CONDA_PREFIX%)"
        goto :env_ready
    )
)

REM 4. Динамический поиск через mamba / conda в PATH (нестандартный каталог установки)
for %%M in (mamba conda) do (
    for /f "delims=" %%P in ('where %%M 2^>nul') do (
        for /f "delims=" %%B in ('call "%%~P" info --base 2^>nul') do (
            if exist "%%~B\envs\rietveld_app\python.exe" (
                set "ENV_DIR=%%~B\envs\rietveld_app"
                set "ENV_MODE=conda-среда rietveld_app (%%~B)"
                goto :env_ready
            )
        )
    )
)

set "FIND_APP_DIR="
set "FIND_NO_UNPACK="
exit /b 1

:env_ready
if "%IS_PORTABLE%"=="1" (
    set "PATH=%ENV_DIR%;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%PATH%"
    set "CONDA_PREFIX=%ENV_DIR%"
    set "PYTHONNOUSERSITE=1"
    set "PYTHONPATH="
) else (
    set "PATH=%ENV_DIR%;%ENV_DIR%\Library\bin;%ENV_DIR%\Scripts;%PATH%"
)
set "PYTHONIOENCODING=utf-8"

if "%IS_PORTABLE%"=="1" if "%FIND_NO_UNPACK%"=="0" (
    if not exist "%ENV_DIR%\.unpacked" (
        if exist "%ENV_DIR%\Scripts\conda-unpack.exe" (
            echo.
            echo [Diffracta] Первичная настройка портативной среды ^(15-30 сек^)...
            "%ENV_DIR%\Scripts\conda-unpack.exe"
            if errorlevel 1 (
                echo.
                echo [ОШИБКА] Не удалось выполнить conda-unpack.exe.
                echo Убедитесь, что путь к папке не содержит русских букв и пробелов.
                set "FIND_APP_DIR="
                set "FIND_NO_UNPACK="
                exit /b 2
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
                set "FIND_APP_DIR="
                set "FIND_NO_UNPACK="
                exit /b 2
            )
            >"%ENV_DIR%\.unpacked" echo unpacked
        )
    )
)

set "FIND_APP_DIR="
set "FIND_NO_UNPACK="
exit /b 0
