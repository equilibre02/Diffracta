@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

set "CHECK_ONLY=0"
if /I "%~1"=="--check-only" set "CHECK_ONLY=1"

REM 1. Проверка уже установленной портативной среды .\env\
if exist "%APP_DIR%env\python.exe" (
    echo [Diffracta] Найдена готовая локальная портативная среда: "%APP_DIR%env"
    echo [Diffracta] Установка не требуется — запускайте run.bat.
    if "%CHECK_ONLY%"=="0" pause
    exit /b 0
)

REM 2. Проверка уже установленной conda-среды rietveld_app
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
        echo [Diffracta] Найдена готовая conda-среда rietveld_app: "%%~R\envs\rietveld_app"
        echo [Diffracta] Установка не требуется — запускайте run.bat.
        if "%CHECK_ONLY%"=="0" pause
        exit /b 0
    )
)

REM 3. Поиск mamba / conda в стандартных путях Windows и PATH
set "PKG_MGR="
set "PKG_KIND="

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
    if not defined PKG_MGR if exist "%%~R\condabin\mamba.bat" (
        set "PKG_MGR=%%~R\condabin\mamba.bat"
        set "PKG_KIND=mamba"
    )
    if not defined PKG_MGR if exist "%%~R\Library\bin\mamba.exe" (
        set "PKG_MGR=%%~R\Library\bin\mamba.exe"
        set "PKG_KIND=mamba"
    )
    if not defined PKG_MGR if exist "%%~R\Scripts\mamba.exe" (
        set "PKG_MGR=%%~R\Scripts\mamba.exe"
        set "PKG_KIND=mamba"
    )
    if not defined PKG_MGR if exist "%%~R\condabin\conda.bat" (
        set "PKG_MGR=%%~R\condabin\conda.bat"
        set "PKG_KIND=conda"
    )
    if not defined PKG_MGR if exist "%%~R\Scripts\conda.exe" (
        set "PKG_MGR=%%~R\Scripts\conda.exe"
        set "PKG_KIND=conda"
    )
)

if not defined PKG_MGR (
    for /f "delims=" %%P in ('where mamba 2^>nul') do (
        if not defined PKG_MGR (
            set "PKG_MGR=%%~P"
            set "PKG_KIND=mamba"
        )
    )
)

if not defined PKG_MGR (
    for /f "delims=" %%P in ('where conda 2^>nul') do (
        if not defined PKG_MGR (
            set "PKG_MGR=%%~P"
            set "PKG_KIND=conda"
        )
    )
)

if not defined PKG_MGR goto :no_conda

if "%CHECK_ONLY%"=="1" (
    echo [Diffracta] Найден менеджер сред %PKG_KIND%: "%PKG_MGR%"
    echo [Diffracta] Готово к созданию среды rietveld_app из environment.yml.
    exit /b 0
)

echo.
echo ============================================================================
echo   Diffracta — Установка окружения rietveld_app из environment.yml
echo   Инструмент: %PKG_KIND% ^(%PKG_MGR%^)
echo ============================================================================
echo.

call "%PKG_MGR%" env create -f "%APP_DIR%environment.yml"
if errorlevel 1 (
    echo.
    echo [ОШИБКА] Не удалось создать среду rietveld_app из environment.yml.
    echo Проверьте подключение к интернету и отсутствие кириллицы в пути.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo   [Diffracta] Среда rietveld_app успешно установлена!
echo   Теперь запустите run.bat для открытия приложения.
echo ============================================================================
echo.
pause
exit /b 0

:no_conda
echo.
echo ============================================================================
echo [Diffracta] Conda / Mamba не найдены на этом компьютере.
echo ============================================================================
echo.
echo Выберите один из двух способов установки:
echo   1. Без установки Python ^(рекомендуется для лаборатории^):
echo      Скачайте готовый архив Diffracta-v1.0.0-Windows-Portable.zip
echo      в разделе GitHub Releases, распакуйте в папку без кириллицы
echo      ^(например, D:\Diffracta\^) и запустите run.bat.
echo   2. Из исходников:
echo      Установите Miniforge3 ^(https://conda-forge.org/miniforge/^),
echo      затем повторно запустите install.bat.
echo.
if "%CHECK_ONLY%"=="0" pause
exit /b 1
