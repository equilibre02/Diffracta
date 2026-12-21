@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

call "%APP_DIR%scripts\find_env.bat" "%APP_DIR%"
set "FIND_RC=%ERRORLEVEL%"
if "%FIND_RC%"=="2" (
    pause
    exit /b 1
)
if not "%FIND_RC%"=="0" (
    echo.
    echo ============================================================================
    echo [ОШИБКА] Не найдена рабочая среда Python для запуска Diffracta!
    echo ============================================================================
    echo.
    echo Проверены варианты:
    echo   1. Локальная портативная среда: "%APP_DIR%env\python.exe"
    echo   2. Conda-среда "rietveld_app" в miniforge3 / miniconda3 / anaconda3
    echo      ^(каталоги %%USERPROFILE%%, %%LOCALAPPDATA%%, C:\, C:\ProgramData\ и PATH^).
    echo.
    echo Как исправить:
    echo   - Без установки Python: скачайте готовый архив Diffracta-Windows-Portable.zip
    echo     из GitHub Releases и распакуйте его в папку без кириллицы ^(например, D:\Diffracta\^).
    echo   - Из исходников: запустите install.bat ^(создаст среду rietveld_app из environment.yml^).
    echo.
    pause
    exit /b 1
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
set "EXIT_CODE=%ERRORLEVEL%"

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
