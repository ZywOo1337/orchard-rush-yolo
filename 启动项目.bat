@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

set "PYEXE="
set "PYFLAG="
if defined ORCHARD_PYTHON (
    if not exist "%ORCHARD_PYTHON%" goto invalid_override
    set "PYEXE=%ORCHARD_PYTHON%"
    goto resolved
)
if exist ".venv\Scripts\python.exe" (
    set "PYEXE=%CD%\.venv\Scripts\python.exe"
    goto resolved
)
if exist "D:\anaconda\envs\timegan\python.exe" (
    set "PYEXE=D:\anaconda\envs\timegan\python.exe"
    goto resolved
)
where py.exe >nul 2>nul
if not errorlevel 1 (
    py.exe -3.12 --version >nul 2>nul
    if not errorlevel 1 (
        set "PYEXE=py.exe"
        set "PYFLAG=-3.12"
        goto resolved
    )
)
where python.exe >nul 2>nul
if not errorlevel 1 (
    set "PYEXE=python.exe"
    goto resolved
)
echo Python 3.12 was not found. See README.md for setup instructions.
goto startup_error

:invalid_override
echo ORCHARD_PYTHON must point to an existing python.exe.
goto startup_error

:resolved
if /i "%~1"=="--check" goto check
if /i "%~1"=="human" goto human
if /i "%~1"=="auto" goto auto
if /i "%~1"=="labels" goto labels
if /i "%~1"=="screen" goto screen
if /i "%~1"=="plix-labels" goto plix_labels
if /i "%~1"=="tune" goto tune
if /i "%~1"=="self-train" goto self_train
if /i "%~1"=="observe-train" goto observe_train
if not "%~1"=="" (
    echo Usage: launch without arguments, or pass human, auto, labels, screen, plix-labels, tune, self-train, observe-train, or --check.
    popd
    exit /b 2
)

echo Orchard Rush
echo.
echo   1  Human game         SPACE starts, ESC closes
echo   2  YOLO auto play     starts automatically, ESC closes
echo   3  Manual label review
echo   4  Full-screen Plix AI   F8 starts or pauses
echo   5  Inspect Plix boxes in LabelImg
echo   6  Tune Plix bomb check using labeled replays
echo   7  Self-training Plix AI loop   auto-play + auto-restart + hot-reload training
echo   8  Observe-only Plix learning   you play, AI captures missed fruits and self-trains
echo   Q  Quit
echo.
choice /C 12345678Q /N /M "Select 1-8 or Q: "
if errorlevel 9 goto success
if errorlevel 8 goto observe_train
if errorlevel 7 goto self_train
if errorlevel 6 goto tune
if errorlevel 5 goto plix_labels
if errorlevel 4 goto screen
if errorlevel 3 goto labels
if errorlevel 2 goto auto
if errorlevel 1 goto human
goto startup_error

:human
"%PYEXE%" %PYFLAG% game.py
goto done

:auto
"%PYEXE%" %PYFLAG% autoplay.py play
goto done

:labels
"%PYEXE%" %PYFLAG% label.py
goto done

:screen
"%PYEXE%" %PYFLAG% screen_autoplay.py
goto done

:tune
"%PYEXE%" %PYFLAG% plix_optimize_guard.py --publish
goto done

:self_train
"%PYEXE%" %PYFLAG% plix_self_train.py
goto done

:observe_train
"%PYEXE%" %PYFLAG% plix_self_train.py --observe-only
goto done

:plix_labels
set "PLIX_LABELS=labelimg_workspace_plix"
if exist "labelimg_workspace_plix_v2\annotations\classes.txt" set "PLIX_LABELS=labelimg_workspace_plix_v2"
if not exist "%PLIX_LABELS%\classes.txt" (
    echo The Plix LabelImg workspace is missing.
    goto startup_error
)
set "LABELIMG_EXE=D:\anaconda\envs\labelimg\Scripts\labelImg.exe"
if defined ORCHARD_LABELIMG set "LABELIMG_EXE=%ORCHARD_LABELIMG%"
if not exist "%LABELIMG_EXE%" (
    echo LabelImg was not found. Set ORCHARD_LABELIMG to your labelImg.exe path.
    goto startup_error
)
"%LABELIMG_EXE%" "%CD%\%PLIX_LABELS%\images" "%CD%\%PLIX_LABELS%\classes.txt" "%CD%\%PLIX_LABELS%\annotations"
goto done

:check
"%PYEXE%" %PYFLAG% -c "import sys, cv2, imageio_ffmpeg, mss, numpy, pygame, torch, ultralytics, yaml; print(sys.executable); print('CUDA available:', torch.cuda.is_available())"
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%

:done
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" goto success
echo.
echo The project exited with status %RESULT%. See README.md for setup.
if "%~1"=="" pause
popd
exit /b %RESULT%

:startup_error
if "%~1"=="" pause
popd
exit /b 1

:success
popd
exit /b 0
