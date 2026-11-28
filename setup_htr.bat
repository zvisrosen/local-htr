@echo off
setlocal
REM ============================================================
REM  Local HTR: one-time setup on Windows.
REM  Safe to re-run: steps that are already done are skipped.
REM
REM   1. Python packages (from requirements.txt)
REM   2. Ollama settings: model folder + parallel requests
REM   3. glm-ocr-htr      handwriting/text model (main model)
REM   4. LightOnOCR-3     tables model (optional)
REM   5. firered-ocr-q8   fallback model (optional)
REM
REM  Part of Local HTR. MIT License, see LICENSE.
REM ============================================================
cd /d "%~dp0"

echo.
echo === 1. Python packages ===
python --version || (echo Python not found. Install it from python.org and tick "Add to PATH". & pause & exit /b 1)
python -m pip install --upgrade -r requirements.txt
if errorlevel 1 (echo pip install failed. & pause & exit /b 1)

echo.
echo === 2. Ollama settings ===
where ollama >nul 2>&1 || (echo Ollama not found. Install it from https://ollama.com/download then re-run. & pause & exit /b 1)
ollama --version

echo.
echo Where should Ollama keep its models?
echo   Current setting: %OLLAMA_MODELS%
echo   (blank above = default, C:\Users\%USERNAME%\.ollama\models)
set "NEWDIR="
set /p NEWDIR="Folder path, or Enter to leave as is: "
if not "%NEWDIR%"=="" (
    if not exist "%NEWDIR%" mkdir "%NEWDIR%"
    setx OLLAMA_MODELS "%NEWDIR%" >nul
    set "OLLAMA_MODELS=%NEWDIR%"
    echo   OLLAMA_MODELS set to %NEWDIR%
)

REM Let Ollama work on several pages at once. glm-ocr is small enough
REM that 3 slots fit comfortably in 16 GB alongside a fallback model.
setx OLLAMA_NUM_PARALLEL 3 >nul
set "OLLAMA_NUM_PARALLEL=3"
echo   OLLAMA_NUM_PARALLEL set to 3

echo.
echo Restarting Ollama so the settings take effect...
taskkill /IM "ollama app.exe" /F >nul 2>&1
taskkill /IM ollama.exe /F >nul 2>&1
timeout /t 2 /nobreak >nul
if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" (
    start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
) else (
    start "" /min ollama serve
)
timeout /t 6 /nobreak >nul
ollama list >nul 2>&1 || (echo Ollama did not come back up. Start it from the Start menu, then re-run. & pause & exit /b 1)

echo.
echo === 3. glm-ocr-htr ===
ollama show glm-ocr-htr >nul 2>&1
if not errorlevel 1 (
    echo   already installed
) else (
    ollama pull glm-ocr || (echo Pull failed. & pause & exit /b 1)
    ollama create glm-ocr-htr -f models\glm-ocr-htr.Modelfile
)

echo.
echo === 4. LightOnOCR-3 (optional, for Tables to HTML) ===
ollama show richardyoung/lightonocr-3-4b >nul 2>&1
if not errorlevel 1 (
    echo   already installed
    goto firered
)
set "DOLO="
set /p DOLO="Install LightOnOCR-3 for turning tables and lists into HTML? (a few GB) [y/N]: "
if /i "%DOLO%"=="y" ollama pull richardyoung/lightonocr-3-4b

:firered
echo.
echo === 5. firered-ocr-q8 (optional fallback) ===
ollama show firered-ocr-q8 >nul 2>&1
if not errorlevel 1 (
    echo   already installed
    goto done
)
set "DOFR="
set /p DOFR="Install FireRed-OCR as a second opinion for difficult pages? (~2.3 GB) [y/N]: "
if /i not "%DOFR%"=="y" goto done
ollama pull hf.co/prithivMLmods/FireRed-OCR-GGUF:Q8_0 || (echo Pull failed. & goto done)
ollama create firered-ocr-q8 -f models\firered-ocr-q8.Modelfile

:done
echo.
echo ============================================================
echo  Ready. Double-click htr_launcher.pyw to start,
echo  or from a command prompt in this folder:
echo    python htr_transcribe.py --input some_folder_or.pdf --limit 5
echo ============================================================
pause
