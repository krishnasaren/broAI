@echo off
REM ============================================================
REM  MyAI System - Windows Setup Script
REM  Double-click this file or run from Command Prompt / PowerShell
REM ============================================================

title MyAI System Setup

echo.
echo  ============================================================
echo   MyAI System -- Windows Automated Setup
echo  ============================================================
echo.

REM Check Python
python --version >nul 2>&1

if errorlevel 1 (
    echo  [ERROR] Python not found!
    echo  Download Python 3.10+ from: https://www.python.org/downloads/
    echo  Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version') do set PYVER=%%i
echo  [OK] Python %PYVER% found

REM Create virtual environment
echo.
echo  [1/5] Creating virtual environment...
if not exist venv (
    python -m venv venv
    echo  [OK] venv\ created
) else (
    echo  [OK] venv\ already exists
)

REM Activate venv
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo  [2/5] Upgrading pip...
python -m pip install --upgrade pip --quiet

REM Detect CUDA
echo.
echo  [3/5] Detecting hardware...
python -c "import torch; print('GPU: CUDA available')" 2>nul
if errorlevel 1 (
    echo  No GPU detected -- installing CPU PyTorch
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
) else (
    echo  GPU detected -- installing CUDA PyTorch ^(CUDA 12.1^)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --quiet
)

REM Install dependencies
echo.
echo  [4/5] Installing dependencies...
pip install fastapi uvicorn[standard] pydantic tqdm numpy rich regex sentencepiece --quiet
echo  [OK] All dependencies installed

REM Create directories
echo.
echo  [5/5] Creating directories...
if not exist data         mkdir data
if not exist checkpoints  mkdir checkpoints
if not exist tokenizer    mkdir tokenizer
if not exist logs         mkdir logs
echo  [OK] Directories created

REM Create .env
if not exist .env (
    echo MODEL_PATH=checkpoints/best > .env
    echo TOKENIZER_PATH=tokenizer >> .env
    echo HOST=0.0.0.0 >> .env
    echo PORT=8000 >> .env
    echo DEVICE=auto >> .env
    echo  [OK] .env created
)

echo.
echo  ============================================================
echo   Setup Complete!
echo  ============================================================
echo.
echo   Next steps:
echo.
echo   1. Activate environment:
echo      venv\Scripts\activate
echo.
echo   2. Train tokenizer:
echo      python scripts\pipeline.py --step tokenizer
echo.
echo   3. Pre-train model:
echo      python scripts\pipeline.py --step pretrain --model nano --steps 500
echo.
echo   4. Fine-tune model:
echo      python scripts\pipeline.py --step sft --model nano --steps 200
echo.
echo   5. Start web server:
echo      python scripts\pipeline.py --step serve
echo      Then open: http://localhost:8000
echo.
echo   6. Or use console chat:
echo      python cli.py
echo.
echo  ============================================================
echo.
pause
