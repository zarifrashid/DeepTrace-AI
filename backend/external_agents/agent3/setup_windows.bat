@echo off
setlocal

echo ========================================
echo DeepTrace Agent 3 - Windows Setup
echo ========================================
echo.
python --version
python -c "import sys; print('Python executable:', sys.executable)"
echo.

echo Upgrading pip/setuptools/wheel...
python -m pip install --upgrade pip setuptools wheel

echo.
echo Installing dependencies using prebuilt wheels...
pip install --prefer-binary -r requirements.txt

if errorlevel 1 (
    echo.
    echo INSTALL FAILED.
    echo Most common fix: install Python 3.11 or 3.12 from python.org,
    echo then delete .venv and create it again using py -3.11 -m venv .venv
    exit /b 1
)

echo.
echo Verifying imports...
python -c "import cv2, numpy, skimage, fastapi; print('cv2:', cv2.__version__); print('numpy:', numpy.__version__); print('skimage:', skimage.__version__); print('fastapi ok')"

if errorlevel 1 (
    echo Import verification failed.
    exit /b 1
)

echo.
echo Setup complete. Now run:
echo python cli.py --file samples/flicker_manipulated_like.mp4 --save
endlocal
