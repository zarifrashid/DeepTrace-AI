@echo off
setlocal
REM DeepTrace Agent 3 full-stack setup for Windows. Recommended Python: 3.11.x
py -3.11 --version || (echo Python 3.11 not found. Install Python 3.11.9 first. && exit /b 1)
if exist .venv rmdir /s /q .venv
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install --prefer-binary -r requirements-fullstack.txt
python cli_fullstack.py --file samples\flicker_manipulated_like.mp4 --save --allow-fallback
echo.
echo If the default model downloaded correctly, rerun without --allow-fallback:
echo python cli_fullstack.py --file samples\flicker_manipulated_like.mp4 --save
endlocal
