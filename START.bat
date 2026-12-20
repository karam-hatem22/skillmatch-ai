@echo off
title SkillMatch AI
color 0A
echo.
echo  ============================================
echo    SkillMatch AI - Career Recommendation
echo  ============================================
echo.
echo  Starting server...
echo  Browser will open automatically.
echo.
echo  To stop: press Ctrl+C
echo.

cd /d "%~dp0"

python run.py

if errorlevel 1 (
    echo.
    echo  ERROR: Something went wrong.
    echo  Make sure Python is installed:
    echo    https://www.python.org/downloads/
    echo.
    echo  Then run:
    echo    pip install numpy scipy scikit-learn
    echo.
    pause
)
