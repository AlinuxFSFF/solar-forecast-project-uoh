@echo off
cd /d "%~dp0"
echo Starting SolarForecast... (close this window to stop)
python -m streamlit run app.py
pause
