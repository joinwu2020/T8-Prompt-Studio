@echo off
chcp 65001 >nul
cd /d "%~dp0"
python t8_webui.py %*
pause
