@echo off
cd /d "%~dp0"
python hqreader.py %*
if errorlevel 1 pause

