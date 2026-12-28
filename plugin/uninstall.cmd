@echo off
rem Removes the plugin: double-click.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -Remove
echo.
pause
