@echo off
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
  python Geometry.pyz
) else (
  py -3 Geometry.pyz
)
if errorlevel 1 pause
