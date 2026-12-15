@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title AlphaGen Studio - install
echo.
echo  AlphaGen Studio - complete installation
echo  1) libraries + SAM 3.1 models   2) After Effects panel
echo.
if /i "%~1"=="auto" ( call "%~dp0setup.bat" auto ) else ( call "%~dp0setup.bat" )
if errorlevel 1 exit /b 1
if exist "%ProgramFiles%\Adobe\Adobe After Effects*" (
  if /i "%~1"=="auto" ( call "%~dp0after_effects\install.bat" x quiet ) else ( call "%~dp0after_effects\install.bat" )
) else (
  echo  After Effects not found - panel skipped ^(later: after_effects\install.bat^).
)
exit /b %errorlevel%
