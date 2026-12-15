@echo off
setlocal EnableExtensions
rem AlphaGen Studio - panel do After Effects (2023 a novejsi). Bez prav spravce: instaluje do profilu uzivatele.
rem   install.bat            podepsany panel z AlphaGenStudio-AE.zxp (firemni PC, bez vyvojarskeho rezimu)
rem   install.bat dev        nepodepsana kopie slozky panel\ (jen kdyz je zapnuty PlayerDebugMode)
rem   install.bat uninstall  odebere panel
cd /d "%~dp0"
set "EXT=%APPDATA%\Adobe\CEP\extensions\com.petroza.alphagen.ae"
set "CFG=%APPDATA%\AlphaGenStudio"
rem systemove nastroje - Git for Windows muze mit v PATH vlastni tar/find
set "SYS=%SystemRoot%\System32"
for %%I in ("%~dp0..") do set "ROOT=%%~fI"

echo.
echo  AlphaGen Studio - After Effects panel
echo  -------------------------------------

"%SYS%\tasklist.exe" /FI "IMAGENAME eq AfterFX.exe" 2>nul | "%SYS%\find.exe" /I "AfterFX.exe" >nul && (
  echo  ! After Effects is running. Close it first, then run this again.
  echo.
  if /I not "%~2"=="quiet" pause
  exit /b 1
)

if /I "%~1"=="uninstall" (
  if exist "%EXT%" rmdir /S /Q "%EXT%"
  echo  Panel removed.
  echo.
  pause
  exit /b 0
)

if exist "%EXT%" rmdir /S /Q "%EXT%"
mkdir "%EXT%" || goto :fail

if /I "%~1"=="dev" (
  "%SYS%\xcopy.exe" "panel" "%EXT%" /E /I /Q /Y >nul || goto :fail
  echo  Installed UNSIGNED copy of panel\ - works only with PlayerDebugMode enabled.
) else (
  if not exist "AlphaGenStudio-AE.zxp" (
    echo  ! AlphaGenStudio-AE.zxp is missing next to this file.
    goto :fail
  )
  rem .zxp je ZIP s podpisem - rozbaleni zachova META-INF\signatures.xml, After Effects podpis overi sam
  "%SYS%\tar.exe" -xf "AlphaGenStudio-AE.zxp" -C "%EXT%" || goto :fail
  if not exist "%EXT%\META-INF\signatures.xml" (
    echo  ! The package is not signed.
    goto :fail
  )
  echo  Installed signed panel.
)

rem kde je AlphaGen Studio (panel ho spousti) - slozka nad after_effects\
if not exist "%CFG%" mkdir "%CFG%"
> "%CFG%\root.txt" echo %ROOT%
echo  AlphaGen Studio folder: %ROOT%
if not exist "%ROOT%\.venv\Scripts\python.exe" (
  echo.
  echo  ! AlphaGen Studio itself is not set up yet - run "%ROOT%\setup.bat" and download the models
  echo    in start.bat ^> Models. The panel needs it to compute mattes.
)
echo.
echo  Done. Start After Effects ^> Window ^> Extensions ^> AlphaGen Studio.
echo.
if /I not "%~2"=="quiet" pause
exit /b 0

:fail
echo.
echo  Installation failed.
echo.
if /I not "%~2"=="quiet" pause
exit /b 1
