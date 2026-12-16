@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
set "AUTO="
if /i "%~1"=="auto" set "AUTO=1"
title TN Keyer - setup

echo ==========================================================
echo   TN Keyer - setup (Windows 11, NVIDIA CUDA)
echo ==========================================================
echo.

rem ---------------------------------------------------------------- uv
set "UV=uv"
where uv >nul 2>nul
if errorlevel 1 (
  echo [..] uv not found - installing via pip ^(py launcher^)...
  py -3 -m pip install --user uv
  if errorlevel 1 (
    echo [ERROR] Install Python 3.10+ from python.org or uv from https://docs.astral.sh/uv/
    goto :fail
  )
  set "UV=py -3 -m uv"
)
%UV% --version || goto :fail

rem ---------------------------------------------------------------- git
where git >nul 2>nul
if errorlevel 1 (
  if not exist "vendor\LTX-2\pyproject.toml" (
    echo [ERROR] git and the vendor\LTX-2 folder are missing. Install Git for Windows: winget install Git.Git
    goto :fail
  )
)

rem ---------------------------------------------------------------- FFmpeg
where ffmpeg >nul 2>nul
if errorlevel 1 (
  if not exist "tools\ffmpeg\bin\ffmpeg.exe" (
    echo [..] FFmpeg not found. Trying winget install Gyan.FFmpeg ...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements
    if errorlevel 1 (
      echo [ERROR] Install FFmpeg manually ^(winget install Gyan.FFmpeg^) or extract it to tools\ffmpeg\bin
      goto :fail
    )
    echo [i] After installing FFmpeg you may need to open a new window to reload PATH.
  )
)

rem ---------------------------------------------------------------- NVIDIA
where nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo [WARNING] nvidia-smi not found - AlphaGen will not run without an NVIDIA GPU and driver.
) else (
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
)

rem ---------------------------------------------------------------- LTX-2 (oficialni repo)
if not exist "vendor\LTX-2\pyproject.toml" (
  echo [..] Cloning the official Lightricks/LTX-2 repository ...
  git clone https://github.com/Lightricks/LTX-2.git vendor\LTX-2 || goto :fail
  rem tested commit (2026-11-12) - 'setup.bat update' moves to the latest
  git -C vendor\LTX-2 checkout --quiet f0f2f8607189c78a72420b2b63cb1975b5eca179 || goto :fail
)
if /i "%~1"=="update" (
  echo [..] Updating vendor\LTX-2 to the latest version ^(untested combination!^)
  git -C vendor\LTX-2 checkout --quiet main && git -C vendor\LTX-2 pull --ff-only || goto :fail
)

echo [..] Installing the LTX-2 inference environment ^(torch + CUDA, several GB^) ...
set UV_LINK_MODE=copy
pushd vendor\LTX-2
%UV% sync --package ltx-pipelines --python 3.12
if errorlevel 1 ( popd & goto :fail )
popd

rem ---------------------------------------------------------------- SAM 3.1 (oficialni kod Meta, SAM License)
if not exist "vendor\sam3\sam3\model_builder.py" (
  echo [..] Getting the official facebookresearch/sam3 code ...
  if exist vendor\sam3 rmdir /s /q vendor\sam3
  git init --quiet vendor\sam3 || goto :fail
  git -C vendor\sam3 remote add origin https://github.com/facebookresearch/sam3.git
  git -C vendor\sam3 fetch --quiet --depth 1 origin e2ff460f9a4bc861835cecca90f2ce68bfe05c1f || goto :fail
  git -C vendor\sam3 checkout --quiet FETCH_HEAD || goto :fail
)
if not exist "vendor\sam3_deps\timm" (
  echo [..] Installing SAM 3.1 helper packages ...
  %UV% pip install --python vendor\LTX-2\.venv\Scripts\python.exe --target vendor\sam3_deps --no-deps timm==1.0.22 ftfy==6.1.1 wcwidth==0.2.13 setuptools==80.9.0 regex==2026.12.10 psutil==7.2.2 pycocotools==2.0.11 || goto :fail
)

if not exist "vendor\sam3_deps\diffusers" (
  echo [..] Installing VideoMaMa helper packages ...
  %UV% pip install --python vendor\LTX-2\.venv\Scripts\python.exe --target vendor\sam3_deps --no-deps diffusers==0.35.2 importlib_metadata==8.7.0 zipp==3.23.0 requests==2.32.5 charset-normalizer==3.4.4 urllib3==2.6.2 idna==3.11 certifi==2026.11.20 || goto :fail
)

rem ---------------------------------------------------------------- GUI prostredi
if not exist ".venv\Scripts\python.exe" (
  echo [..] Creating the application environment .venv ...
  %UV% venv .venv --python 3.12 || goto :fail
)
%UV% pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :fail

rem ---------------------------------------------------------------- modely SAM 3.1
echo.
echo SAM 3.1 + ViTMatte models: 2 GB, no account needed.
echo License: licenses\SAM-License.txt ^(free incl. commercial use, no military use^), ViTMatte Apache 2.0.
set "DLSAM=1"
if not defined AUTO (
  choice /C YN /M "Accept the license and download them now"
  if errorlevel 2 set "DLSAM="
)
if defined DLSAM (
  .venv\Scripts\python.exe -m alphagen_studio.cli download-sam
  if errorlevel 1 echo [WARNING] Download failed - retry in the app: Models ^> Download SAM 3.1
)

rem ---------------------------------------------------------------- kontrola
echo.
echo [..] Environment check:
.venv\Scripts\python.exe -m alphagen_studio.cli check
echo.
echo ==========================================================
echo   Done. Run start.bat. SAM 3.1 works right away.
echo   VideoMaMa ^(6.3 GB, no account, testing only^): menu Models.
echo   AlphaGen models (~67.5 GB, Hugging Face token): menu Models.
echo ==========================================================
if not defined AUTO pause
exit /b 0

:fail
echo.
echo [ERROR] Setup failed - see the output above.
if not defined AUTO pause
exit /b 1
