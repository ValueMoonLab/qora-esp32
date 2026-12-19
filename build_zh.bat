@echo off
rem Build the Chinese firmware for an ESP32-S3 board. Default board: cardputer (no PSRAM).
rem usage: build_zh.bat [board] [extra idf.py args]
rem Override IDF_PATH / IDF_TOOLS_PATH from the environment if ESP-IDF lives elsewhere.
setlocal
set MSYSTEM=
set MSYSCON=
rem IDF's export.bat/install.bat begin with "if defined MSYSTEM ( echo This .bat file is for Windows
rem CMD.EXE shell only. )" and this shell is git-bash, which sets MSYSTEM in every child cmd.exe, so
rem the two .bat entry points are unusable unless they are cleared here.
if "%IDF_PATH%"=="" set "IDF_PATH=E:\tools\esp\esp-idf"
if "%IDF_TOOLS_PATH%"=="" set "IDF_TOOLS_PATH=%IDF_PATH%\..\tools"
set IDF_GITHUB_ASSETS=dl.espressif.cn/github_assets
set "BOARD=%~1"
if "%BOARD%"=="" set "BOARD=cardputer"
call "%IDF_PATH%\export.bat" || exit /b 1
cd /d "%~dp0firmware" || exit /b 1
idf.py -B build/%BOARD% -DBOARD=%BOARD% -DTV_ZH_FRONTEND=ON %2 %3 %4 build || exit /b 1
idf.py -B build/%BOARD% size || exit /b 1
echo BUILD_ZH_DONE %BOARD%
