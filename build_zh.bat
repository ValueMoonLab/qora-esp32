@echo off
rem Build the Chinese firmware for the ESP32-S3 board using the installed ESP-IDF v6.1.1.
rem usage: build_zh.bat [board] [extra idf.py args]
setlocal
set MSYSTEM=
set MSYSCON=
rem IDF's export.bat/install.bat begin with "if defined MSYSTEM ( echo This .bat file is for Windows
rem CMD.EXE shell only. )" and this shell is git-bash, which sets MSYSTEM in every child cmd.exe, so
rem the two .bat entry points are unusable unless they are cleared here.
set IDF_TOOLS_PATH=E:\tools\esp\tools
set IDF_GITHUB_ASSETS=dl.espressif.cn/github_assets
set BOARD=%1
if "%BOARD%"=="" set BOARD=waveshare_s3_audio
shift
call "E:\tools\esp\esp-idf\export.bat" || exit /b 1
cd /d E:\tools\tiny-voca-esp32s3\firmware
idf.py -B build/%BOARD% -DBOARD=%BOARD% -DTV_ZH_FRONTEND=ON %2 %3 %4 build || exit /b 1
idf.py -B build/%BOARD% size || exit /b 1
echo BUILD_ZH_DONE %BOARD%
