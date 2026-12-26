@echo off
rem Computes the valley into valley\work, then opens it. A step is skipped when its result is there.
rem Delete work\ to start over. Arguments go to the viewer, for example: run still june.png view=4
setlocal
cd /d "%~dp0"
if not exist work mkdir work
cd work
if not exist uplift.bin ..\bin\uplift || exit /b 1
if not exist glacier.bin ..\bin\glacier || exit /b 1
if not exist retreat.bin ..\bin\retreat || exit /b 1
if not exist fans.bin ..\bin\fans || exit /b 1
if not exist land.bin ..\bin\channel || exit /b 1
if not exist junesnow.bin ..\bin\snow june || exit /b 1
if not exist stream.bin ..\bin\stream || exit /b 1
if not exist plants.bin ..\bin\plants || exit /b 1
if not exist apron.bin ..\bin\cliffs || exit /b 1
if not exist storm.bin ..\bin\storm || exit /b 1
if not exist winter.bin ..\bin\snow winter || exit /b 1
if not exist blocks.bin ..\bin\blocks || exit /b 1
if not exist bank.bin ..\bin\bank || exit /b 1
..\bin\viewer %*
