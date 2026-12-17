@echo off
rem 1) the land: 12.72 Myr on the mesh (about 25 min on 10 cores)
rem 2) the engine: the last 320 kyr with ice ages, then finer grids down to 2 m, and the pictures in out\
setlocal
cd /d "%~dp0"
if not exist work mkdir work
if not exist out mkdir out
if not exist work\inh.bin bin\land.exe data\uplift.bin work || exit /b 1
bin\engine.exe 12073 given || exit /b 1
echo pictures in out\
