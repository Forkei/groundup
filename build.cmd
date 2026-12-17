@echo off
rem Builds the land solver and the engine. Needs Visual Studio 2022 (C++) and the CUDA toolkit 12.x,
rem run from an "x64 Native Tools Command Prompt" or with vcvars64.bat called first.
setlocal
cd /d "%~dp0"
if not exist bin mkdir bin
cl /nologo /O2 /std:c++17 /EHsc /Isrc\column land\join.cpp /Fo:bin\ /Fe:bin\land.exe || exit /b 1
set "ARCH=%WS_ARCH%"
if "%ARCH%"=="" set "ARCH=native"
for %%u in (column terrain river climate biosphere foliage render) do (
    set "OPT=-O1 -Xptxas=-O2"
    if "%%u"=="render" set "OPT=-O0 -Xptxas=-O1"
    call nvcc -std=c++20 -arch=%ARCH% %%OPT%% -Xcompiler=/EHsc,/utf-8 -Isrc -c src\column\%%u.cu -o bin\%%u.obj || exit /b 1
)
nvcc -arch=%ARCH% bin\column.obj bin\terrain.obj bin\river.obj bin\climate.obj bin\biosphere.obj bin\foliage.obj bin\render.obj -o bin\engine.exe d3d12.lib dxgi.lib || exit /b 1
echo built bin\land.exe and bin\engine.exe
