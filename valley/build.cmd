@echo off
rem Builds the valley: the programs of the land steps, the viewer and the shaders, all into valley\bin.
rem Needs Visual Studio 2022 (C++) and the Windows SDK. Run it from an "x64 Native Tools Command
rem Prompt" or call vcvars64.bat first. CUDA is not used here.
setlocal
cd /d "%~dp0src"
if not exist ..\bin\viewer mkdir ..\bin\viewer
set "CC=cl /nologo /std:c++20 /EHsc /O2 /MT"
set "LIBS=d3d11.lib dxgi.lib user32.lib ole32.lib windowscodecs.lib"
for %%s in (uplift glacier retreat fans channel snow stream plants cliffs storm blocks bank) do (
    %CC% %%s.cpp /Fo..\bin\ /Fe..\bin\%%s.exe /link %LIBS% || exit /b 1
)
%CC% viewer\*.cpp /Fo..\bin\viewer\ /Fe..\bin\viewer.exe /link %LIBS% || exit /b 1

set "FXC=fxc /nologo /O3"
%FXC% /T cs_5_0 /E glacier /Fo ..\bin\glacier.cso glacier.hlsl || exit /b 1
for %%e in (push balance) do %FXC% /T cs_5_0 /E %%e /Fo ..\bin\%%e.cso stream.hlsl || exit /b 1
cd viewer\shaders
set "OUT=..\..\..\bin"
for %%e in (blendSnow floodReaches castShade growPlants) do (
    %FXC% /T cs_5_0 /E %%e /Fo %OUT%\%%e.cso update.hlsl || exit /b 1
)
for %%f in (sky stones cliffs rain) do (
    %FXC% /T vs_5_0 /E %%fVS /Fo %OUT%\%%fVS.cso %%f.hlsl || exit /b 1
    %FXC% /T ps_5_0 /E %%fPS /Fo %OUT%\%%fPS.cso %%f.hlsl || exit /b 1
)
for %%e in (trees boughs herbs deadwood) do (
    %FXC% /T vs_5_0 /E %%eVS /Fo %OUT%\%%eVS.cso plants.hlsl || exit /b 1
    %FXC% /T ps_5_0 /E %%ePS /Fo %OUT%\%%ePS.cso plants.hlsl || exit /b 1
)
%FXC% /T vs_5_0 /E terrainVS /Fo %OUT%\terrainVS.cso terrain.hlsl || exit /b 1
rem fxc needs many minutes to optimise the ground shader, and the driver optimises it again anyway.
fxc /nologo /Od /Qstrip_reflect /T ps_5_0 /E terrainPS /Fo %OUT%\terrainPS.cso terrain.hlsl || exit /b 1
echo built valley\bin
