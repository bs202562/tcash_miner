@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%vswhere%" goto fail
for /f "usebackq delims=" %%i in (`"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vs=%%i"
if not defined vs goto fail
call "%vs%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 goto fail
if not defined CUDA_PATH goto fail
set "out=%~dp0build\batchwide"
if not exist "%out%" mkdir "%out%"
"%CUDA_PATH%\bin\nvcc.exe" --fatbin -std=c++17 -arch=sm_75 -DTCASH_EH_BLAKE3 -I"cuda" -Xptxas=-dlcm=ca,-dscm=cs,-v cuda\equi_miner.cu -o "%out%\kernels.fatbin"
if errorlevel 1 goto fail
node.exe cuda\embed.js "%out%\kernels.fatbin" "%out%\kernels.inc"
if errorlevel 1 goto fail
cl.exe /nologo /O2 /std:c++17 /EHsc /MT /DNOMINMAX /DGRAPH_BATCH=4 /DTCASH_EH_BLAKE3 /utf-8 /I"cuda" /I"%CUDA_PATH%\include" /I"%out%" /Fo"%out%\worker.obj" /Fe"%out%\tcash-fast.exe" worker.cpp /link /LIBPATH:"%CUDA_PATH%\lib\x64" cuda.lib
if errorlevel 1 goto fail
echo Built "%out%\tcash-fast.exe"
popd
exit /b 0
:fail
echo Build failed. Check MSVC x64, CUDA_PATH, Node.js and compiler diagnostics. 1>&2
popd
exit /b 1
