@echo off
call "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /std:c++17 /O2 /Ob2 /DNDEBUG /EHsc /W4 /arch:AVX2 /I "<home>\AppData\Local\Temp\llmx-activation-final-perf-candidate-20260925\build\generated" /I "<home>\AppData\Local\Temp\llmx-activation-final-perf-candidate-20260925\src" "<home>\AppData\Local\Temp\llmx-activation-final-perf-20260925\compare.cpp" /Fo:"<home>\AppData\Local\Temp\llmx-activation-final-perf-20260925\candidate.obj" /Fe:"<home>\AppData\Local\Temp\llmx-activation-final-perf-20260925\candidate.exe"
