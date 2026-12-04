@call "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat" >nul
@cl /nologo /std:c++17 /O2 /Ob2 /DNDEBUG /EHsc /W4 /arch:AVX2 /I <home>\AppData\Local\Temp\llmx-activation-perf-candidate-20260924\build\generated /I <home>\AppData\Local\Temp\llmx-activation-perf-candidate-20260924\src <home>\AppData\Local\Temp\llmx-activation-perf-20260924\compare.cpp /Fo:<home>\AppData\Local\Temp\llmx-activation-perf-20260924\candidate.obj /Fe:<home>\AppData\Local\Temp\llmx-activation-perf-20260924\candidate.exe
@exit /b %errorlevel%
