@call "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat" >nul
@cl /nologo /std:c++17 /O2 /Ob2 /DNDEBUG /EHsc /W4 /arch:AVX2 /I <home>\AppData\Local\Temp\llmx-activation-perf-layout-20260924\build\generated /I <home>\AppData\Local\Temp\llmx-activation-perf-layout-20260924\src <home>\AppData\Local\Temp\llmx-activation-perf-20260924\compare.cpp /Fo:<home>\AppData\Local\Temp\llmx-activation-perf-20260924\layout.obj /Fe:<home>\AppData\Local\Temp\llmx-activation-perf-20260924\layout.exe
@exit /b %errorlevel%
