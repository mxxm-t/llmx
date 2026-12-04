@call "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Auxiliary/Build/vcvars64.bat" >nul
@cl /nologo /std:c++17 /O2 /Ob2 /DNDEBUG /EHsc /W4 /arch:AVX2 /DLLMX_COMPARE_REFERENCE /I <home>\Desktop\Projects\llmx-ref\include /I <home>\Desktop\Projects\llmx-ref\ggml\include <home>\AppData\Local\Temp\llmx-activation-perf-20260924\compare.cpp /Fo:<home>\AppData\Local\Temp\llmx-activation-perf-20260924\mx.obj /Fe:<home>\AppData\Local\Temp\llmx-activation-perf-20260924\mx.exe /link <home>\AppData\Local\Temp\llmx-activation-perf-20260924\mx-build\src\Release\llama.lib
@exit /b %errorlevel%
