# Building llmx

llmx builds from source with a C++17 compiler and CMake on Windows, Linux and macOS, or with `build.bat` alone on Windows.
It links no third-party libraries.
The CPU backend is always built; the optional Vulkan backend needs the Vulkan headers and the `glslc` shader compiler at build time, and the Vulkan loader and a driver at run time.
The optional ROCm backend builds on Linux and Windows and needs the ROCm SDK at build time and the HIP runtime at run time.
This page lists what each platform needs, the commands, where the binary lands and how to test it.
[Install](INSTALL.md#build-from-source) keeps a short quick start.

## Requirements on every platform

- **An x86-64 CPU with AVX2, FMA and F16C.**
  The whole binary is compiled for them: `build.bat` and CMake with MSVC pass `/arch:AVX2`, and CMake with GCC or Clang passes `-mavx2 -mfma -mf16c` on x86-64.
  CMake with GCC or Clang also passes `-ffp-contract=off` to every target, so a multiply-add fuses only where the code writes an FMA, as MSVC's default `/fp:precise` compiles it from Visual Studio 2022 on.
  The kernels use them with no runtime check, so the binary does not run on an older CPU, and a compile without them stops at one error in `src/backends/cpu/cpu_backend.hpp`.
  The CPU backend is written with x86 intrinsics, so ARM, Apple Silicon included, is not supported.
- **A C++17 compiler.**
  MSVC from Visual Studio 2022 or later on Windows, GCC or Clang on Linux, and Apple Clang on macOS.
  CI builds with MSVC, GCC and Apple Clang ([CI](CI.md)).
- **CMake 3.16 or later**, the minimum `CMakeLists.txt` sets, for every route except `build.bat`.
  CMake's Visual Studio generators need a newer one: 3.21 or later for Visual Studio 2022, and 4.2 or later for Visual Studio 2026.
  `ctest --test-dir`, used under [Tests](#after-building-the-tests), needs CTest 3.20 or later.
- **git**, for the build identifier that `llmx --version` prints, and for the tests' `dead-code` and `docs` components, which in a git checkout read the files git tracks and the new ones it does not ignore.
  Without git, or in a tree that is not a git checkout, the build still works and reports `0.3.0+unknown`, and in a tree that is not a git checkout those two components read the files at the root and under `src`, `tests`, `tools`, `docs`, `cmake`, `docker` and `.github`.
- **Python 3**, only to run the tests.
  The suite runs with its standard library, but full raw-block decoder coverage also needs NumPy and one check of a chat prompt Jinja2; without them those checks skip, or fail with `--require-tools`.
  CI runs Python 3.12 and installs both.
  CTest's compiled-code checks `cuda-sass`, `rocm-isa` and `rocm-isa-loops` and its check of the Vulkan kernels' write sets, `vulkan-write-sets`, run Python scripts too; a build host without Python 3 still configures, builds the tests and lists those four as disabled.
- **curl 8.4 or later** at run time, only for `llmx pull`, which runs curl as a child process to download models.
  On Windows that is the `curl.exe` in the Windows system directory, and elsewhere the first `curl` on the `PATH`.
  The build does not need it.

## Windows

Install Visual Studio 2022 or later, or the Build Tools for Visual Studio, with the **Desktop development with C++** workload.
Install git, and Python 3 to run the tests.
Use Windows 10 version 1803 or later: llmx's short waits take the high-resolution timer that version brought, and without it they last up to a clock tick, commonly 15.6 ms.

Both MSVC build routes pass `/bigobj`, since the runtime's one translation unit can hold more sections than the default object format allows; it changes the object file's format, not the code.
Both also embed `cmake/windows.manifest` in their executables to opt into Windows long paths.
Paths beyond 260 characters also require the Windows `LongPathsEnabled` policy; llmx does not change that system setting.
The round-trip test exercises long model and output paths when the policy is enabled and reports that case as skipped otherwise.

### `build.bat`: the CPU backend without CMake

From a Command Prompt in the repository root:

```bat
build.bat
llmx.exe --version
```

In PowerShell, type `.\build.bat` and `.\llmx.exe --version`.

`build.bat` asks `vswhere.exe`, which the Visual Studio Installer keeps in `%ProgramFiles(x86)%\Microsoft Visual Studio\Installer`, for the newest installation that has the x64 C++ tools, and loads that installation's compiler environment through `vcvars64.bat`, so any Command Prompt or PowerShell window works.
If `vswhere.exe` is missing, or no installation has the C++ tools, it stops and says which.
It compiles `src\cli\main.cpp` and `src\core\build_id.cpp` in one `cl` call and writes `llmx.exe` to the repository root, with its version header in `build\plain-generated` and the object files `main.obj` and `build_id.obj` beside `llmx.exe`; git ignores all three.
It builds the CPU backend only: the Vulkan backend and the native tests need CMake.
CI runs `build.bat` on its Windows runner too, requires the binary to report the same version as the CMake build, and runs the tests on it.

### CMake

```bat
cmake -S . -B build
cmake --build build --config Release --parallel
build\Release\llmx.exe --version
```

CMake picks the newest Visual Studio it knows as the generator.
That generator holds several configurations in one build directory, so `--config Release` selects the optimized build and the binary lands in `build\Release\`.
The lines in [Install](INSTALL.md#build-from-source) pass `-DCMAKE_BUILD_TYPE=Release` on every platform, which this generator ignores with a warning.
A standalone CMake works, and so does the one the workload's **C++ CMake tools for Windows** component installs, which a Developer Command Prompt puts on the `PATH`.

### The Vulkan backend on Windows

Install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) from LunarG.
It provides the Vulkan headers and `glslc`, and its installer sets the `VULKAN_SDK` environment variable, under which CMake looks for both (`%VULKAN_SDK%\Include` and `%VULKAN_SDK%\Bin`).
Open a new terminal after installing it, so the variable is set there.
Then configure with the option, build, and run the synthetic benchmark on the first device as a check that the device and the build work:

```bat
cmake -S . -B build -DLLMX_HAS_BACKEND_VULKAN=ON
cmake --build build --config Release --parallel
build\Release\llmx.exe bench --device vulkan:0
```

Without `vulkan/vulkan.h` or `glslc`, configuring stops with `LLMX_HAS_BACKEND_VULKAN needs vulkan/vulkan.h and glslc: install the Vulkan headers and shaderc, or set VULKAN_SDK`.
The SDK is needed only to build.
At run time llmx loads `vulkan-1.dll`, which the GPU driver installs; on a machine without it, `--device vulkan:N` fails with a message and the CPU backend still runs.
The Windows results in [VULKAN](VULKAN.md) were built with SDK 1.4.357.

The option stays set in the build directory's cache.
Configure again with `-DLLMX_HAS_BACKEND_VULKAN=OFF` to go back, or keep the two builds side by side in separate directories, such as `build` and `build-vulkan`; git ignores both.

## Linux

### The CPU backend on Linux

On Debian or Ubuntu, install the compiler, CMake and git:

```sh
sudo apt-get install build-essential cmake git
```

Other distributions need the equivalent: `g++` or `clang++`, `make`, `cmake` and `git`.
Add `python3` to run the tests and `curl` for `llmx pull`.
Then, in the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
./build/llmx --version
```

The default generator, Unix Makefiles, holds one configuration per build directory, so `CMAKE_BUILD_TYPE` selects the optimized build and the binary lands at `build/llmx`.

### The Vulkan backend on Linux

The build needs the Vulkan headers and a `glslc` new enough for the shader extensions the kernels use.
Running on a device needs the Vulkan loader, `libvulkan.so.1`, and a driver for the card.

**Ubuntu 24.04.**
The distribution's own `glslc` is older than those shader extensions, so CI's Vulkan job takes the headers and the compiler from the LunarG repository, with these commands:

```sh
sudo wget -qO /etc/apt/trusted.gpg.d/lunarg.asc https://packages.lunarg.com/lunarg-signing-key-pub.asc
sudo wget -qO /etc/apt/sources.list.d/lunarg-vulkan-noble.list https://packages.lunarg.com/vulkan/lunarg-vulkan-noble.list
sudo apt-get update
sudo apt-get install -y --no-install-recommends shaderc vulkan-headers
```

LunarG's noble repository stopped at SDK 1.4.313, which is new enough; for a newer SDK, use the Linux archive described under **Elsewhere**.
CI builds there and runs the CTests, whose device tests skip, since hosted runners have no GPU.
To run on a card, the machine also needs the loader (package `libvulkan1`) and a driver, such as Mesa's `mesa-vulkan-drivers`, which includes RADV for AMD cards.

**Debian 13 (trixie).**
The distribution's packages are new enough.
These are the ones the Docker image below installs for the build and the device, and they bring the compiler, CMake, git, `glslc`, the headers, the loader and Mesa's drivers:

```sh
sudo apt-get install build-essential cmake git glslc libvulkan-dev mesa-vulkan-drivers
```

The image also installs `python3`, `curl`, `ca-certificates`, and `vulkan-tools` for `vulkaninfo`, which lists the devices the loader sees.

**Elsewhere,** CMake looks for `vulkan/vulkan.h` and `glslc` on the system paths and under `$VULKAN_SDK/include` and `$VULKAN_SDK/bin`, so any source of the headers and a recent `glslc` works, the Vulkan SDK's Linux archive included once `source setup-env.sh` has set `VULKAN_SDK` in that shell.

Then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLMX_HAS_BACKEND_VULKAN=ON
cmake --build build --config Release --parallel
./build/llmx bench --device vulkan:0
```

**Access to the card.**
The driver opens the card's render node, `/dev/dri/renderD128` and up, which on Debian and Ubuntu belongs to the `render` group.
Add your user to that group and log in again:

```sh
sudo usermod -aG render "$USER"
```

### The ROCm backend on Linux

The build needs the HIP headers (`hip/hip_runtime_api.h`) and the ROCm `clang++`, which CMake looks for under `$ROCM_PATH`, then `/opt/rocm`.
Running on a device needs a ROCm install that provides the HIP runtime, `libamdhip64.so`, and the kernel driver for the card.

**Ubuntu 24.04.**
The distribution packages an older HIP under the same names, so CI's ROCm job takes the headers and the compiler from AMD's repository at ROCm 7.2.1 and prefers it for every package it has:

```sh
sudo wget -qO /etc/apt/trusted.gpg.d/rocm.asc https://repo.radeon.com/rocm/rocm.gpg.key
echo "deb [arch=amd64] https://repo.radeon.com/rocm/apt/7.2.1 noble main" | sudo tee /etc/apt/sources.list.d/rocm.list
printf 'Package: *
Pin: origin repo.radeon.com
Pin-Priority: 600
' | sudo tee /etc/apt/preferences.d/rocm-pin-600
sudo apt-get update
sudo apt-get install -y --no-install-recommends hip-dev rocm-device-libs
```

CI builds there without running the device tests, since hosted runners have no GPU.
**Elsewhere,** install the ROCm SDK under `/opt/rocm`, or set `ROCM_PATH` to its root.
Then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLMX_HAS_BACKEND_ROCM=ON
cmake --build build --config Release --parallel
./build/llmx bench --device rocm:0
```

Without the headers or the compiler, configuring stops with `LLMX_HAS_BACKEND_ROCM needs hip/hip_runtime_api.h and the ROCm clang++: install the ROCm SDK, or set ROCM_PATH (HIP_PATH on Windows)`, and on another system with `LLMX_HAS_BACKEND_ROCM is Linux and Windows only`.
The HIP kernels are compiled at build time to a code object for each architecture in `LLMX_ROCM_ARCHS` and embedded in the binary, with a second build of the 16-bit integer products for gfx906 when the list has it; by default the list holds every AMD architecture from gfx906 (MI50) on, and on Linux only gfx906 (AMD MI50) has run them (GPU architectures, below).
gfx942 (AMD MI300X) is in the default list so a ROCm build and the release's binaries load on it, but no llmx run on an MI300X is recorded and it is not checked against Hugging Face there ([ROCM](ROCM.md)).
The ROCm 10 SDK keeps its clang++ under `lib/llvm/bin`, and the configure finds it there too.
Nothing links against the HIP runtime: llmx opens `libamdhip64.so` when a ROCm device is first asked for, so a ROCm build still runs on the CPU or a Vulkan device on a machine without ROCm, and `--device rocm:N` there fails with a message.
The device checks recorded in [STATUS](STATUS.md) ran under ROCm 7.2.1.
gfx906 is deprecated in ROCm, in maintenance mode since 5.7, and ROCm 10 ships no gfx906 library kernels, but llmx needs none: AMD's own ROCm 7.2.1 and 10.2.0 runtimes run its gfx906 code objects on an MI50 ([ROCM](ROCM.md), ROCm 10).
The ROCm and Vulkan backends can be built into one binary, both options given.

**Access to the card.**
The HIP runtime opens `/dev/kfd` and the card's render node, which on Debian and Ubuntu belong to the `render` group (on some distributions `video`), so add your user to it as for Vulkan.

### The ROCm backend on Windows

The build needs the same HIP headers and ROCm `clang++`, found under `%HIP_PATH%` (its `include`, `lib\llvm\bin` and `bin`), which both AMD's HIP SDK installer and TheRock's `rocm-sdk` wheels provide; CI's Windows ROCm job takes TheRock's wheels at a pinned release from AMD's index:

```
python -m venv C:\TheRock
C:\TheRock\Scripts\python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[devel]==10.0.0"
C:\TheRock\Scripts\rocm-sdk init
for /f %r in ('C:\TheRock\Scripts\rocm-sdk path --root') do set HIP_PATH=%r
cmake -S . -B build -DLLMX_HAS_BACKEND_ROCM=ON
cmake --build build --config Release
```

Where Windows does not create the wheel's symlinks, `rocm-sdk path --root` points to `_rocm_sdk_devel`, which lacks `lib\llvm\bin`; configure also searches the sibling `_rocm_sdk_core` directory, or you can point `HIP_PATH` to `C:\TheRock\Lib\site-packages\_rocm_sdk_core` directly.

MSVC compiles the host code as on any Windows build; the ROCm `clang++` compiles the kernels and assembles the object that embeds them, since MSVC has no inline assembly (`cmake/embed_modules.cmake`).
The Windows default target list is gfx906, gfx1030 to gfx1032, gfx1100 to gfx1103, gfx1150 to gfx1153, gfx1200 and gfx1201: AMD ships no Windows HIP runtime for its Instinct targets, so those are left out.
Nothing links against the HIP runtime: llmx opens `amdhip64_7.dll`, `amdhip64_6.dll` or the display driver's `amdhip64.dll`, from its own directory or System32 only, when a ROCm device is first asked for.
gfx906 (Radeon VII, Radeon Pro VII, MI50) runs on the display driver's HIP 5.7 runtime, which loads code objects of version 4 only, so a Windows build compiles its gfx906 code as version 4 (`-Xarch_gfx906 -mcode-object-version=4`) and the rest at the compiler's default; it is experimental ([ROCM](ROCM.md), Windows).
Tensor groups (`--tensor-width` above 1) are refused on Windows.
The Windows ROCm `clang++` ignores `-parallel-jobs`, so the kernels compile one target after another: on a 4-core hosted runner the f32 module took 22 minutes over the 14 default targets and the int16 module more than 96, so CI's job builds gfx906 and gfx1201 alone and the release job allows four hours.
The release's `windows-x64-rocm` zip is this build with the Vulkan backend too, and carries no AMD DLL ([RELEASE](RELEASE.md)).

### The CUDA backend on Linux

The CUDA backend ([CUDA](CUDA.md)) is in development and has no download: dense qwen3 and qwen35 models have run on an RTX 3060 and an RTX 3090 at `--dtype f32`, `f16` and `int8`, and the MoE models and DeepSeek-V4.1's operations on an RTX 3090.
Install the CUDA toolkit 12.8 or newer, the first with sm_120, under `/usr/local/cuda`, or set `CUDA_PATH` to its root.
Then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLMX_HAS_BACKEND_CUDA=ON
cmake --build build --config Release --parallel
```

Without `nvcc` or `cuda.h`, configuring stops with `LLMX_HAS_BACKEND_CUDA needs nvcc and cuda.h: install the CUDA toolkit 12.8 or newer, or set CUDA_PATH`, with an older toolkit with `LLMX_HAS_BACKEND_CUDA needs the CUDA toolkit 12.8 or newer`, and on another system with `LLMX_HAS_BACKEND_CUDA is Linux only`.
The kernels are compiled at build time to a fatbin with SASS for each compute capability in `LLMX_CUDA_ARCHS` and PTX for later GPUs, and embedded in the binary; by default the list holds every NVIDIA architecture from sm_70 (V100) on, or from sm_75 with CUDA 13, which no longer compiles for sm_70 (GPU architectures, below).
Nothing links against the driver, the CUDA runtime or a vendor library: llmx opens `libcuda.so.1` when a CUDA device is first asked for, so a CUDA build still runs on the CPU on a machine without the driver, and `--device cuda:N` there says the device is missing.

### GPU architectures

A ROCm or CUDA build holds its kernels only for the GPU architectures it was compiled for.
The defaults cover every architecture from AMD MI50 and NVIDIA V100 on:

| Option | Default | GPUs |
|---|---|---|
| `LLMX_ROCM_ARCHS` | on Linux `gfx906;gfx908;gfx90a;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201` | MI50 and Radeon VII, MI100, MI210 and MI250, MI300, MI350, RX 6800 to 6950, RX 7900, RX 7700 and 7800, RX 7600, Ryzen AI 300, Ryzen AI Max (Strix Halo), RX 9060, RX 9070 and Radeon AI Pro R9700; on Windows the list of The ROCm backend on Windows, above |
| `LLMX_CUDA_ARCHS` | `70;75;80;86;89;90;100;120`, without `70` from CUDA 13 | V100, T4 and RTX 20, A100, RTX 30 and A10, RTX 40 and L40, H100 and H200, B200, RTX 50 |

Of the ROCm targets, gfx906 has run the kernels on Linux and Windows and gfx1201 (R9700) on Windows; of the CUDA targets, sm_86 (RTX 3060 and 3090) has run them; every other architecture is compiled and not yet run.
A CUDA build adds PTX for the lowest listed architecture from sm_80 on (the lowest listed when none is), which the driver compiles at load for a later GPU the list does not name, such as sm_103 or sm_121.
Before sm_80 the int8 tensor-core tiles run as four-way integer dots over the same fragments, with the same sums and more time.
The 16-bit integer dot build of the ROCm int16 kernels is compiled for gfx906 alone, so it exists only when the list has gfx906.

To build for a GPU the default leaves out, name its architecture, as ROCm's `rocminfo` (the `gfx` name) or `nvidia-smi --query-gpu=compute_cap --format=csv` (8.6 is `86`) report it; the list replaces the default, so keep the others you need:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLMX_HAS_BACKEND_ROCM=ON -DLLMX_ROCM_ARCHS="gfx1030;gfx1031;gfx1032"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLMX_HAS_BACKEND_CUDA=ON -DLLMX_CUDA_ARCHS="87"
```

A shorter list builds faster and makes a smaller binary, so a build for one machine can name its GPUs alone, as `-DLLMX_ROCM_ARCHS=gfx906`.
On an existing build directory the option given again replaces the cached list.
A device whose architecture the build lacks is refused when it is first asked for, with `rocm: this build has no kernels for gfx1031: rebuild with it in LLMX_ROCM_ARCHS (docs/BUILD.md)`, and the CUDA backend says the same of `sm_` names.
The name has to be one the toolkit's compiler accepts; an unknown one stops the build at the kernel compile.

The targets of one kernel file compile side by side, as many as the build's memory holds while both kernel files compile, at 1 GiB a ROCm target and 3 GiB a CUDA target; the memory is the machine's, or a container's limit where it is lower.
Each ROCm target adds about 7.5 MB to the binary and each CUDA target about 13 MB.
Cold builds in containers of 4 CPUs and 12 GiB (ROCm 7.2.1, CUDA 12.9.1), which compile six ROCm or two CUDA targets at once, on a shared 16-core machine at a load of 15 to 30, so the times are upper bounds; the kernel compile is the `llmx-rocm-kernels` or `llmx-cuda-kernels` target, and linking `llmx` takes 2 to 4 minutes more:

| Build | Kernel compile | Kernel modules | `llmx` |
|---|---|---|---|
| ROCm, the default list (13 targets) | 1099 s | 103 MB | 108 MB |
| ROCm, `gfx906` | 233 s | 12 MB | 17 MB |
| CUDA, the default list (8 targets) | 1227 s | 108 MB | 114 MB |
| CUDA, `80;86;89;90;120` | 1160 s | 74 MB | 80 MB |

### Docker, with nothing installed on the host

`docker/Dockerfile` builds a Debian trixie image with everything the Vulkan backend needs: the compiler, CMake, git, `glslc`, the headers, the loader, Mesa's drivers, Python and curl.
The host needs only Docker and the kernel driver for its cards, which reach the container through `/dev/dri`, so its own packages stay untouched.
From the repository root, build the image with your own user and group ids, then start a shell in it with the repository mounted at `/llmx` and the host's `render` group added so the container may open the render nodes:

```sh
docker build --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" -t llmx-dev docker
docker run --rm -it --device /dev/dri \
  --group-add "$(getent group render | cut -d: -f3)" \
  -v "$PWD:/llmx" -w /llmx llmx-dev
```

Inside, the ordinary commands apply:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLLMX_HAS_BACKEND_VULKAN=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/llmx bench --model <model.gguf> --device vulkan:0
```

The container runs as the user `llmx` with the ids the build arguments give (1000 without them; a group the base image already has under that id is used as it is), not as root, so the build directory it writes into the mounted tree belongs to you on the host, and `llmx pull` keeps its cache under that user's home.
The image carries no ROCm SDK or runtime, so it does not build the ROCm backend.
The released binaries and the images that run them are built by `docker/release/` instead ([RELEASE](RELEASE.md)).

A tensor group of MI50s under Mesa's RADV copies its sums on a transfer-only queue family only when the driver offers one, which RADV does under its `RADV_PERFTEST=transfer_queue` switch (docs/VULKAN.md, The copy queue and `RADV_PERFTEST`).
Give it to the container with `-e`, beside the other `docker run` arguments, for a server or a bench:

```sh
docker run --rm -it --device /dev/dri -e RADV_PERFTEST=transfer_queue   --group-add "$(getent group render | cut -d: -f3)"   -v "$PWD:/llmx" -w /llmx llmx-dev   ./build/llmx serve <model.gguf> --device vulkan:0,vulkan:1,vulkan:2,vulkan:3 --tensor-width 2
```

## macOS

Only Intel Macs are supported, since the build needs AVX2, FMA and F16C; Apple Silicon is not supported.
Install the Xcode Command Line Tools, which bring Apple Clang, `make` and git, and install CMake, for example from Homebrew:

```sh
xcode-select --install
brew install cmake
```

Then, in the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
./build/llmx --version
```

This builds the CPU backend, the configuration CI builds and tests on its `macos-15-intel` runner.
The Vulkan backend is not supported on macOS: it opens the Vulkan loader only as `vulkan-1.dll` or `libvulkan.so.1`.

## Outputs and options

| Route | Binary |
|---|---|
| `build.bat` | `llmx.exe` in the repository root |
| CMake with a Visual Studio generator, the default on Windows | `build\Release\llmx.exe` |
| CMake with Makefiles or Ninja, Makefiles being the default on Linux and macOS | `build/llmx` |

Other generators that hold several configurations, such as Ninja Multi-Config or Xcode, also put the binary under `build/Release/`.

| CMake option | Default | Effect |
|---|---|---|
| `LLMX_HAS_BACKEND_VULKAN` | `OFF` | Builds the Vulkan backend into `llmx`, with every shader compiled by `glslc` at build time and embedded in the binary, so there are no shader files to ship |
| `LLMX_HAS_BACKEND_ROCM` | `OFF` | Builds the ROCm backend into `llmx`, on Linux or Windows, with every HIP kernel compiled by the ROCm `clang++` at build time and embedded in the binary |
| `LLMX_HAS_BACKEND_CUDA` | `OFF` | Builds the CUDA backend into `llmx`, Linux only, with every kernel compiled by `nvcc` at build time and embedded in the binary |
| `LLMX_ROCM_ARCHS` | every AMD architecture from gfx906 on | The AMD GPU architectures the ROCm kernels are compiled for (GPU architectures, above) |
| `LLMX_CUDA_ARCHS` | every NVIDIA architecture from sm_70 on (sm_75 from CUDA 13) | The NVIDIA compute capabilities the CUDA kernels are compiled for (GPU architectures, above) |
| `BUILD_TESTING` | `ON` | Builds the native tests and tools and registers the tests with CTest; `OFF` builds only `llmx` and, in a Vulkan, ROCm or CUDA build, the backend libraries it links |

With `BUILD_TESTING` on, every build has `llmx`, the `llmx-*-test` programs behind the CTests and the tools `llmx-cpu-f32-check`, `llmx-split-check`, `llmx-encode-image`, `llmx-decode-probe`, `llmx-shape-bench`, `llmx-route-probe`, `llmx-drafter-pack`, `llmx-model-logits` and, on Linux, `llmx-cli-cases`, which are not tests; those that run a model take Vulkan, ROCm and CUDA devices when the build has them, and `llmx-prefill-placement-test` is built on Windows only.
The split tool accepts an optional dtype (`auto`, `f16`, `bf16`, `f32` or `int8`) after its cache type and an optional tensor width after the dtype, applying the dtype to both placements and reporting their completed matrix paths.
`llmx-backends` links every backend library the build has; `llmx` and each test or tool that reaches `backends/devices.hpp` link it, so a device build's tests and tools take the same backends as the binary.
These targets exist only with `LLMX_HAS_BACKEND_VULKAN=ON`:

- `llmx-vulkan`, the backend library the binary, tests and tools link, and `llmx-vulkan-shaders`, the step that compiles the shaders.
- `llmx-backend-vulkan-test`, the CTest `backend-vulkan`, and `llmx-vulkan-lifetime-test`, the CTests `vulkan-buffer`, `vulkan-float-controls`, `vulkan-float-controls-device`, `vulkan-lifetime` and `vulkan-scratch`.
- `llmx-vulkan-quantization-test`, the CTest `vulkan-quantization`, which checks packed activations and Q8 reconstruction at floating-point range boundaries.
- `llmx-vulkan-index-test`, `llmx-vulkan-dispatch-test`, `llmx-vulkan-sum-test`, `llmx-mxfp4-vulkan-test` and `llmx-iq4-nl-vulkan-test`, the CTests `vulkan-index`, `vulkan-dispatch` and `vulkan-dispatch-modules`, `vulkan-sum`, `mxfp4-vulkan` and `iq4-nl-vulkan`, and a `-vulkan` CTest beside several CPU tests, which runs that test on the first Vulkan device ([TESTS](TESTS.md)).
- The tools `llmx-multi-device-bench`, `llmx-moe-kernel-bench` and `llmx-vk-handoff`, which are not tests.

These exist only with `LLMX_HAS_BACKEND_ROCM=ON`:

- `llmx-rocm`, the backend library, and `llmx-rocm-kernels`, the step that compiles the HIP kernels.
- `llmx-rocm-runtime-test`, the CTest `rocm-runtime`, and `llmx-backend-rocm-test`, the CTests `backend-rocm`, `backend-rocm-sixteen`, `backend-rocm-queues`, `backend-rocm-queues-no-engine`, `backend-rocm-land-no-engine`, `backend-rocm-ring`, `backend-rocm-scratch` and `backend-rocm-order`, each reported as skipped without a HIP runtime or a device.
- `llmx-fake-hip`, on Linux, the runtime library without a device that the CTest `hip-first-call` gives `llmx serve`, and `llmx-rocm-watches-test`, the CTest `rocm-watches`, which needs no device either.
- A `-rocm` CTest beside several CPU tests, which runs that test on the first ROCm device.
- The CTests `rocm-isa` and, when the list has gfx906, `rocm-isa-loops`, which read the built code objects without a device.

These exist only with `LLMX_HAS_BACKEND_CUDA=ON`:

- `llmx-cuda`, the backend library, and `llmx-cuda-kernels`, the step that compiles the kernels.
- `llmx-cuda-driver-test`, the CTest `cuda-driver`, which needs no device, the CTest `cuda-sass`, which reads the built fatbins, and `llmx-backend-cuda-test`, the CTest `backend-cuda`, reported as skipped without a driver or a device.

CTest runs the native tests in every configuration, and the Vulkan, ROCm and CUDA builds add the device tests above.

### The build identifier

`llmx --version` prints the release and the commit the binary was built from, for example `llmx 0.3.0+g0123456789ab`.

- `0.3.0` is the release: `project(llmx VERSION ...)` in `CMakeLists.txt`, and `LLMX_RELEASE_VERSION` in `src/config.hpp` for `build.bat`.
- `g` and at least 12 hex digits name the commit.
- `.dirty` follows when tracked files differ from that commit; untracked files do not count.
- `unknown` replaces the commit when git is missing or the source directory is not the top of a git checkout, as in a source archive.
- `nightly.YYYYMMDD.` comes before the `g` in a build configured with `-DLLMX_NIGHTLY=ON`, which the nightly channel builds ([RELEASE](RELEASE.md#the-nightly-channel)): the date is the commit's, in UTC, so every build of one commit prints the same identifier, and the build fails where git cannot read the commit.

After it comes `numerics` and 16 hex digits, the numerics fingerprint: the SHA-256 over the sources that can change a result's bits, which `cmake/numerics-sources.txt` states (everything under `src/`, `cmake/`, `CMakeLists.txt` and `build.bat` but what it names out). Two builds with one fingerprint, compiler and flags read each other's disk cache (`docs/design/DISK-TIER.md`, The entry file).
Every file on disk under those roots is hashed, tracked by git or not, so a stray editor or backup file under `src/` or `cmake/` gives two builds of one commit two fingerprints.

Both routes refresh the identifier and the fingerprint on every build, CMake without reconfiguring, `build.bat` through `cmake/numerics-fingerprint.ps1`; neither needs git for the fingerprint, adds the time of the build or changes the release number.

## After building: the tests

The native tests run through CTest after a CMake build, and the Python suite drives the built binary.
[TESTS](TESTS.md) describes what each test covers, and [CI](CI.md) which of them each hosted job runs.

Windows, after `build.bat` (the suite's default binary is `llmx.exe` in the repository root, so no `--exe` is needed):

```bat
python tests/run_tests.py --no-perf-floor
```

Windows, after the CMake build:

```bat
ctest --test-dir build -C Release --output-on-failure
python tests/run_tests.py --exe build/Release/llmx.exe --no-perf-floor
```

Linux and macOS:

```sh
ctest --test-dir build -C Release --output-on-failure
python3 tests/run_tests.py --exe build/llmx --no-perf-floor
```

- `--no-perf-floor` reports the `perf` component's timings without enforcing its floors, which were set on the development workstation; CI passes it too.
- `--device vulkan:0` or `--device rocm:0` selects that device for model commands; the `threads` component explicitly checks CPU workers and `split` explicitly names its CPU backends (AGENTS.md, Configuration).
- `--dtype auto|f32|f16|bf16|int8` sends that dtype to every model command that does not select its own; the HF checks read which matrix paths ran and hold them to the bound of the arithmetic that ran.
- `--only baseline` runs just the named components, comma separated for several.
- Real-model checks skip when their models are absent; `tools/fetch_test_models.py` downloads the pinned models they use, and `--require-baseline` makes a missing one fail the suite.
- `raw-blocks` checks the spec decoders' numpy form only where numpy is installed and otherwise skips those checks, as `reference-consumer` does its rendering of a chat prompt without jinja2; `--require-tools`, which CI passes, makes either a failure.
- In a Vulkan build without a usable device, CTest reports `backend-vulkan`, `vulkan-lifetime`, `vulkan-float-controls-device` and `vulkan-quantization` as skipped.
  `vulkan-float-controls` runs without a device.
  With a usable device, `vulkan-float-controls-device` submits the intercepted shader words to real `vkCreateShaderModule` and destroys each module; it does not create pipelines or execute shaders.

The `mxfp4` CTest covers CPU MXFP4; the Python component checks the selected device.
A Vulkan build also provides `mxfp4-vulkan`, a focused native test of its F32/BF16 and F16 row/tile paths; it reports a skip when no compatible device is available.
CMake also builds `llmx-cpu-f32-check`, the independent HF test control; the suite requires it with `--require-tools`.
A selected device without MXFP4 kernels is an explicit skip unless `--require-device-types MXFP4` makes support mandatory.
