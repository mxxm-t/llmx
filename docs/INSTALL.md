# Install

llmx is one program with no installer: download the archive for your system, unpack it and run `llmx`.
A Docker image and a build from source are the other two ways.
This page says which download to take, how to check it, what a GPU needs, and what to do when it does not start.

## Which download

Every release on the [releases page](https://github.com/mxxm-t/llmx/releases) holds these files; `X.Y.Z` is the version, such as `0.3.0`.

| File | Backends | Take it when |
|---|---|---|
| `llmx-X.Y.Z-linux-x86_64.tar.gz` | CPU, Vulkan, ROCm | You run Linux, with any GPU or none. |
| `llmx-X.Y.Z-windows-x64.zip` | CPU, Vulkan | You run Windows with an NVIDIA or AMD GPU, or none. |
| `llmx-X.Y.Z-windows-x64-rocm.zip` | CPU, Vulkan, ROCm | You run Windows with an AMD GPU and want to try ROCm; it is experimental there. |
| `SHA256SUMS`, `SHA256SUMS.minisig`, `llmx.pub` | | You want to check the download (below). |

All three need an x86-64 CPU with AVX2, FMA and F16C: Intel Haswell (2013), AMD Excavator (2015) or later.
ARM CPUs, Apple Silicon included, are not supported.
The Linux binary needs glibc 2.35 or later (Ubuntu 22.04, Debian 12 and later) and links nothing else.
`llmx pull`, which downloads models, needs curl 8.4 or later; without it, download a GGUF file yourself and give its path.

The [nightly pre-release](https://github.com/mxxm-t/llmx/releases/tag/nightly) holds the same files, built from the newest code on every change.
It has passed the checks every change passes, but not the runs on GPUs a release gets before it is published.

## Download, check and unpack

On Windows, in PowerShell, with the zip, `SHA256SUMS`, `SHA256SUMS.minisig` and `llmx.pub` in one folder:

```powershell
minisign -Vm SHA256SUMS -p llmx.pub
Get-Content SHA256SUMS
Get-FileHash llmx-0.3.0-windows-x64.zip | Format-List Algorithm,Hash
```

```text
Signature and comment signature verified
Trusted comment: llmx 0.3.0
42c0f741c8dd86730a9fc464dc139cd0c743982aaa874f995921d5946b8c3f95  llmx-0.3.0-linux-x86_64.tar.gz
7a8abc5649bd8862bed63c0cb178af338949d37c1aedb9d16f45846760996f6a  llmx-0.3.0-windows-x64-rocm.zip
1218f9bbb905f845a827c86ed1c25bdfd22368cc28be1185e856b31ba785f345  llmx-0.3.0-windows-x64.zip

Algorithm : SHA256
Hash      : 1218F9BBB905F845A827C86ED1C25BDFD22368CC28BE1185E856B31BA785F345
```

The signature line says `SHA256SUMS` is the one the project signed, and the hash of the zip matches its line in it.
`minisign` is optional ([minisign](https://jedisct1.github.io/minisign/), on Windows `winget install jedisct1.minisign`); the hash check alone catches a broken download.

```powershell
Expand-Archive llmx-0.3.0-windows-x64.zip -DestinationPath .
cd llmx-0.3.0-windows-x64
.\llmx.exe --version
```

```text
llmx 0.3.0+g38aa58b5c205 numerics c2487a66583726df
```

Run on 2026-12-14 on Windows 10 with the 0.3.0 release files.
The folder holds `llmx.exe`, `README.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md` and `tools/`, which has the [chat companion](../tools/chat_ui/README.md) and the [health dashboard](../tools/health_dashboard/README.md).

On Linux:

```sh
minisign -Vm SHA256SUMS -p llmx.pub
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf llmx-0.3.0-linux-x86_64.tar.gz && cd llmx-0.3.0-linux-x86_64
./llmx --version
```

```text
Signature and comment signature verified
Trusted comment: llmx 0.3.0
llmx-0.3.0-linux-x86_64.tar.gz: OK
llmx 0.3.0+g38aa58b5c205 numerics c2487a66583726df
```

Run on 2026-12-14 in an Ubuntu 24.04 container with no GPU, with the 0.3.0 release files; `tar` and `cd` print nothing.
Nothing needs installing: move the folder where you like, or put it on your `PATH`.

## What a GPU needs

The CPU runs with nothing more.
A GPU needs only its driver; llmx loads the GPU libraries when you first ask for a device, so the same binary runs on a machine without them.

| GPU | System | Install |
|---|---|---|
| AMD or NVIDIA, through Vulkan | Windows | The vendor's display driver, which brings `vulkan-1.dll`. |
| AMD or NVIDIA, through Vulkan | Linux | The Vulkan loader and driver, such as `libvulkan1` and `mesa-vulkan-drivers` on Debian and Ubuntu, and your user in the `render` group. |
| AMD, through ROCm | Linux | The ROCm 7 or 10 runtime (`libamdhip64.so`), and your user in the `render` group. Kernels are built in for MI50 (gfx906) and later. |
| AMD, through ROCm | Windows, `-rocm` zip | The AMD display driver's HIP runtime; the zip ships no AMD library. Experimental. |

To check that llmx sees a GPU, run a model on it with `--device vulkan:0` or `--device rocm:0` ([First run](USAGE.md)).
Which backend suits which card is on the [README](../README.md#backends).

## Docker

The images hold the same Linux binary as the archive, with the GPU libraries inside, so the host needs only its kernel driver.

| Image | For |
|---|---|
| `ghcr.io/mxxm-t/llmx:X.Y.Z-vulkan` | Vulkan, on any Linux host that passes `/dev/dri`. |
| `ghcr.io/mxxm-t/llmx:X.Y.Z-rocm7` | ROCm 7.2.1, on a host with the amdgpu driver that passes `/dev/kfd` and `/dev/dri`. |
| `ghcr.io/mxxm-t/llmx:X.Y.Z-rocm10` | The same on ROCm 10.2. |
| `ghcr.io/mxxm-t/llmx:chat-X.Y.Z` | The chat companion and the health dashboard, beside a server. |

The tags `vulkan`, `rocm7`, `rocm10` and `chat` follow the newest release, and `nightly-vulkan` and the like the nightly build.
The image runs `llmx`, so the arguments after the image name are its command line.
With the model in `~/models`, through Vulkan:

```sh
docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
  -v "$HOME/models:/models" -p 127.0.0.1:8080:8080 \
  ghcr.io/mxxm-t/llmx:0.3.0-vulkan serve /models/Qwen3-0.6B-Q8_0.gguf --device vulkan:0 --host 0.0.0.0 --no-auth
```

```text
server: no authentication: every client that reaches 0.0.0.0:8080 may use it
Reading model metadata...
Loading tensor data: 100%
Preparing model...
dtype: auto -> f16 (model declares bf16); vulkan:0 native: f16 (NVFP4 tile inputs, F8_E4M3), block-int16 (quantized rows and eligible tiles; TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS rows on lookup-dot profiles), f32 (TQ1_0/TQ2_0/IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ2_S/IQ3_S/IQ4_NL/IQ4_XS fallback, other products, routers)
serving Qwen3-0.6B-Q8_0.gguf on http://0.0.0.0:8080 (device vulkan:0, up to 16 sequences over 286208 KV tokens, a request holding up to 40960 tokens, 12233 MiB of host memory for evicted prefixes, queue of 64)
server: KV cache f16/f16, no layer on the CPU, load mode auto
server: up to 2 passes in flight over 1 stage, 4 sampling threads beside the scheduler's
```

Through ROCm, pass `--device /dev/kfd` beside `--device /dev/dri` and take the `rocm7` image with `--device rocm:0`; it prints the same lines with `rocm:0` in them.

Either serves the API on `http://127.0.0.1:8080/v1` of the host alone; from another terminal:

```sh
curl -s http://127.0.0.1:8080/v1/models
```

```json
{"object":"list","data":[{"id":"Qwen3-0.6B-Q8_0.gguf","object":"model","created":1797238567,"owned_by":"llmx","context_length":40960,"vocab":151936}]}
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50 and Docker 29.8, with the 0.3.0 images; the server stops on Ctrl+C.
Inside the container llmx listens on all addresses, and `-p 127.0.0.1:8080:8080` publishes the port on the host's loopback alone.
To serve other machines, publish the port on all addresses and give a key file in place of `--no-auth` ([Serving](SERVING.md#setups)).

[docker/compose.yaml](../docker/compose.yaml) runs the server and the chat companion together, from a checkout of the repository:

```sh
head -c 32 /dev/urandom | base64 | tr -d '/+=\n' > docker/api-key && chmod 600 docker/api-key
LLMX_MODELS=~/models LLMX_MODEL=Qwen3-0.6B-Q8_0.gguf docker compose -f docker/compose.yaml --profile vulkan up -d
```

```text
 Volume docker_chat-data Creating 
 Volume docker_chat-data Creating 
 Container docker-llmx-vulkan-1 Creating 
 Volume docker_pdf-reader Creating 
 Volume docker_pdf-reader Creating 
 Volume docker_chat-data Created 
 Volume docker_chat-data Created 
 Volume docker_pdf-reader Created 
 Volume docker_pdf-reader Created 
 Container docker-chat-1 Creating 
 Container docker-chat-1 Created 
 Container docker-llmx-vulkan-1 Created 
 Container docker-chat-1 Starting 
 Container docker-llmx-vulkan-1 Starting 
 Container docker-chat-1 Started 
 Container docker-llmx-vulkan-1 Started 
```

Run on 2026-12-14 on Linux with one AMD Instinct MI50, Docker Compose 5.5 and the 0.3.0 images already pulled and built; the first `up` also pulls `mxxm/llmx:vulkan` and builds the companion.
The model loads in the background: the server answers `{"error":"the server is starting"}` until it is ready, then the companion at `http://127.0.0.1:8183` lists the model.
The profile `rocm` serves through ROCm, and the file's comments list its other settings.

To stop both, give the same two variables again, since Compose reads them to parse the file:

```sh
LLMX_MODELS=~/models LLMX_MODEL=Qwen3-0.6B-Q8_0.gguf docker compose -f docker/compose.yaml --profile vulkan down
```

```text
 Container docker-llmx-vulkan-1 Stopping 
 Container docker-chat-1 Stopping 
 Container docker-llmx-vulkan-1 Stopped 
 Container docker-llmx-vulkan-1 Removing 
 Container docker-chat-1 Stopped 
 Container docker-chat-1 Removing 
 Container docker-llmx-vulkan-1 Removed 
 Container docker-chat-1 Removed 
```

The conversations stay in the volume `docker_chat-data`.
Without the variables, `down` stops nothing and prints `error while interpolating ... required variable LLMX_MODEL is missing a value`.

## Build from source

With CMake and a C++17 compiler, in a checkout of the repository; add `-DLLMX_HAS_BACKEND_VULKAN=ON` or `-DLLMX_HAS_BACKEND_ROCM=ON` to the first line for a GPU.
On Linux:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```text
-- The CXX compiler identification is GNU 14.2.0
-- Detecting CXX compiler ABI info
-- Detecting CXX compiler ABI info - done
-- Check for working CXX compiler: /usr/bin/c++ - skipped
-- Detecting CXX compile features
-- Detecting CXX compile features - done
-- Found Python3: /usr/bin/python3 (found version "3.13.5") found components: Interpreter
-- Performing Test CMAKE_HAVE_LIBC_PTHREAD
-- Performing Test CMAKE_HAVE_LIBC_PTHREAD - Success
-- Found Threads: TRUE
-- Configuring done (0.6s)
-- Generating done (0.3s)
-- Build files have been written to: /home/user/llmx/build
```

```sh
cmake --build build --parallel --target llmx
./build/llmx --version
```

The build compiles one source file, prints some compiler warnings, and ends with:

```text
Linking CXX executable llmx
Built target llmx
llmx 0.3.0+gbd8fc268eec5 numerics d4d1aa5a35f57577
```

Run on 2026-12-14 in a Debian 13 container (GCC 14.2, CMake 3.31) on a checkout of `bd8fc268e`; the build took 2 minutes 51 seconds.
`--target llmx` builds the program alone; without it the build also compiles the native tests, which takes much longer and more memory.

On Windows, with Visual Studio 2026 (or 2022) and CMake, in PowerShell:

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel --config Release --target llmx
.\build\Release\llmx.exe --version
```

The first line ends with a warning that Visual Studio does not use `CMAKE_BUILD_TYPE`, which `--config Release` sets in its place:

```text
CMake Warning:
  Manually-specified variables were not used by the project:

    CMAKE_BUILD_TYPE


-- Build files have been written to: C:/llmx/build
```

The second prints compiler warnings and ends with the program's path, and the third gives its version:

```text
  llmx.vcxproj -> C:\llmx\build\Release\llmx.exe
llmx 0.3.0+gbd8fc268eec5 numerics d4d1aa5a35f57577
```

Run on 2026-12-14 on Windows 10 with Visual Studio 2026 (MSVC 19.50) and CMake 4.3, on a checkout of `bd8fc268e` in `C:\llmx`.
`build.bat` builds a CPU-only `llmx.exe` without CMake.
Intel macOS builds for the CPU only and has no download.
What each platform and GPU backend needs is in [BUILD](BUILD.md).

## Common problems

| What you see | What it means | What to do |
|---|---|---|
| `Illegal instruction` as soon as llmx starts | The CPU lacks AVX2, FMA or F16C. | Use a newer CPU; no build runs without them. |
| ``./llmx: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.35' not found (required by ./llmx)`` | The Linux system's C library is older than the binary needs (here Ubuntu 20.04). | Use Ubuntu 22.04, Debian 12 or later, the Docker image, or build from source. |
| `error: --device rocm: this build has no ROCm backend (LLMX_HAS_BACKEND_ROCM)` | The plain Windows zip has no ROCm. | Take the `-rocm` zip, or use `--device vulkan:0`. |
| `error: vulkan: libvulkan.so.1 is not installed` | No Vulkan loader on the system. | Install the GPU driver (Linux: `libvulkan1` and `mesa-vulkan-drivers`). |
| `error: vulkan: no device at index 7 of 2` | The number after `vulkan:` is past the devices the driver lists. | Count from 0 in the order `vulkaninfo --summary` prints them; Mesa also lists its software device, `llvmpipe`, after the GPUs. |
| `error: vulkan: llvmpipe (LLVM 19.1.7, 256 bits) has subgroups narrower than 32 lanes` | Vulkan sees no GPU, only Mesa's software device. | Install the GPU's Vulkan driver; on Linux add your user to the `render` group, and in Docker pass `--device /dev/dri`. |
| `error: rocm: no HIP runtime (libamdhip64.so) could be opened` | The ROCm runtime is not installed. | Install ROCm 7 or 10, or use the `rocm7` image. |
| `error: rocm: the HIP runtime did not initialise` | The runtime is there but cannot open the GPU. | Add your user to the `render` group and check that `rocminfo` lists the card; in Docker pass `--device /dev/kfd --device /dev/dri`. |
| `error: rocm: no device 7 (1 seen)` | The number after `rocm:` is past the cards the runtime sees. | Count from 0 in the order `rocminfo` lists the GPUs. |
| `c++: fatal error: Killed signal terminated program cc1plus` | A build of every target ran out of memory, several compilers at once. | Build `--target llmx`, or give `--parallel` a smaller number such as `--parallel 4`. |
| `error: pull: curl transfer failed (exit 22, HTTP 401)` | The repository name is wrong, or the model is gated. | Check the name on Hugging Face; for a gated model set `HF_TOKEN`. |

`Illegal instruction` is the system's message, and the compiler's came from the build above with every target and `--parallel` on 44 threads in 26 GB.
Each other one came from the 0.3.0 release files, on Windows and in Linux containers: Ubuntu 20.04, Ubuntu 24.04 without GPU libraries, and the 0.3.0 images with one MI50 or none passed in.

Next: [First run](USAGE.md), downloading a model and chatting with it.
