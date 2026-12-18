# `src/backends/devices.hpp` - backends named by a device spec

Where a device spec becomes a backend, for every caller: the CLI's `--device`, the tools, and the tests.

- `canonical_device(spec)`: a spec in its one spelling, `cpu`, `vulkan:N` or `rocm:N`; `vulkan` alone and `vulkan:00` are `vulkan:0`, and `rocm` alone is `rocm:0`. Another backend name or a malformed index throws.
- `device_specs(value)`: a comma-separated list of specs, each canonical, in order. An empty entry or a device listed twice throws, since two stages would drive one backend and its free memory would count twice.
- `make_cpu_backend()`: the CPU backend, every command's host, and the backend a `Model` made without one takes; the model reaches the backends through this file and `backend.hpp` alone.
- `make_backend(spec, diagnostics)`: the backend a spec names; `diagnostics` asks a device backend to time its kernels (`bench --profile`). A Vulkan, ROCm or CUDA spec in a build without that backend throws.
- `make_backends(specs, diagnostics)`: one backend per spec, in the list's order.

How the model is placed over those backends is the model layer's (`infer::place_model`, `model/place.hpp`).
