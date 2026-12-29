# `src/backends/devices.hpp` - backends named by a device spec

Where a device spec becomes a backend, for every caller: the CLI's `--device`, the tools, and the tests.

- `canonical_device(spec)`: a spec in its one spelling, `cpu`, `vulkan:N` or `rocm:N`; `vulkan` alone and `vulkan:00` are `vulkan:0`, and `rocm` alone is `rocm:0`. Another backend name or a malformed index throws.
- `device_specs(value)`: a comma-separated list of specs, each canonical, in order. An empty entry or a device listed twice throws, since two stages would drive one backend and its free memory would count twice.
- `make_cpu_backend()`: the CPU backend, every command's host, and the backend a `Model` made without one takes; the model reaches the backends through this file and `backend.hpp` alone.
- `make_backend(spec, diagnostics)`: the backend of one device that is in no tensor group, made through `make_backends`, so that no command or tool opens a device unclaimed; `diagnostics` asks a device backend to time its kernels (`bench --profile`). A Vulkan, ROCm or CUDA spec in a build without that backend throws.
- `open_runtimes(specs)`: opens the HIP runtime where the list names a ROCm device, since its first call must come before another thread maps memory ([ROCM](../ROCM.md), First call); `serve` calls it before its front's threads.
- `make_backends(specs, diagnostics, width)`: `open_runtimes`, then `open_devices` over `closed_device` of each spec, for groups of `width` devices, which every caller names. `open_backend(spec, diagnostics)` opens one of them.
- `open_devices(devices, specs, width, open, wait)`: the order of every start: `claim_devices`, then one backend per spec through `open`, in the list's order, each holding its claim, then `check_shared`, before anything sums on them. A group reads each device once more right before it opens it, since the last look is as old as the openings since, and is refused at once if another process came. The tests give it devices and an `open` of their own.
- `closed_device(spec)`: a listed device before it is opened ([device_claim](backends-device_claim.md)); ROCm alone can say something of one.
- `claim_devices(devices, specs, width, wait)`: this process's claims on the devices, taken before any is opened. Every device is claimed in the order of the claim files, the same in every process, so of groups that start at once one gets them all and none holds what another waits for in a ring.
  At a width above 1 each device is claimed alone, and the processes seen computing on it are read. A look ends at the first device that another process claims or computes on, and the whole list is looked at again, `kEndedReads` times in all and `kEndedWait` apart, after one line that says so, since a process that has just ended still holds its queues for a moment; then the start throws. It goes on only after one look that finds every device free, so no device is opened on a reading from before a wait.
  The reading is told whether this process has opened the device before, since the list may then show the process itself, which a container cannot tell from another.
  At width 1 the claim is shared and only a refused one is waited for: another process's tensor group holds the device, and the start throws once that has lasted. Another process's shared claim refuses nothing.
- `check_shared(backends, specs, width)`: what a start says about its opened devices that other processes compute on (`Backend::other_use`), for every command and tool that opens a device list ([CLI](../CLI.md#devices-another-process-uses)).
  At a width above 1 a device in use throws at once: `claim_devices` has waited already, so the other process came to the device unseen by it, and the refusal says that it came while the devices were being opened. Devices that cannot tell are named in one note; a claim that could not be locked is not one of them, since the driver's list was read all the same.
  At width 1 a device in use gives one warning line.
- `shared_with(use)`: the words both use, with the processes and their memory where the system names them; `shared_devices(backends, names)`: the same for each device in use, which a placement refused for memory adds to its message.

How the model is placed over those backends is the model layer's (`infer::place_model`, `model/place.hpp`).
