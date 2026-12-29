# `src/backends/device_claim.hpp` - a process's claim on a device before it opens it

What `claim_devices` ([devices](backends-devices.md)) takes for each listed device before the first backend is made, so that a tensor group beside another process is refused before it has used a card.

- `ClosedDevice`: a listed device before it is opened, as its backend names it: the file by which every process claims it, and a reading of the processes seen computing on it. ROCm gives both (`rocm_closed_device`); Vulkan, CUDA and the CPU give an empty one, which claims and refuses nothing.
  The file is `/sys/bus/pci/devices/ADDRESS/vendor` (`pci_claim_file`, [rocm](backends-rocm.md)), whichever backend names it: it exists for every PCI device under Linux whichever driver runs it, needs no rights beyond reading, and nothing has to create or remove it.
- `DeviceClaim::take(file, alone)`: a `flock` on the file, exclusive for a tensor group and shared for any other start, tried without waiting; null while another process's claim stands against it.
  Inside a process a device has one claim, which each of its backends shares and which becomes exclusive when a group asks for it.
  A file that cannot be opened or locked, and any system but Linux, gives a claim that keeps nobody off; the driver's list alone then speaks for the device.
- `DeviceClaim::mark_opened(file)`, `opened(file)`: whether this process has opened the device before, in any backend, after which the driver's list shows the process itself.
  It holds for the life of the process, since HIP keeps its queues that long: on an MI50 with ROCm 7.2.1 the driver lists 1 copy and 5 compute queues after work on 3 streams, and the same once all are destroyed and 2 s later.
  An opening that failed does not count: a queue it left makes a later group in a container refuse itself, while the other mistake would take another process for this one.

A backend holds its claim (`Backend::hold_claim`) until it is destroyed.
The kernel drops the lock when its process ends, killed ones included, so there is no stale claim to clean up.
The file descriptor is closed on `exec`, so a program that llmx starts holds none.

Processes see each other's locks where they share a sysfs, which is one for each network namespace: on the host, in one container, and in containers on the host's network.
Docker's default AppArmor profile (`docker-default`) refuses every lock under `/sys` with `EACCES`, so in a container the claim also needs `--security-opt apparmor=unconfined` where the host runs AppArmor.
A container with a network of its own, Docker's default and that of `docker/compose.yaml`, has a sysfs of its own and does not see the claim; there, and where the lock is refused, the kernel driver's list, which is the host's everywhere, still shows a process that has opened the device, and `check_shared` catches two groups that opened it within the time one opening takes. A start at width 1 cannot tell there that the process it sees is a group, so it is only warned.
