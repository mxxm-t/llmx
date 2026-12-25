"""vulkan-offsets (docs/TESTS.md): no kernel is bound off a device's storage offset alignment, read from a recording driver, and the kernels launched are those of tests/data/vulkan_offsets.txt."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import common  # noqa: E402

LIST = os.path.join(ROOT, "data", "vulkan_offsets.txt")
ALIGNMENTS = (16, 64, 256)
REPLY = 6
TEXT = "abcabdabeabfabgabhabiabjabkablabmabnaboabpabqabr" * 3


def models(directory):
    """The fixture models the driver records, one of each architecture written here."""
    import f32
    import moe
    import qwen35
    yield f32.write_model(os.path.join(directory, "f32.gguf"), f32.tensors(False))
    q8 = os.path.join(directory, "moe-q8.gguf")
    moe.write_q8_model(q8, 1.0)
    yield q8
    for fixture in qwen35.FIXTURES:
        yield qwen35.write_fixture(directory, fixture)


def recorded(exe, library, files, alignment, directory):
    """The lines the driver wrote over a prompt and its reply on each file and the synthetic bench."""
    out = os.path.join(directory, "record-%d.txt" % alignment)
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(p for p in (library, os.environ.get("LD_LIBRARY_PATH")) if p), LLMX_RECORD_ALIGNMENT=str(alignment), LLMX_RECORD_FILE=out)
    runs = [["generate", f, TEXT[:common.gguf_context(f) - REPLY], "-n", str(REPLY), "--ignore-eos", "--temp", "0"] for f in files] + [["bench", "--iters", "1"]]
    for args in runs:
        done = subprocess.run([exe] + args + ["--device", "vulkan:0"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        if done.returncode:
            raise SystemExit("vulkan-offsets: %s exits %d:\n%s" % (" ".join(args[:2]), done.returncode, done.stdout.decode("utf-8", "replace")[-3000:]))
    with open(out, encoding="ascii") as f:
        return set(f.read().splitlines())


def main():
    exe, library = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as directory:
        files = list(models(directory))
        found, off = set(), set()
        for alignment in ALIGNMENTS:
            for line in recorded(exe, library, files, alignment, directory):
                name, _, place = line.partition(" ")
                if place.isdigit():
                    off.add("%s binding %s at %d bytes" % (name, place, alignment))
                else:
                    found.add(name if not place else "%s %s at %d bytes" % (name, place, alignment))
        # A device that binds at any float, as AMD's, runs the kernels' own modules, which the driver knows by their bytes.
        changed = {line for line in recorded(exe, library, files, 4, directory) if " " in line or line == "unknown"}
    if sys.argv[3:] == ["--write"]:
        with open(LIST, "w", encoding="ascii", newline="\n") as f:
            f.writelines(line + "\n" for line in sorted(found))
    with open(LIST, encoding="ascii") as f:
        listed = set(f.read().splitlines())
    kernels = len({line.split()[0] for line in found})
    print("vulkan-offsets: %d kernels launched, %d launches below the data, %d bindings off the alignment" % (kernels, len(found) - sum(" " not in line for line in found), len(off)))
    for line in sorted(off):
        print("vulkan-offsets: bound off the alignment: " + line)
    for line in sorted(changed):
        print("vulkan-offsets: not the kernel's own module on a device of 4 bytes: " + line)
    for line in sorted(found - listed):
        print("vulkan-offsets: launched but not in the list: " + line)
    for line in sorted(listed - found):
        print("vulkan-offsets: listed but no longer launched so: " + line)
    return 0 if found and found == listed and not off and not changed else 1


if __name__ == "__main__":
    sys.exit(main())
