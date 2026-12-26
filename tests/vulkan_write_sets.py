"""The CTest vulkan-write-sets: PROGRAM holds the kernels' write sets to the shader sources in FOLDER, and a missing source is the last line of its stdout."""
import re
import subprocess
import sys

program, folder = sys.argv[1:]
missing = "no-such-folder"


def run(where):
    return subprocess.run([program, "--write-sets", where], capture_output=True, text=True, encoding="utf-8", errors="replace")


held = run(folder)
print(held.stdout + held.stderr, end="")
lost = run(missing)
named = re.search(r"backend-vulkan: shader source missing: " + missing + r"/\w+\.comp\n\Z", lost.stdout)
if lost.returncode != 1 or not named:
    print(f"a missing source ended {lost.returncode}, stdout {lost.stdout!r}, stderr {lost.stderr!r}")
sys.exit(0 if held.returncode == 0 and lost.returncode == 1 and named else 1)
