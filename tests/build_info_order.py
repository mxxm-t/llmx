"""The `build-info-order` CTest (docs/TESTS.md): every target the build compiles waits for the target that writes llmx-build-info.hpp."""
import sys

WRITER = "llmx-build-info"


def main():
    # One line a compiled target, its name and then the targets it was made to wait for, which cmake/tests.cmake has CMake write.
    with open(sys.argv[1], encoding="ascii") as f:
        waits = {words[0]: words[1:] for words in map(str.split, f) if words}
    if "llmx" not in waits:
        print("FAIL: %s does not list llmx" % sys.argv[1])
        return 1
    early = sorted(t for t, on in waits.items() if WRITER not in on)
    for t in early:
        print("FAIL: %s may be compiled before %s writes the header" % (t, WRITER))
    print("build-info-order: %d of %d compiled targets wait for %s" % (len(waits) - len(early), len(waits), WRITER))
    return 1 if early else 0


if __name__ == "__main__":
    sys.exit(main())
