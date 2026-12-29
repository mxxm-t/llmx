"""The `build-info-order` CTest (docs/TESTS.md): src/core/build_id.cpp alone reads llmx-build-info.hpp, so a new commit compiles that unit and no other, and its target waits for the header.

No source beside src/config.hpp may include it, since a quoted include takes the file beside it before the build's own."""
from pathlib import Path
import re
import sys

WRITER, HOLDER, UNIT = "llmx-build-info", "llmx-build-id", "src/core/build_id.cpp"
READS = re.compile(r'#\s*include\s*["<]llmx-build-info\.hpp[">]|\bLLMX_(?:BUILD_REVISION|NUMERICS|BUILD_FLAGS|GLSLC_VERSION)\b')
CONFIG = re.compile(r'#\s*include\s*"config\.hpp"')


def main():
    # One line a compiled target, its name and then the targets it was made to wait for, which cmake/tests.cmake has CMake write.
    with open(sys.argv[1], encoding="ascii") as f:
        waits = {words[0]: words[1:] for words in map(str.split, f) if words}
    root = Path(__file__).resolve().parent.parent
    sources = [root / "cmake/llmx-config.hpp.in"] + sorted(p for d in ("src", "tests", "tools") for p in (root / d).rglob("*") if p.suffix in (".cpp", ".hpp", ".h"))
    readers = [p.relative_to(root).as_posix() for p in sources if READS.search(p.read_text(encoding="utf-8"))]
    bad = ["%s reads the build's identity, so every commit compiles what includes it" % r for r in readers if r != UNIT]
    bad += ["%s reads the fallback src/config.hpp beside it, not the build's" % p.name for p in sources if p.parent == root / "src" and CONFIG.search(p.read_text(encoding="utf-8"))]
    if UNIT not in readers:
        bad.append("%s does not read the header" % UNIT)
    if WRITER not in waits.get(HOLDER, []):
        bad.append("%s may be compiled before %s writes the header" % (HOLDER, WRITER))
    for why in bad:
        print("FAIL: " + why)
    print("build-info-order: %d of %d sources read the header" % (len(readers), len(sources)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
