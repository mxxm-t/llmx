# `src/core/build_id.hpp` - what names this build

The version, the revision, the numerics fingerprint, the build's flags and the shader compiler's version, as functions that return fixed texts.
`--version`, the first line of the help, `/v1/health` and the disk tier's identity ([DISK-TIER](../design/DISK-TIER.md)) read them.

The texts themselves are in `src/core/build_id.cpp` ([page](core-build_id-unit.md)), so a file that includes this header is not compiled again for a new commit.
