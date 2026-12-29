# `src/core/build_id.cpp` - the one unit that holds the build's identity

- Both build routes write the texts into `generated/llmx-build-info.hpp` at every build: CMake in `cmake/build-info.cmake`, which rewrites the file only when it changes, and `build.bat`, which stops where it cannot write it.
- `build_id.cpp` is the only unit that includes that header, so a new commit compiles this unit and links, and no other unit is compiled again. `build-info-order` holds that ([TESTS](../TESTS.md)).
- It lies below `src/`, so its `config.hpp` is the build's, with the release of `project(llmx VERSION ...)`, and not the fallback beside it.
- The unit does not compile without the header, and a program does not link without the unit, so no program names another build than its own.
- CMake builds the unit as the static library `llmx-build-id`, which every target links; `build.bat` gives it to `cl` beside `src/cli/main.cpp`.
- The revision is `g<commit>[.dirty]`, or `unknown` without usable Git metadata ([BUILD](../BUILD.md#the-build-identifier)).
