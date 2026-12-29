#pragma once
// What names this build: the texts the build writes into llmx-build-info.hpp, which build_id.cpp alone reads, so a new commit compiles that unit and no other.

namespace build_id {

const char* version();    // the release and the revision, "0.3.0+g0123456789ab"
const char* revision();   // the commit and its dirty marker, or "unknown"
const char* numerics();   // the numerics fingerprint (cmake/numerics-sources.txt)
const char* flags();      // the compiler, configuration, flags and options
const char* shaders();    // the shader compiler's version, or ""

}  // namespace build_id
