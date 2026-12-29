#include "core/build_id.hpp"
#include "config.hpp"
// No fallback, since a program without it would name another build.
#include "llmx-build-info.hpp"

namespace build_id {

const char* version() { return LLMX_RELEASE_VERSION "+" LLMX_BUILD_REVISION; }
const char* revision() { return LLMX_BUILD_REVISION; }
const char* numerics() { return LLMX_NUMERICS; }
const char* flags() { return LLMX_BUILD_FLAGS; }
const char* shaders() { return LLMX_GLSLC_VERSION; }

}  // namespace build_id
