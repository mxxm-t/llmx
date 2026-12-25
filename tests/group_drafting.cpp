// The tests reply-end, slice-parity, draft-policy-parity and spec compiled as one unit, so the runtime and the server harness they all include are compiled once (docs/TESTS.md, Tests compiled in a group).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "inference/generate.hpp"
#include "server_harness.hpp"
#include "tiny_qwen.hpp"
#include "transition_model.hpp"

namespace test_reply_end {
#include "reply_end.cpp"
}
namespace test_slice_parity {
#include "slice_parity.cpp"
}
namespace test_draft_policy_parity {
#include "draft_policy_parity.cpp"
}
namespace test_spec {
#include "spec.cpp"
}
