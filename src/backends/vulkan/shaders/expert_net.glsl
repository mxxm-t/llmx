// What the launches of one ask of a layer's end net share (expert_hidden.comp, expert_answer.comp and expert_expect.comp in turn; backend.hpp ExpertNet, kernels/f32_expert_expect.h ExpertExpect).
// The prompt's last row lies at ids[last], its picks at seen[set] and what one launch leaves the next at seen[work].
layout(push_constant) uniform P { uint n_expert; uint hidden; uint k; uint flags; uint picks; uint answers; uint whole; uint last; uint set; uint heard; float one; uint ask; uint work; uint most; } p;
// rate[n_expert], bias[n_expert], h0[hidden], b[7], v[hidden][7], profile[n_expert], shares[15], zeros to a whole 16 bytes, then in F16 a[hidden][3 n_expert] and c[n_expert][hidden] (RouteHeadEnd::pack).
layout(set = 0, binding = 0) readonly buffer N { uint net[]; };
layout(set = 0, binding = 1) buffer C { uint seen[]; };
#include "expert_seen.glsl"
const uint kFeatures = 7u, kMostExperts = 1024u, kMostHidden = 256u, kShares = 15u;
// The lanes that share a hidden value's row and an expert's (ExpertNet::kSumLanes, kAnswerLanes).
const uint kSumLanes = 16u, kAnswerLanes = 8u;
float full(uint i) { return uintBitsToFloat(net[i]); }
uint bias_at() { return p.n_expert; }
uint h0_at() { return 2u * p.n_expert; }
uint b_at() { return h0_at() + p.hidden; }
uint v_at() { return b_at() + kFeatures; }
uint profile_at() { return v_at() + p.hidden * kFeatures; }
uint shares_at() { return profile_at() + p.n_expert; }
uint a_at() { return (shares_at() + kShares + 3u) / 4u * 4u; }
uint c_at() { return a_at() + p.hidden * 3u * p.n_expert / 2u; }
