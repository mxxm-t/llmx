#pragma once

// tanh in float from IEEE adds, multiplies and one divide, so the CPU and the GPU kernels that both call it get the same bits (docs/src/core-tanh.md).
// constexpr makes it a host and device function under HIP and nvcc's --expt-relaxed-constexpr; every build compiles it without contraction.
inline constexpr float tanh_exact(float x) {
    const float ax = x < 0.0f ? -x : x;
    if (ax != ax) return x;
    if (!(ax < 9.1f)) return x < 0.0f ? -1.0f : 1.0f;
    // e^y - 1 for y = -2|x| as 2^-m (e^r - 1) + (2^-m - 1), r = y + m ln2 with ln2 in two parts so m * ln2_hi is exact.
    const float y = -2.0f * ax;
    const int m = int(-y * 1.44269504f + 0.5f);
    const float r = (y + float(m) * 0.693145751953125f) + float(m) * 1.428606765330187e-06f;
    float q = 1.0f / 40320.0f;
    q = 1.0f / 5040.0f + r * q;
    q = 1.0f / 720.0f + r * q;
    q = 1.0f / 120.0f + r * q;
    q = 1.0f / 24.0f + r * q;
    q = 1.0f / 6.0f + r * q;
    q = 0.5f + r * q;
    const float p = r + (r * r) * q;
    float s = 1.0f, b = 0.5f;
    for (int k = m; k; k >>= 1) {
        if (k & 1) s *= b;
        b *= b;
    }
    const float em1 = s * p + (s - 1.0f);
    const float mag = -em1 / (2.0f + em1);
    return x > 0.0f ? mag : x < 0.0f ? -mag : x;
}
