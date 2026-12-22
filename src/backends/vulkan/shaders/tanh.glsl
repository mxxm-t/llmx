// tanh(v) in float: an odd series below 1/8, where (1 - e) / (1 + e) would cancel, and through e = exp(-2|v|) above, so a large |v| gives +-1 rather than inf / inf.
#ifndef LLMX_TANH_GLSL
#define LLMX_TANH_GLSL
float tanh_of(float v) {
    float a = abs(v);
    if (a < 0.125) { float s = v * v; return v * (1.0 + s * (-1.0 / 3.0 + s * (2.0 / 15.0 + s * (-17.0 / 315.0)))); }
    float e = exp(-2.0 * a);
    return sign(v) * ((1.0 - e) / (1.0 + e));
}

// Same IEEE adds, multiplies and one divide as src/core/tanh.hpp::tanh_exact, with precise disabling FMA contraction.
float tanh_exact(float x) {
    precise float ax = x < 0.0 ? -x : x;
    if (isnan(ax)) return x;
    if (!(ax < 9.1)) return x < 0.0 ? -1.0 : 1.0;
    precise float y = -2.0 * ax;
    precise float mf = -y * 1.44269504 + 0.5;
    int m = int(mf);
    precise float r = (y + float(m) * 0.693145751953125) + float(m) * 1.428606765330187e-06;
    precise float q = 1.0 / 40320.0;
    q = 1.0 / 5040.0 + r * q;
    q = 1.0 / 720.0 + r * q;
    q = 1.0 / 120.0 + r * q;
    q = 1.0 / 24.0 + r * q;
    q = 1.0 / 6.0 + r * q;
    q = 0.5 + r * q;
    precise float p = r + (r * r) * q;
    precise float s = 1.0, b = 0.5;
    for (int k = m; k != 0; k >>= 1) {
        if ((k & 1) != 0) s *= b;
        b *= b;
    }
    precise float em1 = s * p + (s - 1.0);
    precise float mag = -em1 / (2.0 + em1);
    return x > 0.0 ? mag : x < 0.0 ? -mag : x;
}
#endif
