// Scale both operands by 2^-64 to avoid a zero reciprocal on gfx906.
const float kGateScale = 1.0 / 18446744073709551616.0;
float stream_gate(float numerator, float x) {
    float d = 1.0 + exp(-x);
    float s = abs(numerator) >= 1.0 ? kGateScale : 1.0;
    precise float result = (numerator * s) / (d * s);
    return result;
}
vec4 stream_gate(vec4 numerator, vec4 x) {
    vec4 d = vec4(1.0) + exp(-x);
    vec4 s = mix(vec4(1.0), vec4(kGateScale), greaterThanEqual(abs(numerator), vec4(1.0)));
    precise vec4 result = (numerator * s) / (d * s);
    return result;
}
