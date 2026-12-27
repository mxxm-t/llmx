#ifndef LLMX_GRID_COMPONENT_GLSL
#define LLMX_GRID_COMPONENT_GLSL
// A dictionary word's byte at `lane` as a value of IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS: scaled, then its sign bit flipped where `negative` is 1, so a zero keeps its sign.
float grid_component(uint word, uint lane, uint negative, float scaled) {
    precise float value = scaled * float((word >> (8u * lane)) & 255u);
    return uintBitsToFloat(floatBitsToUint(value) ^ (negative << 31u));
}
#endif
