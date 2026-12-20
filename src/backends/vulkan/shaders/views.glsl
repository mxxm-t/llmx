// The view table a batched cache kernel reads (vulkan_attention.hpp, view_table): tab[0] holds the count, six words per view follow, then all block ids.
// Each view stores batch row, dispatch-local row, row count, history length, block-table offset and first visible position; a workgroup walks the few entries.
#ifndef LLMX_VIEWS_GLSL
#define LLMX_VIEWS_GLSL
#define VIEW_WORDS 6u
uint view_count() { return tab[0]; }
uint view_row0(uint v) { return tab[1u + VIEW_WORDS * v]; }
uint view_local0(uint v) { return tab[2u + VIEW_WORDS * v]; }
uint view_nq(uint v) { return tab[3u + VIEW_WORDS * v]; }
uint view_hist(uint v) { return tab[4u + VIEW_WORDS * v]; }
uint view_block(uint v, uint i) { return tab[1u + VIEW_WORDS * view_count() + tab[5u + VIEW_WORDS * v] + i]; }
uint view_first(uint v) { return tab[6u + VIEW_WORDS * v]; }
// The first float of complete group g's pooled row in view v's auxiliary blocks: each block of `block_floats` holds its tokens' rows, `rows_floats` of them, then a row a group of `compression` tokens.
uint pooled_row(uint v, uint g, uint compression, uint bt, uint block_floats, uint rows_floats, uint dim) {
    uint t = g * compression;
    return view_block(v, t / bt) * block_floats + rows_floats + (t % bt) / compression * dim;
}
// The view holding dispatch-local row g, and g's row within it; the batch row is view_row0(v) + b.
void view_of_row(uint g, out uint v, out uint b) {
    uint n = view_count();
    v = 0u;
    for (uint i = 1u; i < n; ++i) if (g >= view_local0(i)) v = i;
    b = g - view_local0(v);
}
#endif
