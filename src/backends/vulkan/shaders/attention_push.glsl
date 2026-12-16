// The push block of attention.comp and attention_vec.comp, one layout for both, which VulkanBackend::attention fills.
layout(push_constant) uniform P {
    uint rows; uint n_head; uint n_head_kv; uint dim; uint bt; float scale; uint nsplit; uint chunk; uint quant; uint max_parts; uint hg;
#ifdef LLMX_SPARSE
    uint selected_stride; uint id_shift; uint id_groups;
#elif defined(LLMX_WINDOW)
    // A windowed row attends only positions above its own minus `window` (KVView::window), in the place of the non-causal build's first workgroup.
    uint window;
    uint xrows;
    // A non-causal view's rows read through the block's last row (`open` 1 or 2), from their own position minus `window`, or, at 2, from the view's end minus `window` (KVView::tail_window).
    uint open;
    // The positions at the view's start that hold no row (KVView::first), which no row attends.
    uint first;
#else
    // The non-causal build's first workgroup of the call (docs/VISION.md, section 3); the causal builds and attention_vec.comp do not read it.
    uint wg0;
    // The rows of the whole call, whose twin this dispatch's rows are written into; a call's narrow rows may take one dispatch for each grouping.
    uint xrows;
#endif
} p;
// A sparse build writes no twin, so its call's rows are its own.
#ifdef LLMX_SPARSE
#define XROWS p.rows
#else
#define XROWS p.xrows
#endif
