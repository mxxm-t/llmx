// A sparse row's selection slots (Op::sparse_attention_blocks): slot t is position t mod 2^id_shift of the block its id names, the ids group-major by KV head, and a padding id names none.
// At id_shift 0 and one group a slot is its id, the chain every other caller runs.
uint slot_base(uint row, uint kvh) {
    return (row * p.id_groups + kvh / (p.n_head_kv / p.id_groups)) * p.selected_stride;
}
// An id past the visible blocks, padding included, names none before the shift, which would wrap it into the history.
#ifdef LLMX_SPARSE_FIRST
uint slot_token(uint base, uint t, uint visible, uint first_pos) {
    uint id = ids[base + (t >> p.id_shift)];
    if (id > (visible >> p.id_shift)) return visible;
    uint tok = (id << p.id_shift) + (t & ((1u << p.id_shift) - 1u));
    return tok < first_pos ? visible : tok;
}
#else
uint slot_token(uint base, uint t, uint visible) {
    uint id = ids[base + (t >> p.id_shift)];
    return id > (visible >> p.id_shift) ? visible : (id << p.id_shift) + (t & ((1u << p.id_shift) - 1u));
}
#endif
// Slots a stream sums from zero before the streams' sums join the row's total, since a longer F32 sum loses the weights far below its largest (docs/PRECISION.md, Attention value sums).
// Zero is the build for a selection of one part, whose code has no parts; the host chooses it (sparse_one_part).
layout(constant_id = 18) const uint PART_SLOTS = 0u;
