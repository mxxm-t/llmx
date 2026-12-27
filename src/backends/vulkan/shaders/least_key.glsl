// The least key of a workgroup of 64: a key is two words and a slot, compared in that order. The includer declares the shared best_hi, best_lo and best_slot of 64 words each.
bool less(uint ah, uint al, uint as, uint bh, uint bl, uint bs) { return ah < bh || (ah == bh && (al < bl || (al == bl && as < bs))); }
// The least (kh, kl, s) of the workgroup's lanes, in lane 0's words.
void first(uint kh, uint kl, uint s) {
    const uint t = gl_LocalInvocationID.x;
    best_hi[t] = kh;
    best_lo[t] = kl;
    best_slot[t] = s;
    barrier();
    for (uint w = 32u; w > 0u; w >>= 1u) {
        if (t < w && less(best_hi[t + w], best_lo[t + w], best_slot[t + w], best_hi[t], best_lo[t], best_slot[t])) {
            best_hi[t] = best_hi[t + w];
            best_lo[t] = best_lo[t + w];
            best_slot[t] = best_slot[t + w];
        }
        barrier();
    }
}
