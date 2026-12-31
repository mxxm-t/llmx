#pragma once
// f32.gpu's device expert cache: the waves, the keep, the pull, the seats and the lends of a step's experts.

// The least key of a block's 64 lanes, and of equal keys the least slot, in lane 0's words.
__device__ __forceinline__ void expert_first(unsigned long long* best_key, unsigned* best_slot, unsigned t, unsigned long long k, unsigned s) {
    best_key[t] = k;
    best_slot[t] = s;
    __syncthreads();
    for (unsigned w = 32; w > 0; w >>= 1) {
        if (t < w && (best_key[t + w] < best_key[t] || (best_key[t + w] == best_key[t] && best_slot[t + w] < best_slot[t]))) {
            best_key[t] = best_key[t + w];
            best_slot[t] = best_slot[t + w];
        }
        __syncthreads();
    }
}
// A pull's entry word with this bit names the slot of the same pool the expert comes from (backends/expert_tier.hpp, kInSlot).
constexpr unsigned kExpertInSlot = 0x40000000u;
// A wave's last words, one lane's: its count of pulls for the pull and the reader, then its tag, or its own ticket where it took nothing.
__device__ __forceinline__ void expert_wave_end(unsigned* state, unsigned* xchg, unsigned counts, unsigned taken, unsigned long long seq) {
    state[counts + 2 + (seq & 1)] = taken;
    atomic_store_relaxed_system(xchg + 2, taken);
    // The tag goes last: a reader that sees it reads the pulls the host has by then (ExpertRing, Source::by_tag).
    atomic_store_release_system(xchg + 3, (unsigned)seq);
    if (!taken) {
        fence_acquire_system();
        atomic_store_release_system((unsigned long long*)xchg, seq);
    }
}
// A wave, one block of 64: up to `ring` (at most 64) picked experts not yet in slots, lowest id first, each take the listed slot of least class, age and number, never one the step still needs, and their pulls go to exchange half `xchg`.
// With `leaves` experts and slots both go by what the step added to their picks, the least first (ExpertRing::Source::leaves).
extern "C" __global__ void __launch_bounds__(64) llmx_expert_wave(unsigned* state, unsigned* xchg, unsigned n_expert, unsigned view, unsigned ring, unsigned long long seq, unsigned list,
                                                                  unsigned owner, unsigned age, unsigned counts, unsigned flags, unsigned tag, unsigned leaves, unsigned layer_words) {
    __shared__ unsigned long long best_key[64];
    __shared__ unsigned best_slot[64], want_s[64], rank_s[64 / kWave];
    const unsigned t = threadIdx.x;
    const auto first = [&](unsigned long long k, unsigned s) { expert_first(best_key, best_slot, t, k, s); };
    unsigned n = 0;
    // The wants by what the step added and id, each the least past the one before.
    for (unsigned long long past = 0; leaves && n < ring; ++n) {
        unsigned long long k = ~0ull;
        for (unsigned e = t; e < n_expert; e += 64) {
            const unsigned f = state[flags + e];
            const unsigned long long key = (unsigned long long)(f >> kExpertAdds) << 32 | e;
            if ((f & (kExpertPicked | kExpertDone)) == kExpertPicked && state[1 + e] == 0 && key > past && key < k) k = key;
        }
        first(k, 0);
        past = best_key[0];
        if (past == ~0ull) break;
        if (t == 0) want_s[n] = (unsigned)past;
        __syncthreads();
    }
    // The wants, 64 experts a pass, kept in id order by their ranks.
    for (unsigned base = 0; !leaves && base < n_expert && n < ring; base += 64) {
        const unsigned e = base + t;
        const bool want = e < n_expert && (state[flags + e] & (kExpertPicked | kExpertDone)) == kExpertPicked && state[1 + e] == 0;
        unsigned total = 0;
        const unsigned r = block_rank<64>(want, total, rank_s);
        if (want && n + r < ring) want_s[n + r] = e;
        n += total;
    }
    n = n < ring ? n : ring;
    __syncthreads();
    const unsigned clock = state[0];
    // A take changes only its own slot's key, so a view of at most 64 * kWaveHeld keeps each lane's keys in registers from one scan.
    const bool held = view <= 64 * kWaveHeld;
    unsigned long long held_key[kWaveHeld];
    unsigned held_slot[kWaveHeld];
#pragma unroll
    for (unsigned j = 0; j < kWaveHeld; ++j) {
        const unsigned v = t + 64 * j;
        held_key[j] = ~0ull, held_slot[j] = 0xffffffffu;
        if (held && n && v < view) held_slot[j] = state[list + v], held_key[j] = expert_wave_key(state, held_slot[j], owner, age, flags, leaves, tag);
    }
    unsigned taken = 0;
    for (unsigned i = 0; i < n; ++i) {
        unsigned long long k = ~0ull;
        unsigned s = 0xffffffffu;
        if (held) {
#pragma unroll
            for (unsigned j = 0; j < kWaveHeld; ++j)
                if (held_key[j] < k) k = held_key[j], s = held_slot[j];
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// ptxas for sm_120 spills a register where the compiler unrolls this scan by more.
#pragma unroll 2
#endif
            for (unsigned v = t; v < view; v += 64) {
                const unsigned u = state[list + v];
                const unsigned long long key = expert_wave_key(state, u, owner, age, flags, leaves, tag);
                if (key < k) k = key, s = u;
            }
        }
        first(k, s);
        const unsigned b = best_slot[0];
        if (b == 0xffffffffu) break;
        // The taken slot's expert is now picked and not done, which no later take of this wave may take.
#pragma unroll
        for (unsigned j = 0; j < kWaveHeld; ++j)
            if (held_slot[j] == b) held_key[j] = ~0ull;
        if (t == 0) {
            const unsigned e = want_s[i], old = state[owner + b];
            if (old != 0) *expert_map(state, old, tag, layer_words) = 0;
            state[1 + e] = b + 1;
            state[owner + b] = (tag << 16) | (e + 1);
            state[age + b] = clock;
            state[flags + e] |= kExpertPulled;
            // The pair and its need in one store: 1 where a reply's row picked the expert (ExpertRing).
            atomic_store_relaxed_system((unsigned long long*)(xchg + 4 + 2 * taken), (unsigned long long)((state[flags + e] & kExpertReply) != 0) << 32 | ((b << 16) | e));
        }
        ++taken;
        __threadfence_block();
        __syncthreads();
    }
    if (t == 0) {
        state[counts + 1] += taken;
        expert_wave_end(state, xchg, counts, taken, seq);
    }
}

// A closing layer's wave, one block of 64: up to `ring` experts in its `lent` slots, the most needed first, then the lowest id, each take the layer's `own` slot that is empty or least needed, while it is needed less.
// An expert's need is its word at `need` once expert_needs has summed them; each pull's entry word names the slot the expert leaves, which goes empty (ExpertLend::need).
extern "C" __global__ void __launch_bounds__(64) llmx_expert_keep(unsigned* state, unsigned* xchg, const unsigned* lent, unsigned nlent, const unsigned* own, unsigned nown, unsigned* need, unsigned ring,
                                                                  unsigned long long seq, unsigned owner, unsigned age, unsigned counts, unsigned picks, unsigned tag, unsigned layer_words, unsigned n_expert) {
    __shared__ unsigned long long best_key[64];
    __shared__ unsigned best_slot[64];
    const unsigned t = threadIdx.x;
    const auto needed = [&](unsigned o) { return need[(o & 0xffffu) - 1]; };
    expert_needs(need, state + picks, n_expert, 64);
    unsigned taken = 0;
    for (; taken < ring; ++taken) {
        unsigned long long k = ~0ull;
        unsigned s = 0xffffffffu;
        for (unsigned v = t; v < nlent; v += 64) {
            const unsigned u = lent[v], o = state[owner + u];
            if (o >> 16 != tag || o == 0) continue;
            const unsigned long long key = (unsigned long long)~needed(o) << 32 | ((o & 0xffffu) - 1);
            if (key < k) k = key, s = u;
        }
        expert_first(best_key, best_slot, t, k, s);
        const unsigned from = best_slot[0], want = ~(unsigned)(best_key[0] >> 32), e = (unsigned)best_key[0];
        if (from == 0xffffffffu) break;
        __syncthreads();
        k = ~0ull, s = 0xffffffffu;
        for (unsigned v = t; v < nown; v += 64) {
            const unsigned u = own[v], o = state[owner + u];
            // An empty slot goes first, then another layer's expert that stayed, by age, then this layer's least needed.
            const unsigned long long key = o == 0 ? 0ull : o >> 16 != tag ? 1ull << 32 | state[age + u] : 2ull << 32 | needed(o);
            if (key < k || (key == k && u < s)) k = key, s = u;
        }
        expert_first(best_key, best_slot, t, k, s);
        const unsigned to = best_slot[0];
        if (to == 0xffffffffu || best_key[0] >= (2ull << 32 | want)) break;
        __syncthreads();
        if (t == 0) {
            const unsigned old = state[owner + to];
            if (old) *expert_map(state, old, tag, layer_words) = 0;
            state[1 + e] = to + 1;
            state[owner + to] = state[owner + from], state[owner + from] = 0;
            state[age + to] = state[age + from];
            atomic_store_relaxed_system((unsigned long long*)(xchg + 4 + 2 * taken), (unsigned long long)(kExpertInSlot | from) << 32 | ((to << 16) | e));
        }
        __threadfence_block();
        __syncthreads();
    }
    if (t == 0) expert_wave_end(state, xchg, counts, taken, seq);
}

// The three stacks' ring entries and slots of a cache step, an expert's 16-byte units in each, then the host tier's frames: a frame's units and each stack's first unit in its frame.
struct ExpertStacks {
    const uint4* ring[3];
    uint4* dst[3];
    unsigned long long stride[3];
    const uint4* frames;
    unsigned long long frame, off[3];
    const uint4* stage;
    unsigned long long staged;
};
// A pull's entry word with this bit names a frame of the host's tier, which the pull reads in place, in place of a ring entry (backends/expert_ring.hpp, kInFrame).
constexpr unsigned kExpertInFrame = 0x80000000u;
// One of these alone was copied into its slot by the copy engine before the ticket (backends/expert_ring.hpp, kLanded).
constexpr unsigned kExpertLanded = 0xffffffffu;
// The first units, as many as the half's word `staged` says, are in the staging buffer: chunks wholly there are read from it, others in the frame, or without kExpertInFrame were copied into the slot like a landed one's (kInStage).
constexpr unsigned kExpertInStage = 0x20000000u;
// A stack's first unit where llmx_expert_gather copies its frames' part in place of the pull.
constexpr unsigned long long kExpertGathered = ~0ull;
// Pull p's words of wave `seq`, read by one thread from `told`, the half's copy in device memory, where that holds the wave's, or from the host; `staged` is the half's word at `at`.
// False for a landed pull and for a ticket below `seq` or marked failed (Backend::kLandFailed), which sets the fault word; a landed pull reads the ticket in the `first` block alone.
__device__ __forceinline__ bool expert_pulled(const unsigned* xchg, unsigned* fault, const unsigned* told, bool first, unsigned p, unsigned long long seq, unsigned long long at, unsigned& word, unsigned& entry, unsigned& staged) {
    const bool near_by = told && told[3] == (unsigned)seq;
    const auto word_at = [&](unsigned long long i) { return near_by ? told[i] : atomic_load_acquire_system(xchg + i); };
    if (p >= word_at(2) || (near_by && !first && told[5 + 2 * p] == kExpertLanded)) return false;
    const unsigned long long ticket = atomic_load_acquire_system((const unsigned long long*)xchg);
    if (ticket < seq || (ticket >> gpu_shape::kExpertFailedBit)) return atomic_store_relaxed_system(fault, 1u), false;
    word = word_at(4 + 2 * p);
    entry = word_at(5 + 2 * p);
    if (entry == kExpertLanded) return false;
    staged = entry & kExpertInStage ? word_at(at) : 0u;
    return true;
}

// A wave's copies from the ring into slots once the reader has filled them: block (x, y) copies chunk x % chunks of stack y for pull x / chunks.
// `told` may hold the wave's words in device memory (docs/src/backends-expert_ring.md), and a ticket that is not the wave's copies nothing (expert_pulled).
extern "C" __global__ void llmx_expert_pull(const unsigned* xchg, unsigned* fault, ExpertStacks st, unsigned chunks, unsigned long long chunk, unsigned long long seq, const unsigned* pulls, const unsigned* told LLMX_SEEN) {
    __shared__ unsigned word_s, entry_s, go_s, staged_s;
    const unsigned p = blockIdx.x / chunks;
    // A block past the wave's pulls, which the wave left in device memory, ends without reading the exchange, which is host memory (docs/src/backends-expert_ring.md).
    if (p >= *pulls) return;
    if (threadIdx.x == 0) {
        unsigned word = 0, entry = 0, staged = 0;
        const bool ready = expert_pulled(xchg, fault, told, blockIdx.x == 0 && blockIdx.y == 0, p, seq, st.staged, word, entry, staged);
        word_s = word, entry_s = entry, staged_s = staged;
        go_s = ready && !(entry & kExpertInFrame && st.off[blockIdx.y] == kExpertGathered);
    }
    __syncthreads();
    if (!go_s) return;
    const unsigned word = word_s, entry = entry_s, y = blockIdx.y;
    const unsigned long long stride = st.stride[y], to = (unsigned long long)(word >> 16) * stride;
    const unsigned long long first = (blockIdx.x % chunks) * chunk, last = first + chunk < stride ? first + chunk : stride, in_stage = st.off[y] - st.off[0];
    const bool staged = staged_s && in_stage + last <= staged_s;
    if (!staged && (entry & (kExpertInFrame | kExpertInStage)) == kExpertInStage) return;
    const uint4* const from = staged                     ? st.stage + in_stage
                              : entry & kExpertInFrame ? st.frames + (unsigned long long)(entry & ~(kExpertInFrame | kExpertInStage)) * st.frame + st.off[y]
                              : entry & kExpertInSlot  ? st.dst[y] + (unsigned long long)(entry & ~kExpertInSlot) * stride
                                                       : st.ring[y] + (unsigned long long)entry * stride;
    for (unsigned long long i = first + threadIdx.x; i < last; i += kThreads) st.dst[y][to + i] = from[i];
}

// A stack whose part of a frame is runs of `run` bytes `pitch` apart, or one run off a 16-byte unit, the first at byte `at`.
struct ExpertRuns {
    const uint4* frames;
    uint4* dst;
    unsigned long long frame, at;
    unsigned stride, run, pitch;
};
// Copies those parts of a wave's frames into their slots: block x writes bytes x % blocks * kGatherBytes on of pull x / blocks, blocks a slot's stride over kGatherBytes.
// Each run's covering 16-byte words are read once into shared memory, where the slot's words are joined.
extern "C" __global__ void llmx_expert_gather(const unsigned* xchg, unsigned* fault, ExpertRuns g, unsigned long long seq, const unsigned* pulls, const unsigned* told LLMX_SEEN) {
    using gpu_shape::kGatherBytes;
    __shared__ uint4 held[kGatherBytes / 16 + 2 * gpu_shape::kGatherRuns + 1];
    __shared__ unsigned word_s, entry_s, go_s;
    const unsigned blocks = (g.stride + kGatherBytes - 1) / kGatherBytes, p = blockIdx.x / blocks;
    if (p >= *pulls) return;
    if (threadIdx.x == 0) {
        unsigned word = 0, entry = 0, staged = 0;
        const bool ready = expert_pulled(xchg, fault, told, blockIdx.x == 0, p, seq, 0, word, entry, staged);
        go_s = ready && (entry & kExpertInFrame);
        word_s = word, entry_s = entry;
    }
    __syncthreads();
    if (!go_s) return;
    const unsigned first = blockIdx.x % blocks * kGatherBytes, bytes = g.stride - first < kGatherBytes ? g.stride - first : kGatherBytes;
    const unsigned r0 = first / g.run, skip = first - r0 * g.run, rows = (skip + bytes + g.run - 1) / g.run;
    const uint4* const from = g.frames + (unsigned long long)(entry_s & ~kExpertInFrame) * g.frame;
    const unsigned long long at = g.at + (unsigned long long)r0 * g.pitch + skip;
    uint4* const to = g.dst + ((unsigned long long)(word_s >> 16) * g.stride + first) / 16;
    const gpu_shape::GatherBlock at_block{g.run, skip, bytes, g.pitch, at};
    const unsigned cover = ((g.run < bytes ? g.run : bytes) + 30) / 16;
    for (unsigned j = threadIdx.x; j < rows * cover; j += kThreads) {
        const unsigned r = j / cover, c = j - r * cover;
        if (c < at_block.held(r)) held[at_block.first(r) + c] = from[(at_block.source(r) >> 4) + c];
    }
    __syncthreads();
    const unsigned* const w = (const unsigned*)held;
    // The `need` bytes of run r from byte `in` on, the word's others undefined.
    const auto four = [&](unsigned r, unsigned in, unsigned need) {
        const unsigned a = at_block.lies(r, in);
        return byte_align(w[at_block.reach(a, need)], w[a / 4], a & 3);
    };
    for (unsigned i = threadIdx.x; i < bytes / 16; i += kThreads) {
        unsigned out[4], r = (i * 16 + skip) / g.run;
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned b = i * 16 + k * 4;
            if (b >= at_block.ends(r)) ++r;
            const unsigned left = at_block.ends(r) - b;
            unsigned v = four(r, b - at_block.begins(r), left < 4 ? left : 4);
            if (left < 4) v = (v & ((1u << 8 * left) - 1)) | four(r + 1, 0, 4 - left) << 8 * left;
            out[k] = v;
        }
        to[i] = make_uint4(out[0], out[1], out[2], out[3]);
    }
}

// A step's lookup in place of its waves, one block: each entry's slot, or none, for the products, and the step's output copied aside for a step that is given back.
// One store gives the host the step's number above the count of entries without a slot; a step with none moves the clock, ages, hits and picks as the cache's step does (llmx_expert_mark).
extern "C" __global__ void llmx_expert_look(const unsigned* ids, unsigned* out, unsigned* state, unsigned long long* hand, const float* y, float* save, unsigned entries, unsigned n_expert, unsigned width,
                                            unsigned seq, unsigned age, unsigned counts, unsigned picks, ExpertAdds a LLMX_SEEN) {
    __shared__ unsigned miss_s, clock_s;
    const unsigned t = threadIdx.x;
    if (t == 0) miss_s = 0;
    __syncthreads();
    unsigned miss = 0;
    for (unsigned j = t; j < entries; j += kThreads) {
        const unsigned e = ids[j], s = e < n_expert ? state[1 + e] : 0u;
        out[j] = s ? s - 1 : kNoExpert;
        miss += e < n_expert && !s ? 1u : 0u;
    }
    for (unsigned i = t; i < width; i += kThreads) save[i] = y[i];
    if (miss) atomicAdd(&miss_s, miss);
    __syncthreads();
    if (t == 0) *hand = (unsigned long long)seq << 32 | miss_s;
    if (miss_s) return;
    if (t == 0) clock_s = state[0] = state[0] + 1;
    for (unsigned j = t; j < entries; j += kThreads)
        if (out[j] != kNoExpert) {
            const unsigned w = a.rows ? expert_word(a, j) : a.word;
            atomicAdd(state + picks + expert_turn(w, n_expert, ids[j]), expert_add(w));
        }
    __syncthreads();
    // Each entry stores its request's picks of its expert for the host, and the first of an expert to take the clock counts the hit.
    unsigned hits = 0;
    for (unsigned j = t; j < entries; j += kThreads)
        if (out[j] != kNoExpert) {
            const unsigned at = expert_turn(a.rows ? expert_word(a, j) : a.word, n_expert, ids[j]);
            if (a.table) atomic_store_relaxed_system(a.table + at, state[picks + at]);
            hits += atomicExch(state + age + out[j], clock_s) != clock_s;
        }
    if (hits) atomicAdd(state + counts, hits);
}
// The picks of one row of a second run (backend.hpp, MoeStep::again), one block: each entry's slot for the products, or none with weight 0, the other weights raised to the sum of all.
// The picks go to the host as a record at distance 0 (ExpertRecord), its stamp cleared before the words and stored after them; the cache's state is only read.
extern "C" __global__ void llmx_expert_seated(const unsigned* ids, unsigned* out, const unsigned* state, float* weights, unsigned long long* line, unsigned long long pass, unsigned k, unsigned n_expert, unsigned target) {
    if (threadIdx.x) return;
    atomic_store_relaxed_system(line + gpu_shape::kGuessStamp, 0ull);
    unsigned long long id[2] = {~0ull, ~0ull};
    float all = 0.0f, in = 0.0f;
    for (unsigned j = 0; j < k; ++j) {
        const unsigned e = ids[j], s = e < n_expert ? state[1 + e] : 0u;
        out[j] = s ? s - 1 : kNoExpert;
        all += weights[j];
        if (s) in += weights[j];
        id[j / 4] = (id[j / 4] & ~(0xffffull << j % 4 * 16)) | (unsigned long long)(e & 0xffff) << j % 4 * 16;
    }
    const float by = in > 0.0f ? all / in : 0.0f;
    for (unsigned j = 0; j < k; ++j) weights[j] = out[j] != kNoExpert ? weights[j] * by : 0.0f;
    __threadfence_system();
    const unsigned long long word[gpu_shape::kGuessHead] = {0, 0, id[0], id[1], 0, 0, k | 1ull << 8 | (unsigned long long)target << 32, 0};
    for (unsigned i = 1; i < gpu_shape::kGuessHead; ++i) atomic_store_relaxed_system(line + i, word[i]);
    __threadfence_system();
    atomic_store_relaxed_system(line + gpu_shape::kGuessStamp, pass);
}
// A round's entries, one block: an entry whose expert the step still needs and is in a slot reads that slot, every other entry none; then those experts are done.
// The last round stores the count of picked experts still outside a slot at `unplaced`, a fault to the host, and with a `view` ages its experts' slots by what the step added to their picks.
extern "C" __global__ void llmx_expert_round(const unsigned* ids, unsigned* out, unsigned* state, unsigned* unplaced, unsigned n_expert, unsigned entries, unsigned flags, unsigned last, unsigned view, unsigned list,
                                             unsigned owner, unsigned age) {
    __shared__ unsigned left_s;
    const unsigned t = threadIdx.x;
    if (t == 0) left_s = 0;
    for (unsigned j = t; j < entries; j += kThreads) {
        const unsigned e = ids[j];
        out[j] = e < n_expert && (state[flags + e] & kExpertDone) == 0 && state[1 + e] ? state[1 + e] - 1 : kNoExpert;
    }
    __syncthreads();
    unsigned left = 0;
    for (unsigned e = t; e < n_expert; e += kThreads)
        if ((state[flags + e] & (kExpertPicked | kExpertDone)) == kExpertPicked) {
            if (state[1 + e]) state[flags + e] |= kExpertDone;
            else ++left;
        }
    if (last && left) atomicAdd(&left_s, left);
    __syncthreads();
    if (t == 0 && left_s) atomic_store_relaxed_system(unplaced, left_s);
    if (!view) return;
    const unsigned clock = state[0];
    // What the step's picks and an end net's answer add to view slot v's expert, 0 for one neither named, a free slot or another layer's expert (ExpertLend::stays), which this layer's map does not have there.
    const auto added = [&](unsigned v) {
        const unsigned u = state[list + v], o = state[owner + u];
        return o && state[o & 0xffffu] == u + 1 ? state[flags + (o & 0xffffu) - 1] >> kExpertAdds : 0u;
    };
    for (unsigned v = t; v < view; v += kThreads) {
        const unsigned a = added(v);
        if (!a) continue;
        unsigned rank = 0;
        for (unsigned i = 0; i < view; ++i) {
            const unsigned b = added(i);
            rank += b && (b < a || (b == a && i < v));
        }
        state[age + state[list + v]] = clock + rank;
    }
    __syncthreads();
    if (t == 0) state[0] = clock + view;
}

// A lend, one block over pool words from the first layer's state (backend.hpp ExpertLend::words): each slot goes empty, its owner's map entry cleared where it names the slot, and each list takes its layer's place.
// The slots' owners are distinct layers' experts and the lists other words, so no thread's write meets another's.
extern "C" __global__ void llmx_expert_lend(unsigned* pool, unsigned* lend, unsigned n_expert, unsigned layer_words, unsigned owner, unsigned need, unsigned age, unsigned picks, unsigned tag) {
    const unsigned t = threadIdx.x, n = lend[0];
    if (need) expert_needs(lend + need, pool + picks, n_expert, kThreads);
    for (unsigned i = t; i < n; i += kThreads) {
        const unsigned u = lend[1 + i], o = pool[owner + u];
        // At `need` lie a close's words of need (ExpertLend::stays): the slots keep the experts of layer `tag`, whose ages become their ranks by need, the least needed 0, below any age a step gives.
        if (need) {
            const auto needed = [&](unsigned v) { return lend[need + (v & 0xffffu) - 1]; };
            if (o == 0 || o >> 16 != tag) continue;
            const unsigned a = needed(o);
            unsigned rank = 0;
            for (unsigned j = 0; j < n; ++j) {
                const unsigned v = pool[owner + lend[1 + j]];
                if (v == 0 || v >> 16 != tag) continue;
                const unsigned b = needed(v);
                rank += b < a || (b == a && j < i);
            }
            pool[age + u] = rank;
            continue;
        }
        if (o != 0) {
            unsigned* map = pool + (o >> 16) * layer_words + 1 + (o & 0xffffu) - 1;
            if (*map == u + 1) *map = 0;
        }
        pool[owner + u] = 0;
    }
    // The closing layer's clock passes every rank, so the ages of its next steps do.
    if (need && t == 0 && pool[tag * layer_words] < n) pool[tag * layer_words] = n;
    unsigned at = 1 + n;
    const unsigned lists = lend[at++];
    for (unsigned l = 0; l < lists; ++l) {
        const unsigned tag = lend[at], len = lend[at + 1];
        for (unsigned i = t; i < len; i += kThreads) pool[tag * layer_words + 1 + n_expert + i] = lend[at + 2 + i];
        at += 2 + len;
    }
}
