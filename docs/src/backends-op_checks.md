# `src/backends/op_checks.hpp` - what an op asks of its call

The checks that follow from an op's contract (`backends/backend.hpp`), one function an op in `backend::op_checks`, called first by the CPU backend, the GPU core and the Vulkan backend before they record or compute anything.
It depends on `backend.hpp` alone, so a check reads slices, sizes and runs and no backend's types.

- `held(refusals, op, operands)`: every operand (`Held`, a slice and its floats) has storage and lies inside its allocation, refused as "operand without storage" and by `span` or, where the backend names the op, "<op> operand outside its allocation".
- `op_checks::<op>(refusals, ...)`: sizes and constants, then the call's runs where the op takes them as a contract (`check_runs`), the operands' allocations and last which operands may overlap. It returns the floats the op writes, or the rows of an argmax, and 0 where the call has nothing to do.
- `Refusals` holds a backend's words where the backends' differ: its prefix ("backend: " on the CPU, `Api::prefix` in the GPU core, "vulkan: "), the prefix of the row copy's sizes and the caps ("backend: " on Vulkan too), whether an operand past its allocation names its op, and the argmax and row mix texts the CPU words its own way. They are joined only when a call is refused.
- The ops here are the row copy, the softcap and the clamped squared ReLU, the three argmax ops, the row mix, the gated norm, the sigmoid and tanh gates, the scaled SiLU, the stream mix and injection, the signed square-root gate, the unit rows, the tap weighted rows, the mHC coefficients, collapse and expansion, the gathered rows, the layer norm, the two model format ops, the top-k rows and candidate blocks (whose operands `selection` checks), the compressor pooling, the code messages, the grouped row dots and the chain pick.
- Checked by each backend itself: the ops that read a weight by its type (`embed`, `embed_ids`, the matmuls), a view of a cache or a recurrent state (attention, whether a sparse attention's views fit their storage, the indexer's scores, the pooled rows, the causal convolution, the gated delta rule), and the expert ops. Their checks read the backend's own storage or its table of kernels.

- `tail_conv` answers whether a convolution is the tail subset the device kernels take, and refuses one without its residual, weights or sizes; the GPU core and Vulkan ask it, while the CPU runs every form.
- `sparse_attention_sink` returns the floats of each operand (`SparseFloats`) after the call's sizes, entries, tail and gate form; its limit of 1024 named rows a row is the device kernels', which the CPU lifts. `sparse_sink_operands` then holds those operands to their allocations and the output apart from them; Vulkan and the GPU core check their word offset and row id limits between the two.
- `sparse_attention` checks the sizes and the views, sizes first, and returns the call's rows, 0 without views; the backend says whether its kernels take a head this wide.
  `sparse_block_shift` holds a block of ids to a power of two of at most 2^16 positions and a row's slots below 2^31, which the device kernels need and the CPU does not.
  `sparse_attention_operands` holds the queries, ids and output to their allocations and the output apart from both, and `sparse_attention_cache` holds it apart from the buffers of the layer read, which the CPU asks for each view, since its views may lie in several storages.

What stays in a backend is a limit of its own kernels: sizes past 32 bits, a launch's grid, a device without an op, and whether a buffer is its own.
`tests/op_refusals.hpp` sends the same bad calls to every backend, whose words each test spells.
