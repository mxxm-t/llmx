# Adding a quantization format

Open an issue first, naming the format and a released file that uses it; a format with no file people run is not added.
A type is not support until every tensor type of a released file is covered, because real files mix types ([ROADMAP](ROADMAP.md), section 1).

Every type multiplies the per-backend kernel work ([ROADMAP](ROADMAP.md), 4b), and the maintainers decide the gates at the pull request.

## Files a type touches

Names are as of today; [quant-types](src/quant-types.md) and the other `docs/src/quant-*.md` pages describe each file.

1. **Storage metadata:** type id, values per block and bytes per block in `src/quant/types.hpp`.
   The GGUF reader sizes tensors from this table alone.
2. **CPU decoder and dot:** a block decoder registered in `quant::Registry` (`src/quant/quant.hpp`; shared families live in `k_quants.hpp`, `low_bits.hpp`, `tq.hpp` and the other `src/quant/` files) and a fused row dot where decode speed needs it.
3. **Independent decoder for the tests:** the format written again from its description in `tests/spec_decode.py`, not from llmx's decoder, and raw blocks that reach every scale, minimum, high bit and code in `tests/raw_blocks.py`.
4. **Vulkan:** the type in the weight loaders and matmul shaders under `src/backends/vulkan/shaders/` (`qdecode.glsl`, the `matmul_row` and `matmul_tile` families, `embed.comp`) and in `vulkan_kernels.hpp` and `vulkan_matmul.hpp`.
5. **ROCm and CUDA:** `src/backends/gpu/kernels/quant.h` and the kernels beside it, then `backend_core.hpp`.
6. **Writer:** only if `llmx quantize` should write the type; most types are read-only.
7. **Docs:** the README support table, a line in [STATUS](STATUS.md) and [CHANGELOG](../CHANGELOG.md), and the `docs/src` pages of any new file.

## Tests

[TESTS](TESTS.md) describes each one.

- `tests/roundtrip.py` (the round-trip component): `dequantize` of raw blocks must equal the spec decoder bit for bit, the sign of zero included.
- `tests/spec_decode.py` and `tests/raw_blocks.py`: the independent decoders above.
- The backend checks in `tests/backend_vulkan.cpp` (and `backend_rocm.cpp`, `backend_cuda.cpp`): the device kernel against the CPU backend, on the types the backend lists.
- The Hugging Face check on a small released file of that type ([CONTRIBUTING](../CONTRIBUTING.md), Hugging Face reference; [PRECISION](PRECISION.md) for the bounds).

## Order

CPU first, with the decoder tests; then Vulkan, held to the CPU twin; then ROCm and CUDA.
You can do the CPU and Vulkan steps without a GPU only as far as the build and the CPU tests go; say in the pull request what you could not run, and the maintainers run the device and speed gates.
