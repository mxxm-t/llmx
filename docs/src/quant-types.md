# `src/quant/types.hpp` - storage metadata and row sizes

GGUF storage metadata in namespace `quant`, independent of which types a
backend can execute. This is the lowest header of the quant layer.
Which ROCm or CUDA kernel reads a type is the kernel plan's and the type tables' concern ([the GPU backend's page](backends-gpu.md), Kernel selection).

- Type ids, the numbers GGUF files and the backends' kernels name the types
  by: `GGML_TYPE_F32=0`, `F16=1`, `GGML_TYPE_Q4_0=2`, `Q4_1=3`, `Q5_0=6`, `Q5_1=7`, `Q8_0=8`, `Q8_1=9` (auxiliary metadata), `Q2_K=10`, `Q3_K=11`, `Q4_K=12`,
  `Q5_K=13`, `Q6_K=14`, `Q8_K=15` (auxiliary metadata), `IQ2_XXS=16`, `IQ2_XS=17`, `IQ3_XXS=18`, `IQ1_S=19`, `IQ4_NL=20`, `IQ3_S=21`, `IQ2_S=22`, `IQ4_XS=23`, `IQ1_M=29`, `BF16=30`, `I8=24`, `I32=26` and `I64=27` (integers a quantized checkpoint's companions hold, which `format/hf_quant.hpp` consumes), `TQ1_0=34`, `TQ2_0=35`, `MXFP4=39`, `NVFP4=40`, `Q1_0=41`, `Q2_0=42`, `F8_E4M3=43`.
- The block constants of each implemented quantized type, values per block and bytes per block
  (`*_BLOCK`, `*_TYPESIZE`): 32/18 (Q4_0), 32/20 (Q4_1), 32/22 (Q5_0), 32/24 (Q5_1), 32/34 (Q8_0),
  256/84 (Q2_K), 256/110 (Q3_K), 256/144 (Q4_K), 256/176 (Q5_K), 256/210 (Q6_K), 256/66 (IQ2_XXS), 256/74 (IQ2_XS), 256/98 (IQ3_XXS), 256/50 (IQ1_S), 32/18 (IQ4_NL), 256/110 (IQ3_S), 256/82 (IQ2_S), 256/136 (IQ4_XS), 256/56 (IQ1_M), 256/54 (TQ1_0), 256/66 (TQ2_0), 32/17 (MXFP4), 64/36 (NVFP4), 128/18 (Q1_0), 64/18 (Q2_0), 1/1 (F8_E4M3, OCP E4M3 codes with no scale of their own; `F8_E4M3_SCALE_INPUTS`, 128, is the inputs each scale of a weight's grid covers, [weight_scales](format-weight_scales.md)).
- `StorageType` holds a name, values per block and bytes per block.
  `storage_type(id)` returns that metadata for 36 active GGML layouts through
  ID 43, including F16, BF16, the K-quants, IQ and ternary formats, integer
  types, F64, NVFP4, Q1_0, Q2_0 and F8_E4M3. It returns null for an unknown ID or a
  removed layout: 4, 5, 31-33 and 36-38. A name and byte layout do not imply
  a decoder or backend support.
  Q8_1 and Q8_K are auxiliary layouts with no decoder; IQ3_S has a read-only decoder and CPU/Vulkan inference support. The [README support
  matrix](../../README.md#quantization-types) lists current model-weight
  inference and writer support.
  BF16 is the one-value, two-byte storage layout (`BF16_BLOCK`, `BF16_TYPESIZE`).
  `IQ4_NL_VALUES` is the signed nonuniform table both IQ4 formats' indices name, held here so the CPU decoders and the ROCm kernels read one copy.
  F16 and BF16 have read-only decoders in `quant::Registry`; Vulkan uses compile-time weight loaders for embeddings and matrix products.
- `row_bytes(type, nin, rows = 1)` sizes rows from this metadata. It refuses
  an unknown or removed type, then a width that ends inside a block, then
  a byte count that would overflow. Zero rows take zero bytes, but still
  require a known type and whole-block width.
- A `static_assert` that `size_t` holds 64 bits: `row_bytes` sizes a file's
  64-bit dimensions in `size_t`, so a narrower one would cut them short
  before its overflow check, and llmx does not build there.

`quant::Registry` (`quant/quant.hpp`) contains only implemented types and
takes their metadata from this table. The format layer sizes a file's
tensors through `row_bytes` (`gguf::TensorInfo::data_size`), so it can open
metadata for a known layout without an inference kernel. Inference and
raw conversion still check their own support. File extents and backend
rows use the same sizes.

The Vulkan kernels carry their own declared IDs and block sizes in `q.glsl`
([backends-vulkan](backends-vulkan.md)); `gguf-validation` reads those
declarations and checks them against this table without changing shader
expressions. Its independent binary fixtures cover every active layout,
payload bounds, partial rows, removed IDs and overflow. `backend-errors`
holds registry metadata to the table and ensures metadata-only types do not
become executable.

A new executable type adds its decoder to the registry and kernels to the
backends that run it. `tests/roundtrip.py` holds block decoding to an independent
format decoder; `half-weights` holds finite F16/BF16 decoding to a mathematical
oracle and CPU products to exactly widened F32 weights. `backend-vulkan` holds device kernels to the CPU's. A
previously unknown layout also needs storage metadata here; a known layout
does not need another sizing or format implementation.

TQ1_0 and TQ2_0 have read-only CPU decoders in `tq.hpp` ([TQ block layouts](quant-tq.md)). The paired native `tq-format` check holds packed-byte mappings, scale bits and generic CPU products to an independent field oracle. Read-only CPU/Vulkan support is qualified, with applicable model/performance evidence and the approved scoped Vulkan chat baseline exception recorded in [STATUS](../STATUS.md).

IQ2_S has read-only CPU/Vulkan inference support. Its exact qualification scope
and evidence are recorded in [STATUS](../STATUS.md); it has no quantize writer.

IQ2_XXS and IQ2_XS have published read-only CPU/Vulkan inference support, with separate storage metadata and packed shader layouts. The [README support matrix](../../README.md#quantization-types) and [STATUS](../STATUS.md) record supported model-weight execution and completed qualification.

IQ1_S and IQ1_M have read-only CPU decoders in the registry ([family owner](quant-iq1.md)). Read-only CPU/Vulkan qualification is complete; [STATUS](../STATUS.md) records format/operator, HF, raw/chat 16K, split, integration, timing and hosted evidence.

IQ3_XXS has published read-only CPU/Vulkan inference support. Its storage metadata is unchanged; completed qualification and remaining follow-ups are recorded in [STATUS](../STATUS.md).

NVFP4 has read-only CPU decoding and Vulkan embedding/row/tile execution in this tree. The [NVFP4 owner](quant-nvfp4.md) describes its layout and scale handling; [STATUS](../STATUS.md) records the tested model scope and landing state. Storage metadata alone does not establish inference support.

Q1_0 and Q2_0 have read-only CPU decoders in [`low_bits.hpp`](quant-low_bits.md); Q1_0 uses 128 values in 18 bytes and Q2_0 uses 64 values in 18 bytes (type ID 42). CPU registry products use the generic row path; Vulkan uses the shared low-bit decoder with its existing embedding, row and tile owners. Q1 and Q2 qualification is complete, with evidence in [Q1](../Q1.md) and [STATUS](../STATUS.md).
