# `src/format/raw_convert.hpp` - raw F32 tensors to and from GGUF

A model as raw F32 tensors is two files: `model.json` names the model and each
tensor with its shape, and `model.bin` holds their floats in that order. This
is what `llmx quantize` reads and `llmx dequantize` writes. Namespace `format`.
Neither writes over a file it reads ([output_file](format-output_file.md)).
It sits in the format layer because it reads and writes files; the blocks
themselves are the quant layer's, reached through `quant::Registry`.

- `raw_tensors(root, type)`: the tensors `model.json` describes, each to be
  written as `type`; a missing array, name or shape, a rank outside 1 to 4, or
  a dimension that is not an integer from 1 to 2^53-1 throws.
- `quant_type_of(name)`: the type id (`quant/types.hpp`) of `q8_0` or `q4_0`, the only types quantize writes, and none for any other name.
- `file_type_of(type)`: GGUF's `general.file_type` for a model whose matrices
  are all Q8_0 (7) or Q4_0 (2).
- `quantize_raw(json, bin, out, type) -> tensor count`: the model as a GGUF file with every tensor quantized to `type` through the registry (`quant/quant.hpp`), written by `gguf::write_gguf`.
  The size of `model.bin` must match the shapes, and storage past what a vector or a stream can hold is refused before any allocation.
- `dequantize_to_raw(in, json, bin)`: a GGUF file's tensors as raw F32, F32
  tensors copied and half or quantized ones decoded through the registry, from the
  file's payload mapped in place (`gguf::map_payload`). Associated NVFP4 scalar or per-expert F32 scales are applied before writing effective F32 values; companion tensors remain present in the raw inventory. Association uses [weight_scales](format-weight_scales.md), without treating activation `.input_scale` as weight decoding.
  Every tensor's decoder support is checked before mapping the payload or
  allocating decoded buffers; a known layout without a decoder is refused
  by tensor name, with existing destinations preserved.
  Empty tensors keep their names and shapes but contribute no payload; their
  null decoded storage is never passed to a decoder or byte copy.

Both writers use checked staging and publication ([output_file](format-output_file.md)). Raw output paths must name different files. Both outputs finish before either is published; JSON is renamed first. A later binary publication failure names that path and may leave the complete JSON replacement published.

Every path is UTF-8 and every file is opened through `std::filesystem::u8path`, so a path outside the Windows code page opens too.

`tests/roundtrip.py` quantizes and decodes both types, under an ASCII and a non-ASCII directory with the same bytes, and checks refusals. It also checks empty F32 and Q8_0 tensors alone and before, between and after populated tensors, preserving metadata and exact decoded bytes.

Independent Python companion-reference and conversion checks cover scalar, per-expert and sharded weight scales. They verify effective F32 output separately from the runtime model path.
