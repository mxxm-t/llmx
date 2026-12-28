# `src/format/gguf.hpp` - GGUF v3 reader/writer

From-scratch implementation of GGUF v3, in namespace `gguf`, over the storage
layouts described by `quant/types.hpp`. Reading metadata and validating byte
spans do not require an implemented decoder. Model execution and raw conversion
check their own type support; unknown and retired storage IDs are refused.

- Constants: `MAGIC` (`'GGUF'`), `VERSION=3`, `ALIGNMENT=32`. The type ids a
  tensor's `type` holds and their block sizes are the quant layer's
  (`quant/types.hpp`, [quant-types](quant-types.md)).
- `MetaValue`: typed metadata value (all GGUF value types incl. arrays).
- `value_alignment(type)`: the offset alignment a tensor's values are read at, a float's or a narrower one-value type's own size; the directory reader and `infer::gguf_weights` check offsets by it.
- `TensorInfo`: name, dims (`ne[0]` fastest), type, offset; `n_elements()` and
  `data_size()` use checked arithmetic. `data_size()` sizes the tensor's rows
  of `ne[0]` values through `quant::row_bytes`, so a known storage layout
  is read with no change here. An unknown or retired type is refused with
  its ID and tensor name. Quantized rows
  must contain a whole number of blocks, even when the total element count
  would be divisible; a tensor with a zero dimension holds no bytes, however
  wide its rows. The type and the row are checked before the element count,
  so a tensor refused for either is refused for it even when its dimensions
  also overflow.
  The reader drops trailing axes of one past the second, which ggml gives no meaning and some files on the Hub write for every tensor.
- `GGUFModel`: metadata KVs, tensor infos, and all tensor data addressed by
  per-tensor `offsets`: an in-memory model's in one `blob`, a file's data
  section in that file, one `Segment {path, file, start, base, size, first}` per
  shard placed after the one before in offset order, so a sharded model's
  tensors are addressed as one payload. A tensor's segment is found by its
  index (`first` is the segment's first tensor, and a file's tensors follow
  one another), not by its offset, since a zero-sized tensor at the end of
  one file has the offset the next file starts at. A segment's `file` is null until
  `map_payload` maps it read-only (see [mapped_file](format-mapped_file.md)),
  so a sharded model larger than host memory loads without a copy.
  `payload_size()` is the extent the offsets address; `tensor_data(i)` / `tensor_bytes(i)`
  address a tensor in whichever holds it, `tensor_data(i)` is null while its
  file is not mapped, and a mapped model's bytes are read-only.
  `span(i)` is where tensor i's bytes lie in its file, a `format::FileSpan`,
  mapped or not, and after `release_payload()` too, so an encoder opened beside a
  loaded model still reads the text model's rows it needs; it throws for a model
  built in memory, which has no file. `release_payload()` drops the mappings or
  frees the blob once a model on device backends alone has copied every
  weight into device memory, which the loader tells from the backends that
  took each weight ([load](inference-load.md)), so the host does not
  hold the weights twice. `drop_pages(i)` lets one mapped tensor's pages leave the
  host's working set. On Windows a mapped model keeps its file handles open,
  preventing another writer from rewriting or removing the files while loaded.
  POSIX closes each descriptor after mapping; the files must still remain unchanged.
  `composites` holds the tensors made at load from parts of the payload (`Composite {kind, group, zero_offset, parts, order, columns}`, [hf_quant](format-hf_quant.md); `order` and `columns` are an architecture's transform's, [hf_config](model-arch-hf_config.md)), keyed by index: such a tensor keeps the index and offset of its first part so the table stays in file order, has no bytes of its own (`tensor_data` is null, `span` throws, `drop_pages` does nothing), and each part is a `TensorInfo` and its offset, whose file `part_span(offset, bytes)` finds by offset and whose bytes `part_data(offset, bytes)` gives where its file is mapped, null otherwise; `drop_part(offset, bytes)` drops a mapped part's pages from the working set as `drop_pages` does a tensor's.
  `erase_tensors(drop)` removes tensors from the table and the composites' keys with them; a file left with no tensor and no composite's part stops being a segment, and dropping a composite is a logic error.
- `find(key)`: the metadata value under `key`, or null. Every reader of
  metadata looks keys up through it. `read_gguf` refuses a file that repeats
  a key, so the first match is the only one.
- `add_tensor_data` keeps `alignof(float)` between in-memory tensors, so a
  34-byte quantized tensor does not misalign a following F32 tensor.
  A file's tensors are addressed in place, padding included, and `read_gguf`
  refuses a tensor offset that is not float-aligned; each shard's data
  starts at a float-aligned offset.
- `insert_after(i, t, offset)`: tensor `t` at `offset` placed right after tensor `i` in `i`'s file, the segments and composites after it moved by one, as `hf_config` places the second of two tensors a stored one is read as.
- `append(m, other)`: the tensors of `other`, a file `read_gguf` read, joined to `m`'s as files after its own, each tensor in its file as before, so the two load as one payload; `other`'s metadata is not taken, and a name both hold is refused with nothing changed. The loader joins a drafter's MTP blocks so (`infer::spec::join_blocks`).
- `permute(src, out, width, rows, size, order, columns)`: the one owner of a composite's order, `rows` rows of `width` elements of `size` bytes, output row n (or column n with `columns`) from the source's row or column `order[n]`, a whole row or a run of consecutive columns per memcpy; `hf::transform`'s `reorder` calls it with the element size of the tensor's type (4, 2, or 1 for F8_E4M3) and `hf_quant::repack` with 4 for an FP8 grid that follows its weight ([hf_config](model-arch-hf_config.md)).
- `block_of(name)`: the block a tensor named as GGUF names a block's tensors (`blk.N.`) belongs to, or nothing for a tensor of no block.
- `read_gguf(path)` / `write_gguf(m, path, data = {})` with the on-disk layout:
  header, metadata KVs, contiguous tensor infos, then an aligned data section
  with each tensor payload aligned to `general.alignment` (default `ALIGNMENT`).
  The reader and writer require a uint32 alignment that is positive and
  a multiple of eight; non-power-of-two values such as 24 are supported.
  Tensor infos have no individual padding. Before it opens the output,
  `write_gguf` refuses a model whose files are not mapped, so a refusal
  leaves the file at `path` as it was. With `data`, tensor i's bytes are
  `data(i)`, so a tool writes a subset of a mapped file's tensors
  (`llmx-drafter-pack`).
  Writing uses `format::OutputFile` ([output_file](format-output_file.md)): checked writes and close precede replacement, so a preparation failure preserves the destination.
  The model's `files`, the paths of every file it was made from, are the output's sources, which it refuses to replace; `read_gguf` fills them with every shard, one of metadata alone included, and `append` adds the other model's.
  - `read_gguf` reads the headers alone: it parses and checks them and lays
    out the segments, and maps nothing, so `info`, `tokenize` and
    `detokenize`, which need the metadata alone, neither read the payload
    nor hold the files. It refuses a tensor name that repeats, in one file
    or across shards.
  - `map_payload(m)` maps every segment not yet mapped. It refuses a file
    whose size changed since its header was read, since the extents
    `read_gguf` checked no longer describe it. The shards mapped before the
    refused one stay mapped until the model is dropped.
  - `file_size(m, path)` gives the size `read_gguf` found a file to have,
    from its start to the end of its payload, and `check_size(m, path, size)`
    refuses a size that is no longer that one; `map_payload` and the
    loader's readers check a file through it.
  - `warm(m, tensors, progress = {})` warms the given tensors in their given
    order, touching bytes at page-sized intervals (`core::page_size`) within
    steps of up to 8 MiB. The stride starts at the tensor, so an unaligned
    tensor can leave its final page untouched; warming does not guarantee
    that every page is resident when a later reader reaches it.
    Their files must be mapped; a tensor that is not is refused before any
    progress. `bytes_of(m, tensors)` is their bytes, padding excluded. Whether to warm at all is the loader's rule
    ([load](inference-load.md)).

This is the format the CLI reads; the model takes its weights as `ModelWeights`, which `gguf_weights` in `src/model/arch/registry.hpp` builds from a file. Metadata reads
and seeks throw on stream failure; mapped payloads follow the lifetime contract below. Read/write paths are UTF-8 and converted through
`std::filesystem::u8path` so Unicode cache paths also work on Windows.
The internal `Reader` obtains the extent from the
opened stream and bounds strings, arrays and field reads before allocation.
Only version 3 and at most four tensor dimensions are accepted. Nested arrays
are supported up to `MAX_ARRAY_DEPTH` (256 containers); an empty array still
needs a valid element type. Rank-zero F32 and zero-sized tensors are accepted
as file objects; model execution imposes separate shape requirements.

While reading the headers, before anything is mapped or any progress
reported, the reader checks all tensor byte counts and on-disk ranges
against each file's size, including zero-sized tensor offsets. Unordered or
overlapping ranges are accepted if each lies within the data section. Offsets
across shards use checked arithmetic, and `map_payload` checks that each
file still has the size its ranges were checked against. Overlap can amplify memory
use, and this is not a resource quota or complete metadata/model-schema validator.
String encoding, tensor-name semantics beyond uniqueness and general writer
hardening remain separate.

`warm`'s optional `format::LoadProgress` callback starts at `(0, total)`,
`total` being the given tensors' bytes, advances after each step of up to
8 MiB and ends at `(total, total)`. Tensors holding no bytes report `(0, 0)`
once. Completion describes pages read in, not GPU upload or model readiness;
it does not guarantee that every page remains resident. Callback exceptions
propagate. Percentages and console output belong to the caller; no extra
tensor copy is introduced.

Sharded files require the complete typed `split.no` (uint16), `split.count`
(uint16) and `split.tensors.count` (int32) metadata trio. Open the canonical first
`-00001-of-0000N.gguf` file; the reader discovers sibling names and reads each
header through a validated stream, closing it once read. Model/tokenizer metadata is authoritative in the first
shard, which may contain no tensors. Later shards may omit it; repeated keys
must match exactly by type and value, except each file owns its own alignment.
A `split.count` of 0 with `split.no` 0 is one whole file, as the reference's `gguf-split --merge` writes it: it keeps the first shard's keys and sets the count to 0.
It reads as a count of 1: any file name is taken, no other shard is looked for, and `split.tensors.count` must still equal the file's tensors.
Duplicate keys/tensors and mismatched indices/counts/totals fail before progress
or payload allocation. Reading holds one file open at a time; once mapped, a
set holds no descriptor on POSIX and two handles per shard on Windows.

All shards share one offset space and one aggregate progress total; each is
mapped in place, with no copy, and a shard holding metadata alone has no
segment and may end at its header, before the padding to a data section. Each file's extent is checked when its header is read and its size
again when it is mapped, so a shard truncated before loading, or between
reading and mapping, is refused before any progress. A mapped model
requires its files to stay unchanged while it is loaded: a file truncated
or rewritten under a live mapping is not detected, and reading the lost
pages can end the process (SIGBUS on Linux); Windows refuses such writes. The assembled model removes split
bookkeeping so writing it as one GGUF remains valid. Native fixtures exercise
structure, payload bytes and error paths; `tests/shards.py` compares sharded
synthetic model logits and NLL against the committed HF references.
