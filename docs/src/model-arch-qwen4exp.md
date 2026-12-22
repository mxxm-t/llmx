# `src/model/arch/qwen4exp.hpp` - Qwen3.8-Flash-Next config and graph pieces

The module in namespace `infer::qwen4exp` reads and validates Qwen4Exp GGUF configuration, builds a complete `Architecture` plan and runs the graph through the model runtime.
`src/model/arch/registry.hpp` registers it as `qwen4exp`, the one architecture of Qwen3.8-Flash-Next and of the Qwen4 dense and routed files ([QWEN38-FLASH](../QWEN38-FLASH.md#14-qwen4-files)), so ordinary GGUF loading and model commands select it from `general.architecture`.
The pinned text schema, its source provenance and the released file's qualification are in [QWEN38-FLASH](../QWEN38-FLASH.md).

A layer split runs it as any model.
On a tensor group the plan shards attention heads, GDN head tiles, expert hidden dimensions and vocabulary rows, and keeps hyper-connection mixing, QSA selection and PLE replicated.
On a tensor group the members sum a part's block, and each injects the summed block into its streams (`join`).
External PLE rows are read once by the group's first member and uploaded to each member.
Legal widths depend on the plan's head, vocabulary and quant-block spans.

- `Config`: over [qwen_mixers](model-arch-qwen_mixers.md)' attention and GDN geometry, decoder and optional MTP counts, MoE dimensions, normalized layer kinds, QSA compression and indexer geometry, hyper-connection dimensions and optional PLE hash metadata.
  PLE integer arrays stay `uint64_t`, read by `metadata::uint64s` at their exact lengths, since the GGUF writer emits `ARRAY<UINT64>` and `metadata::counts` would narrow the multipliers.
- `read_config(file, prefix)`: reads the `block_count`, text widths, expert keys, attention head and RoPE keys, SSM keys, hyper-connection keys, per-layer recurrent flags and compression ratios, QSA indexer keys, and the optional PLE keys under the registry prefix.
  A missing recurrent array uses `full_attention_interval` (default 4), and its full-attention entries normalize to `qwen_sparse_attention`.
  A present array covers all blocks, including a non-recurrent MTP block, or the target layers alone, as a file joined to a DFly2 drafter keeps it while `block_count` counts the stages too.
  Compression ratios are zero for linear attention and one common value above one for QSA, and the budget must divide by that value.
- `read_gate_and_norm` gives the defaults of a file without `ssm.output_gate_activation` or `expert_weights_norm`: SiLU for a dense file and the sigmoid for a routed one, and normalised expert weights; for a dense file or a routed one with `tokenizer.ggml.pre` `qwen4` `Config::gate_default` names the gate and why, and `open` prints it on stderr.
  `feed_forward_length` present selects the dense SwiGLU block (`ffn_gate`, `ffn_up`, `ffn_down`, with expert metadata refused), absent selects the experts, so the metadata and not the registry name picks the kind.
  `ssm.output_gate_activation` is `silu` or `sigmoid` and sets `NormGate` for the file.
- `merged_runs` reads a merged pair (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`) as two `Role` runs of one tensor, the first role's rows then the second's, for every layer and the MTP block, and refuses a merged tensor beside either half or on a block without the pair.
- PLE is absent when `ple.layers` is absent.
  A present PLE description has one zero-based decoder-layer index, targets a linear-attention layer, uses an n-gram size of at least two and a positive number of heads per order, and carries exact-width multiplier, offset and vocabulary-size arrays.
  Counts and products are checked against the integer widths the config and row indices use.
  The table row width times its head count gives the PLE embedding input width.
- `check_config(config)`: the geometry constraints, apart from metadata parsing: positive dimensions, divisible query/KV and V/K heads, an even rotary width no wider than an attention head, four MRoPE sections (as in HF only the second and third place pairs, so they need not sum to the width), valid HC dimensions, and products and cache sizes within supported integer and allocation bounds.
  PLE may only be attached to a linear layer.
- `fill_tables`: builds the F32 rotary frequency and position tables through `rope::fill` ([rope](model-rope.md)) from the policy its reader resolved (`rope::resolve`), at base frequency `1 / rope_theta^(2i/rope_dim)`, the module's own spelling, and zero-fills its third table; the `arch-qwen4exp` CTest checks cells of them against values from the pinned HF rotary module.
- `Config::ple_hash`, a `blocks::NgramHash` ([blocks](model-arch-blocks.md)), holds the PLE hash's n-gram size, heads per order, multipliers, head offsets and vocabulary sizes, and its fill id, the PLE EOS id; `blocks::ngram_rows(config.ple_hash, vocab_size, previous, current, output)` computes the token-major PLE gather rows.
- `lookup_ids(step)`: applies those rules to each entry's token snapshot and fills the runtime's ID scratch without backend work or I/O.
  The PLE layer declares its table role and head count in `lookup`.
  With an external row source, `apply_ple` gathers the runtime's packed unique rows through remapped IDs; a resident table uses the same hash and the backend's embedding path.
- `ple(config, step, weights, embeddings, out, scratch)`: `blocks::ngram_gate` over the gathered n-gram embeddings (the per-stream keys and a value projected, the keys and current streams normalized, the signed square-root gate into `scratch.gated`), then the gated rows normalized and the causal dilated convolution, SiLU and residual add.
  Its convolution tail is the layer's F32 `state_tail`; `ple_recur` replays that update from saved normalized and gated rows during a recurrent rerun.
- `mix(config, step, weights, out, scratch, inject, gates)` and `inject(config, step, block, gates)`: mix normalized streams through the learned down and up projections, keeping the normalized streams in `scratch.normed`, and for a layer's part make its per-stream inject gates from them into their own slot (`hc_inject`) beside the down product, through one `Backend::hyper_mix` call; then inject a block result into the original streams through those gates.
  The attention parts' input products (linear attention's qkv beside its gate, alpha and beta; sparse attention's q, k, v beside the indexer's q and k) are recorded unordered too, each reading the mixed rows and writing a slot of its own.
  Where every row of the pass sees at most `IndexArgs::whole()` positions, each takes all of them, so the indexer's q product and its norm are skipped; `sparse_attention` gets that limit as its `dense` argument.
  A linear-attention layer is one `Backend::delta_step` call, its products, conv, delta rule and gated norm, and then its output product.
  The architecture also wires the GDN recurrence and convolution, QSA index selection and selected-KV attention, routed and shared experts, PLE lookup and convolution, per-block HC and the final HC head.
  The routed and shared experts are one `blocks::moe_step` call ([blocks](model-arch-blocks.md)) into the block's output rows, cleared first from the model's zero row (`tables[2]`); the expert slots hold k routed rows and the shared expert's rows after them.
  On a tensor group a part writes its block as the member's partial rows (`LayerPlan::partial`, the hidden width, a quarter of the residual's) and makes the gates; the runtime sums the blocks in member order in place, and `join` injects the summed block with those gates (`hc_inject`) into the member's streams, as one device injects its whole block, so a sum moves a quarter of the bytes of the four injected streams.
  `entry_mix` names the mix a part opens with, which the runtime gives the sum before it (`Collective::sum_in_place`); it names none for a layer whose per-layer embedding comes first and none for a drafter's block without streams.
  PLE replay inputs are saved whole on each member, while GDN inputs follow its sharded head tiles.
- The recurrent output gating is `NormGate::sigmoid` for the released qwen4exp GGUF, which carries no key for it, and follows `ssm.output_gate_activation` for Qwen4 files; Qwen35's gated normalization keeps SiLU.
- `plan_drafter`, `draft_rows` and `draft`: the optional MTP block uses the target's raw HC-wide residual and the residual-sized carried rows, marks and KV layer.
  Its input projection (`draft_input`) is one product over a row for every residual stream of a pass row, which `plan_drafter` gives the fit as `PassWidths::draft_products`, `draft_in` and `draft_out`.
  Its input normalizes each hidden stream with `hnorm` and the token embedding with `enorm`, then runs a fused `[embedding; hidden]` projection or the older pair of square projections.
  Context rows write only K and V and, for QSA, raw indexer keys.
  Draft rows run both HC blocks, the routed and shared FFN, then the block's own HC head and the target output matrix.
  The next step carries the raw draft residual before that head.
  An MTP compression of 0 selects ordinary causal attention, and a value above 1 selects QSA with its own ratio; the selected-row slot covers both trunk and MTP ratios.
- Arena sizing (`slot_widths` and `widths`): `widths.dense_attention` is set only when the trunk or a joined drafter actually runs dense causal attention (dense trunk layers, an uncompressed MTP head, DFlash or DFly2), omitting the unused dense-attention scratch on QSA-only Qwen4 models with compressed MTP; non-overlapping scratch slots (`value_gate`, `recurrent`, `expert_gate`, `expert_up`, `expert_act`, `query`, `ple_keys`, `ple_values`, `ple_queries`, `ple_output`) reuse the `conv`, `hc_normed`, `hc_gates`, and `block_output` slots (and MTP reuses the dead PLE saved slots `ple_normed` and `ple_gated` rather than appending five extra slots), leaving indices `0..9` intact for `dflash::Drafter::plan`.
- A joined DFlash sidecar ([dflash](model-arch-dflash.md), `dflash.block_count` in the joined file) drafts in place of the MTP block: the file has one embedded drafter, and `plan_drafter`, `draft_rows` and `draft` go to `dflash::Drafter` before the MTP checks.
  Its roles start at `role_count`, its taps' slot is the first after `slot_widths` (`draft_slot`), carried from the first tap layer on, and its rope is tables 3 and 4, after the fixed zero table, resolved and bound through `dflash::resolve_rope` and `bind_rope`.
  A tap is the attention-side mix of the streams entering a tap layer, the PLE layer's after its lookup is added to them (`slot(mixed)`, which the layer's attention or GDN block reads and leaves, the feed-forward mix coming later in `ffn`): the mixer copies it into the layer's plane after it injects the block, only when a sidecar is joined, so a run without one is untouched.
  The sidecar's `target_layers` are those 0-based layer indices; `tests/fixture_dspine.py` holds this mix to the HF reference's captured mixed input and the PLE layer's entering streams to its captured PLE input (`tap_proof`), and adds the reference's captured PLE output to that layer's streams before it mixes them.
- A joined DFly2 sidecar (`dflash.kind` `dfly2`, docs/SPECULATIVE.md, section 12) becomes nextn stages after the target layers (`normalize_dfly2`, over `dflash::StageJoin`), read into `Config::Dfly2`; `plan_dfly2` gives each stage its own role range, which placement weighs on its paired target layer's device, and `dfly2_rows`, `dfly2_fuse`, the stage calls and `dfly2_correct` run its block.
  What does not depend on the correction's attention is [dfly2](model-arch-dfly2.md)'s.
  A tensor group refuses it at the first draft call.
- `normalize_drafter`: a `dflash` sidecar goes to `dflash::normalize_beside`; otherwise it adapts a sidecar's private and shared converter headers through the registry callback after tokenizer equality.
  It validates before it swaps headers, keeps private globals under the MTP namespace, fills a complete PLE omission and any other omitted scalar key from the target, which the pairing check would require to equal the target's anyway, and restores only the legacy zero compression prefix.
  File spans, tensor order, offsets and payload owners are unchanged.
- `hf_table()`, `hf_derive(config, kv, prefix)`: the table that reads a Qwen4 MoE Hugging Face directory (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`), as Qwen publishes the FP8 checkpoint, as the qwen4exp GGUF file ([hf_config](model-arch-hf_config.md)): the text model's keys from `text_config`, the vision tower and the MTP layer dropped, per-expert weights stacked and the PLE table's numbered shards concatenated (`joins`), and the indexer's fused `index_qk_proj` rows read as its q and k (`rest`, `split_rows`).
  `attention_bias` must be false and `hidden_act` silu; the router's training keys and `full_attention_interval`, which HF reads only where `layer_types` is absent, are accepted and change nothing.
  `hf_derive` writes the layers and their kinds, an indexed layer named `full_attention` as the release names it, the rotary keys (`hf::interleaved_rope`), the gate's activation, the experts' norm and the PLE keys; the PLE multipliers, head offsets and head sizes are computed as HF computes them (splitmix64 multipliers from the config's seed, head sizes the primes after `ngram_vocab_size_base`), and the integer copies the checkpoint stores beside the layer must equal them (`hf::constant`).
  `ple.key_proj` is [ple_embed_dim, hc_count * hidden] in HF's module, as `ple_key` is here.
  The suite's `safetensors` component holds a tiny FP8 directory in the released checkpoint's layout to its F32 twin (`tests/qwen4exp_dir.py`).

The model takes resident PLE tables and explicit file-backed row sources.
The loader builds bounded sources from declared lookup tensor spans, and `PlacementRequest::lookup_storage` selects `auto`, `device`, `file` or `host` residency.
The runtime stages requested packed rows for external sources.

Tests:
- `tests/arch_qwen4exp.cpp` (CTest `arch-qwen4exp`) exercises the reader with in-memory metadata mutations and exact PLE row vectors, including the HF reference rows.
  `--reference FILE` checks the pinned fixture with its pinned integer constants; `--gguf FILE --reference FILE` instead reads PLE metadata and vocabulary from the generated GGUF and checks the PLE hash rows.
- `tests/qwen4exp_graph.cpp` (CTest `qwen4exp-graph`) compares helper outputs with intermediates captured from the pinned HF forward pass.
- `tests/qwen4exp_mtp.cpp` (CTest `qwen4exp-mtp`) compares two draft steps with a scalar-double assembled oracle, exercises selection-sensitive auxiliary keys, checks unchanged target logits, partial rejection and edited continuations, and loads tiny blocks-only GGUF pairs through `infer::load_model`.
- `tests/qwen4exp_model.cpp`, built by CMake and not registered as a CTest, is the end-to-end fixture harness for full, sliced and cached logits, mark and retract, batching, scratch reuse, generated-token follow-up and two-CPU layer placement.
  A host-history snapshot restores the combined recurrent state, PLE token tail and QSA auxiliary KV after a distinct history overwrites the released slots, and the continuation is compared bit for bit with a fresh run.
  It also exercises `infer::load_model` across load modes and lookup-storage policies, checking progress and that tables read from the file do not count as whole-table payload.
  Its `--tensor-width 2` mode runs a group of two CPU backends, or of the two devices `--device vulkan:0,vulkan:1` names, against a one-member CPU control.
- `tests/qwen4exp_fixture.py` also holds six Qwen4 variants (`qwen4`, `qwen4moe`, `qwen4tied`, `qwen4sigmoid`, `qwen4moesigmoid`, `qwen4long`) to HF logits and greedy tokens through the CLI, the dense and routed ones also with their pairs merged, and requires merged-form logits byte-equal to the split form's; `arch-qwen4exp` checks the metadata refusals and defaults above, and `tests/qwen4exp_fixture.py` the merged-tensor refusals.
- `tests/qwen4exp_fixture.py` writes the GGUF fixture and, on POSIX, runs the public server with a kept disk cache: it writes a whole history, restarts after a clean shutdown and after a SIGKILL, and checks adoption, reuse and the next token's log-probabilities against independent tiny HF logits.
