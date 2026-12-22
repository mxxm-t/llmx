# `src/model/arch/dfly2.hpp` - what DFly2 drafters share

A DFly2 drafter (docs/SPECULATIVE.md, section 12) runs beside DeepSeek-V4.1 ([deepseek4](model-arch-deepseek4.md)) and Qwen4 ([qwen4exp](model-arch-qwen4exp.md)).
Namespace `infer::dfly2` holds the parts that do not depend on the target's attention; the target's module gives the stages, the correction's attention and the arena's slots.

- `Role`: the roles both drafters have, the fusion's, the final norm and the correction's norms, SwiGLU block, gate and biases, from an id the target gives; a target's own follow at `role_count`.
- `check_sidecar(side, reads)`: the sidecar must attend over its block non-causally, draft past its anchor, and read its cached rows, which `reads` names in the refusal, and its picks from the same target layers. The other checks and the join are the target's, over `dflash::check_sidecar` and `dflash::StageJoin` ([dflash](model-arch-dflash.md)).
- `width(tensors, name, axis)` and `plan_roles(...)`: a sidecar tensor's axis, and the shared roles added through the target's own call, refused where the block is wider than the correction's place bias or its two biases differ in places; it returns the correction's feed-forward width and those places (`Widths`), by which the target sizes its slots.
- `fuse(...)`: the anchor's embedding and the target's normed row before it, normed side by side and through `eh_proj`, with the carried picks copied into the stages' planes. How the gated sum joins the anchor's row is the target's.
- `previous_rows`, `block_gates` and `pick`: of correction pass j, the embeddings of each block row's previous token, the block read's gate before its tanh, and the target's head over row j + 1 with its largest logit's id. The target records its attention and feed-forward between them.
