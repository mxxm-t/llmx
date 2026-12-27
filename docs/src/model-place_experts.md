# `src/model/place_experts.hpp` - what a placement gives the experts kept on the CPU

Functions of namespace `infer` that the fit, the split and the build in [place.hpp](model-place.md) call, over the request and the planned model of [place_request](model-place_request.md).
How they work together in a placement is on that page and in [MOE-OFFLOAD](../MOE-OFFLOAD.md).

- Which experts: `ffn_on_host` says whether a layer's feed-forward block stays on the CPU, and `device_held_plan` is the plan the devices then hold.
- Slots: `expert_slots` is the cap a layer, `slots_by_default` and `default_slots_refusal` say whether slots are taken without `--expert-cache`, and `require_expert_cache` refuses a device without them.
  `slot_matrices` and `reserve_slot` price them, `cached_slots` spreads a device's room over its layers, `expert_homes` picks the experts they hold from the load, and `cut_slots` takes slots back after a build ran a device short.
- Held rows: `passes_hold` says whether a pass may hold rows, `held_bytes`, `held_host`, `held_lookups` and `join_bytes` price them, and `stage_room` and `fit_held_rows` fit them into lent slots.
- Beside the slots: `expert_rings` and `guess_bytes` price the copy rings and the guessed layers' copies, and `plans_expert_tier` plans the host's tier.
- `place_experts` runs these for one split, and `missed_bytes` gives the bytes a token then still reads past the slots.
- `host_experts_line(place)`: the lines the plan ends with where experts stay on the host (`--n-cpu-moe`, `--cpu-moe`), giving how many routed layers and, with `--moe-stream-from`, `Placement::stream_tokens`, the least prompt length streamed to the device; then the rows a prompt slice holds (`Placement::held_rows`) and those a short prompt reads beside it (`Placement::join_rows`) as its `held rows:` line, and the homes as `expert homes:`.
