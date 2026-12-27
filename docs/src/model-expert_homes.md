# `src/model/expert_homes.hpp` - the experts a model's slots and tier hold

They are members of `Model`, declared with their contracts in its class in `model/runtime.hpp` ([runtime](model-runtime.md)), which includes this file after the class.

- At the load: `make_tier` makes the host's tier, `warm_tier` gives it its first experts, `home_stacks` names the bytes the slots take, and `fill_homes` writes them and every partial layer's state.
  `foresee_experts`, `make_route_heads` and `make_end_net` give the tier what it forecasts from, and `place_experts` fixes the placement's part of what `experts` returns.
- After it: `restore_homes` puts the slots back as the load left them, through `homes_of`, `home_words` and `write_state`.
- In a held pass: `lend_layer` and `lend_room` take slots of a layer's pool and give them back, both through `move_slots`.
