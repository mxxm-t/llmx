# `src/inference/route_profile.hpp` - the routing profile

A routing profile is how often each expert of each routed layer was picked over a calibration text, and by how many of the texts in it ([MOE-OFFLOAD](../MOE-OFFLOAD.md), The routing profile).
This file owns its counting, its file's writer and reader and its checks, so `llmx route-profile`, the loader and the tests share them.

- `RouteProfile`: the routers' identity, the text's SHA-256, the experts a layer, the picks a token, the tokens and texts counted and, for each routed layer in layer order, a row of counts and one of the texts that picked each expert.
- `routed_layers(plan)`: the plan's routed layers, and the experts each has, which must agree.
- `route_identity(file, plan)`: the SHA-256 over the stored bytes of what each routed layer keeps beside its expert stacks (`Stream::copy`, its router among them), read from the file at the tensors' spans, in layer and role order.
- `RouteCounter`: its `hook()` is a `RouteHook` (`ModelOptions::routes`) that adds a step's picks up under a lock, since a layer split's stages call it from their own threads; `profile(shape, text)` gives the profile once every routed layer counted the same tokens and picks.
- `route_texts(ids, window, is_end)`: where each text ends, at the model's end token, at a window's end and after `kRouteText` (1024) tokens, since a longer one picks nearly every expert and tells none from another; `RouteCounter::texts` takes them.
- `write_route_profile` writes one line of JSON, the counts and then the texts, both as little-endian u32, through `format::OutputFile`, published whole and never over one of `sources`, the files it was counted from; `read_route_profile` reads it and refuses a later version, a missing key or counts that are not layers times experts; a file of version 1 has no texts and is still read.
- `RouteShape` and `route_shape(file, plan)`: the routing identity, the routed layers and the experts a layer, which a profile is made for and checked against; the loader reads it before the load lets the file's pages go, into `LoadedModel::routes` for a load that counts routes.
- `route_profile_refusal(profile, shape)`: why a profile is not the model's, or empty: other routers, other layers or experts, a layer whose counts do not sum to its tokens times its picks, or an expert in more texts than there are or than its picks allow.
- `route_picks(profile, shape, n_layer)`: the counts by model layer, as `PlacementRequest::expert_picks` takes them.
- `route_chances(profile, shape, n_layer)`: by model layer each expert's chance that a request picks it (`PlacementRequest::expert_seen`), the share of the texts that did, or without texts what its picks a token give over a request of `ExpertTier::kLength` rows.
  The plain share needs no correction for few texts: in a replay of DeepSeek-V4.1-Flash over four cards with 516 frames, one fresh request at a time over 34 texts, a request took 4 to 5% less time than under the ranking before it with a profile of 4 texts, 8% less with 16, 10% less with 64 and 1278, and about the same with one, and mixing in the chance from the picks a token gave no more at any count.
  That chance alone, all a file of version 1 has, made such a request 1 to 2% slower, so the loader says that the file is worth making anew.
- `route_windows(model, ids, window)`: runs the ids in windows of `window` tokens (`kRouteWindow`, 4096, unless `--ctx-size` says) through `Model::score`, each from an empty history.

The loader's `take_route_profile` (`inference/load.hpp`) reads a profile for a load that keeps experts on the CPU and hands its picks to the placement (`expert_homes`, `model/place_experts.hpp`).
