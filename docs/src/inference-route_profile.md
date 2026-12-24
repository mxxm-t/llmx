# `src/inference/route_profile.hpp` - the routing profile

A routing profile is how often each expert of each routed layer was picked over a calibration text ([MOE-OFFLOAD](../MOE-OFFLOAD.md), The routing profile).
This file owns its counting, its file's writer and reader and its checks, so `llmx route-profile`, the loader and the tests share them.

- `RouteProfile`: the routers' identity, the text's SHA-256, the experts a layer, the picks a token, the tokens counted and a row of counts for each routed layer in layer order.
- `routed_layers(plan)`: the plan's routed layers, and the experts each has, which must agree.
- `route_identity(file, plan)`: the SHA-256 over the stored bytes of what each routed layer keeps beside its expert stacks (`Stream::copy`, its router among them), read from the file at the tensors' spans, in layer and role order.
- `RouteCounter`: its `hook()` is a `RouteHook` (`ModelOptions::routes`) that adds a step's picks up under a lock, since a layer split's stages call it from their own threads; `profile(shape, text)` gives the profile once every routed layer counted the same tokens and picks.
- `write_route_profile` writes one line of JSON and then the counts as little-endian u32 through `format::OutputFile`, published whole and never over one of `sources`, the files it was counted from; `read_route_profile` reads it and refuses another version, a missing key or counts that are not layers times experts.
- `RouteShape` and `route_shape(file, plan)`: the routing identity, the routed layers and the experts a layer, which a profile is made for and checked against; the loader reads it before the load lets the file's pages go, into `LoadedModel::routes` for a load that counts routes.
- `route_profile_refusal(profile, shape)`: why a profile is not the model's, or empty: other routers, other layers or experts, or a layer whose counts do not sum to its tokens times its picks.
- `route_picks(profile, shape, n_layer)`: the counts by model layer, as `PlacementRequest::expert_picks` takes them.
- `route_windows(model, ids, window)`: runs the ids in windows of `window` tokens (`kRouteWindow`, 4096, unless `--ctx-size` says) through `Model::score`, each from an empty history.

The loader's `take_route_profile` (`inference/load.hpp`) reads a profile for a load that keeps experts on the CPU and hands its picks to the placement (`expert_homes`, `model/place.hpp`).
