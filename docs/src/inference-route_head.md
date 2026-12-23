# `src/inference/route_head.hpp` - the route head file

A route head forecasts the experts a later layer picks, so the expert tier can read them ahead ([MOE-OFFLOAD](../MOE-OFFLOAD.md), The route head).
This file owns its file's reader and checks, so the loader and the tests share them; `tools/route_head_export.py` is its writer.

- `RouteHeadLayer`: one source layer's head, its source and target layers, its F16 matrices where the file maps them and its two F32 biases.
- `RouteHeadFile`: the routers' identity, the lead, the widths, and the heads by source layer.
- `RouteHeadShape` and `route_head_shape(file, plan)`: the model's routing identity, each routed layer's router input width and the experts a routed layer has, which a head file is checked against.
  The router is the feed-forward matrix that reads the model's width (`embedding_width`) and has an output an expert, so no tensor name is needed; a layer without one has the width 0, and a head for it is refused.
- `route_head_refusal(file, shape, tier, width, head)`: why a mapped head file is refused, or empty with `head` filled: no expert tier, a tensor group (`width` above 1), another version or routers, keys missing, other experts or widths, a source or target that is not a routed layer, a tensor of another type or shape or missing or unknown, an F16 value that is not finite, or an F32 one that is not finite or past 65504.
- `detail::end_refusal`: the same for the file's end net, whose keys, sizes and tensors it reads into `RouteHeadFile::end`; a file may hold it alone, without a route head.
- `read_route_head(path, shape, tier, width)`: reads and maps the file and throws the refusal with the flag's name.

The loader (`inference/load.hpp`) reads the file `PlacementRequest::route_head` names into `ModelOptions::route_head`, the tier being a run with `--expert-cache` and experts on the CPU without `--moe-stream-from`, and the width that of `--tensor-width`.
