# `src/model/route_head.hpp` - a route head as the model runs it

- `RouteHeadLayer` and `RouteHeadFile` hold a head file's weights, the matrices where the file maps them; [route_head](inference-route_head.md) reads and checks them.
- `RouteAhead` is one source layer's head on its device: the weights, scratch for `kRows` (256) rows that the device's heads share, the join of a step's rows and of a held pass's steps so far, and the host memory the tier's planner reads.
  `Model::make_route_heads` makes one for each source layer whose forecast layer has a tier, and `blocks::forecast_later` runs it over the rows entering the layer's router ([model-arch-blocks](model-arch-blocks.md)).
- `give_router(tier, layer, b, w, nin, nout, rule, norm, guesses)` reads a layer's router, its norm weights and its rule's bias from their device for the tier's forecasts, at the load where the architecture names them (`foresee`) and else at the layer's first step.
