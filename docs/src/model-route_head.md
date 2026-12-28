# `src/model/route_head.hpp` - a route head as the model runs it

- `RouteHeadLayer` and `RouteHeadFile` hold a head file's weights, the matrices where the file maps them; [route_head](inference-route_head.md) reads and checks them.
  `RouteHeadFile::layer_buffers` gives the bytes of each device buffer a layer's head takes and `shared_buffers` those of the scratch the heads of one device share.
  The load allocates by them and `reserve_slot` prices each through the device, the shared ones once a device that runs layers, whether or not one of them has a head.
- `RouteAhead` is one source layer's head on its device: the weights, scratch for `kRows` (256) rows that the device's heads share, the join of a step's rows and of a held pass's steps so far, and the host memory the tier's planner reads.
  `Model::make_route_heads` makes one for each source layer whose forecast layer has a tier, and `blocks::forecast_later` runs it over the rows entering the layer's router ([model-arch-blocks](model-arch-blocks.md)).
- `RouteHeadEnd` is the file's end net ([MOE-OFFLOAD](../MOE-OFFLOAD.md), The end net): its layers' weights, `pack`, which lays a layer out as the kernels read it, and `layer_buffers`, the bytes of the two device buffers a layer takes.
  `Model::make_end_net` puts each layer a tier serves on its device, and `place_in_prompt` gives a pass's run its place in its prompt, whether that ends on a turn token, which of its rows join the counts in the set of its request's row (`ExpertTier::Turn::net`) and whether its request has its answer already (`RowRun::answered`), where a later turn of the same history finds them.
- `give_router(tier, layer, b, w, nin, nout, rule, norm, guesses)` reads a layer's router, its norm weights and its rule's bias from their device for the tier's forecasts, at the load where the architecture names them (`foresee`) and else at the layer's first step.
