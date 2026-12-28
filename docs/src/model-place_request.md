# `src/model/place_request.hpp` - what a placement is asked and plans with

The types and counts that [place.hpp](model-place.md) and [place_experts](model-place_experts.md) both read; what each means for the fit is described on the page of `place.hpp`.

- What a model needs: `footprint` counts its memory a device or a group member, `history_need` a history's, and `fit_footprint` adds the media encoder beside it.
- What the devices give: `group_budgets` and `one_root_order` for tensor groups, `host_shares` for the host budget the lookup rows and the evicted prefixes share, and `store_lookup` for a lookup table's storage.
- What is asked: `PlacementRequest`, with the rows a pass takes from it (`fitted_rows`, `beside_rows`, `reply_rows`), `order_members`, whether a CPU backend is added for experts (`adds_host_for_experts`, `host_reads_in_place`), and whether a layer's feed-forward block stays on the CPU (`ffn_on_host`).
- What comes of it: `DtypePlan`, `PlannedModel` and `PlacedModel`.
