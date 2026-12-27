# `src/model/reports.hpp` - what a model reports of its runs

They are members of `Model`, declared with their contracts in its class in `model/runtime.hpp` ([runtime](model-runtime.md)), which includes this file after the class.

- `time_cards` ends a phase on every card, and `card_time_report` and `expert_cache_report` print their lines on stderr at exit.
- `host_times`, `sum_reports`, `take_matrix_paths`, `take_kernel_paths`, `trace_stages` and `stage_times` hand their figures to the caller.
- `each_slot_stack` walks the device slots for a check of their bytes against the file.
