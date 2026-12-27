# `src/model/arch/vision_tower.hpp` - what the vision modules read and check alike

The four vision towers (`qwen3vl_vision.hpp`, `deepseek41_vision.hpp`, `inkling2_vision.hpp` and `pixtral_vision.hpp`) compute different blocks but start from the same numbers, which are read and checked here once.
The pieces their encodes share, the attention runs and the rope, are in `model/encoder.hpp` ([encoder](model-encoder.md)).

- `Config`: the width, feed-forward, blocks, heads, patch, merge and output width, the norm epsilon and the normalization's mean and std. A module's own `Config` derives from it and adds what its tower alone states.
- `read`: fills them from `clip.vision.*`, the epsilon a file may leave out from the module, and the merge from `clip.vision.spatial_merge_size` or the key the module names, as DeepSeek-V4.1's does.
- `check_std`: refuses a std that is not above zero.
- `check_heads`: refuses a head width that is not a multiple of 4 or is past 256.
- `check_patch_embedding`: refuses a patch embedding, under the tensor name the module passes, that is not `[patch, patch, 3, width]`.
- `params`: the patch, merge, mean and std of an image's preprocessing; how the image is fitted is the module's.
- `most_attention_rows`: the most rows a piece's attention takes over any grid of at most n rows, which sizes the encoder's scratch (`EncodeBound::attention_rows`).

What a module refuses beyond that, such as a merge it does not implement, stays in its own `read_config`.
