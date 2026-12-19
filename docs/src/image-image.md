# `src/image/image.hpp` - an image file as the model processor receives it

The front end of image input ([VISION](../VISION.md), section 2): an image file turned into the 8-bit RGB the Qwen vision models' processor receives, and that image sized and resized as the processor resizes it.

`image::decode_image` reads a PNG or a JPEG by its first bytes and refuses GIF, WebP and anything else by name.
It then turns the image by its EXIF orientation as Pillow's `exif_transpose` does, which transformers' `load_image` calls:
- the orientation is IFD0's tag 0x0112, read as Pillow reads it: a directory cut short keeps the entries before the cut, an entry of a type Pillow does not know is skipped, and a tag of several values gives its first;
- with no orientation tag, the first `tiff:Orientation` in the XMP followed by `="` or `>` and a digit, as Pillow falls back to it;
- orientations 2 to 8 mirror, rotate, transpose or transverse the image, and any other value leaves it as it is;
- EXIF that is not TIFF-structured, an orientation of a non-integer type or with no value is refused; Pillow raises on most of these, and where it may still open such a file llmx refuses it rather than give other pixels.

`image::smart_resize` is HF's: the height and width nearest the image's, each a multiple of the factor, holding between the minimum and maximum pixels, its float steps those of the Python reference (a quotient rounded half to even, then scaled by a square root and floored or ceiled), and an aspect ratio past 200 refused.

`image::resize_bicubic` is torchvision's v2 resize of an 8-bit image with bicubic interpolation and antialiasing, as the processor calls it: the width first and then the height, a pass skipped where its size is unchanged, each output sample a fixed-point sum of 16-bit weights of the Keys kernel (a = -0.5) widened by the downscale factor, the weights given the most fraction bits that keep the largest inside 16 bits, and each pass rounded and clamped to 8 bits.

An encoder's `image::Params` (patch, merge, mean, std and smart_resize's pixel bounds) prepares an image in two steps: `resize_for` sizes and resizes it, the pixels a server's digest of an image hashes, and `patches` normalizes the resized image in F32 as the processor's fused rescale and normalize, `(x - 255 mean) / (255 std)`, and cuts it into patches in merge-block order, each patch's values in (channel, row, column) order, once however many temporal frames the encoder's kernels take.

Under `Fit::pad_end` (Inkling's processor) an image is never resized: `fit_size` ceils each side to whole merge blocks of `patch * merge` pixels and refuses an image of more such blocks than `max_rows` (its token bound), `resize_for` returns the image as it is, `grid` gives the ceiled patch grid, and `patches` reads every pixel past the image's bottom or right edge as `pad_value` (-1 on the 0..255 scale, as HF pads before its rescale and normalize), cut in merge-block order like smart_resize.
Under `Fit::longest_side` (Pixtral's, mistral_common's `ImageEncoder`) `longest_side_size` brings both sides down by their ratio to `max_side` when one is past it, each Python-rounded and at least 1, then ceils each to whole cells of `patch * merge` pixels.
`resize_cubic_float` is cv2's `INTER_CUBIC` on a float32 image as mistral_common calls it: no antialias, the width and then the height, each output reading four clamped inputs with OpenCV's weights (A = -0.75), the coordinate, its fraction and the weights kept in double until each weight is rounded once to float, each sum taken tap by tap in float; it leaves the image in `Raster::values` in place of its bytes, an unchanged size copied, and `patches` normalizes those values in mistral_common's three F32 steps, divided by 255, less the mean, over the std.
Under `Matte::checker` `resize_for` first composites an image's alpha with `checkered`, onto Inkling's checkerboard, and under `Matte::white`, Pixtral's, with `whitened`, onto white as Pillow's paste rounds it; `Matte::white` leaves an image whose alpha is an RGB file's tRNS key (`Raster::color_key`) unmatted, as mistral_common returns an image Pillow opens in mode RGB unchanged.
`Matte::drop`, every other encoder's, leaves the alpha unread.

`image-decode` holds all four to the reference processor's bytes over its fixtures (tests/data/image_decode.json), `patches` of `resize_for` to its `pixel_values` with each patch's repeated frame taken once; the `vision` component holds the longest_side fit, the white matte and the float resize through the pixtral tower's golden (docs/TESTS.md, Suite components).
