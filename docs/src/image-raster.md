# `src/image/raster.hpp` - an 8-bit RGB image

`image::Raster` is what the image decoders give and the resize takes: a width, a height and three bytes a pixel, rows top to bottom, and `alpha`, a byte a pixel, where a PNG carries transparency as Pillow sees it, empty otherwise (`docs/src/image-png.md`), and `color_key`, set where that alpha comes from an RGB file's tRNS key, which leaves Pillow's mode RGB.
`values`, three floats a pixel, holds a resize in float (`image::resize_cubic_float`) in place of the bytes.
`kMaxDecodedPixels`, 89,478,485, is the most pixels a decoder accepts, Pillow's decompression-bomb warning threshold, so an image the reference opens without complaint is never refused for its size ([VISION](../VISION.md), section 6).
