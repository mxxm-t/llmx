"""The Pixtral vision tower of Mistral 5's mmproj (clip.projector_type pixtral) in torch, written from Mistral's definition, for llmx's vision checks (docs/NEMOCHONK.md).

    python -X utf8 tools/pixtral_vision_reference.py MMPROJ PIXELS.npy OUT.f32 [--text TEXT.gguf] [--dtype f32|f64]
    python -X utf8 tools/pixtral_vision_reference.py golden [OUT.json]

PIXELS.npy holds one preprocessed image, (3, H, W) float32 with H and W multiples of patch * merge, as mistral_common's ImageEncoder returns it.
OUT.f32 receives the block's rows as the text model reads them: (H / 28) rows of (W / 28) image rows and an [IMG_BREAK] row, the last break an [IMG_END] row.
The marker rows are the text embedding's rows of those tokens: [IMG_BREAK] from the mmproj's v.token_embd.img_break, [IMG_END] from TEXT's token_embd.weight (zeros without --text).
`golden` writes tests/data/pixtral_vision_reference.json: tests/fixture_pixtral.py's tiny files, the test images, each preprocessed as mistral_common 1.13's ImageEncoder calls PIL and cv2, and the block's rows in float64.
The tower: a patch convolution without bias, RMSNorm, blocks of RMSNorm, attention with a 2D rope on adjacent pairs and a SwiGLU feed-forward, then RMSNorm, a 2x2 patch merge, and the adapter's two layers with the tanh GELU between.
"""

import argparse
import os
import sys

if __name__ == "__main__" and sys.argv[1:2] in ([], ["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import spec_decode as sd  # noqa: E402

IMG_END = "[IMG_END]"


def tensors(path, dtype):
    g = sd.GGUF(path)
    # A GGUF shape lists the fastest axis first, so a matrix [in, out] is torch's (out, in).
    return g, {t.name: torch.from_numpy(np.ascontiguousarray(g.decode(t)).reshape(tuple(reversed(t.shape)))).to(dtype) for t in g.tensors}


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_2d(head_dim, rows, cols, theta, dtype):
    """Pair j < head_dim / 4 turns by the patch's row times f[2j], the rest by its column times f[2(j - head_dim / 4) + 1], f[i] = theta^(-2i / head_dim)."""
    f = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    r, c = torch.arange(rows, dtype=torch.float64), torch.arange(cols, dtype=torch.float64)
    fh, fw = torch.outer(r, f[::2]), torch.outer(c, f[1::2])
    ang = torch.cat([fh[:, None, :].expand(rows, cols, -1), fw[None, :, :].expand(rows, cols, -1)], -1).reshape(rows * cols, head_dim // 2)
    return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)


def apply_rope(x, cos, sin):
    """x (n, heads, head_dim) turned pair by adjacent pair, (x[2j], x[2j+1]) as one complex number."""
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


def tower(g, w, pixels, dtype):
    D = g.value("clip.vision.embedding_length")
    heads, blocks = g.value("clip.vision.attention.head_count"), g.value("clip.vision.block_count")
    P, M = g.value("clip.vision.patch_size"), g.value("clip.vision.spatial_merge_size")
    eps, theta = g.value("clip.vision.attention.layer_norm_epsilon"), g.value("clip.rope.freq_base")
    hd = D // heads
    x = torch.from_numpy(pixels).to(dtype)
    _, H, W = x.shape
    gh, gw = H // P, W // P
    # The GGUF's [P, P, 3, D] kernel decodes as torch's (D, 3, P, P).
    conv = w["v.patch_embd.weight"].reshape(D, 3, P, P)
    x = torch.nn.functional.conv2d(x[None], conv, stride=P)[0].reshape(D, gh * gw).T
    x = rms(x, w["v.pre_ln.weight"], eps)
    cos, sin = rope_2d(hd, gh, gw, theta, dtype)
    for i in range(blocks):
        b = "v.blk.%d." % i
        h = rms(x, w[b + "ln1.weight"], eps)
        q, k, v = (h @ w[b + n + ".weight"].T for n in ("attn_q", "attn_k", "attn_v"))
        q, k, v = (t.reshape(-1, heads, hd) for t in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        att = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / hd ** 0.5, -1)
        o = torch.einsum("hqk,khd->qhd", att, v).reshape(-1, D)
        x = x + o @ w[b + "attn_out.weight"].T
        h = rms(x, w[b + "ln2.weight"], eps)
        f = torch.nn.functional.silu(h @ w[b + "ffn_gate.weight"].T) * (h @ w[b + "ffn_up.weight"].T)
        x = x + f @ w[b + "ffn_down.weight"].T
    x = rms(x, w["mm.input_norm.weight"], eps)
    # The 2x2 merge as F.unfold lays it out: a token's inputs channel by channel, d * 4 + (ky * 2 + kx).
    grid = x.T.reshape(1, D, gh, gw)
    t = torch.nn.functional.unfold(grid, kernel_size=M, stride=M)[0].T
    t = t @ w["mm.patch_merger.weight"].T
    t = torch.nn.functional.gelu(t @ w["mm.1.weight"].T, approximate="tanh") @ w["mm.2.weight"].T
    return t, gh // M, gw // M


def text_row(path, text, dtype):
    """Row `text` of TEXT's token_embd.weight."""
    tg = sd.GGUF(path)
    tokens = tg.value("tokenizer.ggml.tokens")[1]
    emb = [x for x in tg.tensors if x.name == "token_embd.weight"][0]
    return torch.from_numpy(np.asarray(tg.decode(emb)).reshape(-1, emb.shape[0])[tokens.index(text)].copy()).to(dtype)


def block(t, h, wd, brk, end):
    """Each token row followed by an [IMG_BREAK] row, the last by an [IMG_END] row."""
    rows = []
    for y in range(h):
        rows.extend(t[y * wd:(y + 1) * wd])
        rows.append(end if y == h - 1 else brk)
    return torch.stack(rows).to(torch.float32).numpy()


def preprocess(path, max_side, cell, mean, std):
    """mistral_common 1.13's ImageEncoder: the token grid of the longest side within max_side, white under any alpha, cv2's float32 INTER_CUBIC and three F32 steps."""
    import cv2
    from PIL import Image
    im = Image.open(path)
    w, h = im.size
    ratio = max(h / max_side, w / max_side)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    tw, th = (w - 1) // cell + 1, (h - 1) // cell + 1
    if im.mode != "RGB":
        im = im.convert("RGBA") if im.mode != "RGBA" else im
        bg = Image.new("RGBA", im.size, "WHITE")
        bg.paste(im, (0, 0), im)
        im = bg.convert("RGB")
    a = cv2.resize(np.array(im, dtype=np.float32), (tw * cell, th * cell), interpolation=cv2.INTER_CUBIC)
    a = np.divide(a, np.float32(255.0), dtype=np.float32)
    a -= np.asarray(mean, dtype=np.float32)
    a /= np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


# The tiny golden's images, by file and --image-max-tokens: whole cells, an image grown, one shrunk past the longest side, one with alpha, the shrunk one under a 12-token bound,
# and an RGB file with a tRNS key on a third of its pixels, which Pillow opens in mode RGB and mistral_common leaves unmatted.
TINY_CASES = [("pixtral-8x12.png", None), ("pixtral-7x10.png", None), ("pixtral-30x40.png", None), ("pixtral-alpha-9x9.png", None), ("pixtral-30x40.png", 12),
              ("pixtral-key-10x9.png", None)]
KEY = (200, 0, 200)


def golden(argv):
    import hashlib
    import json
    import tempfile
    from PIL import Image
    import fixture_pixtral as fx
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "..", "tests", "data")
    out = argv[0] if argv else os.path.join(data, "pixtral_vision_reference.json")
    rng = np.random.default_rng(fx.SEED)
    for name, _ in TINY_CASES:
        path = os.path.join(data, "images", name)
        if os.path.exists(path):
            continue
        h, w = (int(x) for x in name.split("-")[-1][:-4].split("x"))
        alpha = "alpha" in name
        a = rng.integers(0, 256, (h, w, 4 if alpha else 3), dtype=np.uint8)
        if "key" in name:
            y, x = np.mgrid[0:h, 0:w]
            a[(x + y) % 3 == 0] = KEY
            Image.fromarray(a, "RGB").save(path, transparency=KEY)
        else:
            Image.fromarray(a, "RGBA" if alpha else "RGB").save(path)
    c = fx.CONFIG
    cell = c["patch"] * c["merge"]
    doc = {"seed": fx.SEED, "bound": 1e-5, "cases": []}
    with tempfile.TemporaryDirectory() as d:
        mm, text = fx.write_mmproj(os.path.join(d, "mmproj.gguf")), fx.write_text(os.path.join(d, "text.gguf"))
        for key, path in (("mmproj_sha256", mm), ("text_sha256", text)):
            with open(path, "rb") as f:
                doc[key] = hashlib.sha256(f.read()).hexdigest()
        results = {}
        for dtype in (torch.float64, torch.float32):
            g, w = tensors(mm, dtype)
            brk, end = text_row(text, "[IMG_BREAK]", dtype), text_row(text, "[IMG_END]", dtype)
            for name, max_tokens in TINY_CASES:
                side = c["image_size"]
                if max_tokens:
                    n = 1
                    while (n + 1) * (n + 2) <= max_tokens:
                        n += 1
                    side = n * cell
                pixels = preprocess(os.path.join(data, "images", name), side, cell, fx.MEAN, fx.STD)
                with torch.no_grad():
                    t, h, wd = tower(g, w, pixels, dtype)
                results.setdefault((name, max_tokens), []).append((block(t, h, wd, brk, end), h, wd))
    for name, max_tokens in TINY_CASES:
        (r64, h, wd), (r32, _, _) = results[(name, max_tokens)]
        scale = np.maximum(1.0, np.abs(r64).max(1, keepdims=True))
        doc["cases"].append({"file": name, "max_tokens": max_tokens, "grid": [h * c["merge"], wd * c["merge"]], "tokens": int(r64.shape[0]), "width": int(r64.shape[1]),
                             "float32_error": float((np.abs(r32.astype(np.float64) - r64) / scale).max()), "rows": [float("%.9g" % v) for v in r64.ravel()]})
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=None, separators=(",", ":"))
        f.write("\n")
    for e in doc["cases"]:
        print("%s max_tokens %s: grid %s, %d rows, torch float32 %.3g of the row scale from float64" % (e["file"], e["max_tokens"], e["grid"], e["tokens"], e["float32_error"]))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["golden"]:
        return golden(argv[1:])
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("mmproj")
    a.add_argument("pixels")
    a.add_argument("output")
    a.add_argument("--text")
    a.add_argument("--dtype", choices=["f32", "f64"], default="f32")
    args = a.parse_args(argv)
    dtype = torch.float32 if args.dtype == "f32" else torch.float64
    g, w = tensors(args.mmproj, dtype)
    with torch.no_grad():
        t, h, wd = tower(g, w, np.load(args.pixels), dtype)
    brk = w["v.token_embd.img_break"].reshape(-1)
    end = text_row(args.text, IMG_END, dtype) if args.text else torch.zeros_like(brk)
    if end.numel() != brk.numel():
        raise SystemExit("the text embedding's rows are %d wide, the mmproj's %d" % (end.numel(), brk.numel()))
    out = block(t, h, wd, brk, end)
    out.tofile(args.output)
    print("%d rows of %d, a %dx%d token grid" % (out.shape[0], out.shape[1], wd, h))


if __name__ == "__main__":
    main()
