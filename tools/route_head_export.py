"""Write a route head file (docs/MOE-OFFLOAD.md, The route head) from a trained head's folded F32 arrays.

    python -X utf8 tools/route_head_export.py --arrays head.npz --routes model.gguf.routes --output head.gguf

The npz holds lead, width, experts and hidden, and for each source layer l the arrays l<l>.hidden [hidden, width], l<l>.bias [hidden],
l<l>.direct [experts, width], l<l>.mix [experts, hidden] and l<l>.out_bias [experts], row-major by output.
The routers identity is the one the model's routing profile (llmx route-profile) names, which the load checks against the model.
A value that is not finite or past what F16 holds is refused before anything is written; the rounding to F16 is reported per tensor.
"""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and sys.argv[1:2] in (["-h"], ["--help"]):
    print(__doc__)
    sys.exit(0)

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import spec_decode as sd  # noqa: E402

F32, F16, UINT32 = 0, 1, 4
LIMIT = 65504.0
MATRICES = ("hidden", "direct", "mix")


def refuse(why):
    raise SystemExit("route_head_export: " + why)


def routers_of(path):
    with open(path, "rb") as f:
        line = f.readline()
    try:
        return json.loads(line)["routers"]
    except (ValueError, KeyError):
        refuse(path + " is not a routing profile")


def checked(name, v, shape):
    v = np.asarray(v, np.float32)
    if v.shape != shape:
        refuse("%s is %s, not %s" % (name, v.shape, shape))
    if not np.isfinite(v).all():
        refuse("%s holds a value that is not finite" % name)
    if np.abs(v).max(initial=0.0) > LIMIT:
        refuse("%s holds %g, past what F16 holds" % (name, float(np.abs(v).max())))
    return v


def export(arrays, routers, output):
    a = np.load(arrays)
    size = lambda k: int(a[k]) if k in a and int(a[k]) > 0 else refuse("the arrays give no " + k)
    lead, width, experts, hidden = (size(k) for k in ("lead", "width", "experts", "hidden"))
    layers = sorted({int(k[1:k.index(".")]) for k in a.files if k.startswith("l") and "." in k})
    if not layers:
        refuse("the arrays hold no layer")
    shapes = {"hidden": (hidden, width), "bias": (hidden,), "direct": (experts, width), "mix": (experts, hidden),
              "out_bias": (experts,)}
    tensors, report = [], []
    for l in layers:
        for part, shape in shapes.items():
            key = "l%d.%s" % (l, part)
            if key not in a:
                refuse("layer %d has no %s" % (l, part))
            v = checked(key, a[key], shape)
            name = "rh.%d.%s" % (l, part)
            if part in MATRICES:
                h = v.astype(np.float16)
                back = h.astype(np.float32)
                flushed = int(np.count_nonzero((back == 0) & (v != 0)))
                report.append("%s: F16 rounding at most %.3g, %d nonzero values flushed to zero" % (name, float(np.abs(back - v).max()), flushed))
                tensors.append((name, list(reversed(shape)), F16, h.tobytes()))
            else:
                tensors.append((name, list(reversed(shape)), F32, v.tobytes()))
    metadata = {"route_head.version": (UINT32, 2), "route_head.routers": (sd.STRING, routers), "route_head.lead": (UINT32, lead),
                "route_head.width": (UINT32, width), "route_head.experts": (UINT32, experts), "route_head.hidden": (UINT32, hidden)}
    sd.write_gguf(output, metadata, tensors)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arrays", required=True, help="the trained head's folded arrays (npz)")
    ap.add_argument("--routes", required=True, help="the model's routing profile, whose routers identity the file takes")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    for line in export(args.arrays, routers_of(args.routes), args.output):
        print(line)
    print("wrote " + args.output)


if __name__ == "__main__":
    main()
