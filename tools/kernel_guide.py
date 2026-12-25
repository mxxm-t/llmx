"""Writes the tables of docs/KERNELS.md from the GPU backends' kernel tables: the kernel plan's rows, the type families and the other kernels (tests/kernel_tables.py).

    python tools/kernel_guide.py

The part of the page above the marker is written by hand; the docs component fails a page whose tables are not what this writes.
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))

import common
import kernel_tables

GUIDE = "docs/KERNELS.md"
MARKER = "<!-- The tables below are written by tools/kernel_guide.py from the kernel tables; change those, then run it. -->"
SPANS = ("rows", "nin", "nout", "cols", "weights", "outputs")


class Guide:
    def __init__(self, texts):
        self.kernels = kernel_tables.Kernels(texts)
        self.constants = {}
        for p in (kernel_tables.PLAN, kernel_tables.DEVICE_DIR + "shapes.h", kernel_tables.CORE):
            for names in re.findall(r"constexpr (?:unsigned long long|unsigned|size_t|int) (k\w+ = [^;{]+);", common.cpp_code(texts[p])):
                for name, value in re.findall(r"(k\w+) = ([^,]+)", names):
                    self.constants.setdefault(name, value)

    def number(self, text):
        """A span's edge as a number, or None for no edge."""
        text = re.sub(r"(?<=\d)(?:ull|u)\b", "", re.sub(r"\bgpu_\w+::", "", text)).strip()
        if text.startswith("~"):
            return None
        text = re.sub(r"\bk[A-Z]\w*", lambda m: "(%s)" % self.number(self.constants[m.group()]), text)
        if not re.fullmatch(r"[\d\s()*/+<-]+", text):
            raise ValueError("a span's edge is no number: " + text)
        return eval(text.replace("/", "//"), {"__builtins__": {}})   # digits and operators alone, as the line above holds, dividing as C++ does

    def span(self, label, edges):
        if not edges:
            return ""
        lo, hi = (self.number(e) for e in edges)
        if lo == hi:
            return "%s %d" % (label, lo)
        if hi is None:
            return "%s from %d" % (label, lo) if lo else ""
        return "%s %d to %d" % (label, lo, hi) if lo else "%s up to %d" % (label, hi)

    def words(self, kind, name):
        return next((w, rest) for n, w, rest in self.kernels.ops[kind] if n == name)

    def when(self, row):
        """One row's box in words."""
        _, labels = self.words("op", row["op"])
        labels = dict(re.findall(r"(\w+)=([^,]+)", labels))
        if row["pick"] == "expert_repack":
            labels["rows"] = "experts per stack"
        types = [re.sub(r"^.*GGML_TYPE_", "", {"kQ8T": "Q8_0", "kQ4KT": "Q4_K", "kQ51T": "Q5_1", "kQ6KT": "Q6_K", "kF32T": "F32", "kMXFP4T": "MXFP4"}.get(t, t)) for t in row["types"] if t != "kAnyT"]
        parts = ["%s weights" % " and ".join(sorted(set(types), key=types.index))] if types else []
        want = re.findall(r"k[A-Z]\w*", row["flags"])
        for flag in re.findall(r"k[A-Z]\w*", row["fields"][4]):
            text = self.words("flag", flag)[0]
            parts.append(text if flag in want else "not " + text)
        parts += [self.span(labels[s], row["spans"][s]) for s in SPANS if row["spans"][s]]
        if row["also"]:
            parts.append(self.words("rule", row["also"])[0])
        if row["op"] != "repack" and row["layout"] != "0":
            parts.append({"kLayoutLt8": "weights in the lt8 layout",
                      "kLayoutMxfp4Planar4": "weights in planar fours",
                          "kLayoutExp80": "paired experts in the exp80 layout",
                          "kLayoutExp20": "expert down weights in the exp20 layout",
                          "kLayoutQ4Pair": "paired experts in the four-row Q4_K layout",
                          "kCopyBF16": "the weights have a BF16 copy",
                          "kCopyQ8T": "the weights have a Q8_0 tile copy"}[row["layout"]])
        return ", ".join(p for p in parts if p)

    def cards(self, names):
        found = []
        for n in names:
            for c in self.kernels.defined[n][1] or ("",):
                word = kernel_tables.CARDS[c] if c else "all"
                if word not in found:
                    found.append(word)
        return "; ".join(found) if len(found) > 1 or not found else found[0]

    def row_cards(self, row):
        """The narrowest set of cards among the kernels a row needs and its backend properties, and for a repack the widest among the rows that read its layout.
        A repack row is live only where a live row of another table reads its layout (repack_layout in backends/gpu/backend_core.hpp)."""
        t, order = self.kernels.tables, ("gfx906", "gfx1200, gfx1201", "NVIDIA from sm_80", "NVIDIA", "gfx906, NVIDIA", "AMD gfx9", "AMD", "AMD gfx9, NVIDIA", "all")
        # On 32-lane devices the 64-lane module's kernels run on gfx12 alone.
        wave64 = self.kernels.wave64 if "kWave32" in row["properties"] else ()
        have = {kernel_tables.CARDS["wave64"] if t.name[k] in wave64 else self.cards([t.name[k]]) for k in row["needs"]} | ({"gfx906"} if re.search(r"k(Dot|Tile|Set)Module|kCoopSelect", row["properties"]) else set())
        have |= {"AMD gfx9"} if "kWave64" in row["properties"] else set()
        readers = [self.row_cards(r) for r in t.rows if row["op"] == "repack" and r["op"] != "repack" and r["layout"] == row["layout"]]
        have |= {max(readers, key=order.index)} if readers else set()
        return next(c for c in order if c in have)

    def types_of(self, names):
        every = self.kernels.types
        twins = [t for t in every if "llmx_%s_rows16_1" % t in self.kernels.family_owned]
        got = [t for t in every if t in names]
        if not got:
            return "-"
        if got == every:
            return "every type"
        if len(got) > 12:
            left = [t for t in twins if t not in got]
            return "every integer type" + (" but " + ", ".join(t.upper() for t in left) if left else "") if set(got) <= set(twins) else "every type but " + ", ".join(t.upper() for t in every if t not in got)
        return ", ".join(t.upper() for t in got)

    def plan_tables(self):
        t, out = self.kernels.tables, ["## Faster kernels the plan picks", "",
                                       "Each line is a pick of the kernel plan; `--kernels generic` turns every exact one off.",
                                       "A pick with several boxes lists them all, and a call in none of them runs the op's generic kernel.", ""]
        for op in t.ops:
            rows = [r for r in t.rows if r["op"] == op]
            if not rows:
                continue
            out += ["### %s (`%s`)" % (self.words("op", op)[0], op), "", "| Kernel | What it does | When it is chosen | Result | Cards |", "|---|---|---|---|---|"]
            picks = []
            for r in rows:
                key = (r["pick"], shown(r))
                if key not in picks:
                    picks.append(key)
            for pick, kernels in picks:
                mine = [r for r in rows if (r["pick"], shown(r)) == (pick, kernels)]
                boxes = [self.when(r) for r in mine]
                cards = [self.row_cards(r) for r in mine]
                relaxed = mine[0]["tier"] != "bits"
                out.append("| %s | %s | %s | %s | %s |" % (
                    "<br>".join("`%s`" % t.name[k] for k in kernels), self.words("pick", pick)[0],
                    "<br>or ".join(b for b in boxes) if any(boxes) else "every call that reaches it", "relaxed, `--numerics relaxed` alone" if relaxed else "exact", "<br>or ".join(cards) if len(set(cards)) > 1 else cards[0]))
            out.append("")
        return out

    def family_tables(self):
        out, k = ["## Kernels each weight type has", "",
                  "`<t>` stands for the weight type in lower case, as `q4_k`; `{a,b}` stands for either.",
                  "The integer types are those with 16-bit and 8-bit activation kernels: %s." % ", ".join(t.upper() for t in k_types(self.kernels)), ""], self.kernels
        for op in dict.fromkeys(n for n, _, _ in k.ops["family"]):
            out += ["### " + op, "", "| Kernel | When it is chosen | Types | Cards |", "|---|---|---|---|"]
            for n, words, patterns in k.ops["family"]:
                if n == op:
                    got = [pair for p in patterns for pair in k.family_names(p)]
                    out.append("| %s | %s | %s | %s |" % ("<br>".join("`%s`" % p for p in patterns), words, self.types_of({w for _, w in got}), self.cards([n for n, _ in got])))
            out.append("")
        return out

    def op_tables(self):
        out, k = ["## Every other kernel", "",
                  "An op's own kernel is the one it cannot do without, and a shape the only kernel for the calls it takes; another build gives the same result and is picked by shape or by the card's numbers, whatever `--kernels` says, until a row of the kernel plan takes it.", ""], self.kernels
        lines = [(kind, l) for kind in ("base", "shape", "form") for l in k.ops[kind]]
        for op in dict.fromkeys(l[0] for _, l in lines):
            out += ["### " + op + (": other builds" if op in {n for n, _, _ in k.ops["family"]} else ""), "", "| Kernel | Kind | What it does, or when it is chosen | Cards |", "|---|---|---|---|"]
            for kind, (n, words, patterns) in lines:
                if n == op:
                    names = [x for p in patterns for x in kernel_tables.names_of(p)]
                    out.append("| %s | %s | %s | %s |" % ("<br>".join("`%s`" % p for p in patterns), {"base": "own", "shape": "shape", "form": "build"}[kind], words, self.cards(names)))
            out.append("")
        return out

    def render(self):
        return "\n".join(self.plan_tables() + self.family_tables() + self.op_tables()).rstrip() + "\n"


def shown(row):
    """The kernels a row's line names: those it launches, and for a repack the ones that read its layout too."""
    return tuple(row["needs"] if row["op"] == "repack" else row["own"] + row["built"])


def k_types(kernels):
    return [t for t in kernels.types if "llmx_%s_rows16_1" % t in kernels.family_owned]


def page(texts):
    """The guide as it should stand: the hand-written part of the page with the tables written anew."""
    head, marker, _ = texts[GUIDE].partition(MARKER)
    if not marker:
        raise ValueError(GUIDE + " has lost the marker line above its tables")
    return head + MARKER + "\n\n" + Guide(texts).render()


def main():
    text = page(common.read_tree()[0])
    with open(os.path.join(common.ROOT, GUIDE), "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
