"""The GPU backends' kernels as the source has them: what the device sources define, what the backend names, and which plan row, type family or base op owns each (docs/src/backends-gpu.md, Kernel selection), with the Vulkan backend's plan rows.

The `kernel` check of tests/dead_code.py and the page tools/kernel_guide.py writes read it; standard library only.
"""
import collections
import os
import re

import common

CORE = "src/backends/gpu/kernel_table.hpp"
IDS = "src/backends/gpu/kernel_ids.hpp"
PLAN = "src/backends/kernel_plan.hpp"
VULKAN = "src/backends/vulkan/vulkan_backend.cpp"
DEVICE_DIR = "src/backends/gpu/kernels/"
WAVE64 = DEVICE_DIR + "wave64.gpu"
ROUTE = DEVICE_DIR + "route.gpu"
STEP_PAIR = DEVICE_DIR + "step_pair.gpu"
OPS = "tests/data/kernel_ops.txt"
KERNEL = re.compile(r"__global__\s+void\b(?:[^;{}()]|\((?:[^()]|\([^()]*\))*\))*?\b(llmx_\w+)\s*\(")
# A row of kKernelRows: id, name, home module and flags.
ROW = re.compile(r'\{(k\w+), "(\w+)", Home::(\w+)(?:, ([^{}]*))?\}')
ASSEMBLED = re.compile(r"^\s*\.amdhsa_kernel\s+(\w+)", re.M)


def call_args(text, at):
    """The arguments of the call whose `(` is at `at`, split at its own commas, and the place past its `)`."""
    depth, parts, start, i = 0, [], at + 1, at
    while i < len(text):
        c = text[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if not depth:
                parts.append(text[start:i].strip())
                return parts, i + 1
        elif c == "," and depth == 1:
            parts.append(text[start:i].strip())
            start = i + 1
        i += 1
    raise ValueError("an unclosed call: " + text[at:at + 60])


def expand(text, macros, depth=0):
    """`text` with the calls of `macros` written out, arguments pasted by ## as the preprocessor does."""
    out, at = [], 0
    for m in re.finditer(r"\bLLMX_\w+(?=\s*\()", text):
        if m.start() < at or m.group() not in macros:
            continue
        args, end = call_args(text, text.index("(", m.end()))
        params, body = macros[m.group()]
        if params and params[-1] == "...":
            n = len(params) - 1
            args = args[:n] + [", ".join(args[n:])]
        given = dict(zip([p if p != "..." else "__VA_ARGS__" for p in params], args))
        if given:
            body = re.sub(r"\b(%s)\b" % "|".join(map(re.escape, given)), lambda a: given[a.group()], body)
        out += [text[at:m.start()], expand(re.sub(r"\s*##\s*", "", body), macros, depth + 1) if depth < 8 else ""]
        at = end
    return "".join(out) + text[at:]


# The arms of int16.gpu that every module but `columns` builds, on every target, so that they limit no kernel to fewer cards.
OTHER_MODULES = ("!defined(LLMX_COLUMNS)", "not (defined(LLMX_COLUMNS))")


def defined_kernels(code):
    """The kernels one device source defines, each with the conditions its definition stands under; a kernel every arm of a condition with an #else defines stands outside it."""
    macros, found, stack, chunk, arms = {}, {}, [], [], []

    def flush():
        for name in KERNEL.findall(expand("\n".join(chunk), macros)):
            found.setdefault(name, []).append(tuple(stack))
        del chunk[:]

    for line in re.sub(r"\\\r?\n", " ", code).split("\n"):
        m = re.match(r"\s*#\s*(\w+)\s*(.*)", line)
        if not m:
            chunk.append(line)
            continue
        word, rest = m.group(1), m.group(2).strip()
        if word == "define":
            d = re.match(r"(LLMX_\w+)\(([^)]*)\)\s*(.*)", rest)
            if d:
                flush()
                macros[d.group(1)] = ([p.strip() for p in d.group(2).split(",")], d.group(3))
        elif word in ("if", "ifdef", "ifndef", "elif", "else", "endif"):
            flush()
            if word.startswith("if"):
                arms.append([1, False])
                stack.append(({"if": "", "ifdef": "defined ", "ifndef": "not defined "}[word] + rest, len(arms) - 1, 0))
            elif word == "endif":
                stack.pop()
            else:
                cond, group, arm = stack[-1]
                arms[group][0] += 1
                arms[group][1] |= word == "else"
                stack[-1] = (rest if word == "elif" else "not (%s)" % cond, group, arm + 1)
    flush()
    kernels = {}
    for name, places in found.items():
        while True:
            seen = collections.defaultdict(set)
            for p in places:
                if p:
                    seen[p[:-1], p[-1][1]].add(p[-1][2])
            whole = [k for k, got in seen.items() if arms[k[1]][1] and len(got) == arms[k[1]][0]]
            if not whole:
                break
            places = [p[:-1] if p and (p[:-1], p[-1][1]) in whole else p for p in places]
        kernels[name] = tuple(c for c in min(([c for c, _, _ in p if c not in OTHER_MODULES] for p in places), key=len))
    return kernels


def block(code, head, open_="{", close="}"):
    """The text between the braces after `head`, and the place past them."""
    start = code.index(head)
    i = code.index(open_, start + len(head))
    depth, j = 0, i
    while True:
        depth += (code[j] == open_) - (code[j] == close)
        if not depth:
            return code[i + 1:j], j + 1
        j += 1


class Tables:
    """The backend's tables, read from the source."""

    def __init__(self, texts):
        raw = common.cpp_code(texts[CORE], keep_strings=True)
        plan = common.cpp_code(texts[PLAN], keep_strings=True)
        self.raw = raw
        ids = common.cpp_code(source(texts, IDS), keep_strings=True)
        self.ids = [w for w in re.findall(r"\bk\w+", block(ids, "enum Kernel ")[0])]
        assert self.ids.pop() == "kKernels", "the kernel enum ends in kKernels"
        rows = ROW.findall(block(ids, "kKernelRows[kKernels] = ")[0])
        assert [r[0] for r in rows] == self.ids, "kKernelRows has a row a kernel, in the enum's order"
        self.names = [r[1] for r in rows]
        self.home = {r[0]: r[2] for r in rows}
        self.flags = {r[0]: set(re.findall(r"k\w+", r[3])) for r in rows}
        self.name = dict(zip(self.ids, self.names))
        self.pos = {k: i for i, k in enumerate(self.ids)}
        self.ops = re.findall(r'"(\w+)"', block(plan, "kOpNames[] = ")[0])
        self.rows = self.read_rows(raw, r"table<(k\w+)>\(gpu_plan::Op::(\w+), f\)")
        self.vulkan_rows = self.read_vulkan_rows(common.cpp_code(source(texts, VULKAN), keep_strings=True))
        self.families = self.read_families()

    def kernel_ids(self, text):
        return [k for k in re.findall(r"\bk[A-Z]\w*", text) if k in self.pos]

    def read_rows(self, raw, listed, swapped=False):
        """Each table's rows as {op, at, pick, fields}, in the order of the backend's `tables`, whose entries `listed` matches as table and op, or op and table where `swapped`."""
        out = []
        for pair in re.findall(listed, block(raw, "void tables(F&& f) ")[0]):
            op, table = pair if swapped else pair[::-1]
            body = block(raw, "gpu_plan::Row %s[] = " % table)[0]
            at = n = 0
            while "{" in body[at:]:
                at = body.index("{", at)
                fields, at = call_args(body, at)
                out.append({"op": op, "at": n, "table": table, "pick": fields[0].split("::")[-1], "fields": fields})
                n += 1
        for r in out:
            f = r["fields"]
            braces = lambda i: [a for a in call_args(f[i], 0)[0] if a] if i < len(f) and f[i].startswith("{") else []
            r["types"], r["needs"], r["properties"] = braces(1), [re.match(r"k\w+", k).group() for k in braces(2) if k.startswith("k")], f[3]
            r["flags"] = f[5]
            r["spans"] = dict(zip(("rows", "nin", "nout", "cols", "weights", "outputs"), (braces(i) for i in range(6, 12))))
            r["tier"] = f[12].split("::")[-1] if len(f) > 12 else "bits"
            r["also"] = f[13].split("::")[-1] if len(f) > 13 and f[13] != "nullptr" else ""
            r["layout"] = f[14].split("::")[-1] if len(f) > 14 else "0"
            r["budget"] = f[15].split("::")[-1] if len(f) > 15 else "twin"
            own = int(f[16]) if len(f) > 16 else 8
            r["own"] = r["needs"][:own]
            built = re.match(r"(k\w+) \+ 1", f[17]) if len(f) > 17 else None
            r["built"] = [built.group(1)] if built else []
        return out

    def read_vulkan_rows(self, raw):
        """The Vulkan backend's rows: their kernels are builds the compiler checks, so a row needs none here, and a flag mask the backend names is written out."""
        masks = dict(re.findall(r"static constexpr uint32_t (k\w+) = ([^;]+);", raw))
        rows = self.read_rows(raw, r"f\(gpu_plan::Op::(\w+), (k\w+)\)", swapped=True)
        for r in rows:
            r["needs"], r["flags"] = [], re.sub(r"\bk\w+", lambda m: masks.get(m.group(), m.group()), r["flags"])
        return rows

    def read_families(self):
        """The kernels of the type families: {id: (type or twin, part)}, from kTypes, the TwinKernels tables and the offsets their builders take."""
        raw, found = self.raw, collections.OrderedDict()

        def add(k, owner):
            found.setdefault(k, owner)

        after = lambda k, n: self.ids[self.pos[k] + n]
        types = block(raw, "TypeKernels kTypes[] = ")[0]
        at = 0
        while "{" in types[at:]:
            fields, at = call_args(types, types.index("{", at))
            for part, f in zip(("type", "name", "exact", "rows", "embed", "routed", "twin", "cols", "half", "scaled", "outputs", "wide", "brain", "step_route", "half_tall"), fields):
                for k in self.kernel_ids(f):
                    add(k, (fields[1].strip('"'), part))
                    if part == "cols":
                        add(after(k, 1), (fields[1].strip('"'), "cols, many rows"))
        offsets = {name: 1 + max(map(int, re.findall(r"\bk\((\d+)(?: \+ b)?\)", block(raw, "constexpr auto %s = " % name)[0]))) for name in ("k_twins", "quarter_twins")}
        offsets["quarter_twins"] += 2   # k(6 + b) for b to 2
        statements = re.findall(r"^constexpr TwinKernels (k\w+ = .*?);\s*(?=^\w|//|\Z)", raw, re.S | re.M)
        assert statements, CORE + " has no TwinKernels table the reader finds"
        for s in statements:
            twin = s.split(" ")[0]
            for builder, first in re.findall(r"\b(k_twins|quarter_twins)\((?:k\w+, )?(k\w+)", s):
                for i in range(offsets[builder]):
                    add(after(first, i), (self.name[first], builder))
            for k in self.kernel_ids(s):
                add(k, (twin, "twins"))
        # The builds a family's call takes from an id by arithmetic: a gate and up's wide build, the _c2 and _c4 builds of both, and the route's build for each pair of exact decoders.
        for k in list(found):
            if k.startswith("kMoeStep"):
                for x in (k + "W", k + "C2", k + "C4", k + "WC2", k + "WC4"):
                    if x in self.pos:
                        add(x, (found[k][0], "step build"))
        route = self.pos["kMoeStepRoute"]
        for k in self.ids[route:route + 9]:
            add(k, ("route decoders", "step_route"))
        return found


OPS_KINDS = ("base", "shape", "form", "family", "op", "pick", "rule", "flag")


def names_of(pattern):
    """A pattern's names: each {a,b} as each of its alternatives."""
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    return [n for part in m.group(1).split(",") for n in names_of(pattern[:m.start()] + part + pattern[m.end():])]


def source(texts, path):
    """A file of the tree that read_tree gives no text of, as the test data and the assembled kernels, or a planted copy of it."""
    if path in texts:
        return texts[path]
    with open(os.path.join(common.ROOT, path), encoding="utf-8") as f:
        return f.read()


def read_ops(texts):
    """The lines of tests/data/kernel_ops.txt as {kind: [(name, words, [names or patterns])]}, and under "serves" {kernel: plan op} from the shape lines that name one."""
    out = {k: [] for k in OPS_KINDS}
    out["serves"] = {}
    for line in source(texts, OPS).split("\n"):
        if line.strip() and not line.startswith("#"):
            kind, name, words, kernels, op = ([p.strip() for p in line.split("|")] + ["", ""])[:5]
            assert kind in OPS_KINDS, "%s: unknown kind %s" % (OPS, kind)
            assert not op or kind == "shape", "%s: only a shape line names a plan op: %s" % (OPS, line)
            out[kind].append((name, words, kernels if kind == "op" else kernels.split()))
            out["serves"].update((n, op) for p in (kernels.split() if op else []) for n in names_of(p))
    return out


def with_fragments(path, read):
    """Kernel source `path` as the compiler reads it, the fragments it includes in place, a fragment's own too: those of its own name (int16.gpu's int16_*.h), f32.gpu's in wave64.gpu and route.gpu and int16.gpu's in step_pair.gpu; read(path) gives a file's text."""
    name = os.path.basename(path)
    where = path[: len(path) - len(name)]
    owner = {os.path.basename(WAVE64): "f32", os.path.basename(ROUTE): "f32", os.path.basename(STEP_PAIR): "int16"}.get(name, name.split(".")[0])
    pattern = r'^#include "backends/gpu/kernels/(%s_\w+\.h)"$' % re.escape(owner)
    inline = lambda text: re.sub(pattern, lambda m: inline(read(where + m.group(1))), text, flags=re.M)
    return inline(read(path))


def built_sources(texts):
    """The device sources CMake compiles: the portable kernels by their stems and the assembled ones by name."""
    cmake = texts["CMakeLists.txt"]
    stems = re.search(r"set\(LLMX_ROCM_KERNELS ([^)]*)\)", cmake).group(1).split()
    # The assembled sources are the files llmx_rocm_assemble names, in the one directory its body reads them from.
    where = re.search(r"set\(source \$\{CMAKE_CURRENT_SOURCE_DIR\}/([\w/]+/)\$\{name\}\.s\)", cmake).group(1)
    return [DEVICE_DIR + s + ".gpu" for s in stems] + [where + n + ".s" for n in re.findall(r"llmx_rocm_assemble\(\w+ (\w+)\)", cmake)]


def wave64_sources(texts):
    """The device sources CMake compiles again in 64-lane waves for the gfx12 targets alone (CMakeLists.txt, wave64)."""
    return [DEVICE_DIR + s for s in re.findall(r"\$\{wave64_flags\}[^)]*?-c \$\{LLMX_GPU_KERNEL_DIR\}/(\w+\.gpu)", texts["CMakeLists.txt"])]


def wave64_kernels(texts):
    """{kernel: file} over those sources."""
    return {k: p for p in wave64_sources(texts) for k in defined_kernels(common.cpp_code(with_fragments(p, texts.__getitem__)))}


def all_defined(texts):
    """{kernel: (file, the conditions it is compiled under)} over every device source, an assembled kernel's being its one target; a kernel the 64-lane sources alone define is theirs."""
    out = {}
    for p in built_sources(texts):
        if p.endswith(".s"):
            out.update((k, (p, ("assembled",))) for k in ASSEMBLED.findall(source(texts, p)))
        else:
            out.update((k, (p, cond)) for k, cond in defined_kernels(common.cpp_code(with_fragments(p, texts.__getitem__))).items())
    for k, p in wave64_kernels(texts).items():
        out.setdefault(k, (p, ("wave64",)))
    for k in defined_kernels(common.cpp_code(with_fragments(STEP_PAIR, texts.__getitem__))):
        out.setdefault(k, (STEP_PAIR, ("defined LLMX_DOT16",)))
    return out


# The cards a kernel is built for, by the condition its definition stands under; a kernel under any of them is built for fewer than all targets, and a new condition needs its words here.
CARDS = {
    "assembled": "gfx906",
    "wave64": "gfx1200, gfx1201",
    "defined(__gfx906__)": "gfx906",
    "defined LLMX_DOT16": "gfx906",
    "defined(__gfx906__) && defined(LLMX_DOT16)": "gfx906",
    "defined(LLMX_COLUMNS)": "gfx906",
    "GPU_WAVE == 64": "AMD gfx9",
    "defined(__gfx1200__) || defined(__gfx1201__)": "gfx1200, gfx1201",
    "GPU_DOT4": "AMD gfx9, NVIDIA",
    "GPU_DOT4_TAKEN": "gfx906, NVIDIA",
    "GPU_IMMA8": "NVIDIA",
    "GPU_FLOAT_MMA": "NVIDIA from sm_80",
    "defined(__CUDA_ARCH__)": "NVIDIA",
    "defined(__HIP__)": "AMD",
}
# The cards a plan row's backend property limits it to, for the properties that name cards as a condition of CARDS does.
ROW_CARDS = {"kWave64": CARDS["GPU_WAVE == 64"]}


class Kernels:
    """The tables, the kernels the sources define and the words of tests/data/kernel_ops.txt, with what does not agree between them."""

    def __init__(self, texts):
        self.tables = t = Tables(texts)
        self.defined = all_defined(texts)
        self.wave64 = wave64_kernels(texts)
        self.ops = read_ops(texts)
        self.row_owned = {t.name[k] for r in t.rows for k in r["needs"] + r["built"] if k in t.name}
        self.family_owned = {t.name[k] for k in t.families}
        self.types = [n[len("llmx_matmul_rows_"):] for n in t.names if n in self.family_owned and n.startswith("llmx_matmul_rows_")]

    def family_names(self, pattern):
        """The family kernels a pattern names, <t> being any weight type, as [(kernel, type)]."""
        return [(n.replace("<t>", w), w) for n in names_of(pattern) for w in (self.types if "<t>" in n else [""]) if n.replace("<t>", w) in self.family_owned]

    def op_cards(self, op):
        """The cards every row of a plan op needs, by ROW_CARDS, or None for no op, an op without rows or rows that need other cards or none."""
        rows = [r for r in self.tables.rows if r["op"] == op]
        need = [frozenset(ROW_CARDS.get(f, "?" + f) for f in re.findall(r"k\w+", r["properties"])) for r in rows]
        return set(need[0]) if need and len(set(need)) == 1 and need[0] and not any(c.startswith("?") for c in need[0]) else None

    def problems(self):
        """[(file, name, why)]: kernels without an owner, owners without their kernel, and rows or families without their words."""
        t, out = self.tables, []
        for n, (path, _) in self.defined.items():
            if n not in t.names:
                out.append((path, n, "a kernel the source defines and kKernelRows does not name, so nothing launches it"))
        for n in t.names:
            if n not in self.defined:
                out.append((IDS, n, "kKernelRows names it and no device source defines it"))
        for n, (path, conds) in self.defined.items():
            out += [(path, "%s %s" % (n, c), "a condition the CARDS table has no cards for") for c in conds if c not in CARDS]
        listed = {}
        for kind in ("base", "shape", "form"):
            for op, _, patterns in self.ops[kind]:
                if kind == "form":
                    out.append((OPS, patterns[0], "a form line: a kernel the backend's code picks outside the kernel plan, which takes a row of it"))
                for n in (n for p in patterns for n in names_of(p)):
                    listed[n] = kind
                    if n not in t.names:
                        out.append((OPS, n, "a %s line names it and kKernelRows does not" % kind))
                    elif n in self.row_owned or n in self.family_owned:
                        out.append((OPS, n, "a %s line names it and a plan row or a type family owns it" % kind))
                    elif kind != "form" and self.defined.get(n, ("", ()))[1] and self.op_cards(self.ops["serves"].get(n)) != {CARDS.get(c, c) for c in self.defined[n][1]}:
                        out.append((OPS, n, "a %s line names a kernel only some cards build (%s), which takes a row of the kernel plan, or a shape line naming the op whose rows all need those cards" % (kind, "; ".join(CARDS.get(c, c) for c in self.defined[n][1]))))
        out += [(OPS, "%s %s" % (n, op), "a shape line names a plan op that has no rows") for n, op in self.ops["serves"].items() if op not in {r["op"] for r in t.rows}]
        for n in t.names:
            if n not in listed and n not in self.row_owned and n not in self.family_owned:
                out.append((IDS, n, "no plan row, type family or base op owns it: a faster kernel takes a row of the kernel plan, an op's own kernel a line of " + OPS))
        told = {n for _, _, patterns in self.ops["family"] for p in patterns for n, _ in self.family_names(p)}
        out += [(OPS, n, "a type family's kernel no family line describes") for n in sorted(self.family_owned - told)]
        words = {kind: {name for name, _, _ in self.ops[kind]} for kind in ("op", "pick", "rule", "flag")}
        for path, rows in ((CORE, t.rows), (VULKAN, t.vulkan_rows)):
            for r in rows:
                at = "%s:%d" % (r["op"], r["at"])
                out += [(path, "%s %s" % (at, k), "the row names a kernel the backend has not") for k in r["needs"] + r["built"] if k not in t.name]
                needed = {"op": [r["op"]], "pick": [r["pick"]], "rule": [r["also"]] if r["also"] else [], "flag": re.findall(r"k[A-Z]\w*", r["flags"])}
                out += [(OPS, "%s %s" % (kind, w), "%s row %s has no words for it" % ("Vulkan" if path == VULKAN else "GPU", at)) for kind in needed for w in needed[kind] if w not in words[kind]]
        return out
