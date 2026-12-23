"""The runtime names no architecture: outside the modules under src/model/arch/, no file of the runtime, the loader, the passes, the server or the CLI names a registered architecture or a tensor, and neither does a header the modules share (docs/TESTS.md, the Arch boundary entry).

The registered names are read from src/model/arch/registry.hpp. Modules are the headers it includes, headers under src/model/arch/ that implement Architecture and the drafter graphs DRAFTER_GRAPHS lists; the rest are shared.
A listed drafter graph must declare struct Drafter and be included only under src/model/arch/.
A drafter part DRAFTER_PARTS lists is shared and read as such, but may append a sidecar's tensor names to a prefix its module gives; two modules must include it, and nothing outside src/model/arch/.
A name counts wherever it stands as a word: in its own case anywhere, comments and strings included, and in any case outside a string, so a comment's "Qwen3" counts and a model id in a help text does not.
A tensor is a string literal that begins with "blk." or ends in ".weight" or ".bias".
The tokenizer is left out, since its pretokenizer names are keyed by the file's tokenizer and some match architecture names.
Standard library only; it reads the source tree and runs no binary.
"""
import glob
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)
REGISTRY = "src/model/arch/registry.hpp"
LAYERS = ("src/model/*.hpp", "src/inference/*.hpp", "src/server/*.hpp", "src/cli/*.cpp", "src/cli/*.hpp")
# Sidecar drafter graphs, which name their own files' tensors for the modules that include them; each must declare struct Drafter and be included only under src/model/arch/.
DRAFTER_GRAPHS = ("dflash.hpp",)
# Parts that the drafter graphs of several modules share, each the one owner of its sidecar format's tensor names.
DRAFTER_PARTS = ("dfly2.hpp",)
TOKENS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)


def table(text):
    """The body of the registry's table, kArchitectures."""
    m = re.search(r"kArchitectures\[\]\s*=\s*\{(.*?)\};", text, re.S)
    return m.group(1) if m else ""


def registered(text):
    """The names of the registry's table."""
    return re.findall(r'\{\s*"([^"]+)"\s*,', table(text))


def implements_architecture(text):
    """A concrete architecture declaration, ignoring comments and literals."""
    return bool(re.search(r'\bclass\s+\w+\s+(?:final\s+)?[:]\s*public\s+Architecture\b',
                          TOKENS.sub('', text)))


def declares_drafter(text):
    """A sidecar drafter's graph, which names its own file's tensors for the modules that pair it, ignoring comments and literals."""
    return bool(re.search(r'\bstruct\s+Drafter\s*\{', TOKENS.sub('', text)))


def includers(name, sources):
    """Each include of src/model/arch/`name` in `sources`, a map of path to text, as (path, line)."""
    include = re.compile(r'^[ \t]*#include\s+"model/arch/%s"' % re.escape(name), re.M)
    return [(path, text.count("\n", 0, m.start()) + 1) for path, text in sorted(sources.items()) for m in include.finditer(text)]


def module_of(path, registry):
    """The registered module a file under src/model/arch/ belongs to, its header or its directory, or None."""
    modules = {m.split("/")[0] for m in re.findall(r'#include\s+"model/arch/([^"]+)"', registry)}
    top = path[len("src/model/arch/"):].split("/")[0]
    return top if top in modules else None


def drafter_faults(sources, registry, graphs=DRAFTER_GRAPHS, parts=DRAFTER_PARTS):
    """Each listed drafter graph without struct Drafter, each listed part that fewer than two modules include, and each include of either outside src/model/arch/."""
    out = []
    for name in graphs + parts:
        path, users = "src/model/arch/" + name, includers(name, sources)
        if name in graphs and not declares_drafter(sources[path]):
            out.append((path, 1, "no struct Drafter, so it is shared"))
        if name in parts and len({module_of(p, registry) for p, _ in users if p.startswith("src/model/arch/")} - {None}) < 2:
            out.append((path, 1, "a sidecar's tensors for fewer than two modules, so they belong in the module"))
        out += [(p, n, "an include of the drafter header " + name) for p, n in users if not p.startswith("src/model/arch/")]
    return out


def shared(text):
    """Headers that are neither registered modules, an Architecture implementation awaiting registration nor a listed drafter graph."""
    modules = set(re.findall(r'#include\s+"model/arch/([^"/]+\.hpp)"', text))
    paths = []
    for p in glob.glob(os.path.join(ROOT, "src/model/arch/*.hpp")):
        if os.path.basename(p) in modules | {os.path.basename(REGISTRY)} | set(DRAFTER_GRAPHS):
            continue
        with open(p, encoding="utf-8") as f:
            if not implements_architecture(f.read()):
                paths.append(p)
    return sorted(paths)


def findings(path, text, names, part=False):
    """Each registered name and tensor literal in `text`, as (path, line, what), in the order they stand.

    A drafter part (`part`) may append a tensor's name to a prefix it is given, but not name a whole tensor or a block."""
    out = []
    line = lambda pos: text.count("\n", 0, pos) + 1
    unquoted = TOKENS.sub(lambda m: " " * len(m.group(0)) if m.group(0)[0] in "\"'" else m.group(0), text)
    for name in names:
        word = r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(name)
        at = {m.start() for m in re.finditer(word, text)} | {m.start() for m in re.finditer(word, unquoted, re.I)}
        out += [(pos, "the architecture " + name) for pos in at]
    for m in TOKENS.finditer(text):
        token = m.group(0)
        if token.startswith('"'):
            value = token[1:-1]
            appended = part and re.search(r"\w\s*\+\s*$", text[:m.start()])
            if value.startswith("blk.") or value.endswith((".weight", ".bias")) and not appended:
                out.append((m.start(), "the tensor " + token))
    return [(path, line(pos), what) for pos, what in sorted(out)]


def self_test(text, names):
    """The check finds what it is for, and not a name inside a longer word, a tensor name in a comment or a model id in a string; and it read every row of the table."""
    assert implements_architecture('class NewModel final : public Architecture {};')
    assert implements_architecture('class NewModel : public Architecture {};')
    assert not implements_architecture('// class NewModel : public Architecture {};\nvoid helper();')
    assert not implements_architecture('const char* x = "class NewModel : public Architecture {};";')
    assert not implements_architecture('class Helper : public Other {};')
    assert declares_drafter('struct Drafter {\n    int x;\n};')
    assert not declares_drafter('// struct Drafter {\nstruct Drafters {};\nconst char* s = "struct Drafter {";')
    planted = ('int x; // qwen3 in a comment\nf("blk.0.attn_q.weight"); g("output.weight"); h("a.bias");\n// "blk.1."\n'
               'int qwen3x = qwen3moe_count;\n// Qwen3\'s slots\nhelp("Qwen/Qwen3-0.6B");\n')
    got = [what for _, _, what in findings("planted", planted, ["qwen3", "qwen3moe"])]
    want = ["the architecture qwen3", 'the tensor "blk.0.attn_q.weight"', 'the tensor "output.weight"', 'the tensor "a.bias"',
            "the architecture qwen3"]
    assert got == want, "the boundary check's self-test found %s" % got
    part = 'f(last + "corr.up.weight");\ng("output.weight");\nh(last + "blk.0.up.weight");\n// Qwen3\'s stages\n'
    whole = [(2, 'the tensor "output.weight"'), (3, 'the tensor "blk.0.up.weight"'), (4, "the architecture qwen3")]
    assert [f[1:] for f in findings("part", part, ["qwen3"], True)] == whole
    assert [f[1:] for f in findings("shared", part, ["qwen3"])] == [(1, 'the tensor "corr.up.weight"')] + whole
    registry = '#include "model/arch/a.hpp"\n#include "model/arch/b/model.hpp"\n'
    use = '#include "model/arch/part.hpp"\n'
    arch = "src/model/arch/"
    faults = lambda *users: [f[0] for f in drafter_faults(dict({arch + "part.hpp": ""}, **{u: use for u in users}), registry, (), ("part.hpp",))]
    assert faults(arch + "a.hpp", arch + "b/draft.hpp") == []
    assert faults(arch + "b/model.hpp", arch + "b/draft.hpp", arch + "blocks.hpp") == [arch + "part.hpp"]
    assert faults(arch + "a.hpp", arch + "b/draft.hpp", "src/model/runtime.hpp") == ["src/model/runtime.hpp"]
    rows = len(re.findall(r"^\s*\{", table(text), re.M))
    assert names and len(names) == rows, "%d architecture names read from the %d rows of %s" % (len(names), rows, REGISTRY)


def run():
    with open(os.path.join(ROOT, REGISTRY), encoding="utf-8") as f:
        text = f.read()
    names = registered(text)
    self_test(text, names)
    found = []
    paths = sorted({p for pattern in LAYERS for p in glob.glob(os.path.join(ROOT, pattern))} | set(shared(text)))
    for p in paths:
        with open(p, encoding="utf-8") as f:
            found += findings(os.path.relpath(p, ROOT).replace(os.sep, "/"), f.read(), names, os.path.basename(p) in DRAFTER_PARTS)
    sources = {}
    for p in glob.glob(os.path.join(ROOT, "src", "**", "*.*pp"), recursive=True):
        with open(p, encoding="utf-8") as f:
            sources[os.path.relpath(p, ROOT).replace(os.sep, "/")] = f.read()
    found += drafter_faults(sources, text)
    for path, n, what in found:
        print("  %s:%d names %s" % (path, n, what))
    print("arch-boundary: %d files, %d architecture names, %d findings" % (len(paths), len(names), len(found)))
    return not found


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
