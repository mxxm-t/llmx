"""The runtime names no architecture: outside the modules under src/model/arch/, no file of the runtime, the loader, the passes, the server or the CLI names a registered architecture or a tensor, and neither does a header the modules share (docs/TESTS.md, the Arch boundary entry).

The registered names are read from src/model/arch/registry.hpp. Modules are the headers it includes, headers under src/model/arch/ that implement Architecture and the drafter graphs DRAFTER_GRAPHS lists; the rest are shared.
A listed drafter graph must declare struct Drafter and be included only under src/model/arch/.
A drafter part DRAFTER_PARTS lists is shared and read as such, but may append a sidecar's tensor names to a prefix its module gives; two modules must include it, and nothing outside src/model/arch/.
A module part MODULE_PARTS lists, the one owner of what several modules read alike, is held to the same, may be included by files of registered modules alone and includes no registered module's header.
It may name the tail of a block's tensor where it appends it to the prefix its module gives, and again in a Hugging Face name row {"theirs", "ours"} whose second name is such a tail; a whole tensor name, a "blk." literal and an architecture's name in it stay findings.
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
# Parts of the modules themselves that several registered modules share, each the one owner of the tensors those modules read alike.
MODULE_PARTS = ("qwen_mixers.hpp",)
# A row of Hugging Face names: the name under a layer of theirs, then the tail it has in a block of ours.
NAME_ROW = re.compile(r'\{\s*"([^"\\\n]*)"\s*,\s*"([^"\\\n]*)"')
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


def include_faults(sources, registry, graphs=DRAFTER_GRAPHS, parts=DRAFTER_PARTS, module_parts=MODULE_PARTS):
    """Each listed drafter graph without struct Drafter, each listed part that fewer than two modules include, each include of any of them outside src/model/arch/, each include of a module part by a header that belongs to no registered module, and each registered module's header a module part includes."""
    out = []
    for name in graphs + parts + module_parts:
        path, users = "src/model/arch/" + name, includers(name, sources)
        if name in graphs and not declares_drafter(sources[path]):
            out.append((path, 1, "no struct Drafter, so it is shared"))
        if name in parts + module_parts and len({module_of(p, registry) for p, _ in users if p.startswith("src/model/arch/")} - {None}) < 2:
            out.append((path, 1, "a part of fewer than two modules, so it belongs in the module"))
        out += [(p, n, "an include of the modules' header " + name) for p, n in users if not p.startswith("src/model/arch/")
                or name in module_parts and not module_of(p, registry)]
        if name in module_parts:
            text = sources[path]
            out += [(path, text.count("\n", 0, m.start()) + 1, "the registered module's header " + m.group(1))
                    for m in re.finditer(r'^[ \t]*#include\s+"model/arch/([^"]+)"', text, re.M) if module_of("src/model/arch/" + m.group(1), registry)]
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


def findings(path, text, names, part=False, rows=False):
    """Each registered name and tensor literal in `text`, as (path, line, what), in the order they stand.

    A drafter part (`part`) may append a tensor's name to a prefix it is given, but not name a whole tensor or a block.
    A module part (`rows` too) may also name in a NAME_ROW a tail it appends elsewhere, beside the name under a layer it stands for."""
    out = []
    appended_at = lambda pos: part and re.search(r"\w\s*\+\s*$", text[:pos])
    tails = {m.group(0)[1:-1] for m in TOKENS.finditer(text) if m.group(0)[0] == '"' and appended_at(m.start())} if rows else set()
    in_row = {m.start(g) - 1 for m in NAME_ROW.finditer(text) if m.group(2) in tails and not m.group(1).startswith("model.") for g in (1, 2)}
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
            allowed = appended_at(m.start()) or m.start() in in_row
            if value.startswith("blk.") or value.endswith((".weight", ".bias")) and not allowed:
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
    mixers = ('f(pre + "q.weight");\nn = {{"attn.q_proj.weight", "q.weight"},\n{"head.weight", "output.weight"},\n{"model.q.weight", "q.weight"}};\n'
              'g("q.weight"); g("output.weight");\nh(pre + "blk.0.q.weight");\n// Qwen3\'s heads\n')
    kept = [(3, 'the tensor "head.weight"'), (3, 'the tensor "output.weight"'), (4, 'the tensor "model.q.weight"'), (4, 'the tensor "q.weight"'),
            (5, 'the tensor "q.weight"'), (5, 'the tensor "output.weight"'), (6, 'the tensor "blk.0.q.weight"'), (7, "the architecture qwen3")]
    assert [f[1:] for f in findings("module part", mixers, ["qwen3"], True, True)] == kept
    row = [(2, 'the tensor "attn.q_proj.weight"'), (2, 'the tensor "q.weight"')]
    assert [f[1:] for f in findings("drafter part", mixers, ["qwen3"], True)] == row + kept
    assert [f[1:] for f in findings("shared", mixers, ["qwen3"])] == [(1, 'the tensor "q.weight"')] + row + kept
    registry = '#include "model/arch/a.hpp"\n#include "model/arch/b/model.hpp"\n'
    use = '#include "model/arch/part.hpp"\n'
    arch = "src/model/arch/"
    faults = lambda lists, *users, text="": [f[0] for f in include_faults(dict({arch + "part.hpp": text}, **{u: use for u in users}), registry, (), *lists)]
    drafter, module = (("part.hpp",), ()), ((), ("part.hpp",))
    for lists in (drafter, module):
        assert faults(lists, arch + "a.hpp", arch + "b/draft.hpp") == []
        assert faults(lists, arch + "b/model.hpp", arch + "b/draft.hpp") == [arch + "part.hpp"]
        assert faults(lists, arch + "a.hpp", arch + "b/draft.hpp", "src/model/runtime.hpp") == ["src/model/runtime.hpp"]
    assert faults(drafter, arch + "b/model.hpp", arch + "b/draft.hpp", arch + "blocks.hpp") == [arch + "part.hpp"]
    assert faults(module, arch + "a.hpp", arch + "b/draft.hpp", arch + "blocks.hpp") == [arch + "blocks.hpp"]
    pair = (arch + "a.hpp", arch + "b/draft.hpp")
    assert faults(module, *pair, text='#include "model/arch/blocks.hpp"\n// #include "model/arch/a.hpp"\n') == []
    assert faults(module, *pair, text='#include "model/arch/b/model.hpp"\n') == [arch + "part.hpp"]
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
            name = os.path.relpath(p, ROOT).replace(os.sep, "/")
            rows = name in ["src/model/arch/" + part for part in MODULE_PARTS]
            found += findings(name, f.read(), names, rows or os.path.basename(p) in DRAFTER_PARTS, rows)
    sources = {}
    for p in glob.glob(os.path.join(ROOT, "src", "**", "*.*pp"), recursive=True):
        with open(p, encoding="utf-8") as f:
            sources[os.path.relpath(p, ROOT).replace(os.sep, "/")] = f.read()
    found += include_faults(sources, text)
    for path, n, what in found:
        print("  %s:%d names %s" % (path, n, what))
    print("arch-boundary: %d files, %d architecture names, %d findings" % (len(paths), len(names), len(found)))
    return not found


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
