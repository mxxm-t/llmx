"""Holds a change's compiled kernels to main's (docs/TESTS.md, Compiled-code compare).

    python -X utf8 tools/code_compare.py shaders MAIN_BUILD HEAD_BUILD
    python -X utf8 tools/code_compare.py cuda --image IMAGE --work DIR MAIN HEAD

`shaders` compares the generated SPIR-V of two build trees by name and content.
`cuda` compiles the CUDA units of two commits to PTX and judges every kernel; it needs Linux, root, docker and a C compiler, and no GPU.
The last line is the verdict, and the exit status is 0 only for GREEN: an empty list, a missing text and a run over a part of the units are not.
"""

import argparse
import collections
import concurrent.futures
import filecmp
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHADER_DIRS = ("generated/vulkan", "generated/handoff")

# cicc's text depends on its addresses, so each arm is compiled from three folders whose paths differ in length, and main twice from the first.
STATES = {"1": "a", "2": "b" * 60, "3": "c" * 180}
AGAIN = "1 again"
ARMS = [("main", s) for s in STATES] + [("main", AGAIN), ("plant", "1")] + [("head", s) for s in STATES]
# Each unit's planted change: the place, what is replaced there, and the kernels whose code must show it.
PLANTS = {
    "int16": (r"const unsigned long long blocks = nin / 32, row_bytes = nin / KT::values \* LB;", ("nin / 32", "nin / 31"),
              ("llmx_q4_0_routed_tile16", "llmx_iq2_xs_routed_mid16")),
    "f32": (r"sl = blockIdx\.x % nslice, start = sl \* slice,", ("sl * slice,", "sl * slice + 1,"), ("llmx_argmax_slices",)),
}


class Red(Exception):
    """The compare cannot be made, or shows a difference no kernel is named for."""


class Void(Exception):
    """The compare shows nothing: main does not repeat itself, or a planted change is not seen."""


def digest(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode("utf-8", "surrogateescape")).hexdigest()


def digest_file(path):
    with open(path, "rb") as f:
        return digest(f.read())


def read(path):
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write(text)


# Shaders

def shader_files(build):
    """The generated shader files of a build tree, name to content hash."""
    found = {}
    for top in SHADER_DIRS:
        for folder, _, names in os.walk(os.path.join(build, top)):
            for name in names:
                path = os.path.join(folder, name)
                found[os.path.relpath(path, build).replace(os.sep, "/")] = digest_file(path)
    return found


def compare_shaders(main_build, head_build):
    main, head = shader_files(main_build), shader_files(head_build)
    if not main or not head:
        raise Red("%d and %d shader files: an empty list is no compare" % (len(main), len(head)))
    differ = sorted(name for name in set(main) | set(head) if main.get(name) != head.get(name))
    if differ:
        raise Red("%d of %d shader files differ: %s" % (len(differ), len(set(main) | set(head)), " ".join(differ)))
    return "%d shader files, all the same" % len(main)


# The preprocessed source

TOKEN = re.compile(r"""(?P<mark>^[ \t]*\#[ \t]+\d[^\n]*\n)|(?P<directive>^[ \t]*\#[^\n]*\n)|(?P<space>\s+)
    |(?P<string>\b(?:u8|u|U|L)?R"([^(\s]*)\(.*?\)\5"|"(?:[^"\\\n]|\\.)*"|(?<![0-9A-Za-z_])'(?:[^'\\\n]|\\.)*')
    |(?P<word>[A-Za-z_$][\w$]*)|(?P<number>\.?\d(?:[\w.]|'(?=\w)|(?<=[eEpP])[+-])*)|(?P<sign>.)""", re.M | re.S | re.X)
BLOCK = re.compile(r"""(?:inline\s+)?namespace\b[^{;()=]*(?:__attribute__\s*\(\(.*?\)\)[^{;()=]*)?\{|extern\s*"C(?:\+\+)?"\s*\{""", re.S)
ATTRIBUTES = {"__attribute__", "__attribute", "__declspec", "alignas"}
# Words no version of the language allows as a name; `final`, `override`, `requires` and the like are names in most places and must not stand here.
KEYWORDS = set("""asm auto bool char class const constexpr decltype double enum explicit extern float friend inline int long
    mutable noexcept private protected public register short signed sizeof static struct template thread_local
    true false typedef typename union unsigned using virtual void volatile wchar_t __inline __inline__ __extension__ __asm__ __restrict __restrict__""".split())
# Names the compiler looks up without the source writing them, as a range-for does.
IMPLICIT = {"begin", "end", "get", "tuple_size", "tuple_element"}


def nesting(text):
    return (text in ("(", "{", "[")) - (text in (")", "}", "]"))


def bare(tokens):
    """A definition's words and signs without its template heads and attributes, which name nothing it defines."""
    out, i = [], 0
    while i < len(tokens):
        kind, text = tokens[i][:2]
        following = tokens[i + 1][1] if i + 1 < len(tokens) else ""
        if (text == "template" and following == "<" and not out) or (text in ATTRIBUTES and following == "("):
            opening, closing = ("<", ">") if text == "template" else ("(", ")")
            depth = inner = 0
            while True:
                i += 1
                sign = tokens[i][1]
                if text == "template" and nesting(sign):
                    inner += nesting(sign)
                elif not inner:
                    depth += (sign == opening) - (sign == closing)
                    if not depth:
                        break
        elif kind != "directive":
            out.append((kind, text))
        i += 1
    return out


def is_function(tokens):
    """Whether the first brace outside parentheses opens a function's body and not a type's or a value's."""
    depth, called = 0, False
    for _, text in bare(tokens):
        if not depth and text in ("{", "operator"):
            return called or text == "operator"
        if not depth and text == "=":
            return False
        called |= not depth and text == "("
        depth += nesting(text)
    return False


def outline(tokens):
    """A definition's signs outside brackets, each bracket's inside left out, or None where an angle bracket stays open.

    Parentheses that can hold a declared name, as in `Word (name)`, become `(?)`, which no form that is read has."""
    out, inside, closing, angle, value = [], [], [], 0, False
    for kind, text in bare(tokens):
        if closing or nesting(text) > 0:
            if not closing and not angle:
                out.append({"(": "()", "[": "[]", "{": "{}"}[text])
                inside = []
            elif closing:
                inside.append(text)
            if nesting(text) > 0:
                closing.append(text)
            elif nesting(text) < 0:
                closing.pop()
                held = not closing and not angle and out[-1] == "()" and HELD.fullmatch(" ".join(inside[:-1]))
                if held and held["name"] not in KEYWORDS:
                    out[-1] = "(?)"
        elif angle or text == "<" and not value:
            angle += (text == "<") - (text == ">")
            if not angle:
                out.append("<>")
        elif text == ">" and not value and out[-1:] == ["-"]:
            out[-1] = "->"
        else:
            value = text == "=" or value and text != ","
            out.append('""' if kind == "string" else text)
    return None if angle or closing else " ".join(out)


# The forms whose names are read, each matched whole against an outline.
WORD = r"[A-Za-z_$][\w$]*"
NAMES = r"%s(?: <>)?(?: : : %s(?: <>)?)*" % (WORD, WORD)
CHAIN = "(?P<name>" + NAMES + ")"
TYPE = r'(?:(?:%s|<>|""|[:*&]) )+(?<!: )' % WORD
VALUE = r"(?: \[\])*(?: = .*| \{\})?"
RECORD = re.compile(r'(?:(?:%s|"") )*?(?:struct|class|union) (?P<name>%s(?: final)?)(?: :(?: (?:%s|<>|[:,]))+)?(?: \{\}(?P<more>.*?))? ;' % (WORD, NAMES, WORD))
FUNCTION = re.compile(TYPE + CHAIN + r" \(\)(?: const| noexcept(?: \(\))?)*(?: ->(?: (?:%s|<>|[:*&]))+)?(?: \{\}| ;| = (?:default|delete) ;)" % WORD)
VARIABLE = re.compile(TYPE + CHAIN + VALUE)
DECLARATOR = re.compile(r"(?:[*&] )*(?P<name>%s)" % WORD + VALUE)
HELD = re.compile(r"(?:[(*&] |(?:const|volatile) |(?:%s(?: < .* >)? : : )+\* )*(?P<name>%s)(?: (?:\((?! [*&])|[)\[\]]).*)?" % (WORD, WORD))


def names_of(tokens):
    """The names a definition defines, or None where its form is not one of those read whole; None keeps it in every kernel's cut."""
    text = outline(tokens)
    if text is None or re.search(r"\b(?:operator|namespace)\b", text):
        return None
    if re.match(r"using %s = " % WORD, text):
        return {text.split(" ")[1]}
    if re.search(r"\b(?:typedef|enum|using)\b", text):
        return {word for kind, word in bare(tokens) if kind == "word"} - KEYWORDS
    record, function = RECORD.fullmatch(text), FUNCTION.fullmatch(text)
    if record:
        found, more = [record], (record["more"] or "").strip()
        found += map(DECLARATOR.fullmatch, more.split(" , ") if more else ())
    elif function:
        found = [function]
    elif text.endswith(" ;"):
        one, *more = text[:-2].split(" , ")
        found = [VARIABLE.fullmatch(one), *map(DECLARATOR.fullmatch, more)]
    else:
        return None
    if None in found:
        return None
    names = {word for one in found for word in re.findall(WORD, one["name"])}
    return None if names & KEYWORDS else names


class Definition:
    def __init__(self, tokens, project):
        self.start, self.end, self.project = tokens[0][2], tokens[-1][3], project
        tokens = [t for t in tokens if t[0] not in ("mark", "space")]
        self.words = {t[1] for t in tokens if t[0] == "word"}
        texts = [t[1] for t in tokens]
        head = texts[:texts.index("{")] if "{" in texts else []
        checked = "static_assert" in texts[:3] or "_Static_assert" in texts[:3]
        names = None if tokens[0][0] == "directive" else set() if checked else names_of(tokens)
        self.always = names is None or bool(names & IMPLICIT)
        self.names = names or set()
        self.kernel = None
        if any(head[i] in ("__attribute__", "__attribute") and "global" in head[i + 1:i + 4] for i in range(len(head))):
            kernels = [n for n in self.names if n.startswith("llmx_")]
            if len(kernels) != 1:
                raise Red("a kernel's name is not read: " + " ".join(head)[:120])
            self.kernel = kernels[0]


class Unit:
    """A preprocessed unit by its top-level definitions, and what each kernel reaches of them by name."""

    def __init__(self, text):
        self.text = text
        self.definitions = list(self.split())
        self.by_name, self.kernels = {}, {}
        for i, d in enumerate(self.definitions):
            if d.kernel in self.kernels:
                raise Red("kernel %s is defined twice" % d.kernel)
            if d.kernel:
                self.kernels[d.kernel] = i
                continue
            for name in d.names:
                self.by_name.setdefault(name, []).append(i)
        if not self.kernels:
            raise Red("a unit without a kernel")

    def split(self):
        tokens = [(m.lastgroup, m[0], m.start(), m.end()) for m in TOKEN.finditer(self.text)]
        file, first, depth, blocks, entered = "", None, 0, 0, 0
        for i, (kind, text, start, end) in enumerate(tokens):
            if kind == "mark":
                named = re.search(r'"([^"]*)"', text)
                file = named[1] if named else file
                continue
            if first is None:
                if start < entered or kind == "space" or text == ";":
                    continue
                if text == "}":
                    blocks -= 1
                    if blocks < 0:
                        raise Red("a brace closes nothing at %d" % start)
                    continue
                block = BLOCK.match(self.text, start)
                if block:
                    blocks, entered = blocks + 1, block.end()
                    continue
                first, depth, project = i, 0, "src/" in file
            depth += nesting(text)
            done = kind == "directive" and first == i or not depth and text == ";"
            if not depth and text == "}":
                after = i + 1
                while after < len(tokens) and tokens[after][0] in ("mark", "space"):
                    after += 1
                done = (after == len(tokens) or tokens[after][1] not in (";", ",", "=")) and is_function([t for t in tokens[first:i + 1] if t[0] not in ("mark", "space")])
            if done:
                yield Definition(tokens[first:i + 1], project)
                first = None
        if first is not None or blocks:
            raise Red("a unit ends inside a definition")

    def reached(self, kernel):
        """The definitions the kernel can reach: every one that has a name used on the way, all overloads and specializations included."""
        todo = [self.kernels[kernel]] + [i for i, d in enumerate(self.definitions) if d.always and not d.kernel]
        seen, words = set(todo), set()
        while todo:
            fresh = self.definitions[todo.pop()].words - words
            words |= fresh
            more = {i for word in fresh for i in self.by_name.get(word, ())} - seen
            seen |= more
            todo += more
        return seen

    def cut(self, kernel):
        """The unit without the project's definitions the kernel cannot reach, without line markers and blank lines."""
        keep, out, at = self.reached(kernel), [], 0
        for i, d in enumerate(self.definitions):
            if d.project and i not in keep:
                out.append(self.text[at:d.start] + "\n")
                at = d.end
        lines = "".join(out + [self.text[at:]]).split("\n")
        return "".join(line.rstrip() + "\n" for line in lines if line.strip() and not re.match(r"[ \t]*#[ \t]+\d", line))


# The compiled text

UNIT_HASH = re.compile(r"(_gpu_)[0-9a-f]{8}(?=_|\d)")
# The number a function has in its unit, as the labels of its blocks and its stack carry it.
PLACE = re.compile(r"(?<![\w$])(\$L__BB(?=\d+_\d)|__local_depot(?=\d+\b))(\d+)")
HEADER = (".version", ".target", ".address_size")
PTX_FUNCTION = re.compile(r"(?:\.[a-z]+\s+)*\.(entry|func)\b\s*(?:\([^)]*\)\s*)?([\w$]+)?")
PTX_GLOBAL = re.compile(r"[^=;\[]*?([\w$]+)\s*[\[=;]")


class Ptx:
    """A compiled text's items by name, each by the hash of its bytes with the unit's hash and the function's place masked, and what each names."""

    def __init__(self, path):
        if not os.path.isfile(path):
            raise Red("missing text " + path)
        self.path, self.kernels, items = path, set(), {}
        for name, declared, text in self.items(UNIT_HASH.sub(r"\1", read(path))):
            if (name, declared) in items:
                raise Red("%s stands twice in %s" % (name, path))
            items[name, declared] = text
        missing = [h for h in HEADER if (h, False) not in items]
        if missing or not self.kernels:
            raise Red("no %s in %s" % (missing[0] if missing else "kernel", path))
        named = {name for name, _ in items if name not in self.kernels and name not in HEADER}
        self.hash, self.names = {}, {}
        for name in {n for n, _ in items}:
            text = items.get((name, True), "") + "\n" + items.get((name, False), "")
            # Labels of two numbers are not one function's place, so such an item is compared as it stands.
            one = len({m[2] for m in PLACE.finditer(text)}) == 1
            self.hash[name] = digest(PLACE.sub(r"\1#", text) if one else text)
            self.names[name] = set(re.findall(r"[\w$]+", text)) & named if name not in HEADER else set()

    def items(self, text):
        lines, kind = [], None
        for line in text.split("\n"):
            if not lines:
                if not line.strip() or line.lstrip().startswith("//"):
                    continue
                if not line.startswith("."):
                    raise Red("unread line in %s: %s" % (self.path, line[:80]))
                kind = "function" if PTX_FUNCTION.match(line) else "header" if line.split()[0] in HEADER else "global"
                body = False
            lines.append(line)
            if kind == "function":
                body |= line == "{"
                done = line == "}" if body else line.endswith(";") and not line.startswith(("\t", ".pragma"))
            else:
                done = kind == "header" or line.endswith(";")
            if not done:
                continue
            item, lines = "\n".join(lines), []
            found = None if kind == "header" else (PTX_FUNCTION if kind == "function" else PTX_GLOBAL).match(item)
            name = item.split()[0] if kind == "header" else found and found[found.lastindex or 0]
            if not name or kind == "function" and not found[2]:
                raise Red("unnamed item in %s: %s" % (self.path, item[:80]))
            if kind == "function" and found[1] == "entry":
                self.kernels.add(name)
            yield name, kind == "function" and not body, item
        if lines:
            raise Red("cut-off text " + self.path)

    def reached(self, kernel):
        """The header and every function and table the kernel names, directly or through what it names."""
        seen, todo = set(HEADER), [kernel]
        while todo:
            for name in self.names[todo.pop()] - seen:
                seen.add(name)
                todo.append(name)
        return seen

    @functools.cached_property
    def opcodes(self):
        """How often each opcode stands in each function; the file is read again, since only a RED row asks."""
        return {name: collections.Counter(re.findall(r"^\s+(?:@!?%\w+\s+)?([a-z_][\w.]*)", text, re.M))
                for name, declared, text in self.items(UNIT_HASH.sub(r"\1", read(self.path))) if not declared}

    def counts(self, kernel):
        return sum((self.opcodes.get(name, collections.Counter()) for name in {kernel} | self.reached(kernel)), collections.Counter())

    def code(self, kernel):
        """The hash of a kernel's text with all it reaches."""
        return digest("".join(name + self.hash[name] for name in [kernel] + sorted(self.reached(kernel) - {kernel})))


# The rule

def judge_reached(kernel, main, head):
    """For a kernel of equal source: all it reaches in any whole text must have, in every whole text of head, a text that is one of main's."""
    if any(kernel not in text.kernels for text in main + head):
        return "RED same source, a whole text without the kernel"
    names = sorted(set().union(*(text.reached(kernel) for text in main + head)))
    for name in names:
        ours = {text.hash.get(name) for text in main} - {None}
        theirs = {text.hash.get(name) for text in head}
        if not ours:
            return "RED same source, %s is in head only" % name
        if None in theirs:
            return "RED same source, %s is missing in a text of head" % name
        if theirs - ours:
            return "RED same source, %s has a text in head that is none of main's" % name
    called = [name for name in names if name not in HEADER]
    return "green same source, the compiler's own variation, not byte equal; reaches " + (" ".join(called) or "nothing outside itself")


def describe(kernel, kind, main, head):
    """A line for each different text of a kernel: its hash, the states that gave it, its file and the opcodes it counts otherwise than main's first."""
    given, lines = {}, []
    for arm, texts in (("main", main), ("head", head)):
        for state, text in zip(STATES, texts):
            given.setdefault(text.code(kernel), (text, []))[1].append("%s %s" % (arm, state))
    before = main[0].counts(kernel)
    for code, (text, states) in given.items():
        now = text.counts(kernel)
        moved = ", ".join("%s %d to %d" % (op, before[op], now[op]) for op in sorted(before | now) if before[op] != now[op])
        lines.append("\n    %s text %s of %s%s (%s): %s" % (kind, code, ", ".join(states), "" if states[0].startswith("main") else ", none of main's", text.path, moved or "the same opcode counts"))
    return "".join(lines)


def judge_unequal(kernel, units, main, head, compile_unit):
    """A kernel whose texts are not equal state by state: by its cut source, or by its cut and whole texts where that changed."""
    cut = {arm: units[arm].cut(kernel) for arm in ("main", "head")}

    def code(arm, state):
        text = Ptx(compile_unit(cut[arm], state))
        if kernel not in text.kernels:
            raise Red("a cut unit without a text of the kernel")
        return text

    try:
        if cut["main"] == cut["head"]:
            code("main", "1")
            return judge_reached(kernel, main, head)
        ours, theirs = ([code(arm, state) for state in STATES] for arm in ("main", "head"))
    except Red as e:
        return "RED cut unit: %s" % e
    kinds = ("cut", ours, theirs), ("whole", main, head)
    for kind, before, now in kinds:
        if {text.code(kernel) for text in now} - {text.code(kernel) for text in before}:
            return "RED changed source, a %s text of head is none of main's" % kind + "".join(describe(kernel, *each) for each in kinds)
    return "green changed source, every cut and whole text of head is one of main's"


def judge(units, texts, witnesses, altered, compile_unit):
    """The row of every kernel. `units` holds main and head, `texts` a path for each of ARMS, and `compile_unit(source, state)` gives the path of a text."""
    if set(texts) != set(ARMS):
        raise Red("not every arm has a text")
    ptx = {arm: Ptx(path) for arm, path in texts.items()}
    for (arm, state), text in ptx.items():
        differ = text.kernels ^ set(units["head" if arm == "head" else "main"].kernels)
        if differ:
            raise Red("the kernels of %s in state %s are not its source's: %s" % (arm, state, " ".join(sorted(differ))))
    if not filecmp.cmp(texts["main", "1"], texts["main", AGAIN], shallow=False):
        raise Void("main's two texts of state 1 differ")
    main, head = ([ptx[arm, state] for state in STATES] for arm in ("main", "head"))
    planted = ptx["plant", "1"]
    if not witnesses:
        raise Void("no kernel has to show the planted change")
    for kernel in witnesses:
        if kernel not in planted.kernels or planted.code(kernel) in {text.code(kernel) for text in main}:
            raise Void("the planted change is not seen in " + kernel)
    rows = {}
    for kernel in sorted(main[0].kernels | head[0].kernels):
        if kernel not in altered and (kernel in main[0].kernels) != (kernel in head[0].kernels):
            rows[kernel] = "RED only in " + ("main" if kernel in main[0].kernels else "head")
            continue
        if (kernel in main[0].kernels) != (kernel in head[0].kernels):
            rows[kernel] = "named as altered, only in " + ("main" if kernel in main[0].kernels else "head")
            continue
        equal = [t.code(kernel) for t in main] == [t.code(kernel) for t in head]
        if kernel in altered:
            rows[kernel] = "named as altered, " + ("equal" if equal else "differs")
        else:
            rows[kernel] = "green equal" if equal else judge_unequal(kernel, units, main, head, compile_unit)
    # An item no kernel reaches cannot run, and is held to main's texts all the same.
    loose = [{name: text.hash[name] for name in set(text.hash) - text.kernels - set().union(*map(text.reached, text.kernels))} for text in main + head]
    for name in sorted(set().union(*loose)):
        if {text.get(name) for text in loose[len(main):]} - {text.get(name) for text in loose[:len(main)]}:
            rows["(unreached) " + name] = "RED a text in head that is none of main's"
    return rows


def unseen(altered, compared):
    """The names of `altered` that no compared unit of either commit has; a target may leave a kernel out, a whole run may not."""
    return sorted(set(altered).difference(*(unit.kernels for units in compared for unit in units.values())))


def unbuilt(altered, built):
    """A line for each name of `altered` that a unit has on some targets alone, with those where neither commit builds it. `built` holds the kernels of each unit and target."""
    lines = []
    for kernel in altered:
        for unit in sorted({name.split("-")[0] for name in built}):
            has = {name.split("-")[1]: kernel in kernels for name, kernels in built.items() if name.split("-")[0] == unit}
            if any(has.values()) and not all(has.values()):
                lines.append("altered, not built: %s: %s" % (kernel, " ".join("sm_" + target for target in has if not has[target])))
    return lines


def verdict(rows):
    red = sorted(name for name, row in rows.items() if row.startswith("RED"))
    return "RED" if red or not rows else "GREEN"


# The compiler

STEADY = "steady: every mapping placed"
PREPROCESS = r"""set -e; cd /tree
for t in $TARGETS; do for u in $UNITS; do
  k=src/backends/gpu/kernels/$u.gpu; o=/out/$u-$t
  nvcc -ptx --dryrun $FLAGS --gpu-architecture=sm_$t -Isrc $k -o /out/never.ptx > $o.steps 2>&1
  eval "$(grep '^#\$ gcc ' $o.steps | head -1 | sed 's/^#\$ //; s/ -o "[^"]*" *$//') -o $o.ii"
  grep '^#\$ "\$CICC_PATH/cicc"' $o.steps | head -1 | sed -E 's/^#\$ "\$CICC_PATH\/cicc" +//; s/ +"[^"]*\.cpp1\.ii" +-o "[^"]*" *$//; s#(/tmp/)?tmpxft_[0-9a-f]+_#tmpxft_00000001_#g' > $o.args
  test -s $o.ii; test -s $o.args
done; done"""
TOOLCHAIN = r"""set -e; n=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")/nvvm; mkdir /out/lib /out/libdevice
cp -L $n/bin/cicc /out/; cp -L $n/libdevice/libdevice.*.bc /out/libdevice/
for f in $(ldd $n/bin/cicc | grep -o '/[^ ]*'); do cp -L $f /out/lib/; done"""


def tree_build(tree):
    """The flags, units and targets of the CUDA kernels as the tree's own build names them."""
    cmake, nvcc = read(os.path.join(tree, "CMakeLists.txt")), read(os.path.join(tree, "cmake", "nvcc.cmake"))
    flags = re.search(r"COMMAND \$\{NVCC\} (.*?) --threads", nvcc)
    units = re.search(r"set\(LLMX_CUDA_OBJECTS\)\s*foreach\(kernel ([\w ]+)\)", cmake)
    targets = re.search(r'set\(LLMX_CUDA_DEFAULT_ARCHS "([\d;]+)"\)', cmake)
    if not flags or not units or not targets or "$" in flags[1]:
        raise Red("the CUDA build of %s is not read" % tree)
    return flags[1], units[1].split(), targets[1].split(";")


def plant(text, unit):
    """The unit with its planted change."""
    if unit not in PLANTS:
        raise Void("no planted change is written for the unit " + unit)
    place, change, _ = PLANTS[unit]
    found = list(re.finditer(place, text))
    if len(found) != 1:
        raise Void("the place of the planted change stands %d times in %s" % (len(found), unit))
    start, end = found[0].span()
    return text[:start] + text[start:end].replace(*change) + text[end:]


class Compiler:
    """The image's own cicc, run outside the container with fixed addresses and counted clocks, since docker refuses the call that turns address randomisation off."""

    def __init__(self, image, work):
        self.image, self.work = image, os.path.abspath(work)
        self.home = os.path.join(self.work, "toolchain")
        self.steady = os.path.join(self.work, "steady_process.so")
        os.makedirs(os.path.join(self.work, "texts"), exist_ok=True)
        fresh = tempfile.mkdtemp(dir=self.work)
        self.docker(TOOLCHAIN, fresh)
        if not os.path.exists(self.home):
            os.rename(fresh, self.home)
        elif self.hashes(fresh) != self.hashes(self.home):
            raise Red("%s is not the image's toolchain" % self.home)
        else:
            shutil.rmtree(fresh)
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", self.steady, os.path.join(ROOT, "tools", "steady_process.c")], check=True)
        self.key = [self.hashes(self.home), digest_file(self.steady), os.uname().release]

    @staticmethod
    def hashes(folder):
        return {os.path.relpath(os.path.join(at, name), folder): digest_file(os.path.join(at, name)) for at, _, names in os.walk(folder) for name in names}

    def docker(self, script, out, *options):
        run = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", out + ":/out", *options, "--entrypoint", "bash", self.image, "-c", script],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode:
            raise Red("the image's step failed: " + run.stdout[-400:])

    def preprocess(self, tree, out, build, units, targets):
        self.docker(PREPROCESS, out, "-v", tree + ":/tree:ro", "-e", "FLAGS=" + build[0], "-e", "UNITS=" + " ".join(units), "-e", "TARGETS=" + " ".join(targets))

    def command(self, args, folder):
        loader = next(name for name in os.listdir(self.home + "/lib") if name.startswith("ld-"))
        quoted = {k: shlex.quote(v) for k, v in {"home": self.home, "steady": self.steady, "folder": folder, "loader": self.home + "/lib/" + loader}.items()}
        return ("prlimit --stack=8388608: setarch %s -R env -i PATH=/usr/bin:/bin TMPDIR={folder} NVVMIR_LIBRARY_DIR={home}/libdevice LD_PRELOAD={steady} "
                "{loader} --library-path {home}/lib {home}/cicc %s {folder}/in.ii -o out.ptx" % (os.uname().machine, args.replace("{", "{{").replace("}", "}}"))).format(**quoted)

    def compile(self, source, args, state):
        """The path of the source's text in a state; a text is kept under the hash of all that makes it and compiled once."""
        folder = os.path.join(self.work, "state", STATES[state.split()[0]])
        command = self.command(args, folder)
        kept = os.path.join(self.work, "texts", digest(json.dumps([self.key, command, state, digest(source)])) + ".ptx")
        if os.path.exists(kept):
            return kept
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.work) as own:
            write(own + "/in.ii", source)
            # A mount of its own gives every compile of a state the same path. cicc's temporary file goes there too.
            step = "mount --bind %s %s && cd %s && exec %s" % (*map(shlex.quote, (own, folder, folder)), command)
            run = subprocess.run(["unshare", "-m", "bash", "-c", step], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            if run.returncode or STEADY not in run.stdout or not os.path.exists(own + "/out.ptx"):
                raise Red("cicc gave %d: %s" % (run.returncode, run.stdout[-300:]))
            os.replace(own + "/out.ptx", kept)
        return kept


def compare_cuda(o):
    os.makedirs(o.work, exist_ok=True)
    compiler = Compiler(o.image, o.work)
    altered = read(o.altered).split() if o.altered else []
    compared = []
    built = {}
    bad = 0
    with tempfile.TemporaryDirectory(dir=compiler.work) as inputs, concurrent.futures.ThreadPoolExecutor(o.jobs) as pool:
        builds = {}
        for arm in ("main", "head"):
            tree, out = os.path.join(inputs, arm, "tree"), os.path.join(inputs, arm, "out")
            os.makedirs(tree)
            os.makedirs(out)
            commit = subprocess.run(["git", "-C", o.repo, "rev-parse", "--verify", getattr(o, arm) + "^{commit}"], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
            archive = subprocess.run(["git", "-C", o.repo, "archive", commit, "src", "cmake", "CMakeLists.txt"], check=True, stdout=subprocess.PIPE).stdout
            subprocess.run(["tar", "-x", "-C", tree], input=archive, check=True)
            builds[arm] = tree_build(tree)
            compiler.preprocess(tree, out, builds[arm], o.units or builds[arm][1], o.targets or builds[arm][2])
            print("%s is %s" % (arm, commit), flush=True)
        if builds["main"] != builds["head"]:
            raise Red("the two builds' flags, units or targets differ: %s" % builds)
        every = ["%s-%s" % (u, t) for u in builds["main"][1] for t in builds["main"][2]]
        chosen = ["%s-%s" % (u, t) for u in o.units or builds["main"][1] for t in o.targets or builds["main"][2]]
        work = {}
        for name in chosen:
            source = {arm: read("%s/%s/out/%s.ii" % (inputs, arm, name)) for arm in builds}
            args = [read("%s/%s/out/%s.args" % (inputs, arm, name)).strip() for arm in builds]
            if args[0] != args[1]:
                raise Red("the command lines of %s differ" % name)
            if source["main"] == source["head"]:
                work[name] = None
                continue
            source["plant"] = plant(source["main"], name.split("-")[0])
            work[name] = source, args[0], {arm: pool.submit(compiler.compile, source[arm[0]], args[0], arm[1]) for arm in ARMS}
        for name in chosen:
            if work[name] is None:
                print("%s GREEN, the two inputs are byte equal and nothing is compiled" % name, flush=True)
                built[name] = set(Unit(read("%s/main/out/%s.ii" % (inputs, name))).kernels) if altered else set()
                continue
            source, args, texts = work.pop(name)
            try:
                units = {arm: Unit(source[arm]) for arm in builds}
                compared.append(units)
                built[name] = {kernel for unit in units.values() for kernel in unit.kernels}
                witnesses = [k for k in PLANTS[name.split("-")[0]][2] if k in units["main"].kernels]
                rows = judge(units, {arm: text.result() for arm, text in texts.items()}, witnesses, altered, lambda cut, state: compiler.compile(cut, args, state))
            except (Red, Void) as e:
                print("%s %s, %s" % (name, type(e).__name__.upper(), e), flush=True)
                bad += 1
                continue
            for kernel, row in rows.items():
                if row != "green equal":
                    print("  %s %s: %s" % (name, kernel, row))
            print("%s %s, %d of %d rows equal" % (name, verdict(rows), list(rows.values()).count("green equal"), len(rows)), flush=True)
            bad += verdict(rows) != "GREEN"
    for line in unbuilt(altered, built):
        print(line, flush=True)
    if unseen(altered, compared):
        raise Red("named as altered, in no compared unit of either commit: " + " ".join(unseen(altered, compared)))
    if bad:
        raise Red("%d of %d units" % (bad, len(chosen)))
    if set(every) - set(chosen):
        raise Red("only a part of the units, %d of %d, was compared" % (len(set(every) & set(chosen)), len(every)))
    return "%d units" % len(every)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    shaders = commands.add_parser("shaders", help="compare the generated SPIR-V of two build trees")
    shaders.add_argument("main")
    shaders.add_argument("head")
    cuda = commands.add_parser("cuda", help="compare the CUDA kernels of two commits")
    cuda.add_argument("main")
    cuda.add_argument("head")
    cuda.add_argument("--image", required=True, help="the build image, whose nvcc and cicc are used")
    cuda.add_argument("--work", required=True, help="folder for the toolchain and the kept texts; its path is part of what is compiled")
    cuda.add_argument("--repo", default=ROOT)
    cuda.add_argument("--altered", help="file of the kernels the change means to alter, written before the run")
    cuda.add_argument("--units", nargs="+", help="a part of the units, for a trial: the verdict stays RED")
    cuda.add_argument("--targets", nargs="+", help="a part of the targets, for a trial: the verdict stays RED")
    cuda.add_argument("--jobs", type=int, default=4, help="compiles at once")
    o = parser.parse_args(argv)
    try:
        print("GREEN: " + (compare_shaders(o.main, o.head) if o.command == "shaders" else compare_cuda(o)))
        return 0
    except (Red, Void) as e:
        print("%s: %s" % (type(e).__name__.upper(), e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
