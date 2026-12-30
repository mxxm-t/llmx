"""Dead code: what no product path reaches, found from the source in every job and from the linked binaries in a job of its own, the includes held to the layer order, and the names Windows' headers define kept out of the C++ sources.

The product is `llmx` and the tools in tools/; code only tests reach is a finding too, since it is kept for nothing the product does.
Each finding is keyed by its check, file and name, and held to tests/data/known_findings.txt, which a new finding, a count that differs and a listed one that no longer occurs all fail (AGENTS.md, Dead code and stale docs).
Standard library only; the linked check also needs Linux, GCC, GNU ld, binutils, CMake, the Vulkan headers and glslc.
"""
import argparse
import ast
import collections
import functools
import fnmatch
import http.client
import http.server
import io
import os
import re
import shutil
import shlex
import tempfile
import socket
import subprocess
import sys
import threading
import unittest.mock
import urllib.request
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import docs_check
import kernel_tables

# Several checks, and each planted copy of the tree, strip and read the same files, so both are remembered by the text.
code_of = functools.lru_cache(maxsize=None)(common.cpp_code)

# The checks the source reads, run by the suite in every job.
SOURCE_CHECKS = ("unused", "test-only", "override", "shader", "kernel", "flag", "python", "file", "program", "macro", "include", "windows")
# The checks of the linked binaries, run on their own build (`--linked`).
LINKED_CHECKS = ("linked-unreached", "linked-test-only")

CPP_SUFFIXES = (".hpp", ".cpp", ".h")


def cpp_files(texts, tops=("src", "tests", "tools")):
    return sorted(p for p in texts if p.endswith(CPP_SUFFIXES) and p.split("/")[0] in tops)


def rocm_kernels(texts):
    """The ROCm kernel sources CMake compiles: the stems in LLMX_ROCM_KERNELS and the modules the root file's ROCm blocks name by path, such as wave64.gpu."""
    cmake = "\n".join(re.findall(r"^if\(LLMX_HAS_BACKEND_ROCM\)\n(.*?)^(?:endif|else|elseif)\(", re.sub(r"#[^\n]*", "", texts["CMakeLists.txt"]), re.M | re.S))
    m = re.search(r"set\(LLMX_ROCM_KERNELS ([^)]*)\)", cmake)
    stems = set(m.group(1).split() if m else []) | set(re.findall(r"\$\{LLMX_GPU_KERNEL_DIR\}/(\w+)\.gpu", cmake))
    return sorted(p for p in ("src/backends/gpu/kernels/%s.gpu" % k for k in stems) if p in texts)


# ----------------------------------------------------------------------------------------------------------------------
# C++ tokens and the declarations at namespace, class and enum scope.

TOKEN = re.compile(r"""
 (?P<nl>\n)
|(?P<ws>[ \t\r\f\v]+|\\\r?\n)
|(?P<lit>""|'\ ')
|(?P<num>\.?[0-9](?:[0-9a-zA-Z_.]|[eEpP][+-])*)
|(?P<id>[A-Za-z_][A-Za-z0-9_]*)
|(?P<op>::|->|\+\+|--|<=|>=|==|!=|&&|\|\||<<=|>>=|[-+*/%&|^]=|<<|\.\.\.|[{}()\[\];,<>=+\-*/%&|^!~?:.\#@$])
""", re.X)

Tok = collections.namedtuple("Tok", "kind text line pp")

KEYWORDS = set("""alignas alignof and asm auto bool break case catch char char8_t char16_t char32_t class const consteval constexpr
constinit const_cast continue decltype default delete do double dynamic_cast else enum explicit export extern false float for friend
goto if inline int long mutable namespace new noexcept not nullptr operator or private protected public register reinterpret_cast
requires return short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef
typeid typename union unsigned using virtual void volatile wchar_t while override final __attribute__ __declspec __restrict
__forceinline""".split())


@functools.lru_cache(maxsize=None)
def lex(code):
    """Tokens of C++ `code` whose comments and literals `common.cpp_code` blanked; a preprocessor line's tokens carry pp=True."""
    toks, line, pos, start, in_pp = [], 1, 0, True, False
    n = len(code)
    while pos < n:
        m = TOKEN.match(code, pos)
        if not m:
            pos += 1
            continue
        kind, s = m.lastgroup, m.group(0)
        pos = m.end()
        if kind == "nl":
            line += 1
            in_pp, start = False, True
            continue
        if kind == "ws":
            line += s.count("\n")
            continue
        if s == "#" and start:
            in_pp = True
        start = False
        toks.append(Tok("id" if kind == "id" else "lit" if kind == "lit" else "op", s, line, in_pp))
    return toks


def skip_template(texts, k):
    """The index after a `template <...>` prefix starting at `k`, or `k` when there is none."""
    while k < len(texts) and texts[k] == "template" and k + 1 < len(texts) and texts[k + 1] == "<":
        depth = 0
        for m in range(k + 1, len(texts)):
            if texts[m] == "<":
                depth += 1
            elif texts[m] == ">":
                depth -= 1
                if depth == 0:
                    k = m + 1
                    break
        else:
            return len(texts)
    return k


def match_forward(texts, j, open_, close):
    depth = 0
    for k in range(j, len(texts)):
        if texts[k] == open_:
            depth += 1
        elif texts[k] == close:
            depth -= 1
            if depth == 0:
                return k
    return len(texts) - 1


class Declarations:
    """Every declaration at namespace, class and enum scope of a set of C++ files, and every identifier token that is not one."""

    def __init__(self, texts, files):
        self.decls = []          # dicts: name kind file line owner flags
        self.positions = set()   # (file, token index) of declared names
        self.macros = collections.defaultdict(list)   # name -> [(file, line, token index)]
        self.tested = collections.defaultdict(list)   # macro name -> [(file, line)] where a conditional tests it
        self.tokens = {}
        for f in files:
            self.tokens[f] = lex(code_of(texts[f]))
        for f in files:
            self.preprocessor(f)
        for f in files:
            self.scan(f)
        self.uses = collections.defaultdict(collections.Counter)   # name -> top directory -> count
        for f, toks in self.tokens.items():
            top = f.split("/")[0]
            include = False
            for i, t in enumerate(toks):
                if t.pp and t.text == "#":
                    include = i + 1 < len(toks) and toks[i + 1].text == "include"
                if t.kind != "id" or (f, i) in self.positions or (t.pp and include):
                    continue
                self.uses[t.text][top] += 1

    def preprocessor(self, f):
        toks = self.tokens[f]
        for i, t in enumerate(toks):
            if not (t.pp and t.text == "#") or i + 1 >= len(toks):
                continue
            d = toks[i + 1].text
            if d == "define" and i + 2 < len(toks) and toks[i + 2].kind == "id":
                self.macros[toks[i + 2].text].append((f, toks[i + 2].line, i + 2))
                self.positions.add((f, i + 2))
            elif d in ("if", "ifdef", "ifndef", "elif", "undef"):
                k = i + 2
                while k < len(toks) and toks[k].pp and toks[k].text != "#":
                    if toks[k].kind == "id" and toks[k].text != "defined":
                        self.tested[toks[k].text].append((f, toks[k].line))
                    k += 1

    def add(self, f, pair, kind, owner, flags=""):
        idx, tok = pair
        if (f, idx) in self.positions:
            return
        self.positions.add((f, idx))
        self.decls.append({"name": tok.text, "kind": kind, "file": f, "line": tok.line, "owner": owner or "", "flags": flags})

    def head(self, f, head, owner, ends_with):
        """One declaration statement at namespace or class scope, as (index, token) pairs."""
        texts = [t.text for _, t in head]
        if not texts or texts[0] in ("static_assert", "friend", "namespace"):
            return
        if texts[0] == "using":
            if len(texts) > 2 and texts[2] == "=" and head[1][1].kind == "id":
                self.add(f, head[1], "type", owner)
            return
        if texts[0] == "typedef":
            # An attribute's own words, before the name or behind it, are not the name.
            ids, k = [], 0
            while k < len(head):
                if texts[k] == "__attribute__" and texts[k + 1:k + 2] == ["("]:
                    k = match_forward(texts, k + 1, "(", ")")
                elif head[k][1].kind == "id":
                    ids.append(head[k])
                k += 1
            if ids:
                self.add(f, ids[-1], "type", owner)
            return
        k = skip_template(texts, 0)
        body, bt = head[k:], texts[k:]
        if not body:
            return
        if bt[0] in ("class", "struct", "union", "enum"):
            m = 1
            if m < len(bt) and bt[m] in ("class", "struct"):
                m += 1
            while m < len(bt) and bt[m] in ("[", "alignas", "__declspec"):
                m = match_forward(bt, m, "[", "]") + 1 if bt[m] == "[" else match_forward(bt, m + 1, "(", ")") + 1
            if m < len(bt) and body[m][1].kind == "id" and bt[m] not in KEYWORDS and ("(" not in bt[m:] or ends_with == "{"):
                self.add(f, body[m], "enum" if bt[0] == "enum" else "type", owner)
                return
        if "operator" in bt:
            return
        # A function: the first top-level ( after a name that is no keyword or macro, before any top-level =.
        paren = brack = angle = 0
        func = eq_at = None
        for m, s in enumerate(bt):
            if s == "(":
                if paren == brack == angle == 0 and func is None and m > 0:
                    prev = body[m - 1][1]
                    if prev.kind == "id" and prev.text not in KEYWORDS and prev.text not in self.macros \
                            and (m < 2 or bt[m - 2] not in (".", "->", "~")):
                        func = m - 1
                paren += 1
            elif s == ")":
                paren -= 1
                if func is not None and paren == 0:
                    break
            elif s == "[":
                brack += 1
            elif s == "]":
                brack -= 1
            elif s == "<" and paren == brack == 0 and m > 0 and (body[m - 1][1].kind == "id" or bt[m - 1] == "template"):
                angle += 1
            elif s == ">" and angle > 0 and paren == 0:
                angle -= 1
            elif s == "=" and paren == brack == angle == 0:
                eq_at = m
                break
        if func is not None:
            name = bt[func]
            if name == owner or (func > 0 and bt[func - 1] == "~"):
                return
            qualified = func > 1 and bt[func - 1] == "::"
            cls = bt[func - 2] if qualified else owner
            if qualified and name == cls:
                return
            flags = " ".join(x for x in ("override", "final", "virtual", "constexpr") if x in bt)
            self.add(f, body[func], "function", cls, flags)
            return
        # Variables, fields and constants: each declarator's name is the last identifier before = { [ : or the end.
        end = eq_at if eq_at is not None else len(bt)
        parts, cur = [], []
        paren = brack = angle = brace = 0
        for m in range(end):
            s = bt[m]
            paren += (s == "(") - (s == ")")
            brack += (s == "[") - (s == "]")
            brace += (s == "{") - (s == "}")
            if s == "<" and m > 0 and body[m - 1][1].kind == "id":
                angle += 1
            elif s == ">" and angle > 0:
                angle -= 1
            if s == "," and paren == brack == angle == brace == 0:
                parts.append(cur)
                cur = []
                continue
            cur.append(m)
        parts.append(cur)
        flags = set(bt) & {"const", "constexpr", "static"}
        kind = "constant" if flags & {"const", "constexpr"} else "field" if owner and "static" not in flags and self.scope_kind == "class" else "variable"
        for part in parts:
            name = None
            for m in part:
                s = bt[m]
                if s in ("{", "[", "=", ":"):
                    break
                if body[m][1].kind == "id" and s not in KEYWORDS:
                    name = m
            if name is not None and name > 0 and bt[name] not in self.macros:
                self.add(f, body[name], kind, owner)

    def scan(self, f):
        code = [(i, t) for i, t in enumerate(self.tokens[f]) if not t.pp]
        stack = [("namespace", "")]
        head = []
        enum_expect, enum_paren = [], []
        for idx, t in code:
            s = t.text
            kind, name = stack[-1]
            if kind in ("function", "block", "init"):
                if s == "{":
                    stack.append(("block", ""))
                elif s == "}":
                    stack.pop()
                    if stack[-1][0] in ("namespace", "class"):
                        if kind == "init":
                            head.append((idx, t))
                        elif kind == "function":
                            # A lambda's body inside an initializer continues its statement; a function's body ends it.
                            if head and head[-1][1].text == "\x00lambda":
                                head.pop()
                            else:
                                head = []
                continue
            if kind == "enum":
                if s == "}":
                    stack.pop()
                    enum_expect.pop()
                    enum_paren.pop()
                    head = []
                elif t.kind == "id" and enum_expect[-1]:
                    self.add(f, (idx, t), "enumerator", name)
                    enum_expect[-1] = False
                elif s in "()":
                    enum_paren[-1] += 1 if s == "(" else -1
                elif s == "," and enum_paren[-1] == 0:
                    enum_expect[-1] = True
                continue
            self.scope_kind = kind
            if s == ";":
                self.head(f, head, name, ";")
                head = []
            elif s == ":" and len(head) == 1 and head[0][1].text in ("public", "private", "protected"):
                head = []
            elif s == "}":
                if head:
                    self.head(f, head, name, ";")
                head = []
                stack.pop()
                if not stack:
                    stack = [("namespace", "")]
            elif s == "{" and sum((x[1].text == "(") - (x[1].text == ")") for x in head) > 0:
                # A braced default argument, `RowRuns runs = {}`, is part of the declaration its parameter list is in.
                stack.append(("init", ""))
                head.append((idx, t))
            elif s == "{":
                texts = [x[1].text for x in head]
                bare = texts[skip_template(texts, 0):]
                while bare and bare[0] == "typedef":
                    bare = bare[1:]
                # A linkage block opens a scope; a function defined under `extern "C"` on its own line has a parameter list and does not.
                if "namespace" in texts or (texts and texts[0] == "extern" and "(" not in texts):
                    stack.append(("namespace", name))
                    head = []
                elif bare[:1] and bare[0] in ("class", "struct", "union") and "(" not in bare and "=" not in texts:
                    cls = next((x for x in bare[1:] if x not in KEYWORDS and re.match(r"[A-Za-z_]", x)), "")
                    self.head(f, head, name, "{")
                    stack.append(("class", cls))
                    head = []
                elif bare[:1] == ["enum"]:
                    # The name after `enum` and `class` or `struct`; an enum without one is keyed by where it is, never by its underlying type.
                    rest = bare[1:] if bare[1:2] not in (["class"], ["struct"]) else bare[2:]
                    enum = rest[0] if rest and re.match(r"[A-Za-z_]\w*$", rest[0]) and rest[0] not in KEYWORDS else "enum@%s:%d" % (f, t.line)
                    self.head(f, head, name, "{")
                    stack.append(("enum", enum))
                    enum_expect.append(True)
                    enum_paren.append(0)
                    head = []
                elif "(" in texts:
                    if lambda_head(texts):
                        head.append((idx, Tok("op", "\x00lambda", t.line, False)))
                    else:
                        self.head(f, head, name, "{")
                    stack.append(("function", ""))
                else:
                    stack.append(("init", ""))
                    head.append((idx, t))
            else:
                head.append((idx, t))


def lambda_head(texts):
    """Whether a `{` after `texts` opens a lambda's body: a capture list after the statement's first top-level `=`."""
    paren = 0
    for m, s in enumerate(texts):
        if s == "=" and paren == 0:
            return "[" in texts[m:] and "]" in texts[m:]
        paren += (s == "(") - (s == ")")
    return False


def pinned_structs(code_by_file):
    """Structs whose layout a static assertion pins with offsetof or sizeof: their fields mirror a layout something else reads."""
    pinned = set()
    for code in code_by_file.values():
        for m in re.finditer(r"static_assert\s*\((.*?)\)\s*;", code, re.S):
            pinned |= set(re.findall(r"\boffsetof\s*\(\s*(\w+)", m.group(1)))
            pinned |= set(re.findall(r"\bsizeof\s*\(\s*(\w+)\s*\)", m.group(1)))
    return pinned


def integer_enums(code_by_file, declared):
    """The enums of `declared`, the named enums, that a value is cast to from an integer: their enumerators are reached by arithmetic, not by name.
    A cast to a name the file takes as a template parameter is no cast to an enum of that name, and neither is a name in the parentheses after another name, as in `__launch_bounds__(T) name(`."""
    enums = set()
    for code in code_by_file.values():
        params = set(re.findall(r"\b(?:class|typename)\s+(\w+)\s*(?:=[^,>]*)?[,>]", code))
        heads = re.findall(r"(\w*) ?\(\s*(?:\w+\s*::\s*)*(\w+)\s*\)(?=\s*[\w(])", code)
        casts = [name for before, name in heads if not before or before in STATEMENT_WORDS] + re.findall(r"static_cast\s*<\s*(?:\w+\s*::\s*)*(\w+)\s*>", code)
        enums |= (set(casts) & declared) - params
    return enums


def system_configured(toks, index):
    """A macro defined at token `index` that a later `#include <...>` of the same file reads, as VK_NO_PROTOTYPES configures the Vulkan header."""
    for i in range(index, len(toks) - 2):
        if toks[i].pp and toks[i].text == "#" and toks[i + 1].text == "include" and toks[i + 2].text == "<":
            return True
    return False


def name_findings(texts):
    """`unused`: a declaration whose name nothing else names; `test-only`: one in src/ that only tests/ name; `macro`: a macro defined and never used, or an LLMX_ macro tested and set nowhere."""
    files = cpp_files(texts)
    ds = Declarations(texts, files)
    if len(ds.decls) < 1000:
        raise Layout("the name check found only %d declarations" % len(ds.decls))
    # The ROCm kernels compile apart and declare only kernels the backend names by string, so what they name counts as a use.
    for f in rocm_kernels(texts):
        for t in lex(code_of(kernel_tables.with_fragments(f, texts.__getitem__))):
            if t.kind == "id":
                ds.uses[t.text]["src"] += 1
    code = {f: code_of(texts[f]) for f in files}
    pinned = pinned_structs(code)
    enums = integer_enums(code, {d["name"] for d in ds.decls if d["kind"] == "enum"})
    found = {}
    seen = set()
    for d in sorted(ds.decls, key=lambda d: (d["file"], d["line"])):
        if d["name"] == "main" or "override" in d["flags"] or "final" in d["flags"]:
            continue
        if d["kind"] == "field" and d["owner"] in pinned or d["kind"] == "enumerator" and d["owner"] in enums:
            continue
        uses = ds.uses.get(d["name"], collections.Counter())
        top = d["file"].split("/")[0]
        if sum(uses.values()) == 0:
            check = "unused"
        elif top == "src" and uses["src"] == 0 and uses["tools"] == 0:
            check = "test-only"
        else:
            continue
        name = (d["owner"] + "::" if d["owner"] and not d["owner"].startswith("enum@") else "") + d["name"]
        if (check, name) in seen:   # a declaration and its definition
            continue
        seen.add((check, name))
        found[(check, d["file"], name)] = ["%s:%d, a %s" % (d["file"], d["line"], d["kind"])]
    # Macros: one defined and never named again, unless a system header after it reads it; an LLMX_ one tested but set nowhere.
    for name, where in sorted(ds.macros.items()):
        if sum(ds.uses.get(name, {}).values()) or name in ds.tested:
            continue
        f, line, index = where[0]
        if not system_configured(ds.tokens[f], index):
            found[("macro", f, name)] = ["%s:%d, defined and never used" % (f, line)]
    build = "\n".join(t for p, t in texts.items() if p in ("CMakeLists.txt", "build.bat") or p.startswith("cmake/"))
    docs = "\n".join(t for p, t in texts.items() if p.endswith(".md"))
    for name, where in sorted(ds.tested.items()):
        if not name.startswith("LLMX_") or name in ds.macros:
            continue
        if re.search(r"\b" + name + r"\b", build) or re.search(r"[-/]D" + name + r"\b", docs):
            continue
        f, line = where[0]
        found[("macro", f, name)] = ["%s:%d, tested but set nowhere" % (f, line)]
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Virtual overrides, which a link keeps through the vtable whether or not anything calls them.

def body_end(code, start):
    """The index after the brace block that opens at or after `start`."""
    i = code.index("{", start)
    depth = 0
    for j in range(i, len(code)):
        if code[j] == "{":
            depth += 1
        elif code[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(code)


def override_findings(texts):
    """`override`: an override in src/ that neither src/ nor tools/ calls through an object (`->v(`, `.v(`), and no member of its class or a base calls unqualified."""
    code = {f: code_of(texts[f]) for f in cpp_files(texts)}
    classes = {}   # name -> {bases, spans, virtuals, overrides, file}
    for f, c in code.items():
        for m in re.finditer(r"\b(?:class|struct)\s+(\w+)(?:\s+final)?\s*(?::\s*([^{;]+))?\{", c):
            bases = re.findall(r"(?:public|protected|private)?\s*(?:\w+::)*(\w+)\s*(?:<[^>]*>)?\s*(?:,|$)", (m.group(2) or "").strip())
            end = body_end(c, m.end() - 1)
            info = classes.setdefault(m.group(1), {"bases": set(), "spans": [], "virtuals": set(), "overrides": {}, "file": f})
            info["bases"] |= {b for b in bases if b}
            info["spans"].append((f, m.end(), end))
            body = c[m.end():end]
            info["virtuals"] |= set(re.findall(r"\bvirtual\s+[^;{(]*?\b(\w+)\s*\(", body))
            for o in re.finditer(r"\b(\w+)\s*\((?:[^;{}]|=\s*\{[^;{}]*\})*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override|final)\b", body):
                info["overrides"].setdefault(o.group(1), (f, c.count("\n", 0, m.end() + o.start()) + 1))
    # Out-of-class member definitions are member bodies too, a class template's as `Name<T>::member(` included.
    for f, c in code.items():
        for m in re.finditer(r"\b(\w+)(?:<[\w\s,:]*>)?::~?\w+\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?::[^;{]*)?\{", c):
            if m.group(1) in classes:
                classes[m.group(1)]["spans"].append((f, m.end() - 1, body_end(c, m.end() - 1)))

    def ancestors(name, seen):
        for b in classes.get(name, {}).get("bases", ()):
            if b not in seen:
                seen.add(b)
                ancestors(b, seen)
        return seen

    def owner_at(f, pos):
        best = None
        for name, info in classes.items():
            for ff, a, b in info["spans"]:
                if ff == f and a <= pos < b and (best is None or a > best[1]):
                    best = (name, a)
        return best[0] if best else None

    virtual_names = {v for info in classes.values() for v in info["virtuals"]} - set(classes)
    src = {f: c for f, c in code.items() if f.startswith("src/")}
    product = {f: c for f, c in code.items() if f.startswith(("src/", "tools/"))}
    found = {}
    for cname, info in sorted(classes.items()):
        if not info["file"].startswith("src/"):
            continue
        family = ancestors(cname, set()) | {cname}
        for v, (f, line) in sorted(info["overrides"].items()):
            if v not in virtual_names:
                continue
            called = any(re.search(r"(?:->|\.)\s*" + v + r"\s*\(", c) for c in product.values())
            # A declaration or definition, not a call, its parameters on one line or several.
            declared = re.compile(v + r"\s*\((?:[^()]|\([^()]*\))*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override|final|=\s*0|\{)")
            if not called:
                for ff, c in src.items():
                    for m in re.finditer(r"(?<![\w.>:~])" + v + r"\s*\(", c):
                        if declared.match(c, m.start()):
                            continue
                        if owner_at(ff, m.start()) in family:
                            called = True
                            break
                    if called:
                        break
            if not called:
                found[("override", f, cname + "::" + v)] = ["%s:%d, an override product code never calls" % (f, line)]
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Shaders: every source built, every module embedded, in the kernel table and named at a dispatch; every define tested and set.

VK = "src/backends/vulkan/vulkan_kernels.hpp"   # the kernel table and the embedded modules
VK_DIR = "src/backends/vulkan/"                 # the backend's sources, whose dispatches name the kernels
SHADERS = "src/backends/vulkan/shaders/"
VK_MODULES = "cmake/vulkan_shaders.cmake"     # the modules, each compiled and embedded


class Layout(Exception):
    """A file the checks read no longer has the layout they rely on; the check is updated with the change, since a silent pass would check nothing."""


def find(text, what, path, start=0):
    i = text.find(what, start)
    if i < 0:
        raise Layout("%s no longer holds %r" % (path, what))
    return i


def cmake_text(texts):
    """The CMake registrations: the root file, the Vulkan modules' (cmake/vulkan_shaders.cmake) and the tests' and tools' (cmake/tests.cmake)."""
    return texts["CMakeLists.txt"] + "\n" + texts.get("cmake/vulkan_shaders.cmake", "") + "\n" + texts.get("cmake/tests.cmake", "")


def cmake_list(cmake, name):
    m = re.search(r"set\(" + name + r"\s", cmake)
    if not m:
        raise Layout("CMakeLists.txt no longer sets " + name)
    body = re.sub(r"#[^\n]*", "", cmake[m.end():])  # comments go first, as one may hold a parenthesis
    return body[:body.index(")")].split()


def shader_findings(texts):
    """`shader`: a source no CMake entry compiles, an include nothing includes, a module never embedded or tabled, a kernel id no dispatch names, a variant's define its source never tests, a tested define nothing sets, and an #ifndef default nothing overrides."""
    cmake, vk = cmake_text(texts), texts[VK]
    found = {}

    def add(path, name, why):
        found[("shader", path, name)] = [why]

    entries = {}
    for e in cmake_list(cmake, "LLMX_VK_MODULES"):
        parts = e.split("=")
        entries[parts[0]] = (parts[1], parts[2].split("+")) if len(parts) == 3 else (e, [])
    shader_texts = {p[len(SHADERS):]: t for p, t in texts.items() if p.startswith(SHADERS)}
    comps = sorted(p[:-5] for p in shader_texts if p.endswith(".comp"))
    sources = {src for src, _ in entries.values()}
    for c in comps:
        if c not in sources:
            add(SHADERS + c + ".comp", "not built", "no entry of LLMX_VK_MODULES compiles it")
    for name, (src, _) in entries.items():
        if src not in comps:
            add(VK_MODULES, name, "names %s.comp, which does not exist" % src)

    def includes(path):
        return [i for i in re.findall(r'#\s*include\s+"([^"]+)"', shader_texts.get(path, "")) if i in shader_texts]

    reached, work = set(), [c + ".comp" for c in sources if c in comps]
    while work:
        p = work.pop()
        if p not in reached:
            reached.add(p)
            work += includes(p)
    for g in sorted(p for p in shader_texts if p.endswith(".glsl") and p not in reached):
        add(SHADERS + g, "not included", "no built shader includes it")

    code = code_of(vk)
    # cmake/vulkan_shaders.cmake embeds each module as kSpv and its name in camel case.
    arrays = {name: "kSpv" + "".join(w[:1].upper() + w[1:] for w in name.split("_")) for name in entries}
    catalog_start = find(code, "#define LLMX_VULKAN_KERNELS(X)", VK)
    catalog_end = find(code, "#define LLMX_KERNEL_ID", VK, catalog_start)
    catalog = code[catalog_start:catalog_end]
    # A module a profile takes in place of a kernel's own words is tabled outside kKernels (tile_module).
    tables = code[:catalog_start] + code[catalog_end:]
    for inc, arr in sorted(arrays.items()):
        if not re.search(r"\b%s\b" % re.escape(arr), catalog) and not re.search(r"\b%s\b" % re.escape(arr), tables):
            add(VK, arr, "embedded from %s.inc but in neither kKernels nor a module table" % inc)
    ids = re.findall(r"X\((K_[A-Z0-9_]+),", catalog) + ["K_COUNT"]
    raw_catalog = vk[vk.index("#define LLMX_VULKAN_KERNELS(X)"):vk.index("#define LLMX_KERNEL_ID")]
    names = dict(re.findall(r'X\((K_[A-Z0-9_]+), "([^"]*)",', raw_catalog))
    for k in ids[:-1]:
        if not names.get(k):
            add(VK, k + ".name", "kernel catalog entry has no diagnostic name")
    pos = {k: n for n, k in enumerate(ids)}
    outside = code[:catalog_start] + code[catalog_end:]
    for p in sorted(texts):
        if p.startswith(VK_DIR) and p != VK and p.endswith((".cpp", ".hpp")) and not p.startswith(SHADERS):
            outside += "\n" + code_of(texts[p])
    named = set(re.findall(r"\bK_[A-Z0-9_]+\b", outside))
    derived = set()
    # kv_variant(f32, k16, s) returns f32, k16, k16 + 1 or k16 + 2 by the storage's cache types.
    for _, k16 in re.findall(r"kv_variant\(\s*(K_\w+)\s*,\s*(K_\w+)\s*,", outside):
        derived |= {ids[pos[k16] + i] for i in range(3) if pos[k16] + i < len(ids)}
    for k in ids:
        if k != "K_COUNT" and k not in named and k not in derived:
            add(VK, k, "no dispatch names it and no kv_variant call derives it")

    def tested(path, seen):
        if path in seen or path not in shader_texts:
            return set(), set()
        seen.add(path)
        t, d = set(), set()
        for line in code_of(shader_texts[path]).split("\n"):
            s = line.strip()
            if re.match(r"#\s*(if|ifdef|ifndef|elif)\b", s):
                t |= set(re.findall(r"\b[A-Z_][A-Z0-9_]+\b", s)) - {"defined"}
            m = re.match(r"#\s*define\s+(\w+)", s)
            if m:
                d.add(m.group(1))
        for i in includes(path):
            ti, di = tested(i, seen)
            t |= ti
            d |= di
        return t, d

    set_by = collections.defaultdict(list)
    for name, (src, defs) in entries.items():
        t, _ = tested(src + ".comp", set())
        for d in defs:
            set_by[(src, d)].append(name)
            if d not in t:
                add(VK_MODULES, name + " " + d, "%s.comp and its includes never test %s, so the variant is the base module" % (src, d))
    all_defs = {d for _, defs in entries.values() for d in defs}

    def reach(path, seen):
        """The shader files `path` reaches through its includes, itself among them."""
        if path in seen or path not in shader_texts:
            return seen
        seen.add(path)
        for i in includes(path):
            reach(i, seen)
        return seen

    reached_by = {src: reach(src + ".comp", set()) for src in sources}
    # A define an include shared by several sources tests is set where any source including that file sets it, as the row kernels' header serves the fused kernels too.
    shared_set = collections.defaultdict(set)
    for src, files in reached_by.items():
        for (s2, x) in set_by:
            if s2 == src:
                for f in files:
                    shared_set[f].add(x)
    for src in sorted(sources):
        t, d = tested(src + ".comp", set())
        for x in sorted(t):
            if x.startswith("GL_") or x in d or (src, x) in set_by:
                continue
            if any(x in shared_set[f] and x in tested(f, set())[0] for f in reached_by[src] if f != src + ".comp"):
                continue
            add(SHADERS + src + ".comp", x, "tested but nothing sets it")
    # A default a shader overrides with its own #define before it includes the file, as a fused kernel sets the row kernels' hooks.
    overridden = collections.defaultdict(set)
    for src, files in reached_by.items():
        own = set(re.findall(r"^\s*#\s*define\s+(\w+)", code_of(shader_texts.get(src + ".comp", "")), re.M))
        for f in files:
            if f != src + ".comp":
                overridden[f] |= own
    for p in sorted(reached):
        lines = code_of(shader_texts[p]).split("\n")
        for n, line in enumerate(lines):
            m = re.match(r"\s*#\s*ifndef\s+(\w+)", line)
            if not m or m.group(1) in all_defs or m.group(1) in overridden[p] or m.group(1).endswith("_GLSL"):
                continue
            depth = 1
            for later in lines[n + 1:]:
                s = later.strip()
                if re.match(r"#\s*if", s):
                    depth += 1
                elif re.match(r"#\s*endif", s):
                    depth -= 1
                    if not depth:
                        break
                elif re.match(r"#\s*define\s+" + m.group(1) + r"(?!\w)", s):
                    add(SHADERS + p, "#ifndef " + m.group(1), "a default no CMake entry overrides, so the switch changes nothing")
                    break
    return found


# ----------------------------------------------------------------------------------------------------------------------
# GPU kernels: each kernel a ROCm or CUDA source defines has an owner, and each owner its kernels.

def kernel_findings(texts):
    """`kernel`: a kernel no plan row, type family or base op owns, one the sources or kKernelRows lack, a faster kernel picked outside the kernel plan, and a row or family without its words (tests/kernel_tables.py)."""
    found = collections.defaultdict(list)
    for path, name, why in kernel_tables.Kernels(texts).problems():
        found[("kernel", path, name)].append(why)
    for name, why in kernel_dependency_problems(texts):
        found[("kernel", "CMakeLists.txt", name)].append(why)
    return dict(found)


def kernel_dependency_problems(texts):
    """[(name, why)]: a header a kernel source includes, at any depth, that the kernel builds do not depend on, which an existing build directory would keep compiled in its old form; a shared header none includes; and a kernel build without the list."""
    cmake = re.sub(r"#[^\n]*", "", texts["CMakeLists.txt"])
    device, out = kernel_tables.DEVICE_DIR, []
    shared = {"src/" + h for h in cmake_list(cmake, "LLMX_GPU_SHARED_HEADERS")}
    joined = shared if "list(APPEND LLMX_GPU_KERNEL_HEADERS ${LLMX_GPU_SHARED_HEADERS})" in cmake else set()
    by_directory = 'file(GLOB LLMX_GPU_KERNEL_HEADERS CONFIGURE_DEPENDS "${LLMX_GPU_KERNEL_DIR}/*.h")' in cmake
    todo, seen = [p for p in texts if p.startswith(device) and p.endswith(".gpu")], set()
    while todo:
        for name in re.findall(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', kernel_tables.source(texts, todo.pop()), re.M):
            path = "src/" + name
            if path not in seen:
                seen.add(path)
                todo.append(path)
    for path in sorted(seen):
        if path not in joined and not (by_directory and re.fullmatch(re.escape(device) + r"[^/]+\.h", path)):
            out.append((path, "a kernel includes it and no kernel build depends on it, so a change to it leaves an existing build's kernels as they were"))
    out += [(path, "LLMX_GPU_SHARED_HEADERS names it and no kernel includes it") for path in sorted(shared - seen)]
    for command in re.findall(r"add_custom_command\((.*?)VERBATIM\)", cmake, re.S):
        source = re.search(r"\bDEPENDS \$\{LLMX_GPU_KERNEL_DIR\}/(\S+)(?: (\S+))?", command)
        if source and source.group(2) != "${LLMX_GPU_KERNEL_HEADERS}":
            out.append((source.group(1), "its build does not depend on LLMX_GPU_KERNEL_HEADERS"))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# CLI flags: each flag src/cli/main.cpp parses stores into something src/ reads.

MAIN = "src/cli/main.cpp"
USAGE = "src/cli/usage.hpp"
CLI = "src/cli/"


def usage_span(code):
    """Where print_usage's definition starts and ends in `code`, usage.hpp's text."""
    m = re.search(r"\bbool\s+print_usage\s*\(", code)
    if not m:
        raise Layout(USAGE + " no longer defines print_usage")
    return m.start(), body_end(code, m.end())


# What follows a name that is stored into rather than read.
STORE = re.compile(r"\s*(?:[-+*/|&]?=(?!=)|\+\+|--)")


def statement_at(code, pos):
    """The line of `code` that holds `pos`."""
    return code[code.rfind("\n", 0, pos) + 1:code.find("\n", pos)]


def in_if_condition(line, at):
    """Whether position `at` of `line` sits inside the parentheses of an `if` the same line opens."""
    opens = list(re.finditer(r"\bif\s*\(", line[:at]))
    if not opens:
        return False
    span = line[opens[-1].end() - 1:at]
    return span.count("(") > span.count(")")


def flag_findings(texts):
    """`flag`: a flag whose parse stores nothing, or stores into a field or local that nothing uses.
    The help printing the default is no use, nor is a refusal's condition, nor a copy into a field of the same name, which passes the value on.
    A field of a struct src/cli/ declares is looked for in src/cli/, and in all of src/ once a copy passes it on; any other field in all of src/."""
    lines = code_of(texts[MAIN], keep_strings=True).split("\n")
    main_code = code_of(texts[MAIN])
    usage = code_of(texts.get(USAGE, ""))
    a, b = usage_span(usage)
    usage = usage[:a] + re.sub(r"[^\n]", " ", usage[a:b]) + usage[b:]
    main_lines = main_code.split("\n")
    headers = [usage] + [code_of(t) for p, t in sorted(texts.items()) if p.startswith(CLI) and p.endswith(CPP_SUFFIXES) and p not in (MAIN, USAGE)]
    local_structs = {s for c in [main_code] + headers for s in re.findall(r"\bstruct\s+(\w+)\s*(?::[^{;]*)?\{", c)}
    src = [code_of(t) for p, t in sorted(texts.items()) if p.startswith("src/") and p.endswith(CPP_SUFFIXES) and not p.startswith(CLI)]
    found, sites = {}, 0
    for n, line in enumerate(lines, 1):
        for m in re.finditer(r'\b(\w+)\s*==\s*"(-{1,2}[A-Za-z][\w-]*)"', line):
            flag = m.group(2)
            # A parse is a comparison inside an if's condition; one elsewhere, as a spelling mapped to its setting, parses nothing.
            if m.group(1) == "cmd" or not in_if_condition(line, m.start()):
                continue
            sites += 1
            # The statement the comparison guards: from the condition's closing parenthesis to the next ';' or '}'.
            rest = line[m.end():] + "\n" + "\n".join(lines[n:n + 3])
            depth = line[:m.start()].count("(") - line[:m.start()].count(")")
            i = 0
            while i < len(rest) and depth > 0:
                depth += (rest[i] == "(") - (rest[i] == ")")
                i += 1
            stmt = rest[i:].strip()
            if stmt.startswith("throw"):
                continue   # a refusal, not a stored value
            # A statement stores into its target; a block, into the first field it assigns.
            target = re.match(r"(?:\(\w+\)\s*)?([\w.>-]+?)\s*=(?!=)", stmt.lstrip("{").strip()) or \
                re.search(r"(?<![\w.>-])((?:\w+(?:\.|->))+\w+)\s*=(?!=)", stmt.split("}")[0] if stmt.startswith("{") else "")
            if not target:
                found[("flag", MAIN, flag)] = ["%s:%d parses it and stores nothing" % (MAIN, n)]
                continue
            parts = re.split(r"\.|->", target.group(1))
            name, field = parts[-1], len(parts) > 1
            copy = re.compile(r"(?:\.|->)\s*" + re.escape(name) + r"\s*=(?!=)")
            # The parse's own line is no read of it.
            own = "\n".join(main_lines[:n - 1] + [""] + main_lines[n:])
            # The type of the object a field belongs to, from its last declaration before the parse.
            before = "\n".join(main_lines[:n - 1])
            kinds = [d.group(1) for d in re.finditer(r"\b(\w+)\s*[&*]?\s+" + re.escape(parts[0]) + r"\s*[;,)=({]", before)
                     if d.group(1) not in ("return", "else", "case", "throw", "delete", "new", "do", "goto", "sizeof")]
            local = not field or bool(kinds) and kinds[-1] in local_structs
            reads, copied = 0, False
            for c in [own] + headers + ([] if local else src):
                for u in re.finditer(r"\b" + re.escape(name) + r"\b", c):
                    if STORE.match(c, u.end()):
                        continue
                    if not field and re.search(r"\b(?:bool|int|size_t|double|float|auto|uint\d+_t|std::string)\s*$", c[max(0, u.start() - 40):u.start()]):
                        continue   # the local's declaration
                    statement = statement_at(c, u.end())
                    if re.match(r"\s*(?:else\s+)?if\s*\(.*\)\s*throw\b", statement):
                        continue   # a refusal's condition
                    if copy.search(statement):
                        copied = True
                        continue
                    reads += 1
            if not reads and copied and local and field:
                reads = sum(1 for c in src for u in re.finditer(r"\b" + re.escape(name) + r"\b", c)
                            if not STORE.match(c, u.end()) and not copy.search(statement_at(c, u.end())))
            if not reads:
                found[("flag", MAIN, flag)] = ["%s:%d stores it in %s, which nothing uses" % (MAIN, n, target.group(1))]
    if not sites:
        raise Layout(MAIN + " no longer compares an argument with a flag's literal")
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Python: definitions nothing reaches from a module's top level, argparse options never read, test modules nothing runs.

# Methods a standard library caller reaches by name: handler and test hooks, and every method of the objects tests stand in for.
PY_HOOKS = {"setUp", "tearDown", "setUpClass", "tearDownClass", "run", "handle", "log_message", "log_request", "log_error",
            "do_GET", "do_POST", "do_HEAD", "do_PUT", "do_DELETE", "do_OPTIONS", "do_PATCH", "default", "handle_starttag", "handle_endtag",
            "handle_data", "finish", "setup", "server_bind", "handle_error", "send_error", "address_string", "emit", "format"}
PY_PROTOCOLS = set()
for _cls in (socket.socket, io.RawIOBase, io.BufferedReader, io.TextIOWrapper, http.client.HTTPResponse, subprocess.Popen,
             threading.Thread, http.server.BaseHTTPRequestHandler, http.server.ThreadingHTTPServer, urllib.request.HTTPRedirectHandler):
    PY_PROTOCOLS |= {a for a in dir(_cls) if not a.startswith("_")}


# Each planted copy of the tree parses the same modules; the trees are only read, so each text is parsed once.
parse_python = functools.lru_cache(maxsize=None)(ast.parse)


def python_findings(texts):
    """`python`: a function, class, method or module constant in tests/ or tools/ that nothing reaches, an argparse option that neither its module nor a module its parsed namespace goes to reads, and a test module no suite import, CTest, workflow step or live doc's command line runs."""
    modules = {}
    for p in sorted(texts):
        if p.endswith(".py") and p.split("/")[0] in ("tests", "tools"):
            directory, filename = p.rsplit("/", 1)
            modules[(directory, filename[:-3])] = (p, parse_python(texts[p], p))
    paths = {p: mod for mod, (p, _) in modules.items()}

    def module(directory, name, level=0):
        relative = name.replace(".", "/")
        if level:
            for _ in range(level - 1):
                directory = directory.rsplit("/", 1)[0] if "/" in directory else ""
            candidates = [directory + ("/" + relative if relative else "")]
        else:
            candidates = [directory + "/" + relative, relative, "tests/" + relative, "tools/" + relative]
        for path in candidates:
            for filename in (path + ".py", path + "/__init__.py"):
                if filename in paths:
                    return paths[filename]
        return None

    imports = collections.defaultdict(dict)
    for mod, (_, tree) in modules.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    m = module(mod[0], a.name)
                    if m:
                        imports[mod][a.asname or a.name] = ("module", m)
            elif isinstance(node, ast.ImportFrom):
                name = node.module or ""
                m = module(mod[0], name, node.level)
                for a in node.names:
                    child = module(mod[0], (name + "." if name else "") + a.name, node.level)
                    if child:
                        imports[mod][a.asname or a.name] = ("module", child)
                    elif m:
                        imports[mod][a.asname or a.name] = ("name", m, a.name)

    # The modules whose TestCases all run: named for discovery, ended by unittest.main() or loaded whole by a suite.
    whole = {mod for mod in modules if mod[1].startswith("test")}
    for mod, (_, tree) in modules.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "main" and isinstance(node.func.value, ast.Name) and node.func.value.id == "unittest":
                    whole.add(mod)
                elif node.func.attr == "loadTestsFromModule" and node.args:
                    loaded = imports[mod].get(node.args[0].id) if isinstance(node.args[0], ast.Name) else None
                    if loaded and loaded[0] == "module":
                        whole.add(loaded[1])
                    elif "__name__" in ast.unparse(node.args[0]):
                        whole.add(mod)

    defs, by_name, top_defs, node_def = {}, collections.defaultdict(set), collections.defaultdict(dict), {}
    edges, roots = collections.defaultdict(set), set()

    def add(mod, kind, node, qual):
        i = modules[mod][0] + "::" + qual
        defs[i] = {"kind": kind, "name": node.name, "file": modules[mod][0], "line": node.lineno, "qual": qual}
        by_name[node.name].add(i)
        node_def[id(node)] = i
        return i

    def collect(mod, body, prefix, cls):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if cls is not None:
                    i = add(mod, "method", node, prefix + node.name)
                    if node.name.startswith(("__", "test", "visit_")) or node.name in PY_PROTOCOLS or node.name in PY_HOOKS:
                        roots.add(i)
                else:
                    i = add(mod, "function", node, prefix + node.name)
                    if not prefix:
                        top_defs[mod][node.name] = i
                if node.decorator_list:
                    roots.add(i)
                collect(mod, node.body, prefix + node.name + ".", None)
            elif isinstance(node, ast.ClassDef):
                i = add(mod, "class", node, prefix + node.name)
                if not prefix:
                    top_defs[mod][node.name] = i
                # unittest finds a TestCase by its base where the whole module is loaded; elsewhere a suite has to name it.
                if mod in whole and any((b.id if isinstance(b, ast.Name) else getattr(b, "attr", "")) == "TestCase" for b in node.bases):
                    roots.add(i)
                collect(mod, node.body, prefix + node.name + ".", node.name)
            elif isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                subs = []
                for field in ("body", "orelse", "finalbody", "handlers"):
                    for s in getattr(node, field, None) or []:
                        subs += s.body if isinstance(s, ast.ExceptHandler) else [s]
                collect(mod, subs, prefix, cls)

    for mod, (p, tree) in modules.items():
        collect(mod, tree.body, "", None)
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name) and n.id not in top_defs[mod]:
                        i = p + "::" + n.id
                        defs[i] = {"kind": "constant", "name": n.id, "file": p, "line": node.lineno, "qual": n.id}
                        by_name[n.id].add(i)
                        top_defs[mod][n.id] = i
                        if n.id.startswith("__"):
                            roots.add(i)

    attrs, attr_strings = collections.defaultdict(collections.Counter), collections.defaultdict(set)

    class Refs(ast.NodeVisitor):
        def __init__(self, mod):
            self.mod, self.stack, self.scopes = mod, ["root:" + modules[mod][0]], [{}]

        def local_defs(self, body):
            d, work = {}, list(body)
            while work:
                s = work.pop()
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if id(s) in node_def:
                        d[s.name] = node_def[id(s)]
                    continue
                work.extend(ast.iter_child_nodes(s))
            return d

        def visit_FunctionDef(self, node):
            for x in node.decorator_list + node.args.defaults + [k for k in node.args.kw_defaults if k is not None]:
                self.visit(x)
            self.stack.append(node_def.get(id(node), self.stack[-1]))
            self.scopes.append(self.local_defs(node.body))
            for s in node.body:
                self.visit(s)
            self.scopes.pop()
            self.stack.pop()
        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node):
            for x in node.bases + node.keywords + node.decorator_list:
                self.visit(x)
            self.stack.append(node_def.get(id(node), self.stack[-1]))
            for s in node.body:
                self.visit(s)
            self.stack.pop()

        def resolve(self, name):
            for scope in reversed(self.scopes[1:]):
                if name in scope:
                    return {scope[name]}
            if name in top_defs[self.mod]:
                return {top_defs[self.mod][name]}
            imp = imports[self.mod].get(name)
            if imp and imp[0] == "name" and imp[2] in top_defs[imp[1]]:
                return {top_defs[imp[1]][imp[2]]}
            return set()

        def visit_Name(self, node):
            if not isinstance(node.ctx, ast.Store):
                edges[self.stack[-1]] |= self.resolve(node.id) - {self.stack[-1]}

        def visit_Attribute(self, node):
            self.generic_visit(node)
            attrs[self.mod][node.attr] += 1
            base = node.value
            target = callee(imports[self.mod], node)
            if target:
                other, name = target
                if name in top_defs[other]:
                    edges[self.stack[-1]].add(top_defs[other][name])
                return
            if isinstance(node.ctx, ast.Store) and not (isinstance(base, ast.Name) and base.id == "self"):
                return
            # Anything else may be an instance, so the attribute reaches every definition of that name but a constant.
            edges[self.stack[-1]] |= {t for t in by_name.get(node.attr, ()) if defs[t]["kind"] != "constant"} - {self.stack[-1]}

        def visit_Call(self, node):
            self.generic_visit(node)
            f = node.func
            if isinstance(f, ast.Name) and f.id in ("getattr", "hasattr", "setattr") and len(node.args) >= 2 \
                    and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                attr_strings[self.mod].add(node.args[1].value)
                edges[self.stack[-1]] |= by_name.get(node.args[1].value, set())

    for mod, (p, tree) in modules.items():
        Refs(mod).visit(tree)
        roots.add("root:" + p)
    seen, work = set(), list(roots)
    while work:
        n = work.pop()
        if n not in seen:
            seen.add(n)
            work.extend(edges.get(n, ()))
    found = {}
    for i, d in defs.items():
        if i not in seen:
            found[("python", d["file"], d["qual"])] = ["%s:%d, a %s nothing reaches" % (d["file"], d["line"], d["kind"])]
    # An option is read where its parsed namespace goes: its own module, a module a call hands the namespace to, and a module that calls a function returning it.
    readers = collections.defaultdict(set)
    called = collections.defaultdict(set)   # (module, function) -> the modules that call it
    for mod, (p, tree) in modules.items():
        for c in ast.walk(tree):
            if isinstance(c, ast.Call) and callee(imports[mod], c.func):
                called[callee(imports[mod], c.func)].add(mod)
    for mod, (p, tree) in modules.items():
        readers[mod].add(mod)
        if "parse_args" not in texts[p] and "parse_known_args" not in texts[p]:
            continue
        parsed = {t.id for node in ast.walk(tree) if isinstance(node, ast.Assign) and parses(node.value)
                  for t in node.targets if isinstance(t, ast.Name)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(isinstance(a, ast.Name) and a.id in parsed for a in node.args):
                other = callee(imports[mod], node.func)
                if other:
                    readers[mod].add(other[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                    isinstance(r, ast.Return) and r.value is not None and (parses(r.value) or isinstance(r.value, ast.Name) and r.value.id in parsed)
                    for r in ast.walk(node)):
                readers[mod] |= called[(mod, node.name)]
    for mod, (p, tree) in modules.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                opts = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if not opts:
                    continue
                dest = next((k.value.value for k in node.keywords if k.arg == "dest" and isinstance(k.value, ast.Constant)), None)
                if dest is None:
                    longs = [o for o in opts if o.startswith("--")]
                    dest = (longs[0] if longs else opts[0]).lstrip("-").replace("-", "_")
                if not any(attrs[r].get(dest) or dest in attr_strings[r] or "vars(" in texts[modules[r][0]] for r in readers[mod]):
                    found[("python", p, max(opts, key=len))] = ["%s:%d, an option nothing reads" % (p, node.lineno)]
    # A test module is run by the suite, through run_tests.py's imports, by a workflow step, or by a command line in a live section of a doc.
    commands = script_commands(texts)
    run, work = set(), [("tests", "run_tests")] + [paths[p] for p in commands if p in paths]
    while work:
        mod = work.pop()
        if mod in run or mod not in modules:
            continue
        run.add(mod)
        work += [v[1] for v in imports[mod].values()]
    for (top, name), (p, _) in sorted(modules.items()):
        is_test = top.split("/")[0] == "tests" or name.startswith("test")
        if is_test and name != "__init__" and (top, name) not in run:
            found[("python", p, "module")] = ["%s: no suite import, CTest, workflow step or live doc's command line runs it" % p]
    return found


def parses(node):
    """Whether an expression is a parser's parse_args or parse_known_args call."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("parse_args", "parse_known_args")


def callee(imports, f):
    """(module, function) for a call's function from another module of tests/ or tools/, by the calling module's `imports`: `module.function` or a function imported by name; None for any other."""
    if isinstance(f, ast.Attribute):
        parts, base = [], f.value
        while isinstance(base, ast.Attribute):
            parts.append(base.attr)
            base = base.value
        if isinstance(base, ast.Name):
            imp = imports.get(".".join([base.id] + list(reversed(parts))))
            return (imp[1], f.attr) if imp and imp[0] == "module" else None
    if isinstance(f, ast.Name):
        imp = imports.get(f.id)
        return (imp[1], imp[2]) if imp and imp[0] == "name" else None
    return None


CTEST_SCRIPT = re.compile(r"add_test\(NAME [\w-]+ COMMAND \$\{Python3_EXECUTABLE\} \$\{CMAKE_CURRENT_SOURCE_DIR\}/((?:tests|tools)/(?:[\w-]+/)*\w+\.py)")
SCRIPT_RUN = re.compile(r"\bpy(?:thon3?)?(?:\s+-[A-Za-z]+(?:\s+utf8)?)*\s+((?:tests|tools)/(?:[\w-]+/)*\w+\.py)\b")


def script_commands(texts):
    """The scripts of tests/ and tools/ that a CTest, a workflow step, or a command line in a live section of a doc, runs with Python; a record or a plan naming one runs nothing."""
    lines = [line for p, t in texts.items() if p.startswith(".github/") for line in t.split("\n")]
    docs = set(docs_check.doc_files(texts)) | {p for p in texts if p.startswith("tools/") and p.endswith(".md")}
    for doc in sorted(docs):
        for _, line, region, fence in docs_check.doc_lines(doc, texts[doc]):
            if region == "live":
                lines += [line] if fence else [m.group(2) for m in docs_check.SPAN.finditer(line)]
    commands = {m.group(1) for line in lines for m in SCRIPT_RUN.finditer(line)} | set(CTEST_SCRIPT.findall(cmake_text(texts)))
    for line in lines:
        match = re.search(r"\bpython[3]?(?:\s+-X\s+utf8)?\s+-m\s+unittest\s+discover\b(.*)", line)
        if not match:
            continue
        try:
            args = shlex.split(match.group(1))
        except ValueError:
            continue
        start, pattern = ".", "test*.py"
        for i, arg in enumerate(args):
            if arg in ("-s", "--start-directory") and i + 1 < len(args):
                start = args[i + 1].rstrip("/")
            elif arg in ("-p", "--pattern") and i + 1 < len(args):
                pattern = args[i + 1]
        for path in texts:
            if not path.endswith(".py") or (start != "." and not path.startswith(start + "/")):
                continue
            parent, name = path.rsplit("/", 1) if "/" in path else (".", path)
            relative = parent[len(start) + 1:] if start != "." and parent != start else parent if start == "." else ""
            directory = start if start != "." else ""
            packages = True
            for part in relative.split("/") if relative else []:
                directory = (directory + "/" if directory else "") + part
                if directory + "/__init__.py" not in texts:
                    packages = False
                    break
            if packages and fnmatch.fnmatch(name, pattern):
                commands.add(path)
    return commands


# ----------------------------------------------------------------------------------------------------------------------
# Files: every source file is built, included or run.

def include_target(texts, path, name):
    for c in (os.path.dirname(path) + "/" + name, "src/" + name):
        c = os.path.normpath(c).replace(os.sep, "/")
        if c in texts:
            return c
    return None


# The sources CMake does not build that the linked check builds by hand beside its targets (linked_build), as docs/ASSETS.md builds them, and the executable each makes.
HAND_BUILT = {"tools/compare_cpu.cpp": "llmx-compare-cpu"}


def file_findings(texts):
    """`file`: a src/ file no translation unit CMake builds includes, a test or tool source neither CMake nor the linked check builds, and a test or tool header nothing includes."""
    cmake = cmake_text(texts)
    built = set(re.findall(r"\b((?:src|tests|tools)/[\w/]+\.cpp)\b", cmake)) | set(HAND_BUILT) | set(rocm_kernels(texts))
    reached, work = set(), sorted(built)
    while work:
        p = work.pop()
        if p in reached or p not in texts:
            continue
        reached.add(p)
        work += [t for t in (include_target(texts, p, i) for i in re.findall(r'#\s*include\s+"([^"]+)"', texts[p])) if t]
    found = {}
    for p in sorted(texts):
        if p.endswith(CPP_SUFFIXES) and p.split("/")[0] in ("src", "tests", "tools") and p not in reached:
            why = "neither CMake nor the linked check builds it" if p.endswith(".cpp") else "no built source includes it"
            found[("file", p, "unreached")] = [p + ": " + why]
    return found


# The layer order of AGENTS.md (Architecture): a layer of src/ includes only itself and the layers after it here.
LAYERS = ("cli", "server", "inference", "model", "backends", "tokenizer", "format", "quant", "core")


def layer_rule():
    """What each layer of src/ may include besides itself: the layers after it, image beside tokenizer on core alone, and hub, on core alone, for the CLI."""
    may = {layer: set(LAYERS[i + 1:]) for i, layer in enumerate(LAYERS)}
    may["image"] = {"core"}
    for layer in LAYERS[:LAYERS.index("tokenizer")]:
        may[layer].add("image")
    may["hub"] = {"core"}
    may["cli"].add("hub")
    return may


def include_findings(texts):
    """`include`: an include of a `src/` file in a layer its own may not include, or a `src/` directory the layer order does not name; files at the root of src/ may be included by every layer."""
    may, found = layer_rule(), {}
    for p in sorted(texts):
        parts = p.split("/")
        if parts[0] != "src" or len(parts) < 3:
            continue
        own = parts[1]
        if own not in may:
            found[("include", p, "no layer")] = [p + ": src/%s/ is not in the layer order" % own]
            continue
        code = common.cpp_code(texts[p], keep_strings=True)
        for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]+"([^"]+)"', code, re.M):
            target = include_target(texts, p, m.group(1))
            if not target or target.count("/") < 2:
                continue
            other = target.split("/")[1]
            if other != own and other not in may[own]:
                line = code.count("\n", 0, m.start()) + 1
                found.setdefault(("include", p, other), []).append("%s:%d includes %s" % (p, line, target))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# The names Windows' headers define as macros, which break a declaration there and nowhere else.

# What windows.h defines however it is included, of the names a program could give something of its own; rpcndr.h's `interface` is among them, since nothing here needs it.
WINDOWS_NAMES = re.compile(r"\b(?:near|far|pascal|cdecl|interface|NEAR|FAR|IN|OUT|OPTIONAL|ERROR|NO_ERROR|DELETE|STRICT|IGNORE|ABSOLUTE|RELATIVE|OPAQUE|TRANSPARENT|DIFFERENCE|Yield)\b")
# A directive that only asks about a name or drops it, or holds text or a path, is no use of the name.
NO_USE = re.compile(r"^[ \t]*#[ \t]*(?:undef|if|ifdef|ifndef|elif|include|error|warning|pragma)\b(?:[^\n]*\\\n)*[^\n]*", re.M)
# The headers of Windows that bring windows.h, and those that bring rpcndr.h whatever is defined before them.
WINDOWS_HEADERS = {"windows.h", "winsock2.h", "ws2tcpip.h"}
RPC_HEADERS = {"rpc.h", "rpcndr.h", "ole2.h", "objbase.h", "combaseapi.h", "d3d12.h", "dxgi.h"}
# What changes which of the conditional macros stand, and each use of one: min and max only as a call, since the macros take arguments.
WINDOWS_EVENTS = re.compile(r"^[ \t]*#[ \t]*(?:include[ \t]*<(?P<system>[^>\n]+)>|define[ \t]+(?P<define>NOMINMAX|WIN32_LEAN_AND_MEAN)\b|undef[ \t]+(?P<undef>min|max|small|hyper)\b)"
                            r"|\b(?P<use>small|hyper|(?:min|max)(?=\s*\())\b", re.M)
OWN_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+"(?P<own>[^"\n]+)"', re.M)


@functools.lru_cache(maxsize=None)
def windows_events(text):
    """The events of one file in their order, as (line, kind, name)."""
    found = []
    for pattern, code in ((WINDOWS_EVENTS, code_of(text)), (OWN_INCLUDE, common.cpp_code(text, keep_strings=True))):
        line = at = 0
        for m in pattern.finditer(code):
            line, at = line + code.count("\n", at, m.start(m.lastgroup)), m.start(m.lastgroup)
            found.append((line + 1, m.lastgroup, m.group(m.lastgroup)))
    return sorted(found, key=lambda e: e[0])


def windows_findings(texts):
    """`windows`: a name in the C++ of `src/`, `tests/` or `tools/` that Windows' headers define as a macro.
    WINDOWS_NAMES are refused everywhere, `min(` and `max(` where a source read windows.h without NOMINMAX, and `small` and `hyper` where it read rpcndr.h.
    rpcndr.h comes with windows.h unless WIN32_LEAN_AND_MEAN is defined, and with each of RPC_HEADERS; an `#undef` ends a name's macro."""
    found = {}
    for p in cpp_files(texts):
        code = NO_USE.sub(lambda m: "\n" * m.group(0).count("\n"), code_of(texts[p]))
        for m in WINDOWS_NAMES.finditer(code):
            found.setdefault(("windows", p, m.group(0)), set()).add("%s:%d, a macro of windows.h" % (p, code.count("\n", 0, m.start()) + 1))

    for source in (p for p in cpp_files(texts) if p.endswith(".cpp")):
        seen, defined, macros = set(), set(), set()

        def read(path):
            if path in seen:
                return
            seen.add(path)
            for line, kind, name in windows_events(texts[path]):
                if kind == "own":
                    target = include_target(texts, path, name)
                    if target:
                        read(target)
                elif kind == "system":
                    name = name.lower()
                    first = name in WINDOWS_HEADERS | RPC_HEADERS and "windows.h" not in seen
                    if first:
                        seen.add("windows.h")
                        macros.update(() if "NOMINMAX" in defined else ("min", "max"))
                    if (name in RPC_HEADERS or first and "WIN32_LEAN_AND_MEAN" not in defined) and "rpcndr.h" not in seen:
                        seen.add("rpcndr.h")
                        macros.update(("small", "hyper"))
                elif kind == "define":
                    defined.add(name)
                elif kind == "undef":
                    macros.discard(name)
                elif name in macros:
                    found.setdefault(("windows", path, name), set()).add("%s:%d, a macro of the Windows headers read before it" % (path, line))
        read(source)
    return {k: sorted(v) for k, v in found.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Programs: the hosted suite job builds what the suite runs.

def suite_modules(texts):
    """The files of tests/ that run_tests.py imports, at any depth."""
    reached, work = set(), ["tests/run_tests.py"]
    while work:
        path = work.pop()
        if path in reached or path not in texts:
            continue
        reached.add(path)
        for node in ast.walk(ast.parse(texts[path])):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            work += ["tests/" + name.replace(".", "/") + ".py" for name in names]
    return sorted(reached)


def program_findings(texts):
    """`program`: a program a suite component names that the target llmx-suite does not build, or one it builds that no component names; a program only a device build has is left out."""
    cmake = re.sub(r"#[^\n]*", "", cmake_text(texts))
    programs, device, blocks = {"llmx"}, set(), []
    for line in cmake.split("\n"):
        if re.match(r"\s*if\s*\(", line):
            blocks.append("LLMX_HAS_BACKEND_" in line and " NOT " not in line.replace("(", " "))
        elif re.match(r"\s*else(?:if)?\s*\(", line) and blocks:
            blocks[-1] = False
        elif re.match(r"\s*endif\s*\(", line) and blocks:
            blocks.pop()
        for call, name in re.findall(r"\b(llmx_test|llmx_program|add_executable)\(([\w-]+)", line):
            name = "llmx-" + name + "-test" if call == "llmx_test" else name
            programs.add(name)
            if any(blocks):
                device.add(name)
    listed = re.findall(r"add_dependencies\(llmx-suite\s([^)]*)\)", cmake)
    if not listed:
        raise Layout("cmake/tests.cmake no longer lists what llmx-suite builds")
    built, asked = set(" ".join(listed).split()), {"llmx": "tests/run_tests.py"}
    for path in suite_modules(texts):
        if path == "tests/dead_code.py":   # it names programs to plant them, and runs none
            continue
        for node in ast.walk(ast.parse(texts[path])):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                name = node.value[:-4] if node.value.endswith(".exe") else node.value
                if name in programs - device:
                    asked.setdefault(name, path)
    found = {("program", "cmake/tests.cmake", name): ["%s runs %s, which llmx-suite does not build" % (asked[name], name)] for name in sorted(set(asked) - built)}
    found.update({("program", "cmake/tests.cmake", name): ["llmx-suite builds %s, which no suite component names" % name] for name in sorted(built - set(asked))})
    return found


def source_findings(texts):
    found = {}
    for check in (name_findings, override_findings, shader_findings, kernel_findings, flag_findings, python_findings, file_findings, program_findings, include_findings, windows_findings):
        found.update(check(texts))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# The linked binaries: what each executable of an -O0 build keeps after --gc-sections, with every inline and static function emitted.

LINK_FLAGS = ["-O0", "-fno-inline", "-ffunction-sections", "-fdata-sections", "-fkeep-inline-functions", "-fkeep-static-functions"]


def compile_launcher(argv):
    """The compiler launcher of the linked build: the flags go last, so they override the targets' -O3."""
    os.execvp(argv[0], argv + LINK_FLAGS)


def split_args(s):
    """The top-level comma-separated parts inside the outer parentheses of a demangled signature's parameter list."""
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return [p.strip() for p in parts + [cur] if p.strip()]


def strip_templates(s):
    out, depth, i = [], 0, 0
    while i < len(s):
        if s.startswith(("operator<", "operator>"), i):
            j = i + len("operator")
            while j < len(s) and s[j] in "<>=":
                j += 1
            out.append(s[i:j])
            i = j
            continue
        c = s[i]
        if c == "<":
            depth += 1
        elif c == ">" and depth:
            depth -= 1
        elif not depth:
            out.append(c)
        i += 1
    return "".join(out)


def parse_signature(sig):
    """(qualified name parts, parameter list text, trailing qualifiers) of a demangled function signature without template arguments, or None."""
    s = strip_templates(sig.replace("(anonymous namespace)::", "").replace("[abi:cxx11]", ""))
    # A function returning a reference or pointer to an array or a function wraps its name in the return type's declarator, as `char const (&std::forward(...)) [11]`.
    m = re.match(r"[^(]*\([&*]+\s*(.*)\)\s*(?:\[\d*\]|\(.*\))$", s)
    if m:
        s = m.group(1)
    depth, open_at = 0, None
    for i, c in enumerate(s):
        if c == "(":
            if depth == 0 and open_at is None and not s[:i].endswith("operator"):
                open_at = i
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0 and open_at is not None:
                parts = s[:open_at].split(" ")[-1].split("::")
                return parts, s[open_at + 1:i], s[i + 1:].strip()
    return None


PLATFORM_MACROS = {"_WIN32", "_MSC_VER", "__APPLE__", "__linux__", "__GNUC__", "__clang__", "__unix__", "__x86_64__", "_M_X64"}
LINUX_GCC = {"__linux__", "__GNUC__", "__unix__", "__x86_64__"}


def platform_value(cond):
    """Whether a conditional that names only platform macros holds for Linux GCC, or None when it names anything else."""
    names = set(re.findall(r"[A-Za-z_]\w*", cond)) - {"defined"}
    if not names or not names <= PLATFORM_MACROS:
        return None
    expr = re.sub(r"defined\s*\(?\s*(\w+)\s*\)?", lambda m: str(m.group(1) in LINUX_GCC), cond)
    expr = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: m.group(0) if m.group(0) in ("True", "False") else str(m.group(0) in LINUX_GCC), expr)
    expr = expr.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    try:
        return bool(eval(expr, {"__builtins__": {}}))
    except SyntaxError:
        return None


def linux_only_names(texts):
    """The names src/ code calls only where a Linux GCC build leaves it out, in the branches of platform conditionals it does not take.
    A name also called in code Linux compiles is left to the linker, so a common name such as size is never skipped because another platform calls it too."""
    names, compiled = set(), set()
    for p, t in texts.items():
        if not p.startswith("src/") or not p.endswith(CPP_SUFFIXES):
            continue
        stack = []   # per conditional: [platform, this branch compiled, a branch taken]
        for line in code_of(t).split("\n"):
            m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
            if m:
                d, cond = m.group(1), m.group(2).strip()
                if d in ("ifdef", "ifndef"):
                    cond = ("!" if d == "ifndef" else "") + "defined(%s)" % cond
                if d in ("if", "ifdef", "ifndef"):
                    v = platform_value(cond)
                    stack.append([v is not None, v is not False, bool(v)])
                elif d == "elif" and stack:
                    top = stack[-1]
                    if top[0]:
                        top[1] = not top[2] and platform_value(cond) is not False
                        top[2] = top[2] or top[1]
                elif d == "else" and stack:
                    stack[-1][1] = not stack[-1][2] if stack[-1][0] else True
                elif d == "endif" and stack:
                    stack.pop()
                continue
            called = calls(line)
            if all(frame[1] for frame in stack):
                compiled |= called
            else:
                names |= called
    return names - compiled


# The GPU core of the ROCm and CUDA products, which the linked build leaves out.
GPU_CORE = ("src/backends/gpu/", "src/backends/rocm/", "src/backends/cuda/")


def gpu_core_names(texts):
    """The names of src/ functions that the GPU core alone calls, which the linked build cannot see called.
    A name other src/ code calls too is left to the linker, as in linux_only_names."""
    core, others = set(), set()
    for p, t in texts.items():
        if p.startswith("src/") and p.endswith(CPP_SUFFIXES):
            for line in code_of(t).split("\n"):
                (core if p.startswith(GPU_CORE) else others).update(calls(line))
    return core - others


CALL = re.compile(r"((?:[A-Za-z_]\w*\s*::\s*)*)([A-Za-z_]\w*)\s*\(")
STATEMENT_WORDS = {"return", "else", "case", "throw", "new", "delete", "co_return", "co_await", "sizeof", "not", "and", "or", "do"}


def calls(line):
    """The names a line of stripped code calls; a name after a type, as a declaration or definition has it, is no call."""
    out = set()
    for m in CALL.finditer(line):
        before = line[:m.start()].rstrip()
        word = re.search(r"([A-Za-z_]\w*)$", before)
        declared = word is not None and word.group(1) not in STATEMENT_WORDS or before.endswith(("*", "~")) \
            or before.endswith(">") and not before.endswith("->") or before.endswith("&") and not before.endswith("&&")
        if not declared:
            out.add(m.group(2))
    return out


# A parameter list with its parentheses paired, so a call among a macro's arguments does not run on to the next body; a default may be a braced list, as {} or F{0}.
PARAMETERS = r"\((?:[^;{()]|\{[^;{}()]*\}|\((?:[^;{()]|\((?:[^;{()]|\([^;{()]*\))*\))*\))*\)"


def of_scope(src, paths, scope):
    """The files of `paths` that open every namespace or class `scope` names, or all of them where none does."""
    opens = [re.compile(r"\b(?:namespace\s+(?:\w+\s*::\s*)*%s\b[\w\s:]*|(?:class|struct|union)\s+(?:\w+\s*::\s*)*%s\b[^;{]*)\{" % (n, n)) for n in map(re.escape, scope)]
    return [p for p in paths if all(o.search(src[p]) for o in opens)] or paths


def source_of(src, parts):
    """The src/ file that defines the function `parts` names, from `src`, the stripped code by path: its class's file for a member, else the file with its body, in the namespace `parts` gives."""
    name, owner = parts[-1], parts[-2] if len(parts) > 1 else None
    if owner:
        homes = sorted(p for p, c in src.items() if re.search(r"\b(?:class|struct|union)\s+" + re.escape(owner) + r"\b[^;{]*\{", c))
        homes = of_scope(src, homes, parts[:-2])
        if homes:
            return next((p for p in homes if re.search(r"\b" + re.escape(name.lstrip("~")) + r"\s*\(", src[p])), homes[0])
    defn = re.compile(r"(?:(?:\b[A-Za-z_]\w*|[>*&]|::)\s+|[>*&:]\s*)" + re.escape(name)
                      + r"\s*" + PARAMETERS + r"\s*(?:(?:const|volatile|noexcept(?:\([^)]*\))?|override|final|->\s*[^;{}]+)\s*)*\{")
    bodies = of_scope(src, sorted(p for p, c in src.items() if defn.search(c)), parts[:-1])
    return next((p for p in bodies if p.endswith(".cpp")), bodies[0] if bodies else None)


def name_reported(src, reported, path, parts):
    """Whether the name check reports the function `parts` names, which source_of places in `path`; `reported` holds its (file, name) pairs."""
    member = "::".join(parts[-2:])
    if (path, member) in reported or (path, parts[-1]) in reported:
        return True
    # The name check books a member defined outside its class on the file of that body.
    body = re.compile(r"\b" + r"\s*::\s*".join(map(re.escape, parts[-2:])) + r"\s*\(")
    return len(parts) > 1 and any(name == member and p in src and body.search(src[p]) for p, name in reported)


def special_written(code, parts, params):
    """For a constructor, destructor or assignment: whether its class, in stripped `code`, declares that member with this many parameters and not as = default or = delete."""
    cls, name = parts[-2], parts[-1]
    m = re.search(r"\b(?:class|struct|union)\s+" + re.escape(cls) + r"\b[^;{]*\{", code)
    if not m:
        return False
    body = code[m.end():body_end(code, m.end() - 1)]
    what = re.escape(name) if name != "operator=" else r"operator\s*="
    for d in re.finditer(r"(?<![\w:~])" + what + r"\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)([^;{]*)", body):
        count = len(split_args(d.group(1))) if d.group(1).strip() not in ("", "void") else 0
        if count == params and not re.search(r"=\s*(?:default|delete)", d.group(2)):
            return True
    return False


def readable(sym):
    """A demangled signature as a finding names it: no template arguments, anonymous namespace or ABI tag, and std::string for the library's string."""
    s = strip_templates(sym.replace("(anonymous namespace)::", "").replace("[abi:cxx11]", ""))
    return s.replace("std::__cxx11::basic_string", "std::string")


def nm(path):
    r = subprocess.run(["nm", "-C", "--defined-only", path], capture_output=True, text=True, check=True)
    out = set()
    for line in r.stdout.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[1] in "TtWwi":
            out.add(parts[2])
    return out


def linked_build(root, build, jobs):
    """Configure and build every target with the Vulkan backend at -O0 through the launcher, and the hand-built comparison tool beside them."""
    here = os.path.abspath(__file__)
    # A launcher the environment names for CMake, such as ccache, runs behind this file's own, which would replace it.
    behind = [x for x in os.environ.get("CMAKE_CXX_COMPILER_LAUNCHER", "").split(";") if x]
    subprocess.run(["cmake", "-S", root, "-B", build, "-DCMAKE_BUILD_TYPE=", "-DLLMX_HAS_BACKEND_VULKAN=ON",
                    "-DCMAKE_CXX_COMPILER_LAUNCHER=" + ";".join([sys.executable, here, "--compile"] + behind),
                    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--gc-sections"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", build, "--parallel", str(jobs)], check=True, stdout=subprocess.DEVNULL)
    # The hand-built sources are built against src/ as docs/ASSETS.md builds them.
    cxx = re.search(r"CMAKE_CXX_COMPILER:\w+=(.*)", open(os.path.join(build, "CMakeCache.txt")).read()).group(1).strip()
    for source, exe in HAND_BUILT.items():
        obj = os.path.join(build, exe + ".o")
        subprocess.run([cxx, "-std=c++17", "-mavx2", "-mfma", "-mf16c", "-I", os.path.join(root, "src"), "-c",
                        os.path.join(root, source), "-o", obj] + LINK_FLAGS, check=True)
        subprocess.run([cxx, obj, "-o", os.path.join(build, exe), "-Wl,--gc-sections", "-pthread"], check=True)


def product_objects(build):
    """The objects `build` compiled from src/: CMake keeps each under its target's directory by its source's path, so it is the path inside the build that is read, never the checkout's."""
    root = os.path.join(build, "CMakeFiles")
    out = []
    for directory, _, files in os.walk(root):
        for f in files:
            parts = os.path.relpath(os.path.join(directory, f), root).replace(os.sep, "/").split("/")
            if f.endswith(".o") and len(parts) > 2 and parts[1] == "src":
                out.append(os.path.join(directory, f))
    return out


def linked_findings(texts, build):
    """`linked-unreached`: a src/ function no executable keeps; `linked-test-only`: one only test executables keep.
    Functions are their demangled signatures without template arguments; lambdas, function-local classes, special members nobody wrote or that are defaulted, constexpr functions and functions whose name only code a Linux build leaves out calls are left out, as are functions the name check already reports."""
    cmake = cmake_text(texts)
    kinds = dict({"llmx": "product"}, **{exe: "product" for exe in HAND_BUILT.values()})
    for target, source in common.cmake_programs(cmake)[0].items():
        kinds[target] = "product" if source.startswith(("src/", "tools/")) else "test"
    universe = set()
    for path in product_objects(build):
        universe |= nm(path)
    kept = collections.defaultdict(set)
    for exe, kind in kinds.items():
        path = os.path.join(build, exe)
        # A test only another platform builds is not here; a product executable always is.
        if not os.path.exists(path) and kind == "test":
            continue
        if not os.path.exists(path):
            raise Layout("%s is missing from the linked build" % exe)
        for s in nm(path):
            kept[strip_templates(s)].add(kind)
    # A build whose objects kept no functions would report nothing and pass.
    if sum(1 for s in universe if "product" in kept.get(strip_templates(s), ())) < 100:
        raise Layout("the linked build's executables keep almost none of the functions its objects define")
    namespaces = set()
    for p, t in texts.items():
        if p.startswith("src/"):
            namespaces |= set(re.findall(r"\bnamespace\s+(\w+)", t))
    src = {p: code_of(t) for p, t in texts.items() if p.startswith("src/") and p.endswith(CPP_SUFFIXES)}
    skip, core, reported = linux_only_names(texts), gpu_core_names(texts), name_findings(texts)
    reported = {(k[1], k[2]) for k in reported if k[0] in ("unused", "test-only")}
    found = {}
    for sym in sorted(universe):
        # A lambda, and a class local to a function, live and die with their function.
        if "{lambda" in sym or ")::" in sym.replace("(anonymous namespace)::", "") or sym.startswith(("std::", "__gnu_cxx::", "__cxx")):
            continue
        sig = parse_signature(sym)
        if not sig:
            continue
        parts, params, after = sig
        # The class is local to a member function whose qualifiers stand between its parameters and the class; a name among the parameters does not count.
        if re.match(r"(?:const|volatile|&&?|\s)*::", after):
            continue
        if len(parts) > 1 and parts[0] not in namespaces or parts[-1] in skip:
            continue
        where = kept.get(strip_templates(sym), set())
        if "product" in where:
            continue
        path = source_of(src, parts)
        if not path:
            continue
        special = len(parts) > 1 and (parts[-1] in (parts[-2], "~" + parts[-2]) or parts[-1] == "operator=")
        count = len(split_args(params)) if params.strip() not in ("", "void") else 0
        if special and not special_written(src[path], parts, count):
            continue
        # A constexpr function may run only where a constant is evaluated, which leaves no call in any executable.
        if re.search(r"(?:^|[;{}])[^;{}()]*\b(?:constexpr|consteval)\b[^;{}()]*\b" + re.escape(parts[-1]) + r"\s*\(", src[path]):
            continue
        if name_reported(src, reported, path, parts):
            continue
        # A function a test keeps and the GPU core calls has a product caller this build leaves out; one no executable keeps is still reported.
        if "test" in where and parts[-1] in core and not path.startswith(GPU_CORE):
            continue
        check = "linked-test-only" if "test" in where else "linked-unreached"
        found[(check, path, readable(sym))] = ["kept by %s" % (", ".join(sorted(where)) or "no executable")]
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Planted faults: each check must report the fault planted in a copy of the tree, and the list must refuse an entry that no longer occurs.

def plant(texts, path, before, add):
    """A copy of `texts` with `add` inserted into `path` before the first `before`, or appended when `before` is None."""
    copy = dict(texts)
    t = copy.get(path, "")
    if before is None:
        copy[path] = t + add
    else:
        i = t.index(before)
        copy[path] = t[:i] + add + t[i:]
    return copy


def python_nested_self_test():
    """Nested modules retain their own import identities and declared test entrypoints."""
    tree = {
        "CMakeLists.txt": "",
        ".github/workflows/nested.yml": "run: python -X utf8 -m unittest discover -s tools/one -p 'test_*.py'\n",
        "tools/one/helper.py": "def live(): return 1\ndef dead(): return 2\n",
        "tools/two/helper.py": "def live(): return 3\n",
        "tools/one/test_local.py": "from helper import live\nassert live() == 1\n",
        "tools/two/test_unrun.py": "import unittest\n",
        "tools/one/deep/helper.py": "def relative(): return 4\n",
        "tools/one/deep/test_relative.py": "from .helper import relative\nassert relative() == 4\n",
        "tools/one/deep/__init__.py": "",
        "tools/two/qualified.py": "def reach(): return 5\n",
        "tools/one/test_qualified.py": "import tools.two.qualified as q\nassert q.reach() == 5\n",
        "tools/case/test_case.py": "import unittest\n",
        ".github/workflows/case.yml": "run: python -m unittest discover -s tools/case -p test_CASE.py\n",
        "tools/two/test_direct.py": "import unittest\n",
        "tools/one/test_dotted.py": "import tools.two.dotted\nassert tools.two.dotted.used() == 6\n",
        "tools/two/dotted.py": "def used(): return 6\n",
        "tools/one/test_package.py": "from tools.two import package_helper\nassert package_helper.used_package() == 7\n",
        "tools/two/package_helper.py": "def used_package(): return 7\n",
        "tools/one/no_package/test_not_discovered.py": "import unittest\n",
        "tools/one/testFiltered.py": "import unittest\n",
        "tools/one/test_protocol.py": "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\nfrom urllib.request import HTTPRedirectHandler\nclass Handler(BaseHTTPRequestHandler):\n    def do_PATCH(self): pass\nclass Server(ThreadingHTTPServer):\n    def process_request_thread(self): pass\nclass Redirect(HTTPRedirectHandler):\n    def redirect_request(self): pass\nHandler(); Server(); Redirect()\n",

        "tools/two/README.md": "```\npython tools/two/test_direct.py\n```\n",
    }
    expected = {("python", "tools/one/helper.py", "dead"),
                ("python", "tools/two/helper.py", "live"),
                ("python", "tools/two/test_unrun.py", "module"),
                ("python", "tools/one/no_package/test_not_discovered.py", "module"),
                ("python", "tools/one/testFiltered.py", "module")}
    if os.name != "nt":
        expected.add(("python", "tools/case/test_case.py", "module"))
    got = set(python_findings(tree))
    if got != expected:
        print("  self-test: nested Python findings differ: missing=%s extra=%s" % (sorted(expected - got), sorted(got - expected)))
        return False, 1
    return True, 1


def linked_self_test():
    """The linked check over made-up symbols: what is local to a function is left out however the function is qualified, and everything else no product keeps is reported."""
    tree = {"CMakeLists.txt": "llmx_program(llmx src/cli/main.cpp)\nllmx_test(planted tests/planted.cpp)\n",
            "src/core/planted.hpp": "namespace planted {\nstruct Tier {\n    int read(int n) const { return n; }\n    int read() { return 0; }\n};\n"
                                    "template <class T> int use(T t) { return t.n; }\nint only(int n) { return n; }\nint cored() { return 1; }\nint shared() { return 2; }\nint lost() { return 3; }\n}\n",
            "src/backends/gpu/planted_core.hpp": "inline int core() { return planted::cored() + planted::shared() + planted::lost(); }\n",
            "src/cli/main.cpp": "int main() { planted::Tier t; return t.read() + t.read(1) + planted::use(t) + planted::only(1) + planted::shared(); }\n",
            "tests/planted.cpp": "int main() { return planted::only(1); }\n"}
    product = {"planted::used%d()" % i for i in range(100)} | {"planted::Tier::read()"}
    local = {"planted::Tier::read(int)%s::%s" % (q, member) for q in ("", " const", " volatile", " const volatile", " &", " &&", " const &", " const &&")
             for member in ("{unnamed type#1}::~read()", "{unnamed type#1}::read({unnamed type#1}&&)", "Local::get(int) const")}
    # The last symbol only names a const method's local class among its parameters, so it is a function of its own.
    dead = {"planted::Tier::read(int) const", "int planted::use<planted::Tier>(planted::Tier)",
            "int planted::use<planted::Tier::read(int) const::Local>(planted::Tier::read(int) const::Local)"}
    # The GPU core alone calls `cored` and `lost`, and `shared` has another caller by name; only the first, which a test keeps, is no finding.
    dead.add("planted::lost()")
    tested, cored = {"planted::only(int)", "planted::shared()"}, {"planted::cored()"}
    expected = {("linked-unreached", "src/core/planted.hpp", readable(s)) for s in dead} | {("linked-test-only", "src/core/planted.hpp", s) for s in tested}
    with tempfile.TemporaryDirectory() as build:
        obj = os.path.join(build, "CMakeFiles", "llmx.dir", "src", "cli", "main.cpp.o")
        os.makedirs(os.path.dirname(obj))
        symbols = {os.path.join(build, exe): product for exe in ["llmx"] + list(HAND_BUILT.values())}
        symbols.update({obj: product | local | dead | tested | cored, os.path.join(build, "llmx-planted-test"): tested | cored})
        for path in symbols:
            open(path, "wb").close()
        # The name check refuses a tree this small, and none of these is a finding of its own: every name is one the tree calls.
        with unittest.mock.patch.dict(globals(), nm=symbols.__getitem__, name_findings=lambda texts: {}):
            got = set(linked_findings(tree, build))
    if got != expected:
        print("  self-test: linked findings differ: missing=%s extra=%s" % (sorted(expected - got), sorted(got - expected)))
        return False, 1
    return True, 1


def self_test(texts, found, listed):
    """The planted faults: a dead function, one after a function with a braced default argument, a function only tests call, an unused value of an enum a template parameter shares a name with, a call's parentheses read as a cast to an enum, a macro never used, an override nothing calls, one declared over several lines and one with a braced default argument, an unreached shader, a kernel only a wave of 64 builds on a base line and one only the gfx12 cards build on a shape line, a form line, a flag whose value only the help prints, a flag parsed and dropped, an unreached Python function, an option only another module's namespace reads, an unbuilt test source a record names, an include of a layer above, one of hub outside the CLI, a directory the layer order does not name, a test object under a path holding src/, a constexpr function called inside an initializer list, a name Windows' headers define, and a stale list entry.
    The faults one check reports share a copy of the tree, so each check runs once."""
    # The planted flags go before the --ignore-eos branch, found by its comparison whatever the parser names its spelling.
    anchor = re.search(r'else if \(\w+ == "--ignore-eos"\)', texts[MAIN])
    if not anchor:
        raise AssertionError("dead-code self-test: main.cpp has no --ignore-eos branch to plant flags before")
    flag_line = anchor.group(0)
    names = plant(texts, "src/core/utf8.hpp", None, "\nnamespace utf8 {\ninline int planted_dead_function() { return 1; }\n"
                  "inline int planted_probe() { return 2; }\nstruct PlantedArgs { int n = 0; };\n"
                  "inline int planted_defaulted(PlantedArgs a = {}) { return a.n; }\ninline int planted_after_default() { return 4; }\n}\n"
                  "#define PLANTED_MACRO 1\ntypedef unsigned planted_alias __attribute__((may_alias));\ntypedef unsigned __attribute__((may_alias)) planted_alias_after;\n")
    names = plant(plant(names, "tests/json.cpp", "int main(", "static int planted_use = utf8::planted_probe();\n"),
                  "src/core/json.hpp", "Null, Bool,", "PlantedKind, ")
    flags = plant(plant(texts, MAIN, flag_line, 'else if (a == "--planted-flag") exec.planted_knob = true;\n                '
                        'else if (a == "--planted-noop") flag_value(argc, argv, i, a);\n                '),
                  USAGE, '<< "  --depth N', "<< defaults.planted_knob\n            ")
    python = plant(plant(plant(texts, "tests/version.py", None, "\n\ndef planted_helper():\n    return 3\n"),
                         "tests/skips.py", None, "\n\nclass PlantedCase(unittest.TestCase):\n    def test_planted(self):\n        pass\n"),
                   "tools/fetch_test_models.py", "    args = parser.parse_args(argv)", '    parser.add_argument("--model", help="planted")\n')
    ids = kernel_tables.source(texts, kernel_tables.IDS)
    rows_end = ids.index("\n};", ids.index("kKernelRows[kKernels] = {"))
    plant_ids = lambda planted: ids[:rows_end].replace("kKernels };", ", ".join(planted) + ", kKernels };", 1) + "".join(
        '\n    {%s, "%s", Home::f32},' % (k, n) for k, n in planted.items()) + ids[rows_end:]
    core = plant_ids({"kPlanted": "llmx_planted"})
    # Two planted kernels for the guard cases: one a wave of 64 alone builds and one the gfx12 cards alone build.
    guards = plant_ids({"kPlanted": "llmx_planted", "kPlantedGfx12": "llmx_planted_gfx12"})
    guard_ops = kernel_tables.source(texts, kernel_tables.OPS) + "base | Planted | wave 64 | llmx_planted\nshape | Planted gfx12 | gfx12 | llmx_planted_gfx12\n"
    guard_kernels = ('\n#if GPU_WAVE == 64\nextern "C" __global__ void llmx_planted(float* x) { x[0] = 0; }\n#endif\n'
                     '#if defined(__gfx1200__) || defined(__gfx1201__)\nextern "C" __global__ void llmx_planted_gfx12(float* x) { x[0] = 0; }\n#endif\n')
    # A shape line naming the plan op its kernel serves: hyper_entry's rows all need a wave of 64, and planted_op has no rows.
    serve_ops = kernel_tables.source(texts, kernel_tables.OPS) + "shape | Planted | wave 64 | llmx_planted | hyper_entry\nshape | Planted gfx12 | gfx12 | llmx_planted_gfx12 | planted_op\n"
    serves = plant(dict(texts, **{kernel_tables.IDS: guards, kernel_tables.OPS: serve_ops}), kernel_tables.DEVICE_DIR + "f32.gpu", None, guard_kernels)
    serve_other = kernel_tables.source(texts, kernel_tables.OPS) + "base | Planted | wave 64 | llmx_planted\nshape | Planted gfx12 | gfx12 | llmx_planted_gfx12 | hyper_entry\n"
    cases = [
        (name_findings, names, [
            ("a dead function", ("unused", "src/core/utf8.hpp", "planted_dead_function")),
            ("a dead function after one with a braced default argument", ("unused", "src/core/utf8.hpp", "planted_after_default")),
            ("a function only a test calls", ("test-only", "src/core/utf8.hpp", "planted_probe")),
            ("an unused value of an enum a template parameter shares a name with", ("unused", "src/core/json.hpp", "T::PlantedKind")),
            ("a macro never used", ("macro", "src/core/utf8.hpp", "PLANTED_MACRO")),
            ("a typedef before its attribute", ("unused", "src/core/utf8.hpp", "planted_alias")),
            ("a typedef after its attribute", ("unused", "src/core/utf8.hpp", "planted_alias_after"))]),
        (override_findings, plant(texts, "src/core/utf8.hpp", None, "\nnamespace utf8 {\nstruct PlantedArg { int n = 0; };\n"
                                  "struct PlantedBase {\n    virtual int planted_virtual() = 0;\n    virtual int planted_lines(int a,\n                              int b) = 0;\n"
                                  "    virtual int planted_default(PlantedArg p = {}) = 0;\n};\n"
                                  "struct PlantedImpl : PlantedBase {\n    int planted_virtual() override { return 1; }\n"
                                  "    int planted_lines(int a,\n                      int b) override { return a + b; }\n"
                                  "    int planted_default(PlantedArg p = {}) override { return p.n; }\n};\n}\n"), [
            ("an override nothing calls", ("override", "src/core/utf8.hpp", "PlantedImpl::planted_virtual")),
            ("an override declared over several lines", ("override", "src/core/utf8.hpp", "PlantedImpl::planted_lines")),
            ("an override with a braced default argument", ("override", "src/core/utf8.hpp", "PlantedImpl::planted_default"))]),
        (shader_findings, dict(texts, **{SHADERS + "planted.comp": "#version 450\nvoid main() {}\n"}), [
            ("an unreached shader", ("shader", SHADERS + "planted.comp", "not built"))]),
        (shader_findings, plant(texts, VK, '    X(K_ADD,',
                               '    X(K_PLANTED, "planted", kSpvAdd, sizeof(kSpvAdd), 2, nullptr) \\\n'), [
            ("an orphan kernel catalog ID", ("shader", VK, "K_PLANTED"))]),
        (shader_findings, dict(texts, **{VK: texts[VK].replace("kSpvAdd, sizeof(kSpvAdd),", "kSpvSiluMul, sizeof(kSpvSiluMul),", 1)}), [
            ("an embedded module omitted from the catalog", ("shader", VK, "kSpvAdd"))]),
        (shader_findings, dict(texts, **{VK: texts[VK].replace('X(K_ADD, "add",', 'X(K_ADD, "",', 1)}), [
            ("a missing kernel diagnostic name", ("shader", VK, "K_ADD.name"))]),
        (kernel_findings, plant(dict(texts, **{kernel_tables.IDS: core}), kernel_tables.DEVICE_DIR + "f32.gpu", None,
                                '\nextern "C" __global__ void llmx_planted(float* x) { x[0] = 0; }\n'
                                'extern "C" __global__ void llmx_planted_unnamed(float* x) { x[0] = 0; }\n'), [
            ("a faster kernel without a row", ("kernel", kernel_tables.IDS, "llmx_planted")),
            ("a kernel the backend does not name", ("kernel", kernel_tables.DEVICE_DIR + "f32.gpu", "llmx_planted_unnamed"))]),
        (kernel_findings, dict(texts, **{kernel_tables.CORE: texts[kernel_tables.CORE].replace("{kMoeStepUpQ8N + 1}", "{kPlantedGone + 1}", 1),
                                         kernel_tables.OPS: kernel_tables.source(texts, kernel_tables.OPS) + "form | Planted | one card's | llmx_moe_step_down1_q6_k llmx_moe_step_planted\n"}), [
            ("a row naming a kernel the backend has not", ("kernel", kernel_tables.CORE, "moe_up:0 kPlantedGone")),
            ("a kernel whose row is gone", ("kernel", kernel_tables.IDS, "llmx_moe_step_up_q8_0_n")),
            ("a line naming a row's kernel", ("kernel", kernel_tables.OPS, "llmx_moe_step_down1_q6_k")),
            ("a line naming no kernel", ("kernel", kernel_tables.OPS, "llmx_moe_step_planted"))]),
        (kernel_findings, dict(texts, **{kernel_tables.VULKAN: texts[kernel_tables.VULKAN].replace("gpu_plan::step_blocks32}", "gpu_plan::planted_blocks}", 1)
                                         .replace("kWideMask = gpu_plan::kFills | gpu_plan::kBF16;", "kWideMask = gpu_plan::kFills | gpu_plan::kPlantedFlag;", 1)
                                         .replace("0, kWideMask, gpu_plan::kFills, kWideSides", "0, kWideMask, kWideMask, kWideSides", 1)}), [
            ("a Vulkan row's rule without words", ("kernel", kernel_tables.OPS, "rule planted_blocks")),
            ("a flag of a Vulkan row's mask without words", ("kernel", kernel_tables.OPS, "flag kPlantedFlag"))]),
        (kernel_findings, plant(dict(texts, **{kernel_tables.IDS: core, kernel_tables.OPS: kernel_tables.source(texts, kernel_tables.OPS) + "form | Planted | one card's | llmx_planted\n"}),
                                kernel_tables.DEVICE_DIR + "f32.gpu", None, '\n#if defined(__gfx906__)\nextern "C" __global__ void llmx_planted(float* x) { x[0] = 0; }\n#endif\n'), [
            ("a kernel only gfx906 has in a form line", ("kernel", kernel_tables.OPS, "llmx_planted"))]),
        (kernel_findings, plant(dict(texts, **{kernel_tables.IDS: guards, kernel_tables.OPS: guard_ops}), kernel_tables.DEVICE_DIR + "f32.gpu", None, guard_kernels), [
            ("a kernel only a wave of 64 builds in a base line", ("kernel", kernel_tables.OPS, "llmx_planted")),
            ("a kernel only the gfx12 cards build in a shape line", ("kernel", kernel_tables.OPS, "llmx_planted_gfx12"))]),
        (kernel_findings, serves, [
            ("a shape line naming a plan op without rows", ("kernel", kernel_tables.OPS, "llmx_planted_gfx12 planted_op")),
            ("a kernel only the gfx12 cards build in a shape line naming an op without rows", ("kernel", kernel_tables.OPS, "llmx_planted_gfx12"))]),
        (kernel_findings, plant(dict(texts, **{kernel_tables.IDS: guards, kernel_tables.OPS: serve_other}), kernel_tables.DEVICE_DIR + "f32.gpu", None, guard_kernels), [
            ("a kernel only the gfx12 cards build in a shape line naming an op whose rows need a wave of 64", ("kernel", kernel_tables.OPS, "llmx_planted_gfx12"))]),
        (kernel_findings, plant(dict(texts, **{kernel_tables.IDS: core, kernel_tables.OPS: kernel_tables.source(texts, kernel_tables.OPS) + "form | Planted | every card's | llmx_planted\n"}),
                                kernel_tables.DEVICE_DIR + "f32.gpu", None, '\nextern "C" __global__ void llmx_planted(float* x) { x[0] = 0; }\n'), [
            ("a form line, a kernel picked outside the kernel plan", ("kernel", kernel_tables.OPS, "llmx_planted"))]),
        (kernel_findings, plant(dict(texts, **{"src/planted.hpp": "", "CMakeLists.txt": texts["CMakeLists.txt"].replace(" quant/iq1_grid.inc", " quant/planted_gone.inc", 1)
                                               .replace("wave64.gpu ${LLMX_GPU_KERNEL_HEADERS}", "wave64.gpu", 1)}),
                                kernel_tables.DEVICE_DIR + "port.h", None, '\n#include "planted.hpp"\n'), [
            ("a header a kernel header includes that no kernel build depends on", ("kernel", "CMakeLists.txt", "src/planted.hpp")),
            ("an included table that no kernel build depends on", ("kernel", "CMakeLists.txt", "src/quant/iq1_grid.inc")),
            ("a shared header no kernel includes", ("kernel", "CMakeLists.txt", "src/quant/planted_gone.inc")),
            ("a kernel build without the headers", ("kernel", "CMakeLists.txt", "wave64.gpu"))]),
        (kernel_findings, dict(texts, **{"CMakeLists.txt": texts["CMakeLists.txt"].replace('CONFIGURE_DEPENDS "${LLMX_GPU_KERNEL_DIR}/*.h"', '"${LLMX_GPU_KERNEL_DIR}/quant.h"', 1)}), [
            ("a kernel's own header outside the list by directory", ("kernel", "CMakeLists.txt", kernel_tables.DEVICE_DIR + "f32_expert_guess.h"))]),
        (kernel_findings, dict(texts, **{"CMakeLists.txt": texts["CMakeLists.txt"].replace("list(APPEND LLMX_GPU_KERNEL_HEADERS ${LLMX_GPU_SHARED_HEADERS})", "", 1)}), [
            ("the shared headers outside the list the kernel builds depend on", ("kernel", "CMakeLists.txt", "src/quant/iq1_grid.inc"))]),
        (flag_findings, flags, [
            ("a flag whose value only the help prints", ("flag", MAIN, "--planted-flag")),
            ("a flag parsed and dropped", ("flag", MAIN, "--planted-noop"))]),
        (python_findings, python, [
            ("an unreached Python function", ("python", "tests/version.py", "planted_helper")),
            ("a TestCase its module's suite does not name", ("python", "tests/skips.py", "PlantedCase")),
            ("an option only another module's namespace reads", ("python", "tools/fetch_test_models.py", "--model"))]),
        (include_findings, plant(plant(dict(texts, **{"src/planted/planted.hpp": "#pragma once\n"}), "src/quant/types.hpp", None, '\n#include "format/gguf.hpp"\n'),
                                 "src/server/policy.hpp", None, '\n#include "hub/manifest.hpp"\n'), [
            ("an include of a layer above", ("include", "src/quant/types.hpp", "format")),
            ("an include of hub outside the CLI", ("include", "src/server/policy.hpp", "hub")),
            ("a directory the layer order does not name", ("include", "src/planted/planted.hpp", "no layer"))]),
        (file_findings, plant(dict(texts, **{"tests/planted.cpp": "int main() { return 0; }\n"}), "docs/STATUS.md", None,
                              "\n`tests/planted.cpp` was built by hand.\n"), [
            ("an unbuilt test source a record names", ("file", "tests/planted.cpp", "unreached"))]),
        (program_findings, dict(texts, **{"cmake/tests.cmake": texts["cmake/tests.cmake"].replace(" llmx-arch-nemochonk-test", "").replace(
            "add_dependencies(llmx-suite llmx-cli-cases", "add_dependencies(llmx-suite llmx-json-test llmx-cli-cases")}), [
            ("a program a component runs that the suite's job does not build", ("program", "cmake/tests.cmake", "llmx-arch-nemochonk-test")),
            ("a program the suite's job builds that no component runs", ("program", "cmake/tests.cmake", "llmx-json-test"))]),
    ]
    nested_ok, nested_count = python_nested_self_test()
    linked_ok, linked_count = linked_self_test()
    ok = nested_ok and linked_ok
    count = 1 + nested_count + linked_count
    for check, tree, faults in cases:
        got = check(tree)
        for what, key in faults:
            count += 1
            if key not in got or key in found:
                print("  self-test: %s was not reported as %s" % (what, " | ".join(key)))
                ok = False
    # A kernel every arm of a condition defines is built for every card, so a base line may name it.
    count += 1
    both = plant(dict(texts, **{kernel_tables.IDS: core, kernel_tables.OPS: kernel_tables.source(texts, kernel_tables.OPS) + "base | Planted | every card's | llmx_planted\n"}),
                 kernel_tables.DEVICE_DIR + "f32.gpu", None, '\n#if GPU_WAVE == 64\nextern "C" __global__ void llmx_planted(float* x) { x[0] = 0; }\n#else\n'
                 'extern "C" __global__ void llmx_planted(float* x) { x[0] = 1; }\n#endif\n')
    if ("kernel", kernel_tables.OPS, "llmx_planted") in kernel_findings(both):
        print("  self-test: a kernel every arm of a condition defines was taken for one some cards lack")
        ok = False
    # A helper of port.h that only a module a ROCm block names by path calls is used, a nested if() included; one only a source named in a CMake comment, another block or the block's else() calls is not.
    count += 1
    gpu = kernel_tables.DEVICE_DIR
    helpers = plant(plant(plant(plant(plant(plant(plant(texts, gpu + "port.h", None, "\n__device__ inline float planted_wave64_helper(float x) { return x; }\n"
                                                  "__device__ inline float planted_comment_helper(float x) { return x; }\n"
                                                  "__device__ inline float planted_other_helper(float x) { return x; }\n"
                                                  "__device__ inline float planted_nested_helper(float x) { return x; }\n"),
                                            gpu + "wave64.gpu", None, "\n__device__ float planted_wave64_use(float x) { return planted_wave64_helper(x); }\n"),
                                      gpu + "planted.gpu", None, "__device__ float planted_comment_use(float x) { return planted_comment_helper(x); }\n"),
                                gpu + "planted_other.gpu", None, "__device__ float planted_other_use(float x) { return planted_other_helper(x); }\n"),
                          gpu + "planted_nested.gpu", None, "__device__ float planted_nested_use(float x) { return planted_nested_helper(x); }\n"),
                          "CMakeLists.txt", "    set(LLMX_ROCM_KERNELS ", "    # ${LLMX_GPU_KERNEL_DIR}/planted.gpu\n"),
                    "CMakeLists.txt", "if(LLMX_HAS_BACKEND_CUDA)\n", "if(LLMX_HAS_BACKEND_ROCM)\n    if(WIN32)\n        set(planted ${LLMX_GPU_KERNEL_DIR}/planted_nested.gpu)\n    endif()\n"
                    "else()\n    set(planted ${LLMX_GPU_KERNEL_DIR}/planted_other.gpu)\nendif()\n")
    modules, got = rocm_kernels(helpers), name_findings(helpers)
    if (len(set(modules)) != len(modules) or modules.count(gpu + "int16.gpu") != 1 or modules.count(gpu + "wave64.gpu") != 1
            or gpu + "planted.gpu" in modules or gpu + "planted_other.gpu" in modules
            or ("unused", gpu + "port.h", "planted_wave64_helper") in got or ("unused", gpu + "port.h", "planted_comment_helper") not in got
            or ("unused", gpu + "port.h", "planted_other_helper") not in got
            or gpu + "planted_nested.gpu" not in modules or ("unused", gpu + "port.h", "planted_nested_helper") in got):
        print("  self-test: the ROCm modules, from the set and named by path in a ROCm block, once each and outside comments, did not count as the uses of port.h's helpers")
        ok = False
    # A kernel only a wave of 64 builds may stand in a shape line naming an op whose rows all need a wave of 64.
    count += 1
    if ("kernel", kernel_tables.OPS, "llmx_planted") in kernel_findings(serves):
        print("  self-test: a wave-64 kernel in a shape line naming hyper_entry, whose rows all need a wave of 64, was taken for one that needs a row")
        ok = False
    # A class template's member written outside the class, as Planted<T>::name(, is a member body too, so the override it calls is used and one nothing calls is still reported.
    count += 1
    outside = override_findings(plant(texts, "src/core/utf8.hpp", None, "\nnamespace utf8 {\nstruct PlantedBase {\n    virtual int planted_called() = 0;\n    virtual int planted_uncalled() = 0;\n};\n"
                                      "template <class T> struct PlantedOut : PlantedBase {\n    int planted_called() override;\n    int planted_uncalled() override;\n    int planted_caller();\n};\n"
                                      "template <class T> inline int PlantedOut<T>::planted_called() { return 1; }\ntemplate <class T> inline int PlantedOut<T>::planted_uncalled() { return 2; }\n"
                                      "template <class T> inline int PlantedOut<T>::planted_caller() { return planted_called(); }\n}\n"))
    if (("override", "src/core/utf8.hpp", "PlantedOut::planted_called") in outside or ("override", "src/core/utf8.hpp", "PlantedOut::planted_uncalled") not in outside):
        print("  self-test: an override a class template's member written outside the class calls was taken for one nothing calls, or one nothing calls was missed")
        ok = False
    # The linked check's objects are those built from src/, wherever the tree is checked out: a tree under a path holding src/ must not make a test's objects count.
    with tempfile.TemporaryDirectory() as tmp:
        build = os.path.join(tmp, "src", "llmx", "build")
        made = [os.path.join(build, "CMakeFiles", "llmx-json-test.dir", "tests", "json.cpp.o"),
                os.path.join(build, "CMakeFiles", "llmx.dir", "src", "cli", "main.cpp.o")]
        for path in made:
            os.makedirs(os.path.dirname(path))
            open(path, "wb").close()
        count += 1
        if sorted(product_objects(build)) != [made[1]]:
            print("  self-test: a test object under a path holding src/ was taken for a product source")
            ok = False
    # source_of must place a namespace function at its definition, not at a call inside an initializer list like {f(x)}, 0, { (issue 1399).
    count += 1
    synth = {
        "src/a.hpp": "namespace ns { constexpr int helper(int x) { return x + 1; } }\n",
        "src/b.cpp": "static const Row kRows[] = {{helper(1)}, 0, {2}};\n",
    }
    if source_of(synth, ["ns", "helper"]) != "src/a.hpp":
        print("  self-test: source_of placed a constexpr namespace function at its call site: %s" % (source_of(synth, ["ns", "helper"]),))
        ok = False
    # A function named inside a macro call before a body is defined where its own body is, and a class or function two namespaces name alike is the one of its namespace.
    synth = {
        "src/a.h": "BOUNDS(k, (ns::lanes(true, N)), true)\nvoid g(int n) { h(n); }\n",
        "src/b.h": "namespace ns { constexpr unsigned lanes(bool halves, std::function<int(int (*)(int))> f) { return halves ? 1 : 2; } }\n",
        "src/c.hpp": "namespace top::first { struct Config : second::Config { Config() { n = 1; } }; inline int read(int a) { return a; } }\n",
        "src/d.hpp": "namespace top::second { struct Config { int n = 0; }; inline int read(int a) { return a + 1; } }\n",
        "src/e.hpp": "namespace top { inline int digest(int a, const F& f = {}) { return a; }\ninline int width(int a, F f = F{0, 1}) { return a; } }\n",
        "src/a.cpp": "namespace top { void u() { if (digest(1)) { v(); } if (width(2)) { v(); } } }\n",
    }
    for parts, home in ((["ns", "lanes"], "src/b.h"), (["top", "first", "Config", "Config"], "src/c.hpp"), (["top", "second", "Config", "Config"], "src/d.hpp"),
                        (["top", "first", "read"], "src/c.hpp"), (["top", "second", "read"], "src/d.hpp"), (["top", "digest"], "src/e.hpp"), (["top", "width"], "src/e.hpp")):
        count += 1
        if source_of(synth, parts) != home:
            print("  self-test: source_of placed %s in %s, not %s" % ("::".join(parts), source_of(synth, parts), home))
            ok = False
    # The name check books a member on the file of its body and the linked check on its class's, and the linked check leaves out what the name check reports in either; a class of the same name in a third file is another one.
    synth = {"src/t.hpp": "struct Tier { void probe(int n); void other(); };\n", "src/u.hpp": "inline void Tier::probe(int n) { use(n); }\n", "src/v.hpp": "void other();\n"}
    for reported, name, want in (("src/u.hpp", "probe", True), ("src/t.hpp", "probe", True), ("src/v.hpp", "other", False), ("src/v.hpp", "probe", False)):
        count += 1
        if name_reported(synth, {(reported, "Tier::" + name)}, "src/t.hpp", ["Tier", name]) != want:
            print("  self-test: Tier::%s reported in %s was read as %sreported by the name check" % (name, reported, "not " if want else ""))
            ok = False
    # A name in the parentheses of a call, a kernel's launch bounds or a declaration is no cast to the enum of that name; the casts beside them are.
    count += 1
    synth = {"src/a.h": "#define LANES(name, T) void __launch_bounds__(T) name(int n);\ntemplate <unsigned T> struct A { alignas(T) char c[T]; };\nbool has(Op) const;\n",
             "src/b.hpp": "Kind k(int n) { return (Kind)n; }\nint r = row((ns::Row)n) + (Gone)(n);\nauto l = static_cast<ns::Level>(n);\n"}
    enums = integer_enums(synth, {"T", "Op", "Kind", "Row", "Gone", "Level", "Other"})
    if enums != {"Kind", "Row", "Gone", "Level"}:
        print("  self-test: the enums cast to from an integer were read as %s, not Gone, Kind, Level and Row" % ", ".join(sorted(enums)))
        ok = False
    # A name windows.h defines is refused wherever it stands in code, and min(, max(, small and hyper only in what a source reads after a header of Windows that defines them there.
    count += 1
    lean = "#define NOMINMAX\n#define WIN32_LEAN_AND_MEAN\n"
    synth = {"src/a/near.hpp": "auto near = [](int n) { return n; };\nint far = near(1);\n",
             "tests/own.cpp": "enum class Kind { ERROR, Other };\n#define PLANTED(x) x.OUT\n",
             "src/a/bare.hpp": "#include <winsock2.h>\n", "src/a/least.hpp": "int least = std::min(1, 2);\nint small = 3;\n",
             "tools/bare.cpp": '#include "a/bare.hpp"\n#include "a/least.hpp"\n',
             "tools/late.cpp": lean + "#include <windows.h>\n#include <d3d12.h>\nint hyper = 1;\n",
             "tests/text.cpp": '// near\nconst char* s = "far";\n#undef near\n#ifdef ERROR\n#endif\nint nearest = 0, not_far = 1;\n',
             "src/a/lean.hpp": "#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n#define WIN32_LEAN_AND_MEAN\n#include <windows.h>\n",
             "tests/lean.cpp": '#include "a/lean.hpp"\n#include <windows.h>\nint small = std::max(1, 2);\n',
             "src/a/early.hpp": "int small = std::min(1, 2);\n",
             "tests/before.cpp": '#include "a/early.hpp"\n#include <windows.h>\n#include "a/early.hpp"\nint n = std::min<int>(1, 2) + (std::max)(1, 2);\n',
             "tests/undone.cpp": "#include <windows.h>\n#undef small\n#undef max\n#include <windows.h>\n#include <dxgi.h>\nint small = std::max(1, 2);\n"}
    refused = set(windows_findings(synth))
    want = {("windows",) + k for k in (("src/a/near.hpp", "near"), ("src/a/near.hpp", "far"), ("tests/own.cpp", "ERROR"), ("tests/own.cpp", "OUT"),
                                       ("src/a/least.hpp", "min"), ("src/a/least.hpp", "small"), ("tools/late.cpp", "hyper"))}
    if refused != want:
        print("  self-test: of the names Windows' headers define, %s was refused where none stands and %s was missed" % (sorted(refused - want), sorted(want - refused)))
        ok = False
    stale = dict(listed)
    stale[("unused", "src/core/utf8.hpp", "planted_gone")] = (1, "a planted entry")
    if common.settle_findings(found, SOURCE_CHECKS, stale, say=lambda *a: None):
        print("  self-test: a listed finding that does not occur was accepted")
        ok = False
    return ok, count


def run():
    t0 = time.time()
    texts, _ = common.read_tree()
    listed = common.load_known_findings()
    found = source_findings(texts)
    planted_ok, planted = self_test(texts, found, listed)
    ok = common.settle_findings(found, SOURCE_CHECKS, listed)
    counts = collections.Counter(k[0] for k in found)
    print("dead-code: %d findings (%s) against the list; %d planted faults; %.1f s  [%s]" % (
        len(found), ", ".join("%s %d" % (c, counts[c]) for c in SOURCE_CHECKS if counts[c]), planted, time.time() - t0,
        "ok" if ok and planted_ok else "FAIL"))
    return ok and planted_ok


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--compile":
        compile_launcher(sys.argv[2:])
    parser = argparse.ArgumentParser(description="Dead-code checks; without options, the source checks the suite runs.")
    parser.add_argument("--linked", metavar="BUILD", help="build every target at -O0 with the Vulkan backend into BUILD and check what the executables keep (Linux, GCC)")
    parser.add_argument("--jobs", type=int, default=4, help="parallel build jobs for --linked")
    args = parser.parse_args()
    if not args.linked:
        return 0 if run() else 1
    if not sys.platform.startswith("linux") or not shutil.which("nm"):
        parser.error("--linked needs Linux with GCC, GNU ld, binutils, CMake, the Vulkan headers and glslc")
    t0 = time.time()
    texts, _ = common.read_tree()
    build = os.path.abspath(args.linked)
    linked_build(common.ROOT, build, args.jobs)
    t1 = time.time()
    listed = common.load_known_findings()
    found = linked_findings(texts, build)
    ok = common.settle_findings(found, LINKED_CHECKS, listed)
    counts = collections.Counter(k[0] for k in found)
    print("dead-code --linked: %d findings (%s) against the list; build %.0f s, analysis %.1f s  [%s]" % (
        len(found), ", ".join("%s %d" % (c, counts[c]) for c in LINKED_CHECKS if counts[c]), t1 - t0, time.time() - t1, "ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
