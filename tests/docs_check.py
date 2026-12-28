"""Stale docs: references in the Markdown, and in the code's comments, that the tree no longer has.

Only what a reference names is checked, never whether prose about the code is still true; that is the merge sweep's (AGENTS.md, Dead code and stale docs).
Each finding is keyed by its check, file and name, counted, and held to tests/data/known_findings.txt, which a new finding, a count that differs and a listed one that no longer occurs all fail.
Standard library only; the command and usage checks ask the built binary for its help pages.
"""
import ast
import collections
import contextlib
import datetime
import functools
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import tokenize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common
import cli

sys.path.insert(0, os.path.join(common.ROOT, "tools"))
import kernel_guide
import release_notes
import speed_matrix

CHECKS = ("link", "path", "line-pin", "name", "command", "usage", "test-name", "src-page", "section", "comment", "readme", "changelog", "matrix", "private", "kernel-guide", "paragraph", "ascii", "layout")
CHANGELOG = "CHANGELOG.md"


def doc_files(texts):
    return sorted(p for p in texts if p in ("README.md", "AGENTS.md", "CONTRIBUTING.md", "CLAUDE.md", ".github/copilot-instructions.md", CHANGELOG) or re.fullmatch(r"docs/(src/)?[^/]+\.md", p))


# ----------------------------------------------------------------------------------------------------------------------
# Regions: live text is held to the tree; dated records and plans keep the names they had or will have.

DATED = re.compile(r"20\d\d-\d\d-\d\d")
PLAN_HEADINGS = ("Order of work", "Open questions", "Not chosen", "Out of scope", "Non-goals", "Migration order")
PLAN_DOCS = ("docs/QWEN35.md", "docs/ROADMAP.md")
STATUS_LIVE = ("Status table", "Active feature blocks", "Working rules and ownership")


def heading_region(doc, title, level):
    """The region a heading opens, or None when it inherits its parent's."""
    if doc == "docs/STATUS.md" and level == 2:
        return "live" if title.startswith(STATUS_LIVE) else "plan" if "planned" in title else "record"
    if "planned" in title:
        return "plan"
    if DATED.search(title):
        return "record"
    if level == 2 and title.startswith(PLAN_HEADINGS):
        return "plan"
    return None


def doc_lines(doc, text):
    """(line number, line, region, fenced) for every line of `doc` but a fence's own."""
    fence, stack = False, {}
    # The changelog records what each release changed, so the names it gives may since be gone.
    base = "plan" if doc in PLAN_DOCS else "record" if doc == CHANGELOG else "live"
    for n, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if not fence:
            m = re.match(r"(#{1,6})\s+(.*?)\s*$", line)
            if m:
                level = len(m.group(1))
                stack = {k: v for k, v in stack.items() if k < level}
                stack[level] = heading_region(doc, m.group(2), level)
        region = next((stack[k] for k in sorted(stack, reverse=True) if stack[k]), base)
        yield n, line, region, fence


@functools.lru_cache(maxsize=None)
def headings(text):
    out, fence = [], False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence:
            m = re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)
            if m:
                out.append(m.group(1))
    return tuple(out)


def slugs(text):
    """The anchors GitHub gives a document's headings: lower case, punctuation but - and _ dropped, spaces as -, a repeat numbered."""
    seen, out = collections.Counter(), set()
    for h in headings(text):
        s = re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
        out.add(s if not seen[s] else "%s-%d" % (s, seen[s]))
        seen[s] += 1
    return out


# ----------------------------------------------------------------------------------------------------------------------
# What the tree has: files, the names its code uses, class members, tests, and every command's flags.

ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CODE_TOPS = ("src/", "tests/", "tools/", "cmake/", "docker/", ".github/")
CPP_SOURCES = (".hpp", ".cpp", ".h", ".comp", ".glsl", ".in", ".gpu")
PY_TEXT = (tokenize.STRING,) + tuple(getattr(tokenize, t) for t in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END") if hasattr(tokenize, t))


def python_code(text, keep_strings=True):
    """Python source without its comments and, unless `keep_strings`, without its strings."""
    try:
        return " ".join(t.string for t in tokenize.generate_tokens(io.StringIO(text).readline)
                        if t.type != tokenize.COMMENT and (keep_strings or t.type not in PY_TEXT))
    except (tokenize.TokenError, SyntaxError):
        return text


class Tree:
    def __init__(self, texts, paths, help_pages=None):
        self.texts, self.paths = texts, paths
        self.dirs = {"/".join(p.split("/")[:i]) for p in paths for i in range(1, p.count("/") + 1)}
        self.by_base = collections.defaultdict(list)
        for p in sorted(paths):
            self.by_base[p.rsplit("/", 1)[-1]].append(p)
        self.stems = {os.path.splitext(p.rsplit("/", 1)[-1])[0] for p in paths}
        # The code keeps its strings for the build options a string may carry, and drops them for identifiers and class members, since a name only a message holds is not the code's.
        code, bare = {}, {}
        for p, t in texts.items():
            if not (p.startswith(CODE_TOPS) or p in ("CMakeLists.txt", "build.bat")) or p.endswith(".md"):
                continue
            if p.endswith(CPP_SOURCES):
                code[p], bare[p] = common.cpp_code(t, keep_strings=True), common.cpp_code(t)
            elif p.endswith(".py"):
                code[p], bare[p] = python_code(t), python_code(t, keep_strings=False)
            else:
                code[p] = bare[p] = "\n".join(line for line in t.split("\n") if not line.lstrip().startswith("#"))
        self.code_text = "\n".join(code.values())
        self.bare_text = "\n".join(bare.values())
        self.tokens = set(ID.findall(self.bare_text))
        self.json_keys = set()
        for p in sorted(paths):
            if p.startswith("tests/data/") and p.endswith(".json") and os.path.getsize(os.path.join(common.ROOT, p)) < 8000000:
                with open(os.path.join(common.ROOT, p), encoding="utf-8") as f:
                    self.keys(json.load(f))
        self.members, self.bases = collections.defaultdict(set), collections.defaultdict(set)
        head = re.compile(r"(?<![<,])(?<![<,]\s)\b(?:struct|class|union|enum\s+class|enum|namespace)\s+(?:alignas\s*\([^)]*\)\s*)?([A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)([^;{()]*)\{")
        for p, c in bare.items():
            if not p.endswith((".hpp", ".cpp", ".h")):
                continue
            for m in head.finditer(c):
                depth, j = 0, m.end() - 1
                while j < len(c):
                    depth += (c[j] == "{") - (c[j] == "}")
                    if not depth:
                        break
                    j += 1
                body = set(ID.findall(c[m.end():j]))
                for name in re.split(r"\s*::\s*", m.group(1)):
                    self.members[name] |= body
                if m.group(2).strip().startswith(":"):
                    self.bases[m.group(1)] |= set(re.findall(r"(?:public|private|protected)?\s*(?:\w+::)*(\w+)\s*(?:<[^>]*>)?\s*(?:,|$)", m.group(2).strip()[1:]))
        for p in texts:
            if p.endswith(".py") and p.startswith(("tests/", "tools/")):
                self.members[os.path.splitext(p.rsplit("/", 1)[-1])[0]] |= set(ID.findall(bare[p]))
        cmake = texts["CMakeLists.txt"] + "\n" + texts.get("cmake/tests.cmake", "")
        self.targets, self.ctests = common.cmake_programs(cmake)
        runner = texts["tests/run_tests.py"]
        self.components = dict(re.findall(r'\("([\w-]+)",\s*(?:lambda:\s*)?(\w+)\.run', runner))
        self.build_text = "\n".join(t for p, t in texts.items() if p in ("CMakeLists.txt", "build.bat") or p.startswith(("cmake/", ".github/", "docker/")))
        self.tool_flags = {}
        parsed = {}
        for p, t in texts.items():
            if p.startswith(("tools/", "tests/")) and p.endswith(".py"):
                parsed[p] = set()
                for m in re.finditer(r"add_argument\(([^)]*)", t):
                    parsed[p] |= set(re.findall(r"""["'](-{1,2}[A-Za-z][\w-]*)["']""", m.group(1)))
        for p, t in texts.items():
            if p in parsed:
                flags = set(parsed[p])
                # A script without a parser of its own takes the flags it names, and those of a module beside it that it hands its arguments to, as `module.function(argv, ...)`.
                if not flags:
                    flags = set(re.findall(r"""["'](--?[A-Za-z][\w-]*)["']""", t))
                    aliases = {alias or name: name for name, alias in re.findall(r"^import\s+(\w+)(?:\s+as\s+(\w+))?\s*$", t, re.M)}
                    for name in re.findall(r"\b(\w+)\.\w+\(\s*(?:sys\.)?argv\b", t):
                        flags |= parsed.get(p.rsplit("/", 1)[0] + "/" + aliases.get(name, name) + ".py", set())
                self.tool_flags[p] = flags
            elif p.startswith(("tools/", "tests/")) and p.endswith(".cpp"):
                self.tool_flags[p] = set(re.findall(r'"(--?[A-Za-z][\w-]*)"', t))
        # The planted copies whose code changes take the help pages already read.
        self.help = help_pages if help_pages is not None else read_help_pages()
        self.commands = {c: set().union(*(g["spellings"] for g in groups)) for c, groups in self.help.items()}

    def keys(self, o):
        if isinstance(o, dict):
            for k, v in o.items():
                self.json_keys.add(k)
                self.keys(v)
        elif isinstance(o, list):
            for v in o[:200]:
                self.keys(v)

    def known(self, name):
        """Whether an identifier is one the tree has: in code, a test data key, a file stem or a test's name."""
        return name in self.tokens or name in self.json_keys or name in self.stems or name in self.ctests or name in self.components \
            or name in self.targets

    def member(self, scope, name, seen=None):
        if name in self.members.get(scope, ()) or (scope + "::" + name) in self.bare_text:
            return True
        seen = seen if seen is not None else set()
        for b in self.bases.get(scope, ()):
            if b not in seen:
                seen.add(b)
                if self.member(b, name, seen):
                    return True
        return False

    def resolve(self, path, doc):
        """Whether a repository path as a doc writes it exists: from the root, under src/, beside the doc, by basename or by suffix; a glob when any file matches."""
        q = path.replace("\\", "/").lstrip("./") if not path.startswith("../") else path.replace("\\", "/")
        q = q.rstrip("/")
        if not q:
            return True
        near = os.path.normpath(os.path.join(os.path.dirname(doc), q)).replace(os.sep, "/")
        cands = (q, "src/" + q, near)
        everything = self.paths | self.dirs
        if "*" in q:
            pats = [re.compile(re.escape(c).replace(r"\*", "[^/]*") + "$") for c in cands]
            return any(p.match(f) for p in pats for f in everything)
        if any(c in everything for c in cands):
            return True
        if "/" not in q:
            return q in self.by_base
        return any(f.endswith("/" + q) for f in everything)


def read_help_pages():
    """Each command's option groups from the binary's help pages: [{spellings, default}], by command."""
    pages = {}
    with tempfile.TemporaryDirectory(prefix="llmx_docs_") as directory:
        overview = cli.help_page(None, directory)
        for c in re.findall(r"^  ([a-z][a-z-]*) ", overview, re.M):
            groups = []
            for line in cli.help_page(c, directory).splitlines():
                m = re.match(r"  (-\S.*?)(?:  +(.*)|$)", line)
                if m:
                    groups.append({"spellings": {s.split(" ", 1)[0] for s in m.group(1).split(", ")}, "text": m.group(2) or ""})
                elif groups and re.match(r"\s{4,}\S", line):
                    groups[-1]["text"] += " " + line.strip()
                elif not line.strip():
                    groups.append({"spellings": set(), "text": ""})
            groups = [g for g in groups if g["spellings"]]
            for g in groups:
                d = re.search(r"\(default: ([^)]*)\)", g.pop("text"))
                g["default"] = d.group(1).strip() if d else None
            pages[c] = groups
    return pages


# ----------------------------------------------------------------------------------------------------------------------
# The references a line makes.

MD_LINK = re.compile(r"!?\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SPAN = re.compile(r"(`+)(.+?)\1")
FILE_LINE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:hpp|cpp|h|py|md|comp|glsl|yml|txt|cmake|in|bat|json|sh)):(\d+)")
LINE_SUFFIX = re.compile(r":\d+(?:[-,]\d+)*$")
PIN = re.compile(r"\bat\s+`?[0-9a-f]{7,40}\b")
BARE_PATH = re.compile(r"(?<![\w/`.<-])((?:docs|src|tests|tools|cmake|docker|\.github)/[\w./*-]*[\w/*])")
DOC_PATH = re.compile(r"(?<![\w/.-])(docs/[\w./-]*\.md)\b")
ROOT_FILES = ("CMakeLists.txt", "build.bat", "README.md", "AGENTS.md", ".gitignore")
RUNTIME = ("build/", "build\\", "generated/", "~", "<", "%", "$", "/", "C:", "c:", ".cache/", "models--")
# A doc's heading named with its file, backticked or not: "(AGENTS.md, Tests)"; and one of the same doc: "(Tests, above)".
SECTION = re.compile(r"\(`?((?:docs/)?[A-Z][\w-]*\.md)`?,\s+([A-Z][^)`]*)\)")
NEAR_SECTION = re.compile(r"\(([A-Z][^()`]*?),\s+(?:above|below)\)")
ROADMAP_ITEM = re.compile(r"ROADMAP(?:\.md)?`?\s*\(?#(\d+[a-z]?)\b")


def is_path(t):
    return " " not in t and ("/" in t or re.search(r"\.(?:hpp|cpp|h|py|md|comp|glsl|json|yml|bat|in|cmake|txt|sh)$", t)) \
        and not re.search(r"[(){}\[\]=,;\"'|]", t) and not re.match(r"^(?:https?:|-)", t)


def rooted(t, src_dirs):
    q = t.replace("\\", "/").lstrip("./")
    return q.startswith(("src/", "docs/", "tests/", "tools/", "cmake/", "docker/", ".github/") + tuple(d + "/" for d in src_dirs)) \
        or q in ROOT_FILES or ("/" not in q and re.search(r"\.(?:hpp|cpp|comp|glsl|py)$", q) is not None) \
        or re.fullmatch(r"[A-Z][A-Z0-9-]*\.md", q) is not None


def branch_like(p):
    """Whether a path that is not in the tree may be a branch, such as `tools/server-load-v2`: no extension and no closing `/`, as a file or a directory would have."""
    return not p.endswith("/") and "." not in p.rsplit("/", 1)[-1]


def sentence_at(block, pos):
    """The sentence of `block` around `pos`: from the last full stop before it to the next."""
    start = max(block.rfind(". ", 0, pos), block.rfind(".\n", 0, pos))
    end = min([i for i in (block.find(". ", pos), block.find(".\n", pos)) if i >= 0] or [len(block)])
    return block[start + 1:end + 1]


def blocks(lines):
    """The paragraph or list item each (number, line) belongs to, as its joined text and the line's offset in it."""
    out, cur = {}, []

    def close():
        text, off = "\n".join(l for _, l in cur), 0
        for k, l in cur:
            out[k] = (text, off)
            off += len(l) + 1

    for n, line in lines:
        s = line.strip()
        if not s or re.match(r"(?:[-*+]|\d+[.)])\s|#|\|", s):
            close()
            cur = [(n, line)] if s else []
        else:
            cur.append((n, line))
    close()
    return out


def command_words(text):
    try:
        words = shlex.split(text.replace("\\", "/"), posix=True)
    except ValueError:
        words = text.replace("\\", "/").split()
    return words


def flags_in(words):
    return [w.split("=")[0].rstrip(",.;:)") for w in words if re.match(r"-{1,2}[A-Za-z]", w)]


def check_command(tree, text, prefixed=True):
    """The problems of one command line: an llmx command it lacks or a flag the command does not take, or a flag a script or a built tool does not take.
    Returns None for a line that is not one of the tree's commands, else a list of problems."""
    words = command_words(text.strip().lstrip("$> ").strip())
    if not words:
        return None
    first = words[0]
    if re.search(r"(^|/)llmx(\.exe)?$", first) and prefixed or not prefixed and first in tree.commands:
        rest = words[1:] if prefixed else words
        if not rest or rest[0].startswith(("-", "<")):
            bad = [f for f in flags_in(rest) if f not in ("--version", "--help", "-h")]
            return ["llmx %s" % f for f in bad]
        if rest[0] not in tree.commands:
            return ["llmx " + rest[0]] if re.fullmatch(r"[a-z]+", rest[0]) else []
        return ["%s %s" % (rest[0], f) for f in flags_in(rest[1:]) if f not in tree.commands[rest[0]] | {"--help", "-h"}]
    m = re.search(r"(?:^|/)(llmx-[\w-]+?)(?:\.exe)?$", first)
    if m and prefixed:
        source = tree.targets.get(m.group(1))
        if not source:
            return [m.group(1)]
        return ["%s %s" % (m.group(1), f) for f in flags_in(words[1:]) if f not in tree.tool_flags.get(source, set()) | {"--help", "-h"}]
    if not prefixed and first in tree.ctests:
        source = tree.targets.get(tree.ctests[first])
        return ["%s %s" % (first, f) for f in flags_in(words[1:]) if f not in tree.tool_flags.get(source, set())]
    if first in ("python", "python3", "py") or first.endswith(".py"):
        i = 0 if first.endswith(".py") else 1
        while i < len(words) and words[i] in ("-X", "-u", "-B", "utf8"):
            i += 1
        if i >= len(words) or words[i] == "-m" or words[i] == "-" or not words[i].startswith(("tests/", "tools/")):
            return None
        script = words[i]
        if script not in tree.texts:
            return [script]
        return ["%s %s" % (script, f) for f in flags_in(words[i + 1:]) if f not in tree.tool_flags.get(script, set()) | {"--help", "-h"}]
    return None


class Findings(dict):
    """(check, file, name) -> [where each occurrence was seen]; an occurrence is counted once however many problems it has."""

    def __init__(self):
        super().__init__()
        self.at = set()

    def add(self, check, path, name, where, why, column=0):
        if (check, path, name, where, column) not in self.at:
            self.at.add((check, path, name, where, column))
            self.setdefault((check, path, name), []).append("%s:%s, %s" % (path, where, why))


def section_findings(tree, line, doc=None):
    """The references `line` makes to a doc's heading or a ROADMAP item that the tree lacks; `doc` is the doc a heading named without its file belongs to."""
    out = []
    for m in SECTION.finditer(line):
        target, title = m.group(1), m.group(2).strip().split(",")[0].strip()
        target = target if target.startswith("docs/") or target in ROOT_FILES else "docs/" + target
        if not has_heading(tree, target, title):
            out.append(("%s, %s" % (m.group(1), title), m.start(), "no such heading"))
    for m in NEAR_SECTION.finditer(line) if doc else ():
        title = m.group(1).strip()
        if not has_heading(tree, doc, title) and not has_label(tree, doc, title):
            out.append(("%s, %s" % (title, line[m.end(1) + 1:m.end() - 1].strip()), m.start(), "no such heading in this doc"))
    for m in ROADMAP_ITEM.finditer(line):
        if not any(h.startswith(m.group(1) + ".") for h in headings(tree.texts["docs/ROADMAP.md"])):
            out.append(("ROADMAP #" + m.group(1), m.start(), "no such item"))
    return out


def has_label(tree, doc, title):
    """Whether `doc` has a bold label that starts with `title`, such as a block's **Gates**, which a reference within the doc may name as it names a heading."""
    t = title.lower()
    return any(b.lower().startswith(t) for b in re.findall(r"\*\*([^*\n]+)\*\*", tree.texts.get(doc, "")))


def has_heading(tree, doc, title):
    hs = [re.sub(r"[`*\"]", "", h).lower() for h in headings(tree.texts.get(doc, ""))]
    return any(h.startswith(re.sub(r"[`*\"]", "", title).lower()) for h in hs)


def reference_findings(tree):
    """`link`, `path`, `line-pin`, `name`, `command` and `section`: what each doc's lines name that the tree lacks, then the docs and headings the code's comments name."""
    found = Findings()
    src_dirs = sorted({p.split("/")[1] for p in tree.paths if p.startswith("src/") and p.count("/") >= 2})
    slug_cache = {}

    for doc in doc_files(tree.texts):
        lines = list(doc_lines(doc, tree.texts[doc]))
        paragraph = blocks((n, l) for n, l, _, fence in lines if not fence)
        for n, line, region, fence in lines:
            live = region == "live"

            def add(check, name, why, column=0):
                found.add(check, doc, name, n, why, column)

            if fence:
                if live:
                    problems = check_command(tree, line)
                    for p in problems or ():
                        add("command", p, "a command line the tree does not take")
                continue
            # Links and references to a heading, in every region.
            for m in MD_LINK.finditer(line):
                target = m.group(2)
                if re.match(r"(?:https?|mailto):", target):
                    continue
                path, _, anchor = target.partition("#")
                dest = os.path.normpath(os.path.join(os.path.dirname(doc), path)).replace(os.sep, "/") if path else doc
                if path and dest not in tree.paths and dest.rstrip("/") not in tree.dirs:
                    add("link", target, "no such file", m.start())
                elif anchor and dest.endswith(".md"):
                    if dest not in slug_cache:
                        slug_cache[dest] = slugs(tree.texts.get(dest, ""))
                    if anchor not in slug_cache[dest]:
                        add("link", target, "no such heading", m.start())
            for name, column, why in section_findings(tree, line, doc):
                add("section", name, why, column)
            # Line references carry the commit they point into, in every region.
            text, off = paragraph.get(n, (line, 0))
            for m in FILE_LINE.finditer(line):
                if not PIN.search(sentence_at(text, off + m.start())):
                    add("line-pin", m.group(0), "a line number without the commit it points into", m.start())
            if not live:
                continue
            prose = MD_LINK.sub(" ", SPAN.sub(" ", line))
            for m in BARE_PATH.finditer(prose):
                p = m.group(1).rstrip(".,;:)")
                if not tree.resolve(p, doc) and not branch_like(p):
                    add("path", p, "no such path", m.start())
            for m in re.finditer(r"(?<![\w-])-DLLMX_\w+", line):
                if not re.search(r"\b" + m.group(0)[2:] + r"\b", tree.build_text + "\n" + tree.code_text):
                    add("command", m.group(0), "no such build option", m.start())
            for m in SPAN.finditer(line):
                span_findings(tree, doc, m.group(2).strip(), src_dirs, lambda check, name, why, c=m.start(): add(check, name, why, c))
    for path, n, comment in code_comments(tree.texts):
        for m in DOC_PATH.finditer(comment):
            if m.group(1) not in tree.paths:
                found.add("path", path, m.group(1), n, "a comment names a doc that does not exist", m.start())
        for name, column, why in section_findings(tree, comment):
            found.add("section", path, name, n, "a comment names a heading or item the doc lacks", column)
    return found


def code_comments(texts):
    """(path, line number, text) of every comment, and every Python docstring, in the code and build files."""
    for p, t in sorted(texts.items()):
        if (p.startswith(CODE_TOPS) or p in ("CMakeLists.txt", "build.bat")) and not p.endswith(".md"):
            for n, line in comments_of(p, t):
                yield p, n, line


@functools.lru_cache(maxsize=None)
def comments_of(p, t):
    """(line number, text) of each comment line of the file `p` holding `t`; each planted copy of the tree reads the same files."""
    out = []
    if p.endswith(CPP_SOURCES):
        for m in common.CPP_BLANKS.finditer(t):
            if m.group(0).startswith("/"):
                first = t.count("\n", 0, m.start()) + 1
                for k, line in enumerate(m.group(0).split("\n")):
                    out.append((first + k, line))
    elif p.endswith(".py"):
        try:
            for tok in tokenize.generate_tokens(io.StringIO(t).readline):
                if tok.type == tokenize.COMMENT:
                    out.append((tok.start[0], tok.string))
            for node in ast.walk(ast.parse(t)):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node, clean=False):
                    first = node.body[0].lineno
                    for k, line in enumerate(ast.get_docstring(node, clean=False).split("\n")):
                        out.append((first + k, line))
        except (tokenize.TokenError, SyntaxError):
            pass
    else:
        for n, line in enumerate(t.split("\n"), 1):
            m = re.search(r"(?:^|\s)(?:#|::|rem\s)(.*)", line, re.I) if p.endswith(".bat") else re.search(r"(?:^|\s)#(.*)", line)
            if m:
                out.append((n, m.group(1)))
    return tuple(out)


def span_findings(tree, doc, t, src_dirs, add):
    """What one inline code span of live text names: a path, a command, a qualified name or a call; `add(check, name, why)` takes each problem."""
    if not t:
        return
    words = t.split()
    # A program with arguments is a command line; a bare `llmx-vulkan` is a target's name.
    if re.match(r"^(\.?[/\\])?(build[/\\](Release[/\\])?)?llmx(-[\w-]+)?(\.exe)?\s", t) or re.match(r"^(python3?|py)\s", t):
        for p in check_command(tree, t) or ():
            add("command", p, "a command line the tree does not take")
        return
    if len(words) > 1 and (words[0] in tree.commands or words[0] in tree.ctests) and re.search(r"\s-{1,2}[A-Za-z]", t):
        for p in check_command(tree, t, prefixed=False) or ():
            add("command", p, "a command line the tree does not take")
        return
    m = re.fullmatch(r"((?:[\w.-]+/)*[\w.-]+\.(?:hpp|cpp|h|py|comp|glsl))(?::|\s+)([A-Za-z_~][\w:~]*)", t)
    if m:
        if tree.resolve(m.group(1), doc):
            path = next((p for p in (m.group(1), "src/" + m.group(1)) if p in tree.texts), None) or \
                next((p for p in tree.texts if p.endswith("/" + m.group(1))), None)
            symbol = m.group(2).split("::")[-1].lstrip("~")
            if path and not re.search(r"\b" + re.escape(symbol) + r"\b", tree.texts[path]):
                add("path", t, "the file has no " + symbol)
        else:
            add("path", t, "no such path")
        return
    # A path with a line number is the path; the line number is the line-pin check's.
    path = LINE_SUFFIX.sub("", t) if FILE_LINE.fullmatch(t) else t
    if is_path(path):
        if path.startswith(RUNTIME) or re.search(r"[<>%$~]", path) or not rooted(path, src_dirs) or re.fullmatch(r"[0-9a-f]{40,64}", path):
            return
        if not tree.resolve(path, doc) and not branch_like(path):
            add("path", path, "no such path")
        return
    # A qualified name, with or without arguments, and a call with arguments; `name()` alone is a plain name, which may be another program's.
    qualified = re.fullmatch(r"~?[A-Za-z_]\w*(?:<[^<>]*>)?(?:::~?[A-Za-z_]\w*(?:<[^<>]*>)?)+(\(.*\))?", t)
    call = re.fullmatch(r"([A-Za-z_][\w.]*)\((.+)\)", t)
    if qualified:
        head = re.sub(r"<[^<>]*>", "", t.split("(")[0])
        if not head.startswith("std::"):
            parts = [p.lstrip("~") for p in head.split("::")]
            bad = [p for p in parts if not tree.known(p)]
            if bad:
                add("name", t, "the tree has no " + bad[0])
            elif head not in tree.bare_text and not all(tree.member(a, b) for a, b in zip(parts, parts[1:])):
                add("name", t, "no such member")
    elif call:
        callee = call.group(1)
        bad = [p for p in re.split(r"\.|->", callee) if p and not tree.known(p)]
        if bad and callee not in tree.bare_text:
            add("name", t, "the tree has no " + bad[0])
    args = re.fullmatch(r"[\w:~.<>-]+\((.*)\)", t)
    if args and (qualified or call):
        for a in sorted(set(ID.findall(re.sub(r'"[^"]*"', "", args.group(1))))):
            if len(a) >= 3 and not a.isupper() and not tree.known(a):
                add("name", t, "an argument the tree has no name for: " + a)


# ----------------------------------------------------------------------------------------------------------------------
# docs/CLI.md against the help pages, and the load tool's table against its options.

USAGE = "docs/CLI.md"
NUMBER = r"-?\d+(?:\.\d+)?"


def usage_sections(text):
    """CLI.md's level-2 sections: [(command or None, heading, [(line number, line)])]."""
    out = []
    for n, line in enumerate(text.split("\n"), 1):
        if line.startswith("## "):
            m = re.match(r"## `llmx (\w[\w-]*)", line)
            out.append((m.group(1) if m and not line.startswith("## `llmx --") else None, line, []))
        elif out:
            out[-1][2].append((n, line))
    return out


def number(v):
    """The number a default is, written alone or before a parenthesis, or None."""
    m = re.fullmatch(r"`?(" + NUMBER + r")`?(?:\s*\(.*\))?", (v or "").strip())
    return float(m.group(1)) if m else None


def row_default(cells, header):
    """A table row's numeric default: its Default column, or the one 'default N' of its text."""
    if "default" in header and header.index("default") < len(cells):
        return number(cells[header.index("default")])
    said = re.findall(r"\bdefault(?:s to| is)?:?\s+`?(" + NUMBER + r")`?(?![\w.])", " ".join(cells[1:]))
    return float(said[0]) if len(said) == 1 else None


def table_rows(lines):
    """(line number, first cell's flags, cells, header) of every table row of `lines`."""
    header = None
    for n, line in lines:
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if set(line.replace("|", "").strip()) <= set("-: "):
            continue
        yield n, re.findall(r"`(-{1,2}[A-Za-z][\w-]*)", cells[0]), cells, header


def usage_findings(tree):
    """`usage`: each command's flags as its help page lists them against its CLI.md section, synopsis, table and numeric defaults, the option reference against every help page, and the load tool's options against its table."""
    found = Findings()

    def add(name, n, why):
        found.add("usage", USAGE, name, n, why)

    text = tree.texts[USAGE]
    sections = usage_sections(text)
    commands = sorted(c for c in tree.commands)
    if not commands or not any(tree.help[c] for c in commands):
        raise RuntimeError("the binary's help pages list no commands or no flags, so docs/CLI.md would be held to nothing")
    flag = re.compile(r"(?<![\w-])(-{1,2}[A-Za-z][\w-]*)")
    for c in commands:
        own = [s for s in sections if s[0] == c]
        if not own:
            add(c, 1, "a command with no section")
            continue
        read = own + ([s for s in sections if s[0] == "generate"] if c == "chat" else [])
        mentioned = {f for _, _, lines in read for _, line in lines for f in flag.findall(line)}
        mentioned |= {f for _, h, _ in read for f in flag.findall(h)}
        heading_flags = {f for _, h, _ in own for f in flag.findall(h)}
        exhaustive = heading_flags and not any(re.search(r"\[(?:flags|options)\.\.\.\]", h) for _, h, _ in own)
        taken = tree.commands[c]
        for g in tree.help[c]:
            name = max(g["spellings"], key=len)
            if not g["spellings"] & mentioned:
                add("%s %s" % (c, name), own[0][2][0][0] - 1, "a flag the command takes that its section never names")
            if exhaustive and not g["spellings"] & heading_flags:
                add("%s %s synopsis" % (c, name), own[0][2][0][0] - 1, "a flag the command takes that its synopsis leaves out")
        for f in sorted(heading_flags - taken):
            add("%s %s" % (c, f), own[0][2][0][0] - 1, "a synopsis flag the command does not take")
        defaults = {max(g["spellings"], key=len): number(g["default"]) for g in tree.help[c]}
        for _, _, lines in own:
            for n, flags, cells, header in table_rows(lines):
                for f in flags:
                    if f not in taken:
                        add("%s %s" % (c, f), n, "a table row for a flag the command does not take")
                    group = next((g for g in tree.help[c] if f in g["spellings"]), None)
                    ours = row_default(cells, header)
                    theirs = defaults.get(max(group["spellings"], key=len)) if group else None
                    if ours is not None and theirs is not None and ours != theirs:
                        add("%s %s default" % (c, f), n, "default %g here, %g in the help" % (ours, theirs))
    # The option reference: a row for each flag, naming only flags a command takes, its numeric default every help page's.
    reference = next((s for s in sections if s[1] == "## Option reference"), None)
    rows = set()
    for n, flags, cells, header in table_rows(reference[2] if reference else []):
        for f in flags:
            rows.add(f)
            groups = [g for c in commands for g in tree.help[c] if f in g["spellings"]]
            if not groups:
                add("reference " + f, n, "an option reference row for a flag no command takes")
            ours = row_default(cells, header)
            for theirs in {number(g["default"]) for g in groups} - {None}:
                if ours is not None and ours != theirs:
                    add("reference %s default" % f, n, "default %g here, %g in the help" % (ours, theirs))
    for c in commands:
        for g in tree.help[c]:
            if reference and not g["spellings"] & rows:
                rows |= g["spellings"]
                add("reference " + max(g["spellings"], key=len), reference[2][0][0] - 1, "a flag the option reference has no row for")
    for c, h, lines in sections:
        if c and c not in tree.commands:
            add(c, lines[0][0] - 1 if lines else 1, "a section for a command the binary lacks")
    # The load tool's table against its options.
    tool = "tools/server_load.py"
    options = {}
    for node in ast.walk(ast.parse(tree.texts[tool])):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("-")]
            default = next((k.value.value for k in node.keywords if k.arg == "default" and isinstance(k.value, ast.Constant)), None)
            for name in names:
                options[name] = default if isinstance(default, (int, float)) and not isinstance(default, bool) else None
    section = next((s for s in sections if "`%s`" % tool in s[1]), None)
    if not section:
        add(tool, 1, "no section documents the load tool")
        return found
    rows = set()
    for n, flags, cells, header in table_rows(section[2]):
        for f in flags:
            rows.add(f)
            if f not in options:
                add("%s %s" % (tool, f), n, "a table row for an option the tool does not take")
            ours = row_default(cells, header)
            if ours is not None and options.get(f) is not None and ours != options[f]:
                add("%s %s default" % (tool, f), n, "default %g here, %g in the tool" % (ours, options[f]))
    for f in sorted(set(options) - rows - {"-h", "--help"}):
        add("%s %s" % (tool, f), section[2][0][0] - 1, "an option of the tool its table leaves out")
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Test names, and the docs/src page of every source file.

TEST_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Spans masked as \0N\0, listed with commas or "and".
SPAN_LIST = r"\x00\d+\x00(?:(?:,\s*(?:and\s+)?|\s+and\s+)\x00\d+\x00)*"
CTEST_SPANS = re.compile(r"\bCTests?\b(?:\s*[\w',]+){0,3}?\s*(" + SPAN_LIST + ")")
COMPONENT_SPANS = re.compile(r"\bcomponents?\s+(" + SPAN_LIST + r")|(" + SPAN_LIST + r")\s+components?\b")
TESTS_DOC = "docs/TESTS.md"
# A line of docs/TESTS.md that opens with a test's name and what it does: "`sampler` calls ...".
OPENER = re.compile(r"`([a-z0-9]+(?:-[a-z0-9]+)*)` [a-z]+s\b")


def presented_tests(line):
    """(name, 'ctest' or 'component', column) for each name `line` presents as a test: a span listed after CTest, or beside component.
    A program's name, `llmx-...`, is no test's."""
    spans = []

    def hold(m):
        spans.append((m.group(2).strip(), m.start()))
        return "\x00%d\x00" % (len(spans) - 1)

    masked = SPAN.sub(hold, line)
    out = []
    for pattern, what in ((CTEST_SPANS, "ctest"), (COMPONENT_SPANS, "component")):
        for m in pattern.finditer(masked):
            for i in re.findall(r"\x00(\d+)\x00", next(g for g in m.groups() if g)):
                name, column = spans[int(i)]
                if TEST_NAME.fullmatch(name) and not name.startswith("llmx"):
                    out.append((name, what, column))
    return out


def test_name_findings(tree):
    """`test-name`: a name a live doc presents as a CTest or a suite component, or that opens a line of docs/TESTS.md, that the tree does not have as one; another test-like name in docs/TESTS.md or docs/CI.md that nothing in the tree names; and a CTest or suite component docs/TESTS.md never describes."""
    found = Findings()
    page = tree.texts[TESTS_DOC]
    exact = {"ctest": (tree.ctests, "a CTest the tree lacks"), "component": (tree.components, "a suite component the tree lacks")}
    for doc in doc_files(tree.texts):
        for n, line, region, fence in doc_lines(doc, tree.texts[doc]):
            if region != "live" or fence:
                continue
            in_tests = doc == TESTS_DOC
            held = set()
            for name, what, column in presented_tests(line):
                held.add(column)
                if name not in exact[what][0]:
                    found.add("test-name", doc, name, n, exact[what][1], column)
            m = OPENER.match(line) if in_tests else None
            if m:
                held.add(0)
                if m.group(1) not in tree.ctests and m.group(1) not in tree.components:
                    found.add("test-name", doc, m.group(1), n, "a test docs/TESTS.md describes that the tree lacks")
            if in_tests or doc == "docs/CI.md":
                for s in SPAN.finditer(line):
                    t = s.group(2).strip()
                    if s.start() not in held and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", t) and not tree.known(t) \
                            and t not in tree.code_text and t not in tree.build_text:
                        found.add("test-name", doc, t, n, "a test name the tree lacks", s.start())
    named = set(re.findall(r"`([^`\n]+)`", page))
    for name, target in sorted(tree.ctests.items()):
        if name not in named and tree.targets.get(target, "") not in named:
            found.add("test-name", TESTS_DOC, name, 1, "a CTest docs/TESTS.md never describes")
    for name, module in sorted(tree.components.items()):
        if name not in named and "tests/%s.py" % module not in named:
            found.add("test-name", TESTS_DOC, name, 1, "a suite component docs/TESTS.md never describes")
    return found


def src_page_findings(tree):
    """`src-page`: a src/ file no docs/src page's title names, as the file or a directory holding it, or one two titles name, and a title naming a path that does not exist."""
    found, titles = Findings(), {}
    for p in sorted(tree.texts):
        if re.fullmatch(r"docs/src/[^/]+\.md", p):
            first = tree.texts[p].split("\n", 1)[0]
            m = re.match(r"#\s+`?([^`\s]+)`?", first)
            if m:
                t = m.group(1)
                titles[p] = t if t.startswith("src/") else "src/" + t
    for page, t in titles.items():
        if t.rstrip("/") not in tree.paths and t.rstrip("/") not in tree.dirs:
            found.add("src-page", page, t, 1, "the title names %s, which does not exist" % t)
    for f in sorted(p for p in tree.paths if p.startswith("src/")):
        pages = [page for page, t in titles.items() if t == f or t.endswith("/") and f.startswith(t)]
        if not pages:
            found.add("src-page", f, "no page", 1, "no docs/src page's title names it or a directory holding it")
        elif len(pages) > 1:
            found.add("src-page", f, "pages " + ", ".join(pages), 1, "several pages name it")
    return found


# ----------------------------------------------------------------------------------------------------------------------
# README: its support tables, flags and documentation list against the code and docs that hold the same facts.

README = "README.md"
MODELS = "docs/MODELS.md"
DTYPES = "docs/DTYPES.md"
HUB_OVERVIEW = "docker/hub-overview.md"
GPU_CORE = ("src/backends/gpu/kernel_table.hpp", "TypeKernels kTypes[] =")
# The table each backend's supports_type reads: CPU the decoder registry, Vulkan its weight formats, ROCm and CUDA the shared GPU core's types.
TYPE_TABLES = {"cpu": ("src/quant/quant.hpp", "Registry() : types_"), "vulkan": ("src/backends/vulkan/vulkan_kernels.hpp", "WeightKernels weight_formats[] ="),
               "rocm": GPU_CORE, "cuda": GPU_CORE}
STATUS_RECORD = re.compile(r"docs/STATUS-\d{4}-\d\d\.md")


def braced(tree, path, anchor):
    """The code inside the braces that follow `anchor` in `path`, comments blanked, or None when the anchor or its braces are gone."""
    code = common.cpp_code(tree.texts.get(path, ""), keep_strings=True)
    at = code.find(anchor)
    i = code.find("{", at) if at >= 0 else -1
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(code)):
        depth += (code[j] == "{") - (code[j] == "}")
        if not depth:
            return code[i + 1:j]
    return None


def readme_tables(text, doc=README):
    """(line number, cells, header) of each row of `doc`'s tables outside code fences, by the header's first cell."""
    tables = collections.defaultdict(list)
    lines = [(n, line) for n, line, _, fence in doc_lines(doc, text) if not fence]
    for n, _, cells, header in table_rows(lines):
        tables[header[0]].append((n, cells, header))
    return tables


def cell_status(cell, names):
    """name -> 'supported', 'planned' or None for the types `names` of one cell: `X` supported, `Y` planned per type, else the cell's first word for all."""
    per = {n: s.lower() for n, s in re.findall(r"`(\w+)` (supported|planned)\b", cell, re.I)}
    if per:
        return {n: per.get(n) for n in names}
    word = cell.split()[0].lower().rstrip(",;:") if cell.split() else ""
    return {n: word if word in ("supported", "planned") else None for n in names}


def readme_findings(tree):
    """`readme`: the models tables of README and MODELS name the registered architectures, MODELS's weight types table each backend's types, DTYPES's --dtype table the GPU core's 16-bit integer types; README's flags are the help pages', and every docs/ page is reached from its Documentation section."""
    found = Findings()
    text = tree.texts[README]
    tables = readme_tables(text)

    def add(name, n, why, doc=README):
        found.add("readme", doc, name, n, why)

    anchors = {}

    def anchored(where):
        if where not in anchors:
            anchors[where] = braced(tree, *where)
            if anchors[where] is None:
                add("anchor " + where[1], 1, "%s no longer holds `%s`; update the readme check's anchor (TYPE_TABLES, GPU_CORE or the registry's)" % where)
        return anchors[where] or ""

    registered = set(re.findall(r'\{\s*"([\w-]+)"', anchored(("src/model/arch/registry.hpp", "ArchEntry kArchitectures[] ="))))
    models = readme_tables(tree.texts.get(MODELS, ""), MODELS)
    for doc, doc_tables in ((README, tables), (MODELS, models)):
        rows = {}
        for n, cells, _ in doc_tables.get("architecture", ()):
            m = re.match(r"`([\w-]+)`", cells[0])
            if m:
                rows[m.group(1)] = n
                if m.group(1) not in registered:
                    add("architecture " + m.group(1), n, "src/model/arch/registry.hpp registers no `%s`; remove the row, or name a planned one without backticks" % m.group(1), doc)
        first = min(rows.values(), default=1)
        for a in sorted(registered - set(rows)):
            add("architecture " + a, first, "src/model/arch/registry.hpp registers `%s` and the models table has no row for it; add one" % a, doc)

    reads = {b: set(re.findall(r"\bGGML_TYPE_(\w+)", anchored(where))) for b, where in TYPE_TABLES.items()}
    named = set()
    weights = models.get("weight type", ())
    for n, cells, header in weights:
        types = re.findall(r"`(\w+)`", cells[0])
        named |= set(types)
        for i, h in enumerate(header[1:len(cells)], 1):
            backend = h.split()[0]
            if backend not in reads:
                continue
            table = "%s %s" % TYPE_TABLES[backend]
            for t, status in cell_status(cells[i], types).items():
                if status == "supported" and t not in reads[backend]:
                    add("%s %s" % (backend, t), n, "marked Supported, but %s has no %s row; mark it Planned" % (table, t), MODELS)
                elif status == "planned" and t in reads[backend]:
                    add("%s %s" % (backend, t), n, "marked Planned, but %s reads it; mark it Supported" % table, MODELS)
    for t in sorted(set().union(*reads.values()) - named):
        add("weight format " + t, weights[0][0] if weights else 1, "a backend reads %s and no row of the weight types table names it; add it to a row" % t, MODELS)

    # The GPU core's types with twin kernels are those with 16-bit integer blocks.
    twins = set(re.findall(r'\{\s*quant::GGML_TYPE_(\w+),\s*"\w+"(?:,\s*\w+){4},\s*&', anchored(GPU_CORE)))
    for n, cells, header in readme_tables(tree.texts.get(DTYPES, ""), DTYPES).get("`--dtype`", ()):
        if cells[0] != "`f16`":
            continue
        for i, h in enumerate(header[1:len(cells)], 1):
            if TYPE_TABLES.get(h.split()[0]) != GPU_CORE:
                continue
            for clause in re.split(r",\s+(?!`)", cells[i]):
                if "16-bit integer blocks for" in clause:
                    listed = set(re.findall(r"`(\w+)`", clause))
                    if listed != twins:
                        add("f16 %s integer blocks" % h.split()[0], n, "lists %s; %s gives %s twin kernels, so list exactly those" % (
                            ", ".join(sorted(listed)), GPU_CORE[0], ", ".join(sorted(twins))), DTYPES)

    hub = tree.texts.get(HUB_OVERVIEW, "")
    if "X.Y.Z" not in hub:
        found.add("readme", HUB_OVERVIEW, "X.Y.Z", 1, "holds no X.Y.Z placeholder for the release version; write the version as X.Y.Z")
    for n, line in enumerate(hub.split("\n"), 1):
        if re.search(r"(?<![\w.])\d+\.\d+\.\d+(?![\w.])", line):
            found.add("readme", HUB_OVERVIEW, "version", n, "names a literal version; write X.Y.Z, which docker/hub-overview.sh replaces")

    taken = set().union(*tree.commands.values()) | {"--help"}
    for n, line, _, fence in doc_lines(README, text):
        if not fence:
            for f in re.findall(r"(?<![\w-])(--[A-Za-z][\w-]*)", re.sub(r"python3?\s[^`]*", "", line)):
                if f not in taken:
                    add(f, n, "no command's help page lists %s; name a flag print_usage gives, or add it there" % f)

    lines = text.split("\n")
    start = next((i for i, l in enumerate(lines) if l.strip() == "## Documentation"), None)
    if start is None:
        add("Documentation", 1, "README has no `## Documentation` section; add one linking the docs")
        return found
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    section = {os.path.normpath(m.group(2).split("#")[0]).replace(os.sep, "/") for m in MD_LINK.finditer("\n".join(lines[start:end]))}
    reached = set(section)
    for doc in section:
        t = tree.texts.get(doc, "")
        reached |= {os.path.normpath(os.path.join(os.path.dirname(doc), m.group(2).split("#")[0])).replace(os.sep, "/") for m in MD_LINK.finditer(t)}
        reached |= set(DOC_PATH.findall(t))
    for doc in sorted(p for p in tree.paths if re.fullmatch(r"docs/[^/]+\.md", p) and not STATUS_RECORD.fullmatch(p)):
        if doc not in reached:
            add(doc, start + 1, "neither the Documentation section nor a doc it links links %s; link it from one of them" % doc)
    return found


# ----------------------------------------------------------------------------------------------------------------------
# CHANGELOG.md: the notes the release workflows print, read by the parser they call (docs/RELEASE.md, The changelog).

CHANGELOG_KINDS = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")
CHANGELOG_LINE_MAX = 160
CHANGELOG_SENTENCES_MAX = 2
# The entries each release has, so a line a rebase puts into a released section is found (docs/RELEASE.md, The changelog).
RELEASED_ENTRIES = {"0.3.0": 165, "0.2.1": 11, "0.2.0": 16}
CMAKE_VERSION = re.compile(r"^project\(llmx VERSION ([0-9.]+)", re.M)


def changelog_findings(tree):
    """`changelog`: Unreleased opens CHANGELOG.md, each version heading is `## [X.Y.Z] - YYYY-MM-DD` and newer than the next, subsections are the kinds of change, no link is a reference link a printed section would lose, an entry is one short line of at most two sentences, and the version CMakeLists.txt carries has notes."""
    found = Findings()

    def add(name, n, why):
        found.add("changelog", CHANGELOG, name, n, why)

    text = tree.texts.get(CHANGELOG)
    if text is None:
        add("missing", 1, "the release workflows print a section of CHANGELOG.md; restore it")
        return found
    lines = text.split("\n")
    sections = release_notes.sections(text)
    if not sections or sections[0][0] != release_notes.UNRELEASED or sections[0][1]:
        add("unreleased", sections[0][2] if sections else 1, "the first section must be ## [%s], without a date" % release_notes.UNRELEASED)
    newer = None
    for name, date, n, body in sections:
        version = tuple(int(v) for v in name.split(".")) if name and re.fullmatch(r"\d+\.\d+\.\d+", name) else None
        try:
            datetime.date.fromisoformat(date or "")
        except ValueError:
            date = None
        if n != sections[0][2] and not (version and date):
            add("heading " + lines[n - 1], n, "a release's heading is ## [X.Y.Z] - YYYY-MM-DD, a real date")
        if version and date:
            if newer and (version >= newer[0] or date > newer[1]):
                add("order " + name, n, "versions go newest first, each older and no later than the one above it")
            newer = (version, date)
        entries = sum(line.startswith("- ") for line in body)
        if entries != RELEASED_ENTRIES.get(name, entries):
            add("released " + name, n, "the section has %d entries and the release has %d; a new entry goes under Unreleased" % (entries, RELEASED_ENTRIES[name]))
        for i, line in enumerate(body, n + 1):
            if line.startswith("### ") and line[4:].strip() not in CHANGELOG_KINDS:
                add("kind " + line[4:].strip(), i, "a subsection is one of " + ", ".join(CHANGELOG_KINDS))
    for n, line in enumerate(lines, 1):
        if re.match(r"\[[^\]]+\]:\s", line):
            add("reference link", n, "a reference link's definition is not printed with a section; write the link inline")
    for n, line in enumerate(lines, 1):
        if not line.startswith("- "):
            continue
        prose = re.sub(r"\]\([^)]*\)", "]", re.sub(r"`[^`]*`", "`", line))
        if len(line) > CHANGELOG_LINE_MAX or len(re.findall(r"[.!?](?:\s|$)", prose)) > CHANGELOG_SENTENCES_MAX:
            add("long entry " + line[:40], n, "an entry is one line of at most %d characters and %d sentences; the reasons, flags and figures go in the doc it links" % (CHANGELOG_LINE_MAX, CHANGELOG_SENTENCES_MAX))
    m = CMAKE_VERSION.search(tree.texts.get("CMakeLists.txt", ""))
    if not m:
        add("anchor project(llmx VERSION", 1, "CMakeLists.txt no longer opens a line with project(llmx VERSION X.Y.Z; update CMAKE_VERSION")
    elif release_notes.notes(text, m.group(1)) is None:
        add("version " + m.group(1), 1, "CMakeLists.txt carries %s, whose release needs notes; move the Unreleased lines under ## [%s] - YYYY-MM-DD" % (m.group(1), m.group(1)))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# The speed coverage matrix: its generated section of docs/DEVICE-TUNING.md is no older than MATRIX_DAYS; a kernel path changed since is an alert of tools/speed_matrix.py.

MATRIX_DOC = speed_matrix.TABLE_DOC
MATRIX_DAYS = 14


def matrix_findings(tree):
    """`matrix`: the speed coverage matrix in docs/DEVICE-TUNING.md exists and is at most MATRIX_DAYS old."""
    found = Findings()
    m = re.search(r"^## Speed coverage matrix\n(?:.*\n)*?### Generated (\d{4}-\d\d-\d\d) at main (\S+)", tree.texts.get(MATRIX_DOC, ""), re.M)
    if not m:
        found.add("matrix", MATRIX_DOC, "missing", 1, "regenerate the speed coverage matrix with tools/speed_matrix.py table (docs/DEVICE-TUNING.md, Speed coverage matrix)")
        return found
    age = (datetime.date.today() - datetime.date.fromisoformat(m.group(1))).days
    if age > MATRIX_DAYS:
        found.add("matrix", MATRIX_DOC, "older than %d days" % MATRIX_DAYS, 1, "the speed coverage matrix is %d days old; rerun it and regenerate its table" % age)
    return found


def matrix_note():
    """A line when a kernel path has changed since the matrix doc, or when the git history at hand cannot tell; it fails nothing, as the nightly alerts own it."""
    return speed_matrix.table_note(common.ROOT)


# ----------------------------------------------------------------------------------------------------------------------
# Private data: no file of the tree names a machine, a path or a person of the development setup.
# Each pattern is a label, a pattern and lowercase hints, one of which every match contains, so a file holding none skips the pattern.

PRIVATE = (
    ("user home", r"(?i:(?:\b[a-z]:[/\\]+|/mnt/[a-z]/|(?<![\w.])/[a-z]/)users[/\\]+[^/\<\s\"']|\b[a-z]--users-)", ("users",)),
    ("host address", r"(?<![0-9.])(?:10\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}|172\.(?:1[6-9]|2[0-9]|3[01])\.[0-9]{1,3})\.[0-9]{1,3}(?![0-9]|\.[0-9])", ("10.", "192.", "172.")),
    ("agent id", r"\b[A-Z][A-Z0-9]*D[E]V[0-9]*\b", ("dev",)),
)
PRIVATE_RE = [(label, re.compile(pattern), hints) for label, pattern, hints in PRIVATE]
# Names of the development setup, by digest.
PRIVATE_NAMES = frozenset((
    "d48f3e8ffa529ca70b61876199f34d5d5a035138e4741bb5443e509621211eff", "6ccce4863b70f258d691f59609d31b4502e1ba5199942d3bc5d35d17a4ce771d",
    "0869aab8aa2097d6d90fcbe5872bb10f9fa7f3c8fc6a79bab9c82ef198286727", "873179556093e38c3563aa4889bb3cce117ce73a5c53dc451a17ce5517059c81",
    "a5cc81570549f0a675ff4a5c8f58a18cc400a8b8338792f424068faeecc8fc02", "a1791066e9dab5f1b58bbbfa97e9b08c116bf168e23408ab59e9de54ea41bd33"))
PRIVATE_CASED = frozenset((
    "6489664b94f0ae56869e719ec024e1b5a2e49d28d7a157a5a190785f5b5a9c67", "55300e4566d1edae978580d197a9136f6abca2f35585b9ded1ef714b496dd76e",
    "012017138717015528f7cd7e6b73ebcf87dcb79a904754e9c415573d05ce6f6b"))
PRIVATE_TOKEN = re.compile(r"[A-Za-z0-9_-]+")
PRIVATE_ESCAPE = re.compile(r"\\[nrt]")
PRIVATE_IP = re.compile(r"(?<![0-9.])([0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3})\.[0-9]{1,3}(?![0-9]|\.[0-9])")


def kernel_guide_findings(tree):
    """`kernel-guide`: docs/KERNELS.md's tables are what tools/kernel_guide.py writes from the kernel tables."""
    if tree.texts[kernel_guide.GUIDE] == kernel_guide.page(tree.texts):
        return {}
    return {("kernel-guide", kernel_guide.GUIDE, "tables"): ["not what the kernel tables give: run python tools/kernel_guide.py"]}


@functools.lru_cache(maxsize=None)
def private_digest(word):
    return hashlib.sha256(word.encode()).hexdigest()


def private_name(token, names):
    """Whether a token, a lowercase component of it or a dash-separated part of one is a name whose digest `names` or PRIVATE_CASED holds."""
    if private_digest(token) in PRIVATE_CASED:
        return True
    lower = token.lower()
    return any(private_digest(w) in names for w in [lower] + lower.split("-"))


def tree_records(texts):
    """Every file of the tree that `texts` leaves out and that is text, the evidence and test data among them, by its path."""
    out = {}
    for path in common.tree_files():
        if path in texts:
            continue
        with open(os.path.join(common.ROOT, path), "rb") as f:
            data = f.read()
        if b"\0" not in data:
            out[path] = data.decode("utf-8", errors="replace")
    return out


def private_findings(tree, names=PRIVATE_NAMES):
    """`private`: no text file of the tree, records included, holds a match of PRIVATE or a name whose digest `names` holds."""
    found = Findings()
    for path, text in list(tree.texts.items()) + list(getattr(tree, "records", {}).items()):
        lower = text.lower()
        matches = [(label, m) for label, pattern, hints in PRIVATE_RE if any(h in lower for h in hints) for m in pattern.finditer(text)]
        scan = PRIVATE_ESCAPE.sub("  ", text)
        if any(private_name(t, names) for t in set(PRIVATE_TOKEN.findall(scan))):
            matches += [("private name", m) for m in PRIVATE_TOKEN.finditer(scan) if private_name(m.group(), names)]
        matches += [("host address", m) for m in PRIVATE_IP.finditer(text) if private_digest(m.group(1)) in names]
        for label, m in matches:
            found.add("private", path, label, text.count("\n", 0, m.start()) + 1, "replace it with a neutral placeholder such as <home>, <host> or <work>, or a role")
    return found


def ascii_findings(tree):
    """`ascii`: every tracked text file, the evidence under docs/benchmarks and the test data aside, holds ASCII alone (AGENTS.md, Conventions); a character beyond it is a finding per file and character, at each line it is on.
    The records hold the text files the other checks do not read (kernel sources, scripts, the dashboard, the Dockerfiles)."""
    found = Findings()
    for path, text in list(tree.texts.items()) + list(getattr(tree, "records", {}).items()):
        if path.startswith(("docs/benchmarks/", "tests/data/")) or text.isascii():
            continue
        for n, line in enumerate(text.split("\n"), 1):
            for c in sorted({c for c in line if ord(c) > 127}):
                found.add("ascii", path, "U+%04X" % ord(c), n, "write it as an escape, such as \\u%04x, or keep it in a fixture under tests/data" % ord(c))
    return found


# The docs whose directory tables name the repository's layout (AGENTS.md, Architecture).
LAYOUT_DOCS = ("AGENTS.md", "docs/BUILD.md", "docs/ARCHITECTURE.md")
LAYOUT_PARENTS = ("docker", "tools")


def layout_findings(tree):
    """`layout`: a top-level directory of the files git tracks, or one directly under docker/ or tools/, that no table row of LAYOUT_DOCS names as `DIR/`."""
    found = Findings()
    named = "\n".join(line for p in LAYOUT_DOCS for line in tree.texts.get(p, "").splitlines() if line.startswith("|"))
    dirs = set(tree.tops)
    for p in tree.paths:
        parts = p.split("/")
        if len(parts) > 2 and parts[0] in LAYOUT_PARENTS:
            dirs.add(parts[0] + "/" + parts[1])
    for d in sorted(dirs):
        if "`%s/`" % d not in named:
            found.add("layout", d, "unnamed", 1, "no directory table names it; add its row to docs/ARCHITECTURE.md, The repository")
    return found

def tracked_tops():
    """The top-level directories of the files git tracks, which leaves out a checkout's untracked scratch; a copy without .git has the ones read_tree reads."""
    if not os.path.exists(os.path.join(common.ROOT, ".git")):
        return set(common.TREE_DIRS)
    r = subprocess.run(["git", "-C", common.ROOT, "ls-files", "-z"], capture_output=True, check=True)
    return {n.split("/")[0] for n in r.stdout.decode("utf-8").split("\0") if "/" in n}


def all_findings(tree, digests):
    found = {}
    for check in (reference_findings, usage_findings, test_name_findings, src_page_findings, readme_findings, changelog_findings, matrix_findings, private_findings, kernel_guide_findings, ascii_findings, layout_findings):
        found.update(check(tree))
    found.update(paragraph_findings(tree))
    found.update(comment_findings(tree, digests))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Comments: a block of the code is a sentence or two, and holds nothing a doc owns (AGENTS.md, Conventions).

COMMENT_SENTENCES = 2
COMMENT_LINE = 240
COMMENT_ROOTS = ("src/", "tests/", "tools/")
COMMENT_ALLOWANCE = os.path.join(common.ROOT, "tests", "data", "comment_allowance.txt")
ABBREVIATION = re.compile(r"\b(e\.g|i\.e|etc|vs|cf|approx|incl)\.", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])[)\"'`]*\s+(?=\S)")


def comment_blocks(p, t):
    """(first line, [text of each line]) of each comment block of the file `p` holding `t`: a run of comment-only lines, a block comment, or a comment after code."""
    out = []
    if p.endswith(CPP_SOURCES):
        run = None
        for m in common.CPP_BLANKS.finditer(t):
            s = m.group(0)
            if not s.startswith("/"):
                continue
            first = t.count("\n", 0, m.start()) + 1
            alone = not t[t.rfind("\n", 0, m.start()) + 1:m.start()].strip()
            if s.startswith("//"):
                text = re.sub(r"^//[/!]?", "", s)
                if alone and run and run[0] + len(run[1]) == first:
                    run[1].append(text)
                    continue
                run = [first, [text]]
                out.append(run)
                if not alone:
                    run = None
            else:
                run = None
                body = re.sub(r"\*+/$", "", re.sub(r"^/\*+", "", s))
                out.append((first, [re.sub(r"^\s*\*+", "", l) for l in body.split("\n")]))
    elif p.endswith(".py"):
        run = None
        lines = t.split("\n")
        try:
            for tok in tokenize.generate_tokens(io.StringIO(t).readline):
                if tok.type != tokenize.COMMENT or tok.string.startswith("#!"):
                    continue
                n = tok.start[0]
                alone = not lines[n - 1][:tok.start[1]].strip()
                text = tok.string.lstrip("#")
                if alone and run and run[0] + len(run[1]) == n:
                    run[1].append(text)
                    continue
                run = [n, [text]]
                out.append(run)
                if not alone:
                    run = None
        except (tokenize.TokenError, SyntaxError):
            pass
    return [(n, [l.strip() for l in ls if re.search(r"\w", l)]) for n, ls in out]


def sentences(lines):
    """How many sentences the text of a comment block holds."""
    text = ABBREVIATION.sub(lambda m: m.group(1).replace(".", ""), " ".join(lines))
    return len([x for x in SENTENCE_END.split(text.strip()) if x.strip()])


def comment_walls(p, t, max_sentences=COMMENT_SENTENCES, max_line=COMMENT_LINE):
    """(first line, sentences, longest line, text) of each comment block of the file `p` holding `t` that is a wall."""
    walls = []
    for n, lines in comment_blocks(p, t):
        k, longest = sentences(lines), max(map(len, lines), default=0)
        if k > max_sentences or longest > max_line:
            walls.append((n, k, longest, " ".join(lines)))
    return walls


def wall_digest(walls):
    """A short digest of the text of a file's walls, so a wall replaced by another one changes it."""
    return hashlib.sha256("\n".join(w[3] for w in walls).encode("utf-8")).hexdigest()[:12]


def comment_findings(tree, digests=None):
    """Each wall of the code, and each file whose walls differ in text from its allowance's `digests` (file -> digest)."""
    found = Findings()
    for p, t in sorted(tree.texts.items()):
        if p.startswith(COMMENT_ROOTS) and p.endswith(CPP_SOURCES + (".py",)):
            walls = comment_walls(p, t)
            for n, k, longest, _ in walls:
                found.add("comment", p, "wall", n, "%d sentences, longest line %d characters; keep a sentence or two and move the rest to its doc" % (k, longest))
            if walls and digests and p in digests and digests[p] != wall_digest(walls):
                found.add("comment", p, "wall-changed", walls[0][0], "the walls are not the ones the allowance lists; sweep the file instead of changing its walls")
    return found


def comment_allowance(text):
    """(allowance, digests) of the list `text`, whose line is `file | blocks | digest | reason`: the files not yet swept, their blocks and the digest of their walls."""
    entries, digests = {}, {}
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("#"):
            cells = [c.strip() for c in line.split("|", 3)]
            key = ("comment", cells[0], "wall")
            if len(cells) != 4 or not cells[1].isdigit() or not re.fullmatch("[0-9a-f]{12}", cells[2]) or not cells[3] or key in entries:
                raise SystemExit("%s:%d: want `file | blocks | digest | reason`, each file once" % (COMMENT_ALLOWANCE, n))
            entries[key] = (int(cells[1]), cells[3])
            digests[cells[0]] = cells[2]
    return entries, digests


# ----------------------------------------------------------------------------------------------------------------------
# Paragraphs: the guide and the references are read in short paragraphs; what a paragraph loses goes to the doc that owns the topic.

PARAGRAPH_DOCS = ("docs/USAGE.md", "docs/CLI.md", "docs/API.md")
PARAGRAPH_SENTENCES = 6
PARAGRAPH_LINE = 400
PARAGRAPH_PLANT = "\n## Planted wall\n\nOne. Two. Three. Four. Five. Six. Seven.\n\n## Planted line\n\n" + "word " * 90 + "ends.\n\n## Planted short\n\nOne. Two. Three. Four. Five. Six.\n"


def paragraph_findings(tree):
    """Each paragraph or list item of PARAGRAPH_DOCS of more than PARAGRAPH_SENTENCES sentences or with a line longer than PARAGRAPH_LINE, named by its heading; tables and code are not read."""
    found = Findings()
    for doc in PARAGRAPH_DOCS:
        head, lines, heads = "top", [], {}
        for n, line, _, fence in doc_lines(doc, tree.texts.get(doc, "")):
            m = re.match(r"#{1,6}\s+(.*?)\s*$", line)
            head = m.group(1) if m and not fence else head
            heads[n] = head
            if not fence:
                lines.append((n, line))
        for n, (text, off) in sorted(blocks(lines).items()):
            if off or text.lstrip().startswith(("|", "#")):
                continue
            k, longest = sentences(text.split("\n")), max(map(len, text.split("\n")))
            if k > PARAGRAPH_SENTENCES or longest > PARAGRAPH_LINE:
                found.add("paragraph", doc, heads[n], n, "%d sentences, longest line %d characters; keep a short paragraph and move the rest to the doc that owns it" % (k, longest))
    return found


# ----------------------------------------------------------------------------------------------------------------------
# Planted faults, then the tree.

def plant_texts(texts, plants):
    """A copy of `texts` with each (path, before, add) of `plants` written into its file before the first `before`, or at its end when `before` is None."""
    out = dict(texts)
    for path, before, add in plants:
        t = out.get(path, "")
        i = t.index(before) if before is not None else len(t)
        out[path] = t[:i] + add + t[i:]
    return out


def planted(tree, plants):
    """`tree` with `plants` written into its docs; a doc is no part of the code's index, so the index is shared."""
    copy = object.__new__(Tree)
    copy.__dict__.update(tree.__dict__, texts=plant_texts(tree.texts, plants), paths=tree.paths | {p for p, _, _ in plants})
    return copy


def planted_tops(tree, top):
    """`tree` with one more top-level directory."""
    copy = object.__new__(Tree)
    copy.__dict__.update(tree.__dict__, tops=tree.tops | {top})
    return copy


def planted_text(tree, path, text):
    """`tree` with the text of `path` replaced."""
    copy = object.__new__(Tree)
    copy.__dict__.update(tree.__dict__, texts=dict(tree.texts, **{path: text}))
    return copy


# One line for each kind of private data, written in pieces so that this file holds no match; the name is planted with its digest.
PRIVATE_PLANTS = (
    ("user home", "Built in C:/" + "Users/someone/llmx."),
    ("host address", "Served from 192." + "168.1.20 and 10.0." + "0.5."),
    ("private name", "Run on planted" + "name."),
    ("agent id", "Reviewed by F2" + "DEV."),
)
PLANTED_NAMES = PRIVATE_NAMES | {private_digest("planted" + "name")}


def planted_records(tree, path, text):
    """`tree` with the record `path` holding `text`."""
    copy = object.__new__(Tree)
    copy.__dict__.update(tree.__dict__, records=dict(getattr(tree, "records", {}), **{path: text}))
    return copy


def release_notes_cli_ok():
    """The notes the release workflows print: a missing section and an empty version section fail, and an empty Unreleased section names the last release, and a relative link prints as a GitHub blob URL at the version's tag."""
    cases = [("1.0.0", 1, ""), ("0.9.0", 1, ""), ("0.8.5", 1, ""), ("Unreleased", 0, "No changes are listed since 0.9.0.\n"), ("0.8.0", 0, "### Fixed\n\n- planted ([a](https://github.com/mxxm-t/llmx/blob/v0.8.0/docs/X.md#y), [b](#z), [c](https://example.invalid/w))\n")]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "CHANGELOG.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Changelog\n\n## [Unreleased]\n\n### Added\n\n## [0.9.0] - 2026-02-01\n\n## [0.8.5] - 2026-01-02\n\n### Added\n\nProse alone.\n\n"
                    "## [0.8.0] - 2026-01-01\n\n### Fixed\n\n- planted ([a](docs/X.md#y), [b](#z), [c](https://example.invalid/w))\n")
        ok = True
        for section, code, printed in cases:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                got = release_notes.main(["release_notes.py", section, path])
            if (got, out.getvalue()) != (code, printed):
                print("  self-test: release_notes.py %s exited %d and printed %r, not %d and %r" % (section, got, out.getvalue(), code, printed))
                ok = False
    if release_notes.absolute_links("[a](docs/X.md#y) [b](#z)", "main") != "[a](%smain/docs/X.md#y) [b](#z)" % release_notes.REPO:
        print("  self-test: release_notes.absolute_links did not rewrite a relative link at main")
        ok = False
    return ok


def self_test(tree, found, listed):
    """The planted faults: a dangling path, a broken link, an unpinned line number, a command line with a flag it does not take, a script given a flag of a module it imports without handing it its arguments, a heading reference without backticks in a record, a missing heading of the same doc, a comment naming a doc that does not exist, a qualified name whose member only a string holds, a wrong flag and a wrong default in USAGE.md, a page for a file that does not exist, two CTests removed while docs/TESTS.md describes them, README rows, a flag and a doc the README check must report, changelog faults, a missing and an old speed matrix, private data in a doc and in a record, and a stale list entry.
    A correct pinned line reference must give no finding.
    The faults one check reports share a copy of the tree, so each check runs once."""
    page = "docs/src/core-utf8.md"
    references = [
        ("docs/ARCHITECTURE.md", "\n## ", "\nSee `src/planted/nothing.hpp`.\n"),
        ("docs/BUILD.md", "\n## ", "\nSee [the plan](PLANTED.md#nothing).\n"),
        ("docs/SERVER.md", "\n## ", "\nThe route is at `server/api.hpp:12`.\n"),
        ("docs/BUILD.md", "\n## ", "\n```\nllmx generate model.gguf hi --planted-flag 3\n```\n"),
        ("docs/BUILD.md", "\n## ", "\n```\npython tests/server.py --file-exact planted\n```\n"),
        ("docs/STATUS.md", None, "\nThe rule is in (AGENTS.md, Planted heading).\n"),
        ("docs/BUILD.md", "\n## ", "\nAs the planted steps say (Planted heading, above).\n"),
        ("src/core/utf8.hpp", None, "\n// The rules are in docs/PLANTED.md.\n"),
        ("src/core/utf8.hpp", None, '\nstruct PlantedHolder { const char* note = "planted_member"; };\n'),
        ("docs/ARCHITECTURE.md", None, "\nThe note is `PlantedHolder::planted_member`.\n"),
        ("cmake/tests.cmake", None, "\nllmx_test(planted-group tests/planted.cpp GROUP llmx-group-drafting)\n"),
        (page, None, "\nThe route's parser is at `src/server/api.hpp:64` at 4e00bc9.\n"),
    ]
    four = "\n// One. Two. Three. Four.\n"
    three = "\n// One. Two. Three.\n"
    long_line = "\n// " + "word " * 60 + "ends here.\n"
    short = "\n// A sentence. Another one, with e.g. an abbreviation.\n"
    walls = planted(tree, [("src/core/utf8.hpp", None, add) for add in (four, three, long_line, short)])
    removed = planted(tree, [])
    removed.ctests = {k: v for k, v in tree.ctests.items() if k not in ("sampler", "kv-cache")}
    # The references include code, so their copy is indexed again, with the help pages already read.
    coded = Tree(plant_texts(tree.texts, references), tree.paths, tree.help)
    cases = [
        (reference_findings, coded, [
            ("a dangling path", ("path", "docs/ARCHITECTURE.md", "src/planted/nothing.hpp")),
            ("a broken link", ("link", "docs/BUILD.md", "PLANTED.md#nothing")),
            ("an unpinned line number", ("line-pin", "docs/SERVER.md", "server/api.hpp:12")),
            ("a command line with a flag it does not take", ("command", "docs/BUILD.md", "generate --planted-flag")),
            ("a script given a flag of a module it imports without handing it its arguments", ("command", "docs/BUILD.md", "tests/server.py --file-exact")),
            ("a heading reference without backticks in a record", ("section", "docs/STATUS.md", "AGENTS.md, Planted heading")),
            ("a missing heading of the same doc", ("section", "docs/BUILD.md", "Planted heading, above")),
            ("a comment naming a doc that does not exist", ("path", "src/core/utf8.hpp", "docs/PLANTED.md")),
            ("a qualified name whose member only a string holds", ("name", "docs/ARCHITECTURE.md", "PlantedHolder::planted_member"))]),
        (usage_findings, planted(tree, [(USAGE, "`--seed` is a decimal", "| Flag | Meaning | Default |\n|---|---|---|\n| `--planted-flag N` | a flag generate does not take | 1 |\n\n"),
                                        (USAGE, "This is the command `tests/perf.py` uses", "| Flag | Meaning | Default |\n|---|---|---|\n| `--size N` | matrix width | 2048 |\n\n")]), [
            ("a wrong flag in CLI.md", ("usage", USAGE, "generate --planted-flag")),
            ("a wrong default in CLI.md", ("usage", USAGE, "bench --size default"))]),
        (src_page_findings, planted(tree, [("docs/src/core-planted.md", None, "# `src/core/planted.hpp` - nothing\n")]), [
            ("a page for a file that does not exist", ("src-page", "docs/src/core-planted.md", "src/core/planted.hpp"))]),
        (comment_findings, walls, [("a comment of four sentences", ("comment", "src/core/utf8.hpp", "wall"))]),
        (paragraph_findings, planted(tree, [("docs/API.md", None, PARAGRAPH_PLANT)]), [
            ("a paragraph of seven sentences", ("paragraph", "docs/API.md", "Planted wall")),
            ("a line over 400 characters", ("paragraph", "docs/API.md", "Planted line"))]),
        (test_name_findings, removed, [
            ("a removed CTest docs/TESTS.md opens a line with", ("test-name", TESTS_DOC, "sampler")),
            ("a removed CTest docs/TESTS.md names after CTest", ("test-name", TESTS_DOC, "kv-cache"))]),
        (test_name_findings, coded, [
            ("a CTest compiled in a group docs/TESTS.md never describes", ("test-name", TESTS_DOC, "planted-group"))]),
        (readme_findings, planted(tree, [(README, "| Hy4, GLM-5.3", "| `planted-m1` | | Planned | Planned | Planned | Planned |\n"),
                                         (MODELS, "| `TQ1_0`, `TQ2_0`", "| `Q8_0` | Supported | Supported | Planned | No |\n| `Q8_1` | Planned | Planned | Supported | No |\n"),
                                         (DTYPES, "| `bf16` |", "| `f16` | | | | Native: 16-bit integer blocks for `Q8_0`, F32 products elsewhere |\n"),
                                         (README, "\n## Documentation", "\nRun it with `--planted-flag`.\n"),
                                         ("docs/PLANTED.md", None, "# Planted\n")]), [
            ("a models table row for an architecture the registry lacks", ("readme", README, "architecture planted-m1")),
            ("a type a backend reads marked Planned", ("readme", MODELS, "rocm Q8_0")),
            ("a type a backend does not read marked Supported", ("readme", MODELS, "rocm Q8_1")),
            ("a 16-bit integer list that is not the GPU core's", ("readme", DTYPES, "f16 cuda integer blocks")),
            ("a flag no help page lists", ("readme", README, "--planted-flag")),
            ("a doc the Documentation section does not reach", ("readme", README, "docs/PLANTED.md"))]),
        (readme_findings, planted(tree, [(GPU_CORE[0], GPU_CORE[1].split()[1], "x")]), [
            ("a renamed anchor in the GPU core", ("readme", README, "anchor " + GPU_CORE[1]))]),
        (changelog_findings, planted(tree, [(CHANGELOG, "## [Unreleased]", "## [0.0.1] - 2026-01-01\n\n- planted\n\n"),
                                            (CHANGELOG, None, "\n## 0.0.2\n\n- planted\n\n## [0.0.3] - 2026-13-45\n\n- planted\n\n## [99.0.0] - 2026-01-01\n\n### Improved\n\n- planted\n"),
                                            (CHANGELOG, None, "\n[99.0.0]: https://example.invalid/planted\n"),
                                            (CHANGELOG, None, "\n- One. Two. Three.\n- " + "x" * 160 + "\n"),
                                            ("CMakeLists.txt", "project(llmx VERSION", "project(llmx VERSION 98.0.0 LANGUAGES CXX)\n")]), [
            ("a changelog not opened by Unreleased", ("changelog", CHANGELOG, "unreleased")),
            ("a release heading without its date", ("changelog", CHANGELOG, "heading ## 0.0.2")),
            ("a release heading with an impossible date", ("changelog", CHANGELOG, "heading ## [0.0.3] - 2026-13-45")),
            ("a version newer than the one above it", ("changelog", CHANGELOG, "order 99.0.0")),
            ("a subsection that is no kind of change", ("changelog", CHANGELOG, "kind Improved")),
            ("a reference link", ("changelog", CHANGELOG, "reference link")),
            ("an entry of three sentences", ("changelog", CHANGELOG, "long entry - One. Two. Three.")),
            ("an entry longer than a line", ("changelog", CHANGELOG, "long entry - " + "x" * 38)),
            ("a release version without notes", ("changelog", CHANGELOG, "version 98.0.0"))]),
        (changelog_findings, planted(tree, [(CHANGELOG, "## [0.3.0] - 2026-12-10", "## [0.3.0] - 2026-12-10\n\n- planted\n")]), [
            ("an entry put into a released section", ("changelog", CHANGELOG, "released 0.3.0"))]),
        (changelog_findings, planted(tree, [("CMakeLists.txt", "project(llmx VERSION", "project(llmx")]), [
            ("a moved version line in CMakeLists.txt", ("changelog", CHANGELOG, "anchor project(llmx VERSION"))]),
        (matrix_findings, planted_text(tree, MATRIX_DOC, "# Device tuning\n"), [("a tuning page without its speed matrix", ("matrix", MATRIX_DOC, "missing"))]),
        (matrix_findings, planted_text(tree, MATRIX_DOC, "## Speed coverage matrix\n\n### Generated 2000-01-01 at main 0123abc\n"), [
            ("a speed matrix older than MATRIX_DAYS", ("matrix", MATRIX_DOC, "older than %d days" % MATRIX_DAYS))]),
        (lambda t: private_findings(t, PLANTED_NAMES), planted(tree, [("docs/BUILD.md", None, "\n" + line + "\n") for _, line in PRIVATE_PLANTS]), [
            ("private data in a doc: " + label, ("private", "docs/BUILD.md", label)) for label, _ in PRIVATE_PLANTS]),
        (private_findings, planted_records(tree, "docs/benchmarks/planted.json", '{"cwd": "C:\\\\' + 'Users\\\\x\\\\run"}\n'), [
            ("private data in a record", ("private", "docs/benchmarks/planted.json", "user home"))]),
        (ascii_findings, planted(tree, [("src/core/utf8.hpp", None, "\n// planted caf\u00e9\n"), ("docs/BUILD.md", None, "\nA planted \u2581 mark.\n")]), [
            ("a character beyond ASCII in a comment", ("ascii", "src/core/utf8.hpp", "U+00E9")),
            ("a character beyond ASCII in a doc", ("ascii", "docs/BUILD.md", "U+2581"))]),
        (ascii_findings, planted_records(tree, "tools/planted.js", "// planted caf\u00e9\n"), [
            ("a character beyond ASCII in a text file the other checks do not read", ("ascii", "tools/planted.js", "U+00E9"))]),
        (layout_findings, planted(tree, [("tools/planted_layout/x.py", None, "")]), [
            ("a directory under tools/ no table names", ("layout", "tools/planted_layout", "unnamed"))]),
        (layout_findings, planted_tops(tree, "planted_top"), [("a top-level directory no table names", ("layout", "planted_top", "unnamed"))]),
        (kernel_guide_findings, planted_text(tree, kernel_guide.GUIDE, tree.texts[kernel_guide.GUIDE].replace("`llmx_hc_mix_q8c`", "`llmx_hc_mix_q8`", 1)), [
            ("a kernel guide behind its tables", ("kernel-guide", kernel_guide.GUIDE, "tables"))]),
    ]
    ok, count = True, 2
    for check, planted_tree, faults in cases:
        got = check(planted_tree)
        for what, key in faults:
            count += 1
            if key not in got or (key in found and key not in listed):
                print("  self-test: %s was not reported as %s" % (what, " | ".join(key)))
                ok = False
        if check is reference_findings:
            wrong = sorted(k for k in got if k[1] == page and got[k] != found.get(k))
            if wrong:
                print("  self-test: a correct pinned line reference was reported: %s" % "; ".join(" | ".join(k) for k in wrong))
                ok = False
    count += 1
    if ("paragraph", "docs/API.md", "Planted short") in paragraph_findings(planted(tree, [("docs/API.md", None, PARAGRAPH_PLANT)])):
        print("  self-test: a paragraph of six sentences was reported")
        ok = False
    count += 1
    if private_findings(planted(tree, [("docs/BUILD.md", None, "\nThe Windows SDK 10.0.26100.0 and a script's $DEV are no private data.\n")])).keys() != private_findings(tree).keys():
        print("  self-test: a Windows SDK version or a bare DEV was reported as private data")
        ok = False
    count += 2
    for what, text in (("a literal version", "mxxm/llmx:0.2.0-rocm7"), ("no placeholder", "")):
        edited = tree.texts[HUB_OVERVIEW].replace("X.Y.Z", "") + text if what == "no placeholder" else None
        if not any(k[:2] == ("readme", HUB_OVERVIEW) for k in readme_findings(planted(tree, [(HUB_OVERVIEW, None, text)]) if edited is None else planted_text(tree, HUB_OVERVIEW, edited))):
            print("  self-test: a Docker Hub overview with %s was not reported" % what)
            ok = False
    other = ("readme", README, "--other-flag")
    if other in readme_findings(planted(tree, [(README, "\n## Documentation", "\nRun `python tools/x.py --other-flag`.\n\n## Documentation")])):
        print("  self-test: a flag of a python script was reported as an llmx flag")
        ok = False
    count += 5
    if not release_notes_cli_ok():
        ok = False
    key = ("comment", "src/core/utf8.hpp", "wall")
    count += 3
    if len(comment_findings(walls).get(key, [])) != len(comment_findings(tree).get(key, [])) + 3:
        print("  self-test: blocks of four sentences, of three and with a line past the limit are walls and one of two with an abbreviation is not")
        ok = False
    old, new = Tree.__new__(Tree), Tree.__new__(Tree)
    old.texts = {"src/planted.hpp": "\n// A. B. C.\n"}
    new.texts = {"src/planted.hpp": "\n// D. E. F.\n"}
    digests = {"src/planted.hpp": wall_digest(comment_walls("src/planted.hpp", old.texts["src/planted.hpp"]))}
    changed = ("comment", "src/planted.hpp", "wall-changed")
    if changed in comment_findings(old, digests) or changed not in comment_findings(new, digests):
        print("  self-test: a wall replaced by another is not reported, or the wall the allowance lists is")
        ok = False
    count += 1
    stale = dict(listed)
    stale[("path", "docs/ARCHITECTURE.md", "src/planted/gone.hpp")] = (1, "a planted entry")
    if common.settle_findings(found, CHECKS, stale, say=lambda *a: None):
        print("  self-test: a listed finding that does not occur was accepted")
        ok = False
    return ok, count


def run():
    t0 = time.time()
    texts, paths = common.read_tree()
    tree = Tree(texts, paths)
    tree.records = tree_records(texts)
    tree.tops = tracked_tops()
    listed = common.load_known_findings()
    with open(COMMENT_ALLOWANCE, encoding="utf-8") as f:
        allowance, digests = comment_allowance(f.read())
    listed.update(allowance)
    found = all_findings(tree, digests)
    planted_ok, count = self_test(tree, found, listed)
    ok = common.settle_findings(found, CHECKS, listed)
    counts = collections.Counter(k[0] for k in found)
    note = matrix_note()
    if note:
        print("docs: note, not a finding: " + note)
    print("docs: %d findings (%s) against the list; %d planted faults; %.1f s  [%s]" % (
        len(found), ", ".join("%s %d" % (c, counts[c]) for c in CHECKS if counts[c]) or "none", count, time.time() - t0,
        "ok" if ok and planted_ok else "FAIL"))
    return ok and planted_ok


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Stale-doc checks against the tree and the built binary's help pages.")
    parser.add_argument("--exe", default=common.EXE, help="path to the built llmx executable")
    common.EXE = os.path.abspath(parser.parse_args().exe)
    common.exe_path()
    sys.exit(0 if run() else 1)
