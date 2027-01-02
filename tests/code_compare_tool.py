"""Checks of tools/code_compare.py on made-up shader folders, sources and compiled texts, and of tools/steady_process.c on a small program: no GPU toolkit runs."""

import contextlib
import io
import itertools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import common

sys.path.insert(0, os.path.join(common.ROOT, "tools"))
import code_compare as cc  # noqa: E402

KERNEL = 'extern "C" __attribute__((global)) void %s(int* o) { %s }\n'
SOURCE = ('# 1 "src/backends/gpu/kernels/made.gpu"\nnamespace made {\ntemplate <class T> __attribute__((device)) inline T step(T v) { return v + 1; }\n}\n'
          "__attribute__((device)) inline int unused(int v) { return v; }\n"
          "struct Four { int v[4]; };\n__attribute__((device)) const int TABLE[2] = {1, 2};\n"
          + KERNEL % ("llmx_probe", "Four f{}; int s = 0; for (int x : f) s += x; *o = made::step(TABLE[1] + s);") + KERNEL % ("llmx_other", "*o = 2;"))

HEADER = ".version 8.0\n.target sm_89\n.address_size 64\n"
CALL = "\tcall side, ();\n"
MORE = "\tmov.u32 %r1, 1;\n"
READS = "\tmov.u64 %rd1, tab;\n"


def entry(body="", name="llmx_probe"):
    return "\t// .globl\t%s\n.visible .entry %s(\n\t.param .u64 %s_param_0\n)\n{\n%s\tret;\n}\n" % (name, name, name, body)


def function(name, body=""):
    return ".func %s()\n{\n%s\tret;\n}\n" % (name, body)


def table(value):
    return ".global .align 4 .u32 tab[2] = {1, %d};\n" % value


def placed(labels, depot, size=8, to=3):
    """A body with a stack and two labels, numbered by its function's place in the unit as cicc numbers them."""
    return ("\t.local .align 4 .b8 \t__local_depot%d[%d];\n\tmov.u64 %%SPL, __local_depot%d;\n$L__BB%d_2:\n\tbra.uni $L__BB%d_%d;\n$L__BB%d_3:\n"
            % (depot, size, depot, labels[0], labels[0], to, labels[1]))


PLAIN = entry()
SIDE, SIDE_NEW = function("side") + entry(CALL), function("side", MORE) + entry(CALL)
DEEP = function("deep") + function("side", "\tcall deep, ();\n") + entry(CALL)
DEEP_NEW = function("deep", MORE) + function("side", "\tcall deep, ();\n") + entry(CALL)
TAB, TAB_NEW = table(2) + entry(READS), table(3) + entry(READS)
OTHER = entry(name="llmx_other")
# Kernels of equal source by their whole texts in the three states of main and of head, and how the row begins.
SAME_SOURCE = [
    ("main calls a function in one state, head's text of it is new", [SIDE, PLAIN, PLAIN], [SIDE_NEW] * 3, "RED same source, side has a text in head"),
    ("head alone calls a function, in every state", [PLAIN] * 3, [SIDE_NEW] * 3, "RED same source, side is in head only"),
    ("head alone calls a function, in one state", [PLAIN] * 3, [PLAIN, PLAIN, SIDE], "RED same source, side is in head only"),
    ("a text of head lacks a function main has", [SIDE, PLAIN, PLAIN], [SIDE, PLAIN, SIDE], "RED same source, side is missing"),
    ("the change is two calls deep", [DEEP, DEEP, PLAIN], [DEEP_NEW] * 3, "RED same source, deep has a text in head"),
    ("a table has another value", [TAB] * 3, [TAB, TAB_NEW, TAB], "RED same source, tab has a text in head"),
    ("a text of head lacks the kernel", [PLAIN] * 3, [PLAIN, OTHER, PLAIN], "RED same source, a whole text without the kernel"),
    ("a text of main lacks the kernel", [PLAIN, PLAIN, OTHER], [PLAIN] * 3, "RED same source, a whole text without the kernel"),
    ("main calls in one state, head calls the same text in all", [PLAIN, SIDE, PLAIN], [SIDE] * 3, "green same source"),
    ("nobody calls", [PLAIN, entry(MORE), PLAIN], [entry(MORE + MORE)] * 3, "green same source"),
    ("both sides have the same two texts in other states", [SIDE, SIDE_NEW, SIDE], [SIDE_NEW, SIDE, SIDE_NEW], "green same source"),
]


class CodeCompare(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.count = folder.name, 0

    def text(self, body, header=HEADER):
        self.count += 1
        path = os.path.join(self.folder, "%d.ptx" % self.count)
        cc.write(path, header + body if body else "")
        return path

    def command(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = cc.main(list(argv))
        return status, out.getvalue().strip().split("\n")[-1]

    # Shaders

    def build(self, name, files):
        root = os.path.join(self.folder, name)
        os.makedirs(root)
        for path, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, path)), exist_ok=True)
            cc.write(os.path.join(root, path), text)
        return root

    def test_shaders_need_files_on_both_sides(self):
        files = {"generated/vulkan/add.inc": "1", "generated/handoff/copy.inc": "2"}
        full, empty = self.build("full", files), self.build("empty", {"generated/other.txt": "3"})
        self.assertEqual(self.command("shaders", empty, empty), (1, "RED: 0 and 0 shader files: an empty list is no compare"))
        self.assertEqual(self.command("shaders", full, empty)[0], 1)
        self.assertEqual(self.command("shaders", empty, full)[0], 1)
        self.assertEqual(self.command("shaders", full, os.path.join(self.folder, "absent"))[0], 1)
        self.assertEqual(self.command("shaders", full, self.build("same", files)), (0, "GREEN: 2 shader files, all the same"))

    def test_shaders_differ_by_content_and_name(self):
        files = {"generated/vulkan/add.inc": "1", "generated/handoff/copy.inc": "2"}
        full = self.build("full", files)
        changed = self.build("changed", dict(files, **{"generated/vulkan/add.inc": "9"}))
        less = self.build("less", {"generated/vulkan/add.inc": "1"})
        self.assertEqual(self.command("shaders", full, changed), (1, "RED: 1 of 2 shader files differ: generated/vulkan/add.inc"))
        self.assertEqual(self.command("shaders", full, less), (1, "RED: 1 of 2 shader files differ: generated/handoff/copy.inc"))
        self.assertEqual(self.command("shaders", less, full)[0], 1)

    # The preprocessed source

    def test_a_cut_unit_holds_what_the_kernel_reaches(self):
        unit = cc.Unit(SOURCE)
        self.assertEqual(sorted(unit.kernels), ["llmx_other", "llmx_probe"])
        cut = unit.cut("llmx_probe")
        for held in ("T step(T v)", "TABLE[2]", "struct Four", "llmx_probe"):
            self.assertIn(held, cut)
        for left_out in ("unused", "llmx_other"):
            self.assertNotIn(left_out, cut)

    def test_the_names_a_definition_has(self):
        def names(source):
            tokens = [(m.lastgroup, m[0], m.start(), m.end()) for m in cc.TOKEN.finditer(source)]
            return cc.names_of([t for t in tokens if t[0] != "space"])
        for source, want in (("static inline Word<int> read(const Row& r) { return r.w; }", {"read"}),
                             ("template <class T> typename Lane<T>::Word Lane<T>::get_one(T* p) { return p[0]; }", {"Lane", "get_one"}),
                             ("Lane::Lane(int v) : value(v) {}", None), ("struct Point origin = {1};", {"origin"}),
                             ("auto end_of(int v) -> Word<int> { return v; }", {"end_of"}), ("int first = 1, (second) = 2;", None),
                             ("int first = size(1), second = 2;", {"first", "second"}), ("int first(1), second(2);", None), ("Word (first){1};", None),
                             ("struct Point : Pair {};", {"Point"}), ("struct Point final;", {"Point", "final"}), ("struct final;", {"final"}),
                             ("enum final { first, override };", {"final", "first", "override"}), ("typedef int final;", {"final"}), ("int final = 1, override = 2;", {"final", "override"}),
                             ("int sized(int);", {"sized"}), ("Word sized(Word v);", {"sized"}), ("Word sized(const Word&, int);", {"sized"}), ("Word sized(Word);", None), ("void sized(const Word (&v)[4]);", {"sized"}), ("Word sized(Pair (*v)(int), int n) { return v(n); }", {"sized"}),
                             ("const Word (first);", None), ("Word const (first);", None), ('Word operator""_w(char c) { return c; }', None),
                             ("template <> struct Stage<Q6, 2> : Pair<Q6> {};", {"Stage"}),
                             ("struct Point final { int x; } origin, *other;", {"Point", "final", "origin", "other"}),
                             ("const unsigned first = 4 * kRows, second[2] = {1, 2}, third{3};", {"first", "second", "third"}),
                             ("using Word = Words<4>;", {"Word"}), ("Array& field() { return f; }", {"field"}), ("struct Point;", {"Point"}),
                             ("enum Kind { kOne, kTwo = kLast };", {"Kind", "kOne", "kTwo", "kLast"}), ("typedef int (*Call)(int);", {"Call"}),
                             ("bool operator<(Point a, Point b) { return true; }", None), ("using namespace std;", None)):
            self.assertEqual(names(source), want, source)

    def test_what_changes_the_cut_unit(self):
        base = cc.Unit(SOURCE)
        def equal(source, kernel="llmx_probe"):
            return cc.Unit(source).cut(kernel) == base.cut(kernel)
        self.assertTrue(equal(SOURCE.replace("return v; }", "return v + 9; }")), "a definition the kernel cannot reach")
        self.assertTrue(equal(SOURCE.replace('# 1 "src', '# 7 "src').replace("struct Four", "\n\nstruct Four")), "line numbers and blank lines")
        self.assertFalse(equal(SOURCE.replace("v + 1", "v + 2")), "a function in a namespace")
        self.assertTrue(equal(SOURCE.replace("v + 1", "v + 2"), "llmx_other"))
        self.assertFalse(equal(SOURCE.replace("{1, 2}", "{1, 3}")), "a table's value")
        place = "struct Four { int v[4]; };\n"
        device = "__attribute__((device)) inline "
        apart = [SOURCE.replace(device + "int unused", device + "bool operator==(Four a, Four b) { return true; }\n" + device + "int unused").replace("return v; }", body)
                 for body in ("return v; }", "return v + 9; }")]
        self.assertTrue(cc.Unit(apart[1]).cut("llmx_probe") == cc.Unit(apart[0]).cut("llmx_probe"), "a definition after an operator is its own")
        for what, added in (("an overload", device + "int step(int v) { return v; }\n"),
                            ("a specialization", "namespace made { template <> " + device + "int step<int>(int v) { return v; } }\n"),
                            ("a range's begin", device + "int* begin(Four& f) { return f.v; }\n"),
                            ("an operator", device + "int operator+(Four a, int b) { return b; }\n"),
                            ("a second declarator", "constexpr int first = 1, step = 2;\n"),
                            ("a directive", "#pragma unroll\n")):
            self.assertFalse(equal(SOURCE.replace(place, place + added)), what)

    def test_a_hidden_name_changes_the_cut_unit(self):
        """An inner `limit` hides an outer one, so a reader that drops it unread leaves two equal cuts of different kernels."""
        def hides(statement, name="limit"):
            source = '# 1 "src/made.gpu"\nconstexpr int limit = 3;\nnamespace inner {\n%s\n%s}\n' % (statement, KERNEL % ("llmx_probe", "*o = limit;"))
            self.assertEqual(len({cc.Unit(source.replace("NN", n).replace("limit", name)).cut("llmx_probe") for n in "79"}), 2, statement.replace("limit", name))

        # Words that have a meaning in some places, or in some versions of the language, and are names in all others.
        names = "limit", "final", "override", "requires", "consteval", "constinit"
        types = "constexpr int", "const Four", "made::Four", "Word<1, 2>", "struct Four", "decltype(1)", "auto", "const made::Word<1, 2>::Type*"
        hiding = ("limit = NN", "(limit) = NN", "((limit)) = NN", "limit{NN}", "(limit){NN}", "limit[1] = {NN}", "(limit)[1] = {NN}", "limit(NN)", "(limit)(NN)",
                  "*limit = at(NN)", "(*limit) = at(NN)", "(&limit)[1] = at<NN>", "(*limit)(int) = at<NN>")
        beside = "other = 1", "(other) = 1", "other(1)", "other{1}", "other[2] = {1, 2}", "other = at(1)", "other = Word<1, 2>::value", "other = one < two", "*other = 0", "other"
        for kind, hidden, other in itertools.product(types, hiding, beside):
            for declared in ([hidden], [other, hidden], [hidden, other], [other, hidden, "last = 1"], [other, "last = 1", hidden]):
                for name in names if other == beside[0] else names[:1]:
                    hides("%s %s;" % (kind, ", ".join(declared)), name)
        for statement in ("constexpr auto [limit, other] = Pair{NN, 1};", "struct { int v; } limit = {NN};", "struct Pair { int v; } other = {1}, (limit) = {NN};", "enum { other, limit = NN };",
                          "enum Kind { kOne = NN } other, (limit);", "typedef int other, (limit)[NN];", "using limit = Word<NN>;", "using made::other, at<NN>::limit;", "int limit() { return NN; }",
                          "int (limit)() { return NN; }", "auto limit() -> int { return NN; }", "int other(), limit(int = NN);", "template <int K = NN> int limit = K;", "template <> int limit<int> = NN;",
                          "template <class T> struct limit { T v[NN]; };", "template <> struct limit<int> : Pair { int v[NN]; };", "[[maybe_unused]] constexpr int other = 1, limit = NN;",
                          "__attribute__((device)) const int other = 1, __attribute__((device)) limit = NN;", "union limit { int v[NN]; };", "int Pair::*limit = at(NN);", "limit(int) -> limit<NN>;",
                          "template <class T> requires (sizeof(T) == NN) int limit(T v) { return v; }", "int other = [] { return 1; }(), limit = NN;",
                          "int other = one < two, limit = NN > two;", "const Word<NN> (limit);", "Word<NN> const (limit);",
                          "enum { limit = NN };", "const enum { other, limit = NN };", "static enum Kind : int { limit = NN };", "__thread enum Kind { limit = NN };", "enum limit : int { other = NN };",
                          "typedef Word<NN> limit;", "int typedef limit[NN];", "struct Word<NN> limit;", "struct Word<NN> limit, other;", "struct Pair { int v[NN]; } limit;", "union Pair { int v[NN]; } *limit;",
                          "static union { int v[NN]; int limit; };", "struct limit;\nstruct limit { int v[NN]; };", "__thread Word<NN> (limit);", "Word<NN> __const (limit);", "unsigned __int128 (limit) = NN;",
                          "const Word<NN> (Pair::*limit);", "__thread Word<NN> (Pair::*limit);", "__thread Word<NN> ((*limit)(int));", "__thread Word<NN> (*limit);", "__thread Word<NN> (&(limit));"):
            for name in names:
                hides(statement, name)

    def test_a_source_that_is_not_read_is_red(self):
        for source in ("", "int f();\n", SOURCE + "struct Open {", SOURCE + "}", SOURCE + KERNEL % ("llmx_other", "")):
            with self.assertRaises(cc.Red):
                cc.Unit(source)

    # The compiled texts

    def test_a_text_that_is_not_read_is_red(self):
        body = SIDE + OTHER
        for text in ("", body[:-8], function("side"), body + function("side"), body + "stray\n"):
            with self.assertRaises(cc.Red):
                cc.Ptx(self.text(text))
        with self.assertRaises(cc.Red):
            cc.Ptx(self.text(PLAIN, header=".version 8.0\n.address_size 64\n"))
        with self.assertRaises(cc.Red):
            cc.Ptx(os.path.join(self.folder, "absent"))

    def test_a_kernel_s_code_is_all_it_reaches(self):
        def codes(body, header=HEADER):
            text = cc.Ptx(self.text(body, header))
            return text.code("llmx_probe"), text.code("llmx_other")
        declared = ".func side()\n;\n"
        self.assertEqual(codes(declared + SIDE + OTHER)[1], codes(SIDE + OTHER)[1])
        for old, new in ((SIDE, SIDE_NEW), (DEEP, DEEP_NEW), (TAB, TAB_NEW), (declared + SIDE, declared + SIDE_NEW)):
            before, after = codes(old + OTHER), codes(new + OTHER)
            self.assertNotEqual(before[0], after[0])
            self.assertEqual(before[1], after[1])
        other = codes(PLAIN + OTHER, HEADER.replace("sm_89", "sm_90"))
        self.assertTrue(all(a != b for a, b in zip(other, codes(PLAIN + OTHER))))
        named = [".global .u32 a_gpu_%s_1 = 1;\n" % unit + PLAIN + OTHER for unit in ("0123abcd", "4567ef01")]
        self.assertEqual(codes(named[0]), codes(named[1]))

    # The rule

    def row(self, main, head, sources=(SOURCE, SOURCE), compiled=None):
        """The row of llmx_probe from its whole texts in the states of both sides; `compiled(source is head's, state)` is the cut unit's text."""
        units = dict(zip(("main", "head"), map(cc.Unit, sources)))
        head_cut = units["head"].cut("llmx_probe")
        whole = [[cc.Ptx(self.text(text)) for text in side] for side in (main, head)]
        return cc.judge_unequal("llmx_probe", units, *whole, lambda source, state: self.text(compiled(source == head_cut, state) if compiled else PLAIN))

    def test_equal_source_in_every_order_of_the_states(self):
        for what, main, head, want in SAME_SOURCE:
            rows = {self.row(m, h) for m in set(itertools.permutations(main)) for h in set(itertools.permutations(head))}
            self.assertEqual(len(rows), 1, what)
            self.assertTrue(rows.pop().startswith(want), what)
        self.assertTrue(self.row([PLAIN] * 3, [PLAIN] * 3, compiled=lambda *_: OTHER).startswith("RED cut unit"))

    def test_changed_source_needs_main_s_texts(self):
        sources = SOURCE, SOURCE.replace("v + 1", "1 + v")
        new = entry(MORE)
        swapped = [PLAIN, new, PLAIN], [new, PLAIN, new]
        self.assertTrue(self.row(*swapped, sources, lambda head, state: PLAIN).startswith("green changed source"))
        self.assertTrue(self.row(*swapped, sources, lambda head, state: new if head and state == "3" else PLAIN).startswith("RED changed source, a cut text"))
        self.assertTrue(self.row([PLAIN] * 3, swapped[1], sources, lambda head, state: PLAIN).startswith("RED changed source, a whole text"))

    def test_a_red_row_names_its_texts(self):
        sources = SOURCE, SOURCE.replace("v + 1", "1 + v")
        moved = entry("\tadd.s32 %r1, %r2, 1;\n\t@!%p1 bra $L1;\n" + MORE)
        first, *lines = self.row([PLAIN] * 3, [PLAIN, moved, moved], sources, lambda head, state: PLAIN).split("\n")
        self.assertEqual(first, "RED changed source, a whole text of head is none of main's")
        self.assertEqual([line.split(" (")[0].strip() for line in lines],
                         ["cut text %s of main 1, main 2, main 3, head 1, head 2, head 3" % cc.Ptx(self.text(PLAIN)).code("llmx_probe"),
                          "whole text %s of main 1, main 2, main 3, head 1" % cc.Ptx(self.text(PLAIN)).code("llmx_probe"),
                          "whole text %s of head 2, head 3, none of main's" % cc.Ptx(self.text(moved)).code("llmx_probe")])
        self.assertTrue(lines[2].endswith("): add.s32 0 to 1, bra 0 to 1, mov.u32 0 to 1"), lines[2])
        self.assertTrue(os.path.isfile(re.search(r"\((.*)\)", lines[2])[1]))
        turned = entry(MORE + "\tmov.u32 %r2, 2;\n"), entry("\tmov.u32 %r2, 2;\n" + MORE)
        self.assertTrue(self.row([turned[0]] * 3, [turned[1]] * 3, sources, lambda head, state: turned[head]).endswith("): the same opcode counts"))
        self.assertIn("mov.u32 0 to 1", self.row([SIDE] * 3, [SIDE_NEW] * 3, sources, lambda head, state: PLAIN), "a called function's opcodes")

    def rows(self, head=PLAIN, planted=entry(MORE), again=PLAIN, main=PLAIN, witnesses=("llmx_probe",), altered=(), source=SOURCE, extra=""):
        bodies = dict.fromkeys(cc.ARMS, main)
        bodies.update({("head", state): head + extra for state in cc.STATES})
        bodies.update({("main", cc.AGAIN): again, ("plant", "1"): planted})
        texts = {arm: self.text(body + OTHER) for arm, body in bodies.items()}
        units = {"main": cc.Unit(SOURCE), "head": cc.Unit(source)}
        return cc.judge(units, texts, witnesses, altered, lambda *_: self.text(entry(MORE + MORE)))

    def test_a_unit_s_rows(self):
        self.assertEqual(self.rows(), {"llmx_probe": "green equal", "llmx_other": "green equal"})
        self.assertEqual(cc.verdict(self.rows()), "GREEN")
        changed = dict(head=entry(MORE), source=SOURCE.replace("v + 1", "v + 2"))
        rows = self.rows(**changed)
        self.assertEqual((cc.verdict(rows), rows["llmx_other"]), ("RED", "green equal"))
        self.assertEqual(cc.verdict(self.rows(**changed, altered=["llmx_probe"])), "GREEN")
        self.assertEqual(self.rows(altered=["llmx_absent"]), self.rows(), "a unit or target that does not build an altered kernel has no row of it")
        self.assertEqual(self.rows(extra=function("loose"))["(unreached) loose"], "RED a text in head that is none of main's")
        self.assertEqual(cc.verdict({}), "RED")

    def test_an_altered_kernel_no_unit_has_is_named(self):
        """A kernel some targets leave out is judged where it is built; a name that stands nowhere in the run is a slip in the list."""
        old, new = cc.Unit(SOURCE), cc.Unit(SOURCE.replace("namespace made {", KERNEL % ("llmx_front", "*o = 3;") + "namespace made {"))
        names = ["llmx_probe", "llmx_front", "llmx_absent"]
        self.assertEqual(cc.unseen(names, [{"main": old, "head": new}, {"main": old, "head": old}]), ["llmx_absent"])
        self.assertEqual(cc.unseen(names, [{"main": old, "head": old}]), ["llmx_absent", "llmx_front"])
        self.assertEqual(cc.unseen(names, []), sorted(names), "a run that compiled nothing has seen none")

    def test_an_altered_kernel_s_missing_targets_are_listed(self):
        """A wrong guard leaves a new kernel out of a target without any row, so the run names each target that lacks it."""
        built = {"int16-70": {"llmx_probe"}, "int16-90": {"llmx_probe", "llmx_front"}, "int16-100": set(), "f32-70": {"llmx_wide"}, "f32-90": {"llmx_wide"}}
        self.assertEqual(cc.unbuilt(["llmx_front", "llmx_probe", "llmx_wide", "llmx_absent"], built),
                         ["altered, not built: llmx_front: sm_70 sm_100", "altered, not built: llmx_probe: sm_100"])
        self.assertEqual(cc.unbuilt([], built), [])

    def test_an_altered_kernel_s_row_names_the_one_commit_that_has_it(self):
        front = SOURCE + KERNEL % ("llmx_front", "*o = 3;")
        for side in ("main", "head"):
            units = {arm: cc.Unit(front if arm == side else SOURCE) for arm in ("main", "head")}
            texts = {arm: self.text((entry(MORE) if arm[0] == "plant" else PLAIN) + OTHER + (entry(name="llmx_front") if side == ("head" if arm[0] == "head" else "main") else "")) for arm in cc.ARMS}
            self.assertEqual(cc.judge(units, texts, ["llmx_probe"], ["llmx_front"], None)["llmx_front"], "named as altered, only in " + side)

    def test_a_function_s_place_in_the_unit_is_no_change(self):
        """A new kernel in front moves the number in the labels of every function behind it, and nothing else may pass with it."""
        same = SOURCE.replace("namespace made {", KERNEL % ("llmx_front", "*o = 3;") + "namespace made {")
        changed = same.replace("v + 1", "1 + v")
        def rows(before, after, source=changed, planted=None):
            return self.rows(main=before, again=before, planted=planted or before.replace("\tret;", MORE + "\tret;"), head=entry(name="llmx_front") + after, source=source)
        here, moved = placed((1, 1), 1), placed((18, 18), 18)
        kernel = rows(entry(here), entry(moved))
        self.assertEqual(kernel, {"llmx_front": "RED only in head", "llmx_probe": "green equal", "llmx_other": "green equal"})
        called = rows(function("side", here) + entry(CALL), function("side", moved) + entry(CALL), same)
        self.assertEqual(called["llmx_probe"], "green equal", "a function the kernel calls")
        for what, before, after in (("a branch to another label of the function", here, placed((18, 18), 18, to=2)),
                                    ("another size of the stack", here, placed((18, 18), 18, size=16)),
                                    ("labels of two numbers", placed((1, 2), 1), placed((18, 19), 18)),
                                    ("labels of two numbers in head alone", here, placed((18, 19), 18)),
                                    ("a stack of another number than the labels", placed((1, 1), 2), placed((18, 18), 19))):
            self.assertTrue(rows(entry(before), entry(after))["llmx_probe"].startswith("RED changed source, a whole text"), what)
            self.assertTrue(rows(function("side", before) + entry(CALL), function("side", after) + entry(CALL), same)["llmx_probe"].startswith("RED same source, side has a text"), what)

    def test_what_each_void_check_reads_of_the_labels_numbers(self):
        here, moved = entry(placed((1, 1), 1)), entry(placed((18, 18), 18))
        with self.assertRaises(cc.Void):
            self.rows(main=here, again=moved, head=here)
        for planted in (here, moved):
            with self.assertRaises(cc.Void):
                self.rows(main=here, again=here, planted=planted, head=here)
        self.assertEqual(self.rows(main=here, again=here, planted=entry(placed((18, 18), 18, to=2)), head=here)["llmx_probe"], "green equal")

    def test_a_missing_kernel_is_red(self):
        less = SOURCE.replace(KERNEL % ("llmx_other", "*o = 2;"), "")
        texts = {arm: self.text(entry(MORE) if arm[0] == "plant" else PLAIN) for arm in cc.ARMS}
        with self.assertRaises(cc.Red):
            cc.judge({"main": cc.Unit(SOURCE), "head": cc.Unit(SOURCE)}, texts, ["llmx_probe"], (), None)
        texts.update({arm: self.text((entry(MORE) if arm[0] == "plant" else PLAIN) + OTHER) for arm in cc.ARMS if arm[0] != "head"})
        rows = cc.judge({"main": cc.Unit(SOURCE), "head": cc.Unit(less)}, texts, ["llmx_probe"], (), None)
        self.assertEqual(rows["llmx_other"], "RED only in main")
        del texts["head", "2"]
        with self.assertRaises(cc.Red):
            cc.judge({"main": cc.Unit(SOURCE), "head": cc.Unit(less)}, texts, ["llmx_probe"], (), None)

    def test_a_compare_that_shows_nothing_is_void(self):
        for case in (dict(again=entry(MORE)), dict(planted=PLAIN), dict(witnesses=())):
            with self.assertRaises(cc.Void):
                self.rows(**case)
        for text, unit in (("no such place", "f32"), ("", "made")):
            with self.assertRaises(cc.Void):
                cc.plant(text, unit)

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc"), "needs Linux and a C compiler")
    def test_every_run_has_one_process_number(self):
        steady, probe = os.path.join(self.folder, "steady.so"), os.path.join(self.folder, "probe")
        cc.write(probe + ".c", '#include <stdio.h>\n#include <unistd.h>\nint main(void) { return printf("%ld\\n", (long)getpid()) < 0; }\n')
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", steady, os.path.join(common.ROOT, "tools", "steady_process.c")], check=True)
        subprocess.run(["cc", "-o", probe, probe + ".c"], check=True)
        # Both processes live at the same time, so their own numbers differ.
        runs = [subprocess.Popen([probe], env={"LD_PRELOAD": steady}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) for _ in range(2)]
        numbers = [run.communicate()[0] for run in runs]
        self.assertTrue(numbers[0].strip())
        self.assertEqual(numbers[0], numbers[1])

    def test_the_tree_s_build_and_planted_places(self):
        flags, units, targets = cc.tree_build(common.ROOT)
        self.assertIn("--fmad=false", flags)
        self.assertGreater(len(targets), 1)
        kernels = os.path.join(common.ROOT, "src", "backends", "gpu", "kernels")
        source = "".join(cc.read(os.path.join(kernels, name)) for name in sorted(os.listdir(kernels)) if os.path.isfile(os.path.join(kernels, name)))
        for unit in units:
            self.assertEqual(len(re.findall(cc.PLANTS[unit][0], source)), 1, unit)
            self.assertNotEqual(cc.plant(source, unit), source)


def run():
    return common.run_unittests("code-compare", unittest.defaultTestLoader.loadTestsFromTestCase(CodeCompare))


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
