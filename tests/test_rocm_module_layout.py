#!/usr/bin/env python3
"""Checks tools/rocm_module_layout.py on a small program made here: two kernels, or three, in one module, no compiler and no device."""
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "rocm_module_layout.py"
sys.path.insert(0, str(TOOL.parent))
import rocm_module_layout as layout  # noqa: E402

TEXT, RODATA = 0x2000, 0x1000
GETPC, ADD_LITERAL, END = 0xBE801C00, 0x8000FF00, 0xBF810000
# How a kernel of each target takes the program counter in s0 and s1 before it adds a distance to s0, as the compiler writes it.
TAKES_PC = {"gfx906": [(GETPC,)], "gfx942": [(GETPC,)], "gfx1030": [(0xBE801F00,)], "gfx1102": [(0xBE804700,)], "gfx1150": [(0xBE804700,)],
            "gfx1201": [(0xBE804700, 0xBE810F01), (0xBE804700, 0xBF88FFFE, 0xBE810F01)]}


def program(b_code, second=b"b", added=b"", arch="gfx906", functions=()):
    """A program's bytes: kernels a (256 bytes), `second`, one letter, and with `added` code also x, in one module of target `arch`, 1000 bytes of padding after them.
    `functions`, each a name, an address and a size, stand in .symtab alone, as those that kernels call do."""
    kernels, text, places = [(b"a", struct.pack("<I", 0x7E000280) * 63 + struct.pack("<I", END)), (second, b_code)], b"", []
    if added:
        kernels.append((b"x", added))
    for _, code in kernels:
        places.append(TEXT + len(text))
        text += code + bytes(-len(code) % 256)
    text += bytes(1000)
    names = b"\0" + b"".join(k + b"\0" for k, _ in kernels) + b"".join(k + b".kd\0" for k, _ in kernels) + b"".join(f + b"\0" for f, _, _ in functions)
    rodata = b"".join(bytes(16) + struct.pack("<q", at - RODATA - 64 * i) + bytes(40) for i, at in enumerate(places)) + bytes(1024)
    sym = lambda name, kind, index, value, size: struct.pack("<IBBHQQ", names.index(b"\0" + name + b"\0") + 1, 0x10 | kind, 0, index, value, size)
    syms = bytes(24) + b"".join(sym(k, 2, 4, at, len(code)) for (k, code), at in zip(kernels, places))
    syms += b"".join(sym(k + b".kd", 1, 3, RODATA + 64 * i, 64) for i, (k, _) in enumerate(kernels))
    every = syms + b"".join(sym(f, 2, 4, at, size) for f, at, size in functions)
    rela = struct.pack("<QQq", RODATA, layout.R_AMDGPU_RELATIVE64, TEXT)
    dynamic = struct.pack("<QQQQ", 6, 0x200, 0, 0)
    titles = b"\0.dynsym\0.dynstr\0.rodata\0.text\0.rela\0.dynamic\0.symtab\0.strtab\0.shstrtab\0"
    parts = [(b".dynsym", 11, 2, 0x200, syms, 2), (b".dynstr", 3, 2, 0x300, names, 0), (b".rodata", 1, 2, RODATA, rodata, 0), (b".text", 1, 6, TEXT, text, 0),
             (b".rela", 4, 2, 0x400, rela, 1), (b".dynamic", 6, 3, 0x500, dynamic, 2), (b".symtab", 2, 0, 0, every, 8), (b".strtab", 3, 0, 0, names, 0), (b".shstrtab", 3, 0, 0, titles, 0)]
    body, heads = bytearray(64 + 2 * 56), [bytes(64)]
    for name, kind, flags, address, data, link in parts:
        body += bytes(-len(body) % 256)
        heads.append(struct.pack("<IIQQQQIIQQ", titles.index(name), kind, flags, address, len(body), len(data), link, 0, 8, 0))
        body += data
    struct.pack_into("<IIQQQQQQ", body, 64, 1, 5, 0, 0, 0, len(body), len(body), 4096)
    struct.pack_into("<IIQQQQQQ", body, 120, layout.PT_GNU_STACK, 6, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<QQ", body, 32, 64, len(body))
    struct.pack_into("<HHHH", body, 56, 2, 64, len(heads), len(heads) - 1)
    body += b"".join(heads)
    target = b"hipv4-amdgcn-amd-amdhsa--" + arch.encode()
    head = layout.MAGIC + struct.pack("<QQQQ", 1, 4096, len(body), len(target)) + target
    return b"host" + head.ljust(4096, b"\0") + bytes(body)


class Layout(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = lambda name: str(Path(self.dir.name) / name)
        plain = struct.pack("<I", END) * 64
        reads = struct.pack("<IIi", GETPC, ADD_LITERAL, -4096) + struct.pack("<I", END)
        for name, data in (("plain", program(plain)), ("reads", program(reads))):
            Path(self.path(name)).write_bytes(data)

    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)

    def module(self, name):
        return layout.modules(bytearray(Path(self.path(name)).read_bytes()), "gfx906")[0]

    def test_shift_moves_every_address(self):
        self.assertEqual(self.run_tool("shift", self.path("plain"), self.path("out"), "0=3").returncode, 0)
        before, after = self.module("plain"), self.module("out")
        for k in "ab":
            x, y = before.code(k), after.code(k)
            self.assertEqual((y[0] - x[0], y[1:]), (3 * layout.PAGE, x[1:]))
        rela = after.at + after.sections[after.names.index(".rela")][4]
        self.assertEqual(struct.unpack_from("<QQq", after.data, rela), (RODATA + 0x3000, layout.R_AMDGPU_RELATIVE64, TEXT + 0x3000))
        first = struct.unpack_from("<IIQQQQQQ", after.data, after.at + after.phoff)
        self.assertEqual((first[0], first[5], first[6]), (layout.PT_LOAD, 0, 3 * layout.PAGE))

    def test_graft_takes_the_donors_module(self):
        self.run_tool("shift", self.path("plain"), self.path("donor"), "0=2")
        self.assertEqual(self.run_tool("graft", self.path("plain"), self.path("out"), self.path("donor"), "0").returncode, 0)
        donor, out = self.module("donor"), self.module("out")
        self.assertEqual((out.descriptors, out.names), (donor.descriptors, donor.names))
        table, loaded = (out.sections[out.names.index(n)] for n in (".symtab", ".dynsym"))
        self.assertEqual((table[1], table[4:8]), (layout.SHT_SYMTAB, loaded[4:8]))
        for k in "ab":
            self.assertEqual(out.code(k), donor.code(k))

    def test_shift_moves_a_grafted_module_once(self):
        self.assertEqual(self.run_tool("graft", self.path("plain"), self.path("grafted"), self.path("reads"), "0").returncode, 0)
        self.assertEqual(self.run_tool("shift", self.path("grafted"), self.path("out"), "0=3").returncode, 0)
        before, after = self.module("grafted"), self.module("out")
        for k in "ab":
            x, y = before.code(k), after.code(k)
            self.assertEqual((y[0] - x[0], y[1:]), (3 * layout.PAGE, x[1:]))
            self.assertEqual(after.descriptors[k] - before.descriptors[k], 3 * layout.PAGE)

    def test_graft_names_the_donors_other_kernels(self):
        plain, reads = struct.pack("<I", END) * 64, lambda by, add=ADD_LITERAL: struct.pack("<IIi", GETPC, add, by) + struct.pack("<I", END)
        Path(self.path("other register")).write_bytes(program(reads(-4096, ADD_LITERAL | 4)))
        for name, main, b_code, added, lines in (
                ("added", "plain", plain, plain, ["0:x is in the second program only", "1 kernels differ, 0 more only in their distances to constants"]),
                ("distance", "reads", reads(-4352), plain, ["0:x is in the second program only", "1 kernels differ, 1 more only in their distances to constants"]),
                ("another register's sum", "other register", reads(-4352, ADD_LITERAL | 4), b"", ["0:b 0x2100 0x2100 descriptor 0x1040 0x1040 DIFFERENT: 16 and 16 bytes, 1 words, descriptor same", "1 kernels differ, 0 more only in their distances to constants"]),
                ("shorter", "plain", plain[:84], b"", ["0:b 0x2100 0x2100 descriptor 0x1040 0x1040 DIFFERENT: 256 and 84 bytes, 43 words, descriptor same", "1 kernels differ, 0 more only in their distances to constants"]),
                ("equal size", "plain", GETPC.to_bytes(4, "little") + plain[4:], b"", ["0:b 0x2100 0x2100 descriptor 0x1040 0x1040 DIFFERENT: 256 and 256 bytes, 1 words, descriptor same", "1 kernels differ, 0 more only in their distances to constants"])):
            with self.subTest(name):
                Path(self.path("donor")).write_bytes(program(b_code, added=added))
                r = self.run_tool("graft", self.path(main), self.path("out"), self.path("donor"), "0")
                self.assertEqual((r.returncode, r.stdout.splitlines()), (0, lines))
                self.assertEqual("x" in self.module("out").kernels, bool(added))

    def test_graft_refuses(self):
        plain = struct.pack("<I", END) * 64
        for name, data, module, word in (("other", program(plain, b"c"), "0", "has no b"), ("large", program(plain, added=plain * 32), "0", "bytes of"), ("few", program(plain), "1", "no module 1")):
            Path(self.path(name)).write_bytes(data)
            r = self.run_tool("graft", self.path("plain"), self.path("out"), self.path(name), module)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(word, r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertFalse(Path(self.path("out")).exists())

    def test_no_command_writes_over_an_input(self):
        self.run_tool("shift", self.path("plain"), self.path("donor"), "0=2")
        for out, args in (("plain", ("shift", "0=1")), ("plain", ("graft", self.path("donor"), "0")), ("donor", ("graft", self.path("donor"), "0"))):
            before = Path(self.path(out)).read_bytes()
            r = self.run_tool(args[0], self.path("plain"), self.path(out), *args[1:])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("is an input", r.stderr)
            self.assertEqual(Path(self.path(out)).read_bytes(), before)

    def test_place_points_the_descriptor_at_the_copy(self):
        self.assertEqual(self.run_tool("place", self.path("plain"), self.path("out"), f"0:a@{TEXT + 512:x}").returncode, 0)
        self.assertEqual(self.module("out").code("a")[0], TEXT + 512)
        self.assertEqual(self.module("out").code("a")[1:], self.module("plain").code("a")[1:])
        same = self.run_tool("compare", self.path("plain"), self.path("out"))
        self.assertIn("0 kernels differ", same.stdout)

    def test_place_stops_an_overwritten_kernel(self):
        end = struct.pack("<I", END)
        Path(self.path("three")).write_bytes(program(end * 128, added=end * 60))
        for name, move, over, placed in (("whole", f"0:b@{TEXT:x}", "a", "b"), ("middle", f"0:x@{TEXT + 0x200:x}", "b", "x"), ("padding", f"0:x@{TEXT + 0x400:x}", "", "x")):
            with self.subTest(name):
                self.assertEqual(self.run_tool("place", self.path("three"), self.path("out"), move).returncode, 0)
                before, after = self.module("three"), self.module("out")
                self.assertEqual(after.code(placed)[1:], before.code(placed)[1:])
                for k in "abx":
                    first = struct.unpack_from("<I", after.code(k)[1])[0]
                    self.assertEqual(first == 0xBFFF0000, k in over, k)
                    if k not in over and k != placed:
                        self.assertEqual(after.code(k), before.code(k))

    def test_place_refuses_copies_over_each_other(self):
        for moves in ((f"0:a@{TEXT + 0x200:x}", f"0:b@{TEXT + 0x200:x}"), (f"0:a@{TEXT + 0x200:x}", f"0:a@{TEXT + 0x300:x}")):
            r = self.run_tool("place", self.path("plain"), self.path("out"), *moves)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("two copies", r.stderr)
            self.assertFalse(Path(self.path("out")).exists())

    def test_place_refuses_a_function_that_kernels_call(self):
        end = struct.pack("<I", END)
        Path(self.path("calls")).write_bytes(program(end * 64, added=end * 60, functions=((b"sum", TEXT + 0x480, 0x20), (b"x_stop", TEXT + 0x580, 8))))
        for at, refused in ((0x300, False), (0x400, True), (0x500, False)):
            with self.subTest(hex(at)):
                r = self.run_tool("place", self.path("calls"), self.path("out"), f"0:x@{TEXT + at:x}")
                self.assertEqual((r.returncode != 0, "over sum" in r.stderr, Path(self.path("out")).exists()), (refused, refused, not refused))
                Path(self.path("out")).unlink(missing_ok=True)

    def test_place_refuses_functions_of_one_name_and_a_long_stop(self):
        end = struct.pack("<I", END)
        functions = ((b"sum", TEXT + 0x480, 0x20), (b"sum", TEXT + 0x380, 0x20), (b"long_stop", TEXT + 0x540, 0x20))
        Path(self.path("twice")).write_bytes(program(end * 64, added=end * 60, functions=functions))
        for at, over in ((0x300, "sum"), (0x400, "sum"), (0x500, "long_stop")):
            with self.subTest(hex(at)):
                r = self.run_tool("place", self.path("twice"), self.path("out"), f"0:x@{TEXT + at:x}")
                self.assertEqual((r.returncode != 0, "over " + over in r.stderr, Path(self.path("out")).exists()), (True, True, False))
                Path(self.path("out")).unlink(missing_ok=True)

    def test_place_refuses_a_grafted_module(self):
        self.assertEqual(self.run_tool("graft", self.path("plain"), self.path("donated"), self.path("plain"), "0").returncode, 0)
        r = self.run_tool("place", self.path("donated"), self.path("out"), f"0:a@{TEXT + 0x200:x}")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no symbol table of its own", r.stderr)
        self.assertFalse(Path(self.path("out")).exists())

    def test_place_refuses_a_placed_program(self):
        self.assertEqual(self.run_tool("place", self.path("plain"), self.path("placed"), f"0:a@{TEXT + 0x200:x}").returncode, 0)
        for move in (f"0:b@{TEXT + 0x200:x}", f"0:b@{TEXT + 0x300:x}"):
            r = self.run_tool("place", self.path("placed"), self.path("out"), move)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("a does not enter its own code", r.stderr)
            self.assertFalse(Path(self.path("out")).exists())
        self.assertEqual(self.run_tool("shift", self.path("plain"), self.path("shifted"), "0=1").returncode, 0)
        self.assertEqual(self.run_tool("place", self.path("shifted"), self.path("out"), f"0:a@{TEXT + 0x1200:x}").returncode, 0)

    def test_place_fits_the_last_bytes_of_the_code(self):
        Path(self.path("short")).write_bytes(program(struct.pack("<I", END) * 50))
        self.assertEqual(self.run_tool("place", self.path("short"), self.path("out"), f"0:b@{TEXT + 0x500:x}").returncode, 0)
        self.assertEqual(self.module("out").code("b")[0], TEXT + 0x500)

    def test_place_refuses(self):
        for name, move, word in (("reads", f"0:b@{TEXT + 512:x}", "constants"), ("plain", "0:a@2010", "boundary"), ("plain", "0:a@9000", "outside"), ("plain", f"0:a@{RODATA + 256:x}", "outside the module's code")):
            r = self.run_tool("place", self.path(name), self.path("out"), move)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(word, r.stderr)
            self.assertFalse(Path(self.path("out")).exists())

    def test_compare_sees_a_changed_kernel(self):
        r = self.run_tool("compare", self.path("plain"), self.path("reads"))
        self.assertIn("0:b", r.stdout)
        self.assertIn("1 kernels differ", r.stdout)
        r = self.run_tool("compare", self.path("plain"), self.path("reads"), "a", "y")
        self.assertEqual((r.returncode, r.stderr.strip()), (1, "no module has y"))

    def test_distances_are_known_on_every_target(self):
        def code(take, by, add=ADD_LITERAL, move=0x7E000280):
            words = (*take, add, by & 0xFFFFFFFF, move)
            return struct.pack(f"<{len(words)}I", *words) + struct.pack("<I", END) * (64 - len(words))

        moved = "0 kernels differ, 1 more only in their distances to constants"
        other = "1 kernels differ, 0 more only in their distances to constants"
        for arch, takes in TAKES_PC.items():
            for take in takes:
                first = program(code(take, -4096), arch=arch)
                for name, second, last in (("distance", code(take, -4096 + 64), moved), ("instruction", code(take, -4096, move=0x7E000281), other),
                                           ("distance and instruction", code(take, -4096 + 64, move=0x7E000281), other),
                                           ("distance inside the kernel", code(take, 128), other)):
                    with self.subTest(arch=arch, take=[hex(w) for w in take], name=name):
                        Path(self.path("first")).write_bytes(first)
                        Path(self.path("second")).write_bytes(program(second, arch=arch))
                        r = self.run_tool("compare", self.path("first"), self.path("second"), "--arch", arch)
                        self.assertEqual((r.returncode, r.stdout.splitlines()[-1:]), (0, [last]))
                with self.subTest(arch=arch, take=[hex(w) for w in take], name="another register's sum"):
                    for path, by in (("first", 4096), ("second", 4160)):
                        Path(self.path(path)).write_bytes(program(code(take, by, ADD_LITERAL | 4), arch=arch))
                    r = self.run_tool("compare", self.path("first"), self.path("second"), "--arch", arch)
                    self.assertEqual((r.returncode, r.stdout.splitlines()[-1:]), (0, [other]))
                with self.subTest(arch=arch, take=[hex(w) for w in take], name="place"):
                    Path(self.path("first")).write_bytes(first)
                    r = self.run_tool("place", self.path("first"), self.path("out"), f"0:b@{TEXT + 512:x}", "--arch", arch)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn("constants", r.stderr)

    def test_a_program_counter_of_another_target_is_no_distance(self):
        for path, by in (("first", -4096), ("second", -4032)):
            Path(self.path(path)).write_bytes(program(struct.pack("<IIi", GETPC, ADD_LITERAL, by) + struct.pack("<I", END) * 61, arch="gfx1030"))
        r = self.run_tool("compare", self.path("first"), self.path("second"), "--arch", "gfx1030")
        self.assertEqual((r.returncode, r.stdout.splitlines()[-1:]), (0, ["1 kernels differ, 0 more only in their distances to constants"]))

    def test_compare_names_a_kernel_of_one_program(self):
        Path(self.path("other")).write_bytes(program(struct.pack("<I", END) * 64, b"c"))
        r = self.run_tool("compare", self.path("plain"), self.path("other"))
        self.assertIn("0:b is in the first program only", r.stdout)
        self.assertIn("0:c is in the second program only", r.stdout)
        self.assertIn("2 kernels differ", r.stdout)

    def test_compare_pairs_the_modules_by_their_kernels(self):
        plain, reads = (Path(self.path(p)).read_bytes() for p in ("plain", "reads"))
        route = program(struct.pack("<I", END) * 64, b"r")
        lone, changed = "module {} is in the {} program only: 2 kernels, a to r", "0:b 0x2100 0x2100 descriptor 0x1040 0x1040 DIFFERENT: 256 and 16 bytes, 63 words, descriptor same"
        for name, first, second, names, lines in (
                ("one more in front", plain + reads, route + plain + reads, (), [lone.format(0, "second"), "2 kernels differ"]),
                ("one more behind", plain, reads + route, (), [changed, lone.format(1, "second"), "3 kernels differ"]),
                ("one less", route + plain, reads, (), [lone.format(0, "first"), changed.replace("0:", "1/0:", 1), "3 kernels differ"]),
                ("another order", plain + route, route + plain, (), ["0 kernels differ"]),
                ("a named kernel of the module", plain, route + plain, ("r",), ["0:r is in the second program only", "1 kernels differ"])):
            with self.subTest(name):
                for path, data in (("first", first), ("second", second)):
                    Path(self.path(path)).write_bytes(data)
                r = self.run_tool("compare", self.path("first"), self.path("second"), *names)
                self.assertEqual((r.returncode, r.stdout.splitlines()), (0, lines[:-1] + [f"{lines[-1]}, 0 more only in their distances to constants"]))


if __name__ == "__main__":
    unittest.main()
