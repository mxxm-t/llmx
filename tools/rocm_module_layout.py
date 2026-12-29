#!/usr/bin/env python3
"""Moves kernels of a built ROCm llmx to other addresses without a rebuild, to tell a speed change's code from its placement.

  list EXE [--arch gfx906]                      the program's modules of one target, numbered, with their kernels' count and code
  compare EXE EXE [KERNEL...]                   each kernel whose code or descriptor differs, and a count of those that differ only in their distances to the module's constants,
                                                which are not compared themselves; modules are paired by their kernels' names, written 1/2 where their numbers differ,
                                                and a module of one program only is named and its kernels counted as different;
                                                with names, each of these kernels with its code and descriptor address in both
  graft EXE OUT DONOR MODULE...                 EXE with DONOR's modules in place of its own, which every kernel of EXE's must be in, then `compare EXE OUT`:
                                                a run that launches a kernel it names measures that kernel's change too
  shift EXE OUT MODULE=PAGES...                 a module's kernels up by whole 4096-byte pages, their order and distances kept
  place EXE OUT MODULE:KERNEL@HEXADDR...        a kernel's code copied over other kernels, and its descriptor pointed there;
                                                a run that launches a kernel a copy lies over stops at an illegal instruction;
                                                every copy goes in one call, and none over a function that kernels call or outside the code

A module is its number in `list`. `shift` and `place` keep every kernel's instructions, `graft` takes the donor's; greedy text must equal the input's (docs/DEVICE-TUNING.md, Telling a small model's loss from its kernels' places).
"""
import argparse
import os
import struct
import sys

PAGE = 4096
MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
PT_LOAD, PT_GNU_STACK = 1, 0x6474E551
SHT_SYMTAB, SHT_RELA, SHT_DYNAMIC, SHT_NOBITS, SHT_DYNSYM = 2, 4, 6, 8, 11
ADDRESS_TAGS = (4, 5, 6, 7, 0x6FFFFEF5)  # DT_HASH, DT_STRTAB, DT_SYMTAB, DT_RELA, DT_GNU_HASH
R_AMDGPU_RELATIVE64 = 13
ENTRY_OFFSET = 16  # of kernel_code_entry_byte_offset in a kernel descriptor
ILLEGAL = 0xBFFF0000  # a scalar program instruction of an opcode no target has
GETPC = {"9": 0xBE801C00, "10": 0xBE801F00, "11": 0xBE804700, "12": 0xBE804700}  # s_getpc_b64 of a target's generation, its register left out


class Module:
    """One target's code object inside the program's bytes."""

    def __init__(self, data, at, entry, arch):
        self.data, self.at, self.entry = data, at, entry  # entry: where the bundle holds the object's offset, then its size
        self.generation = arch[3:-2]  # gfx90a is of 9, gfx1201 of 12
        if self.generation not in GETPC:
            sys.exit(f"the code of {arch} is not known here")
        self.phoff, self.shoff = struct.unpack_from("<QQ", data, at + 32)
        self.phnum, _, shnum, shstr = struct.unpack_from("<HHHH", data, at + 56)
        self.sections = [struct.unpack_from("<IIQQQQIIQQ", data, at + self.shoff + 64 * i) for i in range(shnum)]
        self.names = [self.text(self.sections[shstr][4] + s[0]) for s in self.sections]
        self.kernels, self.descriptors, self.functions = {}, {}, []  # functions: the name, address and size of every one the symbol tables name, kernels too
        for s in self.sections:
            if s[1] not in (SHT_DYNSYM, SHT_SYMTAB):
                continue
            strings = self.sections[s[6]][4]
            for i in range(s[5] // 24):
                name, info, _, _, value, size_ = struct.unpack_from("<IBBHQQ", data, at + s[4] + 24 * i)
                name = self.text(strings + name)
                if info & 15 == 2:
                    self.functions.append((name, value, size_))
                if s[1] == SHT_SYMTAB:
                    continue
                if name.endswith(".kd"):
                    self.descriptors[name[:-3]] = value
                elif info & 15 == 2:
                    self.kernels[name] = (value, size_)

    def text(self, offset):
        a = self.at + offset
        return bytes(self.data[a:self.data.index(b"\0", a)]).decode()

    def offset(self, address, size=1):
        """The program's byte that `size` bytes at a module address start at."""
        for s in self.sections:
            if s[2] & 2 and s[1] != SHT_NOBITS and s[3] <= address and address + size <= s[3] + s[5]:
                return self.at + s[4] + address - s[3]
        sys.exit(f"{address:#x} to {address + size:#x} is outside the module's sections")

    def code(self, kernel):
        """The bytes a kernel runs, its descriptor's entry followed, so a placed kernel is read where it went."""
        kd = self.descriptors[kernel]
        at = self.offset(kd)
        entry = kd + struct.unpack_from("<q", self.data, at + ENTRY_OFFSET)[0]
        size = self.kernels[kernel][1]
        o = self.offset(entry, size)
        fixed = bytes(self.data[at:at + ENTRY_OFFSET]) + bytes(self.data[at + ENTRY_OFFSET + 8:at + 64])
        return entry, bytes(self.data[o:o + size]), fixed


def modules(data, arch):
    found, at = [], -1
    while (at := data.find(MAGIC, at + 1)) >= 0:
        count = struct.unpack_from("<Q", data, at + 24)[0]
        if not 0 < count < 40:
            continue
        p = at + 32
        for _ in range(count):
            offset, size, length = struct.unpack_from("<QQQ", data, p)
            target = bytes(data[p + 24:p + 24 + length]).decode(errors="replace")
            if size and target.split("--")[-1].split(":")[0] == arch:
                module = Module(data, at + offset, p, arch)
                if module.descriptors:
                    found.append(module)
            p += 24 + length
    if not found:
        sys.exit(f"no {arch} module in the program")
    return found


def graft(m, donor):
    """The donor's code object in m's room, its symbol table read from the loaded one, which leaves room for added kernels."""
    lost = sorted(m.descriptors.keys() - donor.descriptors.keys())
    if lost:
        sys.exit(f"the donor's module has no {lost[0]}")
    room = struct.unpack_from("<Q", m.data, m.entry + 8)[0]
    loaded = max(s[4] + s[5] for s in donor.sections if s[2] & 2 and s[1] != SHT_NOBITS)
    body, heads = bytearray(donor.data[donor.at:donor.at + loaded]), b""
    dynamic = next(s for s in donor.sections if s[1] == SHT_DYNSYM)
    for s, name in zip(donor.sections, donor.names):
        s = list(s)
        if s[1] == SHT_SYMTAB:  # the runtime finds the kernels here
            s[4:8] = dynamic[4:8]
        elif s[1] and not s[2] & 2:
            text = donor.data[donor.at + s[4]:donor.at + s[4] + s[5]] if name == ".shstrtab" else b""
            s[4], s[5] = len(body), len(text)
            body += text
        heads += struct.pack("<IIQQQQIIQQ", *s)
    body += bytes(-len(body) % 8)
    struct.pack_into("<Q", body, 40, len(body))
    body += heads
    if len(body) > room:
        sys.exit(f"the donor's module takes {len(body)} bytes of {room}")
    m.data[m.at:m.at + room] = body + bytes(room - len(body))
    struct.pack_into("<Q", m.data, m.entry + 8, len(body))


def shift(m, pages):
    """An empty first segment of `pages` pages, every address of the module moved up by as much."""
    data, by = m.data, pages * PAGE
    heads = [list(struct.unpack_from("<IIQQQQQQ", data, m.at + m.phoff + 56 * i)) for i in range(m.phnum)]
    kept = [h for h in heads if h[0] != PT_GNU_STACK]
    if len(kept) != len(heads) - 1:
        sys.exit("the module has no one stack header to take the empty segment's place")
    for h in kept:
        h[3] += by
        h[4] += by
    kept.insert(next(i for i, h in enumerate(kept) if h[0] == PT_LOAD), [PT_LOAD, 4, 0, 0, 0, 0, by, PAGE])
    for i, h in enumerate(kept):
        struct.pack_into("<IIQQQQQQ", data, m.at + m.phoff + 56 * i, *h)
    moved = set()  # the symbol tables' places in the file, one for both in a grafted module
    for i, s in enumerate(m.sections):
        body = m.at + s[4]
        if s[2] & 2:
            struct.pack_into("<Q", data, m.at + m.shoff + 64 * i + 16, s[3] + by)
        if s[1] in (SHT_SYMTAB, SHT_DYNSYM):
            if s[4] in moved:
                continue
            moved.add(s[4])
            for a in range(body, body + s[5], 24):
                index, value = struct.unpack_from("<HQ", data, a + 6)
                if 0 < index < 0xFF00:
                    struct.pack_into("<Q", data, a + 8, value + by)
        elif s[1] == SHT_RELA:
            for a in range(body, body + s[5], 24):
                where, info, add = struct.unpack_from("<QQq", data, a)
                if info & 0xFFFFFFFF != R_AMDGPU_RELATIVE64:
                    sys.exit(f"relocation type {info & 0xFFFFFFFF} is not handled")
                struct.pack_into("<Q", data, a, where + by)
                struct.pack_into("<q", data, a + 16, add + by)
        elif s[1] == SHT_DYNAMIC:
            for a in range(body, body + s[5], 16):
                tag, value = struct.unpack_from("<QQ", data, a)
                if tag in ADDRESS_TAGS:
                    struct.pack_into("<Q", data, a + 8, value + by)


def outside(code, generation):
    """The words that hold a distance from the program counter to a place outside the kernel: s_getpc_b64, then s_add_u32 of a literal to its low register.
    Generation 12 extends the sign of the high register between the two, after an s_wait_alu or without one."""
    words, found = struct.unpack(f"<{len(code) // 4}I", code[:len(code) // 4 * 4]), []
    for i, word in enumerate(words):
        if word & 0xFF80FFFF != GETPC[generation]:
            continue
        low, add = word >> 16 & 0x7F, i + 1
        if generation == "12":
            add += words[add:add + 1] == (0xBF88FFFE,)
            add += words[add:add + 1] == (0xBE800F00 | low + 1 << 16 | low + 1,)
        if add + 1 < len(words) and words[add] >> 23 == 0x100 and {words[add] & 0xFF, words[add] >> 8 & 0xFF} == {0xFF, low}:
            to = 4 * (i + 1) + struct.unpack("<i", struct.pack("<I", words[add + 1]))[0]
            if not 0 <= to <= len(code) + 256:
                found.append(add + 1)
    return found


def pairs(mods, others):
    """The numbers of the modules that share most of their kernels' names, in order among equals, None beside a module that shares none or whose partners are taken."""
    shares = sorted((-len(m.descriptors.keys() & o.descriptors.keys()) / len(m.descriptors.keys() | o.descriptors.keys()), i, j) for i, m in enumerate(mods) for j, o in enumerate(others))
    of = {}
    for share, i, j in shares:
        if share and i not in of and j not in of.values():
            of[i] = j
    return [(i, of.get(i)) for i in range(len(mods))] + [(None, j) for j in range(len(others)) if j not in of.values()]


def compare(mods, others, names):
    for k in names:
        if not any(k in m.descriptors for m in mods + others):
            sys.exit(f"no module has {k}")
    differ = moved = 0
    for i, j in pairs(mods, others):
        m, o = None if i is None else mods[i], None if j is None else others[j]
        first, second = (x.descriptors if x else {} for x in (m, o))
        at_module = j if i is None else i if j is None or i == j else f"{i}/{j}"
        if not names and not (first and second):
            lone = first or second
            differ += len(lone)
            print(f"module {at_module} is in the {'first' if first else 'second'} program only: {len(lone)} kernels, {min(lone)} to {max(lone)}")
            continue
        for k in names or sorted(first | second):
            if k not in first or k not in second:
                if k in first or k in second:
                    differ += 1
                    print(f"{at_module}:{k} is in the {'first' if k in first else 'second'} program only")
                continue
            (at, a, fixed), (to, b, other) = m.code(k), o.code(k)
            words = {j for j in range(0, max(len(a), len(b)), 4) if a[j:j + 4] != b[j:j + 4]}
            far = outside(a, m.generation)
            if not words and fixed == other:
                what = "same"
            elif len(a) == len(b) and fixed == other and far == outside(b, m.generation) and words <= {4 * w for w in far}:
                what, moved = f"same but for {len(words)} distances to constants", moved + 1
            else:
                what, differ = f"DIFFERENT: {len(a)} and {len(b)} bytes, {len(words)} words, descriptor {'same' if fixed == other else 'different'}", differ + 1
            if names or what.startswith("DIFFERENT"):
                print(f"{at_module}:{k} {at:#x} {to:#x} descriptor {first[k]:#x} {second[k]:#x} {what}")
    print(f"{differ} kernels differ, {moved} more only in their distances to constants")


def placeable(m):
    """Refuses a module whose own copies or called functions `place` could not see: only .symtab names a function that kernels call, and `graft` leaves it out."""
    tables = {s[1]: s[4:6] for s in m.sections if s[1] in (SHT_DYNSYM, SHT_SYMTAB)}
    if tables.get(SHT_SYMTAB, tables[SHT_DYNSYM]) == tables[SHT_DYNSYM]:
        sys.exit("the module has no symbol table of its own, so the functions its kernels call are not known")
    moved = next((k for k in m.descriptors if m.code(k)[0] != m.kernels[k][0]), None)
    if moved:
        sys.exit(f"{moved} does not enter its own code, so the program was placed before; place every copy in one call")


def place(m, source, kernel, address):
    """`source` is the program before any placement, so one kernel's target may be another's old place."""
    if address % 256:
        sys.exit(f"{address:#x} is not on a 256-byte boundary")
    start, size = m.kernels[kernel]
    if outside(source[m.offset(start, size):m.offset(start, size) + size], m.generation):
        sys.exit(f"{kernel} reads the module's constants by their distance, which a copy would miss; use shift")
    old, new = m.offset(start, size), m.offset(address, size)
    text = m.sections[m.names.index(".text")]
    if not text[3] <= address <= text[3] + text[5] - size:
        sys.exit(f"{address:#x} to {address + size:#x} is outside the module's code")
    # A NAME_stop function of 8 bytes only ends the code a prefetch reads and is never called.
    called = next((f for f, v, z in m.functions if f not in m.descriptors and not (f.endswith("_stop") and z <= 8) and v < address + size and address < v + max(z, 1)), None)
    if called:
        sys.exit(f"{address:#x} to {address + size:#x} is over {called}, a function that kernels call")
    m.data[new:new + size] = source[old:old + size]
    enter(m, kernel, address)
    over = [k for k, (v, z) in m.kernels.items() if v < address + size and address < v + z and k != kernel]
    print(f"{kernel} {start:#x} -> {address:#x}, over {' '.join(over) or 'padding'}")


def enter(m, kernel, address):
    struct.pack_into("<q", m.data, m.offset(m.descriptors[kernel]) + ENTRY_OFFSET, address - m.descriptors[kernel])


def stop_overwritten(m, copies):
    """Every kernel that stayed and has a copy, a (kernel, address), over a part of it enters an illegal instruction, so a run that launches it stops and never gives a result."""
    spans = sorted((a, a + m.kernels[k][1]) for k, a in copies)
    moved = {k for k, _ in copies}
    if len(moved) < len(copies) or any(x[1] > y[0] for x, y in zip(spans, spans[1:])):
        sys.exit("two copies of one kernel, or two copies over each other")
    covered = lambda start, end: any(a < end and start < b for a, b in spans)
    over = [k for k in m.descriptors if k not in moved and covered(m.kernels[k][0], sum(m.kernels[k]))]
    if not over:
        return
    free = next((a for k in over + sorted(moved) for a in range(m.kernels[k][0], sum(m.kernels[k]), 256) if not covered(a, a + 4)), None)
    if free is None:
        sys.exit(f"no place for the instruction that stops {over[0]}")
    struct.pack_into("<I", m.data, m.offset(free, 4), ILLEGAL)
    for k in over:
        enter(m, k, free)
    print(f"stopped at {free:#x} if launched: {' '.join(over)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("list", "compare", "graft", "shift", "place"))
    p.add_argument("exe")
    p.add_argument("rest", nargs="*")
    p.add_argument("--arch", default="gfx906")
    a = p.parse_args()
    if len(a.rest) < {"list": 0, "compare": 1, "graft": 3, "shift": 2, "place": 2}[a.command]:
        p.error(f"{a.command} needs more arguments")

    out = a.rest[0] if a.rest else None
    if a.command in ("graft", "shift", "place") and any(os.path.exists(out) and os.path.samefile(out, p) for p in [a.exe] + a.rest[1:2] * (a.command == "graft")):
        sys.exit(f"{out} is an input")

    def load(path):
        with open(path, "rb") as f:
            data = bytearray(f.read())
        return data, modules(data, a.arch)

    data, mods = load(a.exe)
    if a.command == "list":
        for i, m in enumerate(mods):
            text = next(s for s, n in zip(m.sections, m.names) if n == ".text")
            print(f"{i} {len(m.descriptors)} kernels, code {text[3]:#x} to {text[3] + text[5]:#x}, first {min(m.kernels, key=lambda k: m.kernels[k][0])}")
        return
    if a.command == "compare":
        compare(mods, load(a.rest[0])[1], a.rest[1:])
        return

    def module(found, index):
        if not index.isdigit() or int(index) >= len(found):
            sys.exit(f"no module {index}, the program has {len(found)}")
        return found[int(index)]

    source, copies = bytes(data), {}
    if a.command == "place":
        for index in sorted({move.split(":")[0] for move in a.rest[1:]}):
            placeable(module(mods, index))
    if a.command == "graft":
        donors = load(a.rest[1])[1]
        for index in a.rest[2:]:
            graft(module(mods, index), module(donors, index))
        compare(modules(source, a.arch), modules(data, a.arch), [])
    for move in a.rest[1:] if a.command != "graft" else ():
        if a.command == "shift":
            index, pages = move.split("=")
            shift(module(mods, index), int(pages))
        else:
            index, kernel = move.split(":")
            kernel, address = kernel.split("@")
            place(module(mods, index), source, kernel, int(address, 16))
            copies.setdefault(int(index), []).append((kernel, int(address, 16)))
    for index, placed in copies.items():
        stop_overwritten(mods[index], placed)
    with open(out, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
