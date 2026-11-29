#!/usr/bin/env python3
"""Make a variant of a cubin (ELF64, little endian) for an experiment on what a driver accepts.

usage: pascal_g1_patch.py OUT IN [CHANGE...]
  --flags 0xHEX              e_flags of the ELF header
  --align GLOB=N             sh_addralign of each section whose name matches GLOB
  --take NAME=FILE[:NAME2]   the content of section NAME becomes that of NAME2 (NAME by default) in FILE
  --body NAME=FILE           the content of section NAME becomes the bytes of FILE
  --zero NAME                the section's bytes become zero (its size stays)

The sections keep their order and the file is laid out again, so a section may change size; each
program header follows the sections it covered in IN (by their offsets, a NOBITS section by the
offset it names). Symbols keep their indices: the number and the order of the sections do not
change. With no CHANGE the result is IN laid out again: the control of an experiment made with it
(the driver must answer for that file what it answers for IN; `cmp IN OUT` says whether the layout
is the one the compiler made).
"""
import fnmatch
import struct
import sys

EHDR = "HHIQQQIHHHHHH"  # after e_ident
PHDR = "IIQQQQQQ"
SHDR = "IIQQQQIIQQ"
PT_LOAD, PT_PHDR, SHT_NOBITS = 1, 6, 8


class Elf:
    def __init__(self, data):
        (_, self.e_type, self.e_machine, self.e_version, self.e_entry, self.e_phoff, self.e_shoff, self.e_flags,
         self.e_ehsize, self.e_phentsize, self.e_phnum, self.e_shentsize, self.e_shnum, self.e_shstrndx) = \
            struct.unpack_from("<16s" + EHDR, data, 0)
        self.ident = bytes(data[:16])
        self.phdrs = [list(struct.unpack_from(PHDR, data, self.e_phoff + i * self.e_phentsize)) for i in range(self.e_phnum)]
        self.shdrs = [list(struct.unpack_from(SHDR, data, self.e_shoff + i * self.e_shentsize)) for i in range(self.e_shnum)]
        shstr = self.shdrs[self.e_shstrndx]
        names = bytes(data[shstr[4]:shstr[4] + shstr[5]])
        self.names = [names[h[0]:names.index(b"\0", h[0])].decode() for h in self.shdrs]
        # The bytes of each section; None for NOBITS.
        self.bodies = [None if h[1] == SHT_NOBITS else bytes(data[h[4]:h[4] + h[5]]) for h in self.shdrs]

    def section(self, name):
        if name not in self.names:
            sys.exit(f"pascal_g1_patch.py: no section {name} (the file has: {' '.join(n for n in self.names if n)})")
        return self.names.index(name)

    def covered(self):
        """For each program header, the sections it covers, by the offsets of the input file."""
        out = []
        for p in self.phdrs:
            end = p[2] + max(p[5], p[6])
            out.append([i for i, h in enumerate(self.shdrs) if i and h[5] and p[2] <= h[4] and h[4] + h[5] <= end])
        return out

    def build(self, covered):
        # As the compiler lays a cubin out: the ELF header, the sections in their order (each at a
        # multiple of its alignment), the section header table, then the program header table.
        in_phoff = self.e_phoff
        cur = self.e_ehsize
        for i, h in enumerate(self.shdrs):
            if not i:
                continue
            body = self.bodies[i]
            if body is None:  # NOBITS: names where it would be
                h[4] = cur
                continue
            if not body and h[4] == 0:  # an empty section the compiler put at 0
                h[4], h[5] = 0, 0
                continue
            if h[8] > 1:
                cur = (cur + h[8] - 1) // h[8] * h[8]
            h[4], h[5] = cur, len(body)
            cur += len(body)
        self.e_shoff = (cur + 7) // 8 * 8
        self.e_phoff = self.e_shoff + self.e_shnum * self.e_shentsize
        for p, m in zip(self.phdrs, covered):
            if p[0] == PT_PHDR or (p[0] == PT_LOAD and not m and p[2] == in_phoff):  # the table itself
                p[2], p[5], p[6] = self.e_phoff, self.e_phnum * self.e_phentsize, self.e_phnum * self.e_phentsize
            elif p[0] == PT_LOAD and m:
                filed = [i for i in m if self.bodies[i] is not None]
                start = min(self.shdrs[i][4] for i in m)
                p[2] = start
                p[5] = max(self.shdrs[i][4] + self.shdrs[i][5] for i in filed) - start if filed else 0
                p[6] = max(self.shdrs[i][4] + self.shdrs[i][5] for i in m) - start
        out = bytearray(self.ident)
        out += struct.pack(EHDR, self.e_type, self.e_machine, self.e_version, self.e_entry, self.e_phoff, self.e_shoff,
                           self.e_flags, self.e_ehsize, self.e_phentsize, self.e_phnum, self.e_shentsize, self.e_shnum,
                           self.e_shstrndx)
        for i, h in enumerate(self.shdrs):
            if i and self.bodies[i]:
                if h[4] < len(out):
                    sys.exit(f"pascal_g1_patch.py: section {self.names[i]} would overlap what precedes it")
                out += bytes(h[4] - len(out))
                out += self.bodies[i]
        out += bytes(self.e_shoff - len(out))
        for h in self.shdrs:
            out += struct.pack(SHDR, *h)
        for p in self.phdrs:
            out += struct.pack(PHDR, *p)
        return bytes(out)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out_path, in_path = sys.argv[1], sys.argv[2]
    elf = Elf(open(in_path, "rb").read())
    covered = elf.covered()
    for change in sys.argv[3:]:
        what, _, value = change.partition("=")
        if what == "--flags":
            elf.e_flags = int(value, 16)
        elif what == "--align":
            pattern, n = value.rsplit("=", 1)
            for i, name in enumerate(elf.names):
                if fnmatch.fnmatchcase(name, pattern):
                    elf.shdrs[i][8] = int(n, 0)
        elif what == "--take":
            name, _, rest = value.partition("=")
            other, _, name2 = rest.partition(":")
            source = Elf(open(other, "rb").read())
            elf.bodies[elf.section(name)] = source.bodies[source.section(name2 or name)]
        elif what == "--body":  # the section's content becomes the bytes of a file
            elf.bodies[elf.section(value.partition("=")[0])] = open(value.partition("=")[2], "rb").read()
        elif what == "--zero":
            i = elf.section(value)
            if elf.bodies[i] is None:
                sys.exit(f"pascal_g1_patch.py: {value} holds no bytes")
            elf.bodies[i] = bytes(len(elf.bodies[i]))
        else:
            sys.exit(f"pascal_g1_patch.py: unknown change {change}\n{__doc__}")
    open(out_path, "wb").write(elf.build(covered))


if __name__ == "__main__":
    main()
