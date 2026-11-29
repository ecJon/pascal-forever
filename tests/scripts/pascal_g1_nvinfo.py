#!/usr/bin/env python3
"""List or change the attributes of a `.nv.info.<function>` section of a cubin, for an experiment on
what a driver accepts. The attributes are written to standard error, the new body of the section to
standard output (for pascal_g1_patch.py --body).

usage: pascal_g1_nvinfo.py CUBIN SECTION [--drop N]... [--set N=HEX]... [--add N=HEX]...

An attribute is a format (1 byte), its number N (1 byte) and a value: 2 bytes for the formats 1 and
3, or for the format 4 a length (2 bytes) and that many bytes. The list must end where the section
does, or the file is not read as one of these (nothing is written).

  --drop N      the attribute N is left out
  --set N=HEX   the value of the attribute N becomes the bytes HEX (for the format 4: the length and the bytes)
  --add N=HEX   the attributes HEX (format, number, value) are put before the first attribute N
"""
import struct
import sys

VALUE = {1: 2, 2: 2, 3: 2, 4: None}  # None: a length and that many bytes


def attributes(body):
    """The attributes as [number, bytes]: the walk must end where the section does."""
    out, i = [], 0
    while i < len(body):
        fmt, num = body[i], body[i + 1]
        if fmt not in VALUE:
            sys.exit(f"pascal_g1_nvinfo.py: format {fmt} at 0x{i:x} is not one this reads")
        size = 2 + 2 if VALUE[fmt] == 2 else 2 + 2 + struct.unpack_from("<H", body, i + 2)[0]
        out.append([num, body[i:i + size]])
        i += size
    return out


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from pascal_g1_patch import Elf
    elf = Elf(open(sys.argv[1], "rb").read())
    attrs = attributes(elf.bodies[elf.section(sys.argv[2])])
    for num, raw in attrs:
        print(f"  attr 0x{num:02x}: {raw[2:].hex(' ')}", file=sys.stderr)
    for change in sys.argv[3:]:
        op, _, value = change.partition("=")
        if op == "--drop":
            attrs = [a for a in attrs if a[0] != int(value, 0)]
        elif op == "--set":
            num, hexbytes = value.split("=", 1)
            new = bytes.fromhex(hexbytes)
            attrs = [[a[0], a[1][:2] + new] if a[0] == int(num, 0) else a for a in attrs]
        elif op == "--add":
            num, hexbytes = value.split("=", 1)
            raw = bytes.fromhex(hexbytes)
            at = next(i for i, a in enumerate(attrs) if a[0] == int(num, 0))
            attrs.insert(at, [raw[1], raw])
        else:
            sys.exit(__doc__)
    body = b"".join(a[1] for a in attrs)
    if [a[0] for a in attributes(body)] != [a[0] for a in attrs]:
        sys.exit("pascal_g1_nvinfo.py: the result does not read back as the same attributes")
    sys.stdout.buffer.write(body)


if __name__ == "__main__":
    main()
