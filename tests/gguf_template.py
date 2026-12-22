#!/usr/bin/env python3
"""tests/gguf_template.py MODEL.gguf OUT.jinja: write the file's tokenizer.chat_template (GGUF v3 metadata, no deps)."""
import struct, sys

f = open(sys.argv[1], "rb")
if f.read(4) != b"GGUF":
    sys.exit("not a GGUF file")
ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rstr():
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n)


def skip(t):
    if t == 8:
        rstr()
    elif t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        for _ in range(n):
            skip(et)
    else:
        f.seek(SIZE[t], 1)


for _ in range(nkv):
    k = rstr().decode()
    t, = struct.unpack("<I", f.read(4))
    if k == "tokenizer.chat_template" and t == 8:
        open(sys.argv[2], "wb").write(rstr())
        sys.exit(0)
    skip(t)
sys.exit("no tokenizer.chat_template in " + sys.argv[1])
