"""Minimal GGUF header reader: metadata + tensor table (works on a truncated file).

usage: python gguf_info.py FILE [--kv] [--tensors] [--summary]
"""
import struct, sys, collections

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


class R:
    def __init__(self, f):
        self.f = f

    def u8(self): return struct.unpack("<B", self.f.read(1))[0]
    def i8(self): return struct.unpack("<b", self.f.read(1))[0]
    def u16(self): return struct.unpack("<H", self.f.read(2))[0]
    def i16(self): return struct.unpack("<h", self.f.read(2))[0]
    def u32(self): return struct.unpack("<I", self.f.read(4))[0]
    def i32(self): return struct.unpack("<i", self.f.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.f.read(8))[0]
    def i64(self): return struct.unpack("<q", self.f.read(8))[0]
    def f32(self): return struct.unpack("<f", self.f.read(4))[0]
    def f64(self): return struct.unpack("<d", self.f.read(8))[0]
    def b(self): return self.u8() != 0
    def s(self):
        n = self.u64()
        return self.f.read(n).decode("utf-8", "replace")

    def val(self, t):
        if t == 0: return self.u8()
        if t == 1: return self.i8()
        if t == 2: return self.u16()
        if t == 3: return self.i16()
        if t == 4: return self.u32()
        if t == 5: return self.i32()
        if t == 6: return self.f32()
        if t == 7: return self.b()
        if t == 8: return self.s()
        if t == 9:
            et = self.u32(); n = self.u64()
            return [self.val(et) for _ in range(n)]
        if t == 10: return self.u64()
        if t == 11: return self.i64()
        if t == 12: return self.f64()
        raise ValueError(f"bad kv type {t}")


def read(path):
    f = open(path, "rb")
    r = R(f)
    assert f.read(4) == b"GGUF", "not gguf"
    ver = r.u32(); nt = r.u64(); nkv = r.u64()
    kv = collections.OrderedDict()
    for _ in range(nkv):
        k = r.s(); t = r.u32(); kv[k] = r.val(t)
    tensors = []
    for _ in range(nt):
        name = r.s(); nd = r.u32(); dims = [r.u64() for _ in range(nd)]
        t = r.u32(); off = r.u64()
        tensors.append((name, dims, t, off))
    align = kv.get("general.alignment", 32)
    data_start = (f.tell() + align - 1) // align * align
    return ver, kv, tensors, data_start


def nbytes(dims, t):
    name, bs, ts = GGML_TYPES[t]
    n = 1
    for d in dims: n *= d
    return n // bs * ts


if __name__ == "__main__":
    path = sys.argv[1]
    ver, kv, tensors, ds = read(path)
    if "--kv" in sys.argv:
        for k, v in kv.items():
            if isinstance(v, list) and len(v) > 16:
                v = f"[{len(v)} items] {v[:8]}..."
            print(f"{k} = {v}")
    if "--tensors" in sys.argv:
        for name, dims, t, off in tensors:
            print(f"{name:50s} {GGML_TYPES.get(t,(str(t),))[0]:8s} {dims} {nbytes(dims,t)/1e6:10.2f} MB")
    # summary by type and by role
    by_type = collections.Counter(); by_role = collections.Counter()
    for name, dims, t, off in tensors:
        nb = nbytes(dims, t)
        by_type[GGML_TYPES.get(t, (str(t),))[0]] += nb
        parts = name.split(".")
        role = ".".join(parts[2:-1]) if parts[0] == "blk" else ".".join(parts[:-1])
        tn = GGML_TYPES.get(t, (str(t),))[0]
        by_role[(role, tn)] += nb
    print(f"version {ver}, {len(tensors)} tensors, data at {ds}")
    for k, v in by_type.most_common():
        print(f"  {k:8s} {v/1e9:8.3f} GB")
    if "--summary" in sys.argv:
        for (role, tn), v in sorted(by_role.items(), key=lambda x: -x[1]):
            print(f"  {role:40s} {tn:8s} {v/1e9:8.3f} GB")
