// Quantized weight formats (GGUF block layouts) and their dot products with int8-quantized activations.
//
// An activation vector is quantized in blocks of 32 (one "item"): int8 q[32], scale d, and s = sum of the
// original floats of the block. A weight row is processed item by item: each item is the 32 weights that
// meet one activation block. dot_item<T>(row, item, xq, d, s) returns the float dot product of the item.
//
// The block layouts and value tables are those of the GGUF formats defined by ggml. ld_b2/ld_b4, scale_min_k4 and
// nib_table16 follow ggml's get_int_b2/get_int_b4, get_scale_min_k4 and get_int_from_table_16 (ggml-cuda/vecdotq.cuh,
// ggml-quants.c), MIT License, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

#define DEVI __device__ __forceinline__

DEVI float h2f(const uint8_t* p) {
    uint16_t v = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(v));
}
// 4 bytes from a 2-byte aligned address
DEVI int ld_b2(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*)p;
    return (int)((uint32_t)q[0] | ((uint32_t)q[1] << 16));
}
DEVI int ld_b4(const uint8_t* p) { return *(const int*)p; }

DEVI int dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

// ---------------------------------------------------------------- per-type item dot products
// xq: 8 ints (32 int8 activations), xd: activation scale, xs: sum of the original activations.

// Q8_0: 34-byte block {half d; int8 q[32]}, item = block
DEVI float dot_q8_0(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    const uint8_t* b = row + item * 34;
    const float d = h2f(b);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s = dp4a(ld_b2(b + 2 + 4 * i), xq[i], s);
    return __fmul_rn(d * xd, (float)s);
}
// The dot functions round explicitly (__fmul_rn / __fmaf_rn are never fused or contracted further), so every kernel that
// calls them, and the multi-token WI<T> copies in kernels_verify.cuh, get bit-identical results whatever the compiler fuses.

// Q8R: Q8_0 repacked at load into 272-byte superblocks {half d[8]; int8 qs[256]} (16-byte aligned quants)
constexpr int T_Q8R_ID = 108;
DEVI float dot_q8r(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    const uint8_t* b = row + (item >> 3) * 272;
    const int sub = item & 7;
    const float d = __half2float(*(const __half*)(b + 2 * sub));
    const int4* q4 = (const int4*)(b + 16 + 32 * sub);
    const int4 a = q4[0], c = q4[1];
    int s = 0;
    s = dp4a(a.x, xq[0], s); s = dp4a(a.y, xq[1], s); s = dp4a(a.z, xq[2], s); s = dp4a(a.w, xq[3], s);
    s = dp4a(c.x, xq[4], s); s = dp4a(c.y, xq[5], s); s = dp4a(c.z, xq[6], s); s = dp4a(c.w, xq[7], s);
    return __fmul_rn(d * xd, (float)s);
}

// K-quant 6-bit scale/min unpack (scales[12]) for sub-block j (0..7)
DEVI void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Q4_K: 144-byte superblock {half d; half dmin; u8 scales[12]; u8 qs[128]}; item j (0..7) of superblock
DEVI float dot_q4_k(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    const uint8_t* b = row + (item >> 3) * 144;
    const int j = item & 7;
    const float d = h2f(b), dmin = h2f(b + 2);
    int sc, m; scale_min_k4(j, b + 4, sc, m);
    const int4* qs4 = (const int4*)(b + 16 + 32 * (j >> 1));
    const int4 qa = qs4[0], qb = qs4[1];
    const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const int sh = 4 * (j & 1);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s = dp4a((qv[i] >> sh) & 0x0F0F0F0F, xq[i], s);
    return __fmaf_rn(d * (float)sc * xd, (float)s, -(dmin * (float)m * xs));
}

// Q5_K: 176-byte superblock {half d; half dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]}
DEVI float dot_q5_k(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    const uint8_t* b = row + (item >> 3) * 176;
    const int j = item & 7;
    const float d = h2f(b), dmin = h2f(b + 2);
    int sc, m; scale_min_k4(j, b + 4, sc, m);
    const int4* qh4 = (const int4*)(b + 16);
    const int4* qs4 = (const int4*)(b + 48 + 32 * (j >> 1));
    const int4 ha = qh4[0], hb = qh4[1], qa = qs4[0], qb = qs4[1];
    const int hv[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    const int sh = 4 * (j & 1);
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lo = (qv[i] >> sh) & 0x0F0F0F0F;
        int hi = ((hv[i] >> j) & 0x01010101) << 4;
        s = dp4a(lo | hi, xq[i], s);
    }
    return __fmaf_rn(d * (float)sc * xd, (float)s, -(dmin * (float)m * xs));
}

// Q6_K: 210-byte superblock {u8 ql[128]; u8 qh[64]; i8 scales[16]; half d}; item i (0..7):
// half n = i/4 (128 weights), group mm = i%4: weights n*128 + 32*mm + l, l = 0..31
DEVI float dot_q6_k(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    const uint8_t* b = row + (item >> 3) * 210;
    const int it = item & 7;
    const int n = it >> 2, mm = it & 3;
    const uint8_t* ql = b + n * 64 + ((mm & 1) ? 32 : 0);
    const uint8_t* qh = b + 128 + n * 32;
    const int8_t* scs = (const int8_t*)(b + 192) + n * 8 + 2 * mm;
    const float d = h2f(b + 208);
    const int shl = (mm >= 2) ? 4 : 0;
    const int shh = 2 * mm;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lo = (ld_b2(ql + 4 * i) >> shl) & 0x0F0F0F0F;
        int hi = ((ld_b2(qh + 4 * i) >> shh) & 0x03030303) << 4;
        int q = __vsubss4(lo | hi, 0x20202020);
        if (i < 4) s0 = dp4a(q, xq[i], s0); else s1 = dp4a(q, xq[i], s1);
    }
    return __fmul_rn(d * xd, __fmaf_rn((float)scs[0], (float)s0, __fmul_rn((float)scs[1], (float)s1)));
}

// IQ4_XS: 136-byte superblock {half d; u16 scales_h; u8 scales_l[4]; u8 qs[128]}; item ib (0..7)
__device__ __constant__ int8_t kvalues_iq4nl_c[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// 4 bytes of nibbles -> int8 table values of the low nibbles (x) and high nibbles (y)
DEVI int2 nib_table16(int q4, const uint32_t* t32) {
    uint32_t tmp[2];
    const uint32_t sel_hi = 0x32103210 | (((uint32_t)q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t lo = __byte_perm(t32[0], t32[1], (uint32_t)q4 >> shift);
        const uint32_t hi = __byte_perm(t32[2], t32[3], (uint32_t)q4 >> shift);
        tmp[i] = __byte_perm(lo, hi, sel_hi >> shift);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
}

DEVI float dot_iq4_xs(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    const uint8_t* b = row + (item >> 3) * 136;
    const int ib = item & 7;
    const float d = h2f(b);
    const uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    const uint8_t* qs = b + 8 + 16 * ib;
    const uint32_t* t32 = (const uint32_t*)kvalues_iq4nl_c;
    int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int2 v = nib_table16(ld_b4(qs + 4 * i), t32);
        s = dp4a(v.x, xq[i], s);       // weights 4i..4i+3 (low nibbles)
        s = dp4a(v.y, xq[i + 4], s);   // weights 16+4i.. (high nibbles)
    }
    return __fmul_rn(d * (float)(ls - 32) * xd, (float)s);
}

// item size in weights is always 32; items per superblock row unit:
template <int T> struct QInfo;
template <> struct QInfo<8>  { static constexpr int bytes_per_32 = 34; };    // Q8_0
template <> struct QInfo<12> { static constexpr int bytes_per_32 = 18; };    // Q4_K (144/8)
template <> struct QInfo<13> { static constexpr int bytes_per_32 = 22; };    // Q5_K
template <> struct QInfo<14> { static constexpr int bytes_per_32 = 0; };     // Q6_K (210/8, not integral)
template <> struct QInfo<23> { static constexpr int bytes_per_32 = 17; };    // IQ4_XS

template <int T>
DEVI float dot_item(const uint8_t* row, int item, const int* xq, float xd, float xs) {
    if constexpr (T == 8) return dot_q8_0(row, item, xq, xd, xs);
    else if constexpr (T == 12) return dot_q4_k(row, item, xq, xd, xs);
    else if constexpr (T == 13) return dot_q5_k(row, item, xq, xd, xs);
    else if constexpr (T == 14) return dot_q6_k(row, item, xq, xd, xs);
    else if constexpr (T == 23) return dot_iq4_xs(row, item, xq, xd, xs);
    else if constexpr (T == T_Q8R_ID) return dot_q8r(row, item, xq, xd, xs);
    else return 0.f;
}

DEVI float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
DEVI float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
template <int W>
DEVI float group_sum(float v) {  // sum within aligned groups of W lanes
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Quantize one 32-value block held one value per lane: returns this lane's int8 in q, and d, s for the block.
DEVI void quant_block_warp(float x, int8_t& q, float& d, float& s) {
    float amax = warp_max(fabsf(x));
    s = warp_sum(x);
    d = amax / 127.f;
    q = (int8_t)(amax == 0.f ? 0 : __float2int_rn(x / d));
}

// ---------------------------------------------------------------- unpacked 32-weight items (multi-token GEMMs)
// result for one activation block = xd * (a * s_lo + a2 * s_hi) - b * xs, with s_lo/s_hi the int dot products over
// the first/last 16 values (q[0..3] / q[4..7]).
struct W32 {
    int q[8];
    float a, a2, b;
};
DEVI float dot_w32(const W32& w, const int* xq, float xd, float xs) {
    int lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { lo = dp4a(w.q[i], xq[i], lo); hi = dp4a(w.q[4 + i], xq[4 + i], hi); }
    return xd * (w.a * (float)lo + w.a2 * (float)hi) - w.b * xs;
}
template <int T>
DEVI W32 unpack_item(const uint8_t* row, int item) {
    W32 w;
    if constexpr (T == T_Q8R_ID) {
        const uint8_t* b = row + (item >> 3) * 272;
        const int sub = item & 7;
        const float d = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        const int4 x = q4[0], y = q4[1];
        w.q[0] = x.x; w.q[1] = x.y; w.q[2] = x.z; w.q[3] = x.w; w.q[4] = y.x; w.q[5] = y.y; w.q[6] = y.z; w.q[7] = y.w;
        w.a = w.a2 = d; w.b = 0.f;
    } else if constexpr (T == 12) {  // Q4_K
        const uint8_t* b = row + (item >> 3) * 144;
        const int j = item & 7;
        int sc, m; scale_min_k4(j, b + 4, sc, m);
        const int4* qs4 = (const int4*)(b + 16 + 32 * (j >> 1));
        const int4 x = qs4[0], y = qs4[1];
        const int sh = 4 * (j & 1);
        const int v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) w.q[i] = (v[i] >> sh) & 0x0F0F0F0F;
        w.a = w.a2 = h2f(b) * (float)sc; w.b = h2f(b + 2) * (float)m;
    } else if constexpr (T == 13) {  // Q5_K
        const uint8_t* b = row + (item >> 3) * 176;
        const int j = item & 7;
        int sc, m; scale_min_k4(j, b + 4, sc, m);
        const int4* qh4 = (const int4*)(b + 16);
        const int4* qs4 = (const int4*)(b + 48 + 32 * (j >> 1));
        const int4 ha = qh4[0], hb = qh4[1], qa = qs4[0], qb = qs4[1];
        const int hv[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int sh = 4 * (j & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) w.q[i] = ((qv[i] >> sh) & 0x0F0F0F0F) | (((hv[i] >> j) & 0x01010101) << 4);
        w.a = w.a2 = h2f(b) * (float)sc; w.b = h2f(b + 2) * (float)m;
    } else if constexpr (T == 14) {  // Q6_K
        const uint8_t* b = row + (item >> 3) * 210;
        const int it = item & 7;
        const int n = it >> 2, mm = it & 3;
        const uint8_t* ql = b + n * 64 + ((mm & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + n * 32;
        const int8_t* scs = (const int8_t*)(b + 192) + n * 8 + 2 * mm;
        const float d = h2f(b + 208);
        const int shl = (mm >= 2) ? 4 : 0, shh = 2 * mm;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lo = (ld_b2(ql + 4 * i) >> shl) & 0x0F0F0F0F;
            int hi = ((ld_b2(qh + 4 * i) >> shh) & 0x03030303) << 4;
            w.q[i] = __vsubss4(lo | hi, 0x20202020);
        }
        w.a = d * (float)scs[0]; w.a2 = d * (float)scs[1]; w.b = 0.f;
    } else if constexpr (T == 23) {  // IQ4_XS
        const uint8_t* b = row + (item >> 3) * 136;
        const int ib = item & 7;
        const uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
        const uint32_t* t32 = (const uint32_t*)kvalues_iq4nl_c;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int2 v = nib_table16(ld_b4(qs + 4 * i), t32);
            w.q[i] = v.x; w.q[4 + i] = v.y;
        }
        w.a = w.a2 = h2f(b) * (float)(ls - 32); w.b = 0.f;
    }
    return w;
}
