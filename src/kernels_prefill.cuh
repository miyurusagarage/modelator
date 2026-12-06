// Batched (multi-token) kernels for chunked prompt processing. Activations are [T][...] token-major.
#pragma once
#include "kernels_decode.cuh"

constexpr int TMAX = 1024;  // tokens per prefill chunk

struct Q8B {  // [T][K] int8, [T][K/32] d and s
    int8_t* q;
    float* d;
    float* s;
};

// lane l ends with sum over the warp of v[l] (31 shuffles for 32 values)
DEVI float transpose_reduce32(float* v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const bool up = lane & off;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = up ? v[i] : v[i + off];
            const float keep = up ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
    return v[0];
}
// same within aligned groups of 8 lanes (8 values -> lane gl holds index gl)
DEVI float transpose_reduce8(float* v) {
    const int gl = threadIdx.x & 7;
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        const bool up = gl & off;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = up ? v[i] : v[i + off];
            const float keep = up ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
    return v[0];
}
DEVI float transpose_reduce16(float* v) {
    const int gl = threadIdx.x & 15;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        const bool up = gl & off;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = up ? v[i] : v[i + off];
            const float keep = up ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
    return v[0];
}

// quantize rows of a [T][K] float matrix: grid (K/32/8, T), block 256 (warp per 32-block)
__global__ void k_quant_rows(const float* x, int K, Q8B out) {
    const int t = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= K / 32) return;
    const float v = x[(size_t)t * K + b * 32 + lane];
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    out.q[(size_t)t * K + b * 32 + lane] = q;
    if (lane == 0) { out.d[(size_t)t * (K / 32) + b] = d; out.s[(size_t)t * (K / 32) + b] = s; }
}

// ---------------------------------------------------------------------------------------------- multi-token GEMM
// out(t, row, v). K >= 1024: warp = RW rows x TT tokens (RW*TT = 32 accumulators per lane), lanes split the items.
// grid (ceil(T/TT), ceil(rows/(8*RW))): consecutive blocks share rows (weights stay in L2).
template <int TT>
struct GemmB {
    static constexpr int RW = 32 / TT;
    static constexpr int ROWS = 8 * RW;
};
template <int K, int TT, int T0, int T1, int T2>
DEVI W32 seg_unpack(const Segs& segs, int row, int item) {
    int si = 0, r = row;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    const Seg& sg = segs.s[si];
    const uint8_t* w = sg.W + (size_t)r * sg.row_bytes;
    if (si == 0) return unpack_item<T0>(w, item);
    if (si == 1) return unpack_item<T1>(w, item);
    return unpack_item<T2>(w, item);
}
DEVI int seg_out(const Segs& segs, int row) {
    int si = 0, r = row;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    return segs.s[si].out_off + r;
}
template <int K, int TT, int T0, int T1, int T2, class Out>
__global__ void __launch_bounds__(256) k_gemm_q(Segs segs, int rows_total, int T, Q8B in, Out out) {
    using G = GemmB<TT>;
    constexpr int NB = K / 32, IPL = NB / 32;
    __shared__ __align__(16) int8_t xq[TT * K];
    __shared__ float xd[TT * NB], xs[TT * NB];
    const int t0 = blockIdx.x * TT;
    const int nt = min(TT, T - t0);
    for (int i = threadIdx.x; i < TT * K / 16; i += 256) {
        const int t = i / (K / 16);
        ((int4*)xq)[i] = t < nt ? ((const int4*)(in.q + (size_t)(t0 + t) * K))[i % (K / 16)] : make_int4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < TT * NB; i += 256) {
        const int t = i / NB;
        xd[i] = t < nt ? in.d[(size_t)(t0 + t) * NB + i % NB] : 0.f;
        xs[i] = t < nt ? in.s[(size_t)(t0 + t) * NB + i % NB] : 0.f;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * G::RW;
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = lane + 32 * i;
#pragma unroll
        for (int r = 0; r < G::RW; ++r) {
            const int row = r0 + r;
            if (row >= rows_total) continue;
            const W32 w = seg_unpack<K, TT, T0, T1, T2>(segs, row, it);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const int4* p4 = (const int4*)(xq + t * K + it * 32);
                const int4 a = p4[0], b = p4[1];
                const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                acc[r * TT + t] += dot_w32(w, xv, xd[t * NB + it], xs[t * NB + it]);
            }
        }
    }
    const float v = transpose_reduce32(acc);
    const int r = lane / TT, t = lane % TT;
    const int row = r0 + r;
    if (row < rows_total && t < nt) out(t0 + t, seg_out(segs, row), v);
}

// output functors (t, index, value)
struct OutStoreB {
    float* y;
    int ld;
    DEVI void operator()(int t, int r, float v) const { y[(size_t)t * ld + r] = v; }
};
struct OutCombineB {  // res[t][s][j] += v * 2 sigmoid(lo_f[t][256+s])
    float* res;
    const float* lo_f;  // [T][260]
    DEVI void operator()(int t, int j, float v) const {
#pragma unroll
        for (int s = 0; s < HC; ++s) res[(size_t)t * HCD + s * NE + j] += v * 2.f * sigmoidf_(lo_f[t * 260 + 256 + s]);
    }
};

// ---------------------------------------------------------------------------------------------- hc mixing
// rstd[t][s] of the hc streams: grid T, block 128
__global__ void k_rstd_b(const float* res, float eps, float* rstd) {
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* r = res + (size_t)t * HCD + warp * NE;  // warp w = stream w
    float a = 0.f;
    for (int k = lane; k < NE; k += 32) { const float v = r[k]; a += v * v; }
    a = warp_sum(a);
    if (lane == 0) rstd[t * 4 + warp] = rsqrtf(a / NE + eps);
}
// split-K hc down for T tokens: grid (T/8, ceil(rows/32), 8 slices), block 256: warp = 4 rows x 8 tokens.
// part: [8 slices][T][rows]
template <int TW>
__global__ void __launch_bounds__(256) k_hc_down_b(const uint8_t* W, int rows, int row_bytes, const float* res,
                                                   const float* gamma, const float* rstd, int T, float* part) {
    __shared__ __align__(16) int8_t xq[8 * 1024];
    __shared__ float xd[8 * 32], xs[8 * 32];
    const int t0 = blockIdx.x * 8, nt = min(8, T - t0);
    const int slice = blockIdx.z, s = slice >> 1, half = slice & 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // quantize 8 tokens x 32 blocks of this slice: warp w handles token w
    {
        const int t = warp;
        for (int b = 0; b < 32; ++b) {
            float v = 0.f;
            if (t < nt) {
                const int k = half * 1024 + b * 32 + lane;
                v = res[(size_t)(t0 + t) * HCD + s * NE + k] * rstd[(t0 + t) * 4 + s] * gamma[s * NE + k];
            }
            int8_t q; float d, sm;
            quant_block_warp(v, q, d, sm);
            xq[t * 1024 + b * 32 + lane] = q;
            if (lane == 0) { xd[t * 32 + b] = d; xs[t * 32 + b] = sm; }
        }
    }
    __syncthreads();
    float acc[32];
    const int item = slice * 32 + lane;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = blockIdx.y * 32 + warp * 4 + r;
        W32 w;
        if (row < rows) w = unpack_item<TW>(W + (size_t)row * row_bytes, item);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int4* p4 = (const int4*)(xq + t * 1024 + lane * 32);
            const int4 a = p4[0], b = p4[1];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            acc[r * 8 + t] = row < rows ? dot_w32(w, xv, xd[t * 32 + lane], xs[t * 32 + lane]) : 0.f;
        }
    }
    const float v = transpose_reduce32(acc);
    const int r = lane / 8, t = lane % 8;
    const int row = blockIdx.y * 32 + warp * 4 + r;
    if (row < rows && t < nt) part[((size_t)slice * T + t0 + t) * rows + row] = v;
}
// hc up + mix for T tokens: grid (T/8, 64 j-blocks), block 256: warp = 4 j's; lane group s (8 lanes) = stream s.
// writes mixed [T][2048], its Q8B, and lo_f [T][260] (block y == 0)
template <int TU>
__global__ void __launch_bounds__(256) k_hc_up_b(const uint8_t* W, int row_bytes, const float* part, int rows_lo,
                                                 const float* res, const float* gamma, const float* rstd, int T,
                                                 float* mixed, Q8B mq, float* lo_f) {
    __shared__ __align__(16) int8_t xq[8 * 256];
    __shared__ float xd[8 * 8], xs[8 * 8], mx[8][32];
    const int t0 = blockIdx.x * 8, nt = min(8, T - t0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {  // warp w: token w; 8 blocks of 32
        const int t = warp;
        for (int b = 0; b < 8; ++b) {
            const int k = b * 32 + lane;
            float v = 0.f;
            if (t < nt) {
#pragma unroll
                for (int p = 0; p < 8; ++p) v += part[((size_t)p * T + t0 + t) * rows_lo + k];
                v *= (1.f / HC);
                if (blockIdx.y == 0) lo_f[(t0 + t) * 260 + k] = v;
            }
            v = siluf_(v);
            int8_t q; float d, sm;
            quant_block_warp(v, q, d, sm);
            xq[t * 256 + k] = q;
            if (lane == 0) { xd[t * 8 + b] = d; xs[t * 8 + b] = sm; }
        }
        if (blockIdx.y == 0 && t < nt && lane < rows_lo - 256) {
            float u = 0.f;
            for (int p = 0; p < 8; ++p) u += part[((size_t)p * T + t0 + t) * rows_lo + 256 + lane];
            lo_f[(t0 + t) * 260 + 256 + lane] = u * (1.f / HC);
        }
    }
    __syncthreads();
    const int s = lane >> 3, it = lane & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int jl = warp * 4 + i, j = blockIdx.y * 32 + jl;
        const W32 w = unpack_item<TU>(W + (size_t)(j + NE * s) * row_bytes, it);
        float g[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int4* p4 = (const int4*)(xq + t * 256 + it * 32);
            const int4 a = p4[0], b = p4[1];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            g[t] = dot_w32(w, xv, xd[t * 8 + it], xs[t * 8 + it]);
        }
        const float gt = transpose_reduce8(g);  // lane (s, it) holds token it's gate for stream s
        float term = 0.f;
        if (it < nt) {
            const int t = t0 + it, k = s * NE + j;
            term = res[(size_t)t * HCD + k] * rstd[t * 4 + s] * gamma[k] * sigmoidf_(gt);
        }
        term += __shfl_xor_sync(0xffffffffu, term, 8);
        term += __shfl_xor_sync(0xffffffffu, term, 16);
        if (s == 0) mx[it][jl] = term * (1.f / HC);
    }
    __syncthreads();
    {  // warp w quantizes token w's 32 j's
        const int t = warp;
        if (t < nt) {
            const float v = mx[t][lane];
            mixed[(size_t)(t0 + t) * NE + blockIdx.y * 32 + lane] = v;
            int8_t q; float d, sm;
            quant_block_warp(v, q, d, sm);
            mq.q[(size_t)(t0 + t) * NE + blockIdx.y * 32 + lane] = q;
            if (lane == 0) { mq.d[(t0 + t) * 64 + blockIdx.y] = d; mq.s[(t0 + t) * 64 + blockIdx.y] = sm; }
        }
    }
}

// ---------------------------------------------------------------------------------------------- embedding
__global__ void k_embed_b(const float* e, int T, float* res) {
    const int t = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = e[(size_t)t * NE + j];
#pragma unroll
    for (int s = 0; s < HC; ++s) res[(size_t)t * HCD + s * NE + j] = v;
}

// ---------------------------------------------------------------------------------------------- GDN
// conv over the chunk: thread per channel (8192); qkvz [T][12352]; ring holds positions pos-3..pos-1
__global__ void k_gdn_conv_b(const float* qkvz, const float* conv_w, float* ring, int pos, int T, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const float* w = conv_w + c * 4;
    float h0 = pos - 3 >= 0 ? ring[((pos - 3) & 3) * 8192 + c] : 0.f;
    float h1 = pos - 2 >= 0 ? ring[((pos - 2) & 3) * 8192 + c] : 0.f;
    float h2 = pos - 1 >= 0 ? ring[((pos - 1) & 3) * 8192 + c] : 0.f;
    for (int t = 0; t < T; ++t) {
        const float x = qkvz[(size_t)t * 12352 + c];
        out[(size_t)t * 8192 + c] = siluf_(w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x);
        h0 = h1; h1 = h2; h2 = x;
    }
    // last three inputs into the ring (positions pos+T-3 .. pos+T-1)
    for (int i = 1; i <= 3; ++i) {
        const int p = pos + T - i;
        if (p < 0) continue;
        const int t = T - i;
        float x;
        if (t >= 0) x = qkvz[(size_t)t * 12352 + c];
        else x = i == 1 ? h2 : (i == 2 ? h1 : h0);  // unreachable for T >= 3; ring already holds them
        if (t >= 0) ring[(p & 3) * 8192 + c] = x;
    }
}
// per (token, k-head): l2 norms; per (token, v-head): gates. grid T, block 256 (8 warps)
__global__ void k_gdn_prep_b(const float* conv, const float* qkvz, const float* dt_bias, const float* ssm_a, float eps,
                             float* qn, float* kn, float* gb) {
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* c = conv + (size_t)t * 8192;
    for (int hh = warp; hh < 32; hh += 8) {  // 0..15 q heads, 16..31 k heads
        const int base = hh < 16 ? hh * 128 : 2048 + (hh - 16) * 128;
        float v[4], sq = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = c[base + lane + 32 * i]; sq += v[i] * v[i]; }
        sq = warp_sum(sq);
        const float r = rsqrtf(sq + eps) * (hh < 16 ? rsqrtf(128.f) : 1.f);
        float* dst = hh < 16 ? qn + (size_t)t * 2048 + hh * 128 : kn + (size_t)t * 2048 + (hh - 16) * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = v[i] * r;
    }
    if (threadIdx.x < 32) {
        const int h = threadIdx.x;
        const float* ba = qkvz + (size_t)t * 12352 + 12288;
        const float alpha = ba[32 + h] + dt_bias[h];
        const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
        gb[t * 64 + h] = __expf(sp * ssm_a[h]);
        gb[t * 64 + 32 + h] = sigmoidf_(ba[h]);
    }
}
// sequential delta rule over the chunk. grid (32, 4), block 128 (as k_gdn)
__global__ void __launch_bounds__(128) k_gdn_seq(const float* qn, const float* kn, const float* conv, const float* gb,
                                                 float* S, int T, float* o) {
    const int h = blockIdx.x, c = blockIdx.y, kh = h & 15;
    const int t_ = threadIdx.x, warp = t_ >> 5, lane = t_ & 31;
    __shared__ float qs[128], ks[128], vs[32], red[4][32], red2[4][32];
    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];
    for (int t = 0; t < T; ++t) {
        qs[t_] = qn[(size_t)t * 2048 + kh * 128 + t_];
        ks[t_] = kn[(size_t)t * 2048 + kh * 128 + t_];
        if (t_ < 32) vs[t_] = conv[(size_t)t * 8192 + 4096 + h * 128 + c * 32 + t_];
        __syncthreads();
        const float g = gb[t * 64 + h], beta = gb[t * 64 + 32 + h];
        float kvp = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kvp += sreg[r] * ks[warp * 32 + r];
        red[warp][lane] = kvp;
        __syncthreads();
        const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
        const float delta = (vs[lane] - kvj) * beta;
        float op = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            sreg[r] = g * sreg[r] + ks[warp * 32 + r] * delta;
            op += sreg[r] * qs[warp * 32 + r];
        }
        red2[warp][lane] = op;
        __syncthreads();
        if (warp == 0) o[(size_t)t * 4096 + h * 128 + col] = red2[0][lane] + red2[1][lane] + red2[2][lane] + red2[3][lane];
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
}
// norm * w * sigmoid(z), quantized: grid (T, 32 heads), block 128
__global__ void k_gdn_post_b(const float* o, const float* qkvz, const float* w, float eps, Q8B out) {
    __shared__ float red[4];
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, warp = i >> 5, lane = i & 31;
    const float v = o[(size_t)t * 4096 + h * 128 + i];
    float sq = warp_sum(v * v);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    const float y = v * rstd * w[i] * sigmoidf_(qkvz[(size_t)t * 12352 + 8192 + h * 128 + i]);
    int8_t q; float d, sm;
    quant_block_warp(y, q, d, sm);
    out.q[(size_t)t * 4096 + h * 128 + i] = q;
    if (lane == 0) { out.d[t * 128 + h * 4 + warp] = d; out.s[t * 128 + h * 4 + warp] = sm; }
}

// ---------------------------------------------------------------------------------------------- attention
// q/k norm + rope for T tokens at positions pos..pos+T-1; k, v into the cache. grid (T, 18), block 256
template <typename KT>
__global__ void k_qk_prep_b(const float* qkv, const float* qn_w, const float* kn_w, float* qout, KT* kc, KT* vc,
                            __half* ksc, __half* vsc, int pos, float eps, float rope_base, int n_rot) {
    const int tok = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const int p = pos + tok;
    const float* row = qkv + (size_t)tok * 9216;
    __shared__ float xs[256], red[8];
    float x;
    const float* w;
    if (b < 16) { x = row[b * 512 + t]; w = qn_w; }
    else { x = row[8192 + (b - 16) * 256 + t]; w = kn_w; }
    float sq = warp_sum(x * x);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    float tot = 0; for (int i = 0; i < 8; ++i) tot += red[i];
    x = x * rsqrtf(tot / 256.f + eps) * w[t];
    xs[t] = x;
    __syncthreads();
    const int half = n_rot / 2;
    float y = x;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float theta = (float)p * powf(rope_base, -2.f * (float)i / (float)n_rot);
        float sn, cs; sincosf(theta, &sn, &cs);
        if (t < half) y = xs[t] * cs - xs[t + half] * sn;
        else y = xs[t - half] * sn + xs[t] * cs;
    }
    if (b < 16) qout[((size_t)tok * 16 + b) * 256 + t] = y;
    else {
        const int kvh = b - 16;
        kv_put(kc, ksc, (size_t)p * 2 + kvh, t, y);
        kv_put(vc, vsc, (size_t)p * 2 + kvh, t, row[8704 + kvh * 256 + t]);
    }
}
// causal attention for T queries (positions pos+t) over the cache; grid (16 heads, ceil(T/8)), warp = one query.
// output gated by sigmoid(gate) -> att [T][4096] float
__global__ void __launch_bounds__(256) k_attn_prefill(const float* q, const __half* kc, const __half* vc, const float* qkv,
                                                      int pos, int T, float scale, float* att) {
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp;
    if (t >= T) return;
    const int kvh = h >> 3;
    const int n = pos + t + 1;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[((size_t)t * 16 + h) * 256 + lane * 8 + i] * scale;
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kk = 0; kk < n; ++kk) {
        uint4 ku = *(const uint4*)(kc + ((size_t)kk * 2 + kvh) * 256 + lane * 8);
        const __half* k8 = (const __half*)&ku;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * __half2float(k8[i]);
        s = warp_sum(s);
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), p = __expf(s - mn);
        l = l * corr + p;
        uint4 vu = *(const uint4*)(vc + ((size_t)kk * 2 + kvh) * 256 + lane * 8);
        const __half* v8 = (const __half*)&vu;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * corr + p * __half2float(v8[i]);
        m = mn;
    }
    const float* gate = qkv + (size_t)t * 9216 + h * 512 + 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) att[(size_t)t * 4096 + h * 256 + lane * 8 + i] = acc[i] / l * sigmoidf_(gate[i]);
}

// ---------------------------------------------------------------------------------------------- MoE
// router logits for T tokens (F32 weights, float x): grid (ceil(T/4), 65), block 128 (warp = row, 4 tokens)
__global__ void __launch_bounds__(128) k_router_b(const float* Wr, const float* Wsg, const float* x, int T, float* logits) {
    __shared__ __align__(16) float xs[4 * NE];
    const int t0 = blockIdx.x * 4, nt = min(4, T - t0);
    for (int i = threadIdx.x; i < 4 * NE / 4; i += 128) {
        const int t = i / (NE / 4);
        ((float4*)xs)[i] = t < nt ? ((const float4*)(x + (size_t)(t0 + t) * NE))[i % (NE / 4)] : make_float4(0, 0, 0, 0);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.y * 4 + warp;
    if (r > NEXP) return;
    const float* w = r < NEXP ? Wr + (size_t)r * NE : Wsg;
    float acc[4] = {0, 0, 0, 0};
#pragma unroll 4
    for (int k = lane * 4; k < NE; k += 128) {
        const float4 a = *(const float4*)(w + k);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float4 b = *(const float4*)(xs + t * NE + k);
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0 && t < nt) logits[(size_t)(t0 + t) * 260 + r] = v;
    }
}
// top-8 per token + counts: grid ceil(T/8), block 256 (warp = token)
__global__ void k_topk_b(const float* logits, int T, int* ids, float* wts, float* sg, int* counts) {
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T) return;
    const float* lg = logits + (size_t)t * 260;
    float v[8], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = lg[lane * 8 + i]; mx = fmaxf(mx, v[i]); }
    mx = warp_max(mx);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __expf(v[i] - mx); sum += v[i]; }
    sum = warp_sum(sum);
    float wsel = 0.f; int idsel = 0;
    for (int kk = 0; kk < NUSED; ++kk) {
        float bv = -1.f; int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == kk) { wsel = bv / sum; idsel = bi; }
#pragma unroll
        for (int i = 0; i < 8; ++i) if (lane * 8 + i == bi) v[i] = -2.f;
    }
    float tot = 0.f;
    for (int i = 0; i < NUSED; ++i) tot += __shfl_sync(0xffffffffu, wsel, i);
    tot = fmaxf(tot, 6.103515625e-5f);
    if (lane < NUSED) {
        ids[t * 8 + lane] = idsel; wts[t * 8 + lane] = wsel / tot;
        if (counts) atomicAdd(&counts[idsel], 1);
    }
    if (lane == 0) sg[t] = sigmoidf_(lg[NEXP]);
}
// exclusive scan of 256 counts (1 block of 256), zeroes fill
__global__ void k_scan256(const int* counts, int* offs, int* fill) {
    __shared__ int s[256];
    const int i = threadIdx.x;
    s[i] = counts[i];
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = i >= o ? s[i - o] : 0;
        __syncthreads();
        s[i] += v;
        __syncthreads();
    }
    offs[i] = s[i] - counts[i];
    fill[i] = 0;
}
// exclusive scan of 256 counts plus a work list of (expert << 16 | tile) for tiles of BN pairs; *nwork = items
__global__ void k_scan_work(const int* counts, int* offs, int* fill, int* work, int* nwork, int BN) {
    __shared__ int s[256], w[256];
    const int i = threadIdx.x;
    const int c = counts[i], nt = (c + BN - 1) / BN;
    s[i] = c; w[i] = nt;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = i >= o ? s[i - o] : 0, u = i >= o ? w[i - o] : 0;
        __syncthreads();
        s[i] += v; w[i] += u;
        __syncthreads();
    }
    offs[i] = s[i] - c;
    fill[i] = 0;
    const int w0 = w[i] - nt;
    for (int k = 0; k < nt; ++k) work[w0 + k] = (i << 16) | k;
    if (i == 255) *nwork = w[255];
}
// pair lists per expert: list[offs[e] + k] = t*8 + slot
__global__ void k_scatter_b(const int* ids, int T, const int* offs, int* fill, int* list) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= T * 8) return;
    const int e = ids[p];
    list[offs[e] + atomicAdd(&fill[e], 1)] = p;
}
// grouped expert gate/up: grid (ceil(T/16) pair tiles, 64 row-blocks of 8 rows, n_exp); warp = 1 row x 16 pairs (gate+up)
// writes hp[pair][512] (float)
template <int TR>
__global__ void __launch_bounds__(256) k_moe_gateup_b(const uint8_t* gate, const uint8_t* up, int rb, size_t estride,
                                                      const int* counts, const int* offs, const int* list, Q8B x,
                                                      float* hp, int tok_shift) {
    const int e = blockIdx.z;
    const int n = counts[e], p0 = blockIdx.x * 16;
    if (p0 >= n) return;
    const int np = min(16, n - p0);
    __shared__ __align__(16) int8_t xq[16 * NE];
    __shared__ float xd[16 * 64], xs[16 * 64];
    __shared__ int pr[16];
    if (threadIdx.x < 16) pr[threadIdx.x] = threadIdx.x < np ? list[offs[e] + p0 + threadIdx.x] : -1;
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * NE / 16; i += 256) {
        const int k = i / (NE / 16), pp = pr[k];
        ((int4*)xq)[i] = pp >= 0 ? ((const int4*)(x.q + (size_t)(pp >> tok_shift) * NE))[i % (NE / 16)] : make_int4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < 16 * 64; i += 256) {
        const int k = i / 64, pp = pr[k];
        xd[i] = pp >= 0 ? x.d[(size_t)(pp >> tok_shift) * 64 + i % 64] : 0.f;
        xs[i] = pp >= 0 ? x.s[(size_t)(pp >> tok_shift) * 64 + i % 64] : 0.f;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;
    const uint8_t* G = gate + e * estride + (size_t)row * rb;
    const uint8_t* U = up + e * estride + (size_t)row * rb;
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int it = lane + 32 * i;
        const W32 wg = unpack_item<TR>(G, it), wu = unpack_item<TR>(U, it);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int4* p4 = (const int4*)(xq + p * NE + it * 32);
            const int4 a = p4[0], b = p4[1];
            const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            acc[p] += dot_w32(wg, xv, xd[p * 64 + it], xs[p * 64 + it]);
            acc[16 + p] += dot_w32(wu, xv, xd[p * 64 + it], xs[p * 64 + it]);
        }
    }
    const float v = transpose_reduce32(acc);           // lane < 16: gate of pair lane; lane >= 16: up of pair lane-16
    const float u = __shfl_down_sync(0xffffffffu, v, 16);
    if (lane < np) hp[(size_t)pr[lane] * FFE + row] = siluf_(v) * u;
}
// grouped expert down: grid (ceil(T/16) pair tiles, 128 row-blocks of 16 rows, n_exp); warp = 2 rows (16-lane groups)
// x 16 pairs; yp[pair][2048] (unweighted)
template <int TR>
__global__ void __launch_bounds__(256) k_moe_down_b(const uint8_t* down, int rb, size_t estride, const int* counts,
                                                    const int* offs, const int* list, Q8B h, float* yp) {
    const int e = blockIdx.z;
    const int n = counts[e], p0 = blockIdx.x * 16;
    if (p0 >= n) return;
    const int np = min(16, n - p0);
    __shared__ __align__(16) int8_t xq[16 * FFE];
    __shared__ float xd[16 * 16], xs[16 * 16];
    __shared__ int pr[16];
    if (threadIdx.x < 16) pr[threadIdx.x] = threadIdx.x < np ? list[offs[e] + p0 + threadIdx.x] : -1;
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * FFE / 16; i += 256) {
        const int k = i / (FFE / 16), pp = pr[k];
        ((int4*)xq)[i] = pp >= 0 ? ((const int4*)(h.q + (size_t)pp * FFE))[i % (FFE / 16)] : make_int4(0, 0, 0, 0);
    }
    if (threadIdx.x < 256) {
        const int i = threadIdx.x, k = i / 16, pp = pr[k];
        xd[i] = pp >= 0 ? h.d[(size_t)pp * 16 + i % 16] : 0.f;
        xs[i] = pp >= 0 ? h.s[(size_t)pp * 16 + i % 16] : 0.f;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 4, it = lane & 15;
    const int row = blockIdx.y * 16 + warp * 2 + g;
    const W32 w = unpack_item<TR>(down + e * estride + (size_t)row * rb, it);
    float acc[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int4* p4 = (const int4*)(xq + p * FFE + it * 32);
        const int4 a = p4[0], b = p4[1];
        const int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        acc[p] = dot_w32(w, xv, xd[p * 16 + it], xs[p * 16 + it]);
    }
    const float v = transpose_reduce16(acc);  // lane gl of group g: pair gl
    if (it < np) yp[(size_t)pr[it] * NE + row] = v;
}
// weighted sum of the 8 routed outputs (+ shared output * gate, + ext), combined into res. grid (T, 8), block 256
__global__ void k_moe_combine_b(const float* yp, const float* wts, const float* sg, const float* ysh, const float* ext,
                                const float* lo_f, float* res, float* out_partial) {
    const int t = blockIdx.x, j = blockIdx.y * 256 + threadIdx.x;
    float acc = 0.f;
    if (yp) {
#pragma unroll
        for (int k = 0; k < NUSED; ++k) acc += wts[t * 8 + k] * yp[((size_t)t * 8 + k) * NE + j];
    }
    if (ysh) acc += sg[t] * ysh[(size_t)t * NE + j];
    if (ext) acc += ext[(size_t)t * NE + j];
    if (res) {
#pragma unroll
        for (int s = 0; s < HC; ++s) res[(size_t)t * HCD + s * NE + j] += acc * 2.f * sigmoidf_(lo_f[t * 260 + 256 + s]);
    } else {
        out_partial[(size_t)t * NE + j] = acc;
    }
}

// ---------------------------------------------------------------------------------------------- float GEMM (BF16 weights)
// y[t][r] = W[r,:] . x[t,:]; grid (ceil(T/4), ceil(rows/8)), block 256 (warp = row, 4 tokens)
__global__ void __launch_bounds__(256) k_gemm_bf16_b(const __nv_bfloat16* W, int rows, const float* x, int T, float* y) {
    __shared__ __align__(16) float xs[4 * NE];
    const int t0 = blockIdx.x * 4, nt = min(4, T - t0);
    for (int i = threadIdx.x; i < 4 * NE / 4; i += 256) {
        const int t = i / (NE / 4);
        ((float4*)xs)[i] = t < nt ? ((const float4*)(x + (size_t)(t0 + t) * NE))[i % (NE / 4)] : make_float4(0, 0, 0, 0);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.y * 8 + warp;
    if (r >= rows) return;
    const __nv_bfloat16* w = W + (size_t)r * NE;
    float acc[4] = {0, 0, 0, 0};
    for (int k = lane * 8; k < NE; k += 256) {
        uint4 u = *(const uint4*)(w + k);
        const __nv_bfloat16* wb = (const __nv_bfloat16*)&u;
        float wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = __bfloat162float(wb[i]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) s += wf[i] * xs[t * NE + k + i];
            acc[t] += s;
        }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0 && t < nt) y[(size_t)(t0 + t) * rows + r] = v;
    }
}

// ---------------------------------------------------------------------------------------------- PLE
// per token: gate[4] and mean square of value -> st[t][8]. grid T, block 256
__global__ void k_ple_stats_b(const float* key, const float* value, const float* res, const float* nk, const float* nq,
                              float eps, float* st) {
    __shared__ float red[8][16];
    const int t = blockIdx.x, i = threadIdx.x, warp = i >> 5, lane = i & 31;
    const float* ky = key + (size_t)t * HCD;
    const float* rs = res + (size_t)t * HCD;
    const float* vl = value + (size_t)t * NE;
    float kk[HC] = {0, 0, 0, 0}, qq[HC] = {0, 0, 0, 0}, kq[HC] = {0, 0, 0, 0}, vv = 0.f;
    for (int j = i; j < NE; j += 256) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float a0 = ky[s * NE + j], b0 = rs[s * NE + j];
            kk[s] += a0 * a0; qq[s] += b0 * b0; kq[s] += a0 * nk[s * NE + j] * b0 * nq[s * NE + j];
        }
        vv += vl[j] * vl[j];
    }
#pragma unroll
    for (int s = 0; s < HC; ++s) { kk[s] = warp_sum(kk[s]); qq[s] = warp_sum(qq[s]); kq[s] = warp_sum(kq[s]); }
    vv = warp_sum(vv);
    if (lane == 0) {
        for (int s = 0; s < HC; ++s) { red[warp][s] = kk[s]; red[warp][4 + s] = qq[s]; red[warp][8 + s] = kq[s]; }
        red[warp][12] = vv;
    }
    __syncthreads();
    if (i < HC) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < 8; ++w) { a += red[w][i]; b += red[w][4 + i]; c += red[w][8 + i]; }
        const float rk = rsqrtf(a / NE + eps), rq = rsqrtf(b / NE + eps);
        const float s_ = c * rk * rq / sqrtf((float)NE);
        const float sg = s_ > 0.f ? 1.f : (s_ < 0.f ? -1.f : 0.f);
        st[t * 8 + i] = sigmoidf_(sg * sqrtf(fmaxf(fabsf(s_), 1e-6f)));
    }
    if (i == 0) { float v = 0; for (int w = 0; w < 8; ++w) v += red[w][12]; st[t * 8 + 4] = v / NE; }
}
// thread per channel: normalized values for every token, the dilated conv, res update, ring update
__global__ void k_ple_apply_b(const float* value, const float* st, const float* ncv, const float* conv_w, float* ring,
                              float* nrm_scratch, float* res, int pos, int T, float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = c / NE, j = c % NE;
    for (int t = 0; t < T; ++t) {
        const float gate = st[t * 8 + s];
        const float gated = value[(size_t)t * NE + j] * gate;
        nrm_scratch[(size_t)t * HCD + c] = gated * rsqrtf(gate * gate * st[t * 8 + 4] + eps) * ncv[c];
    }
    for (int t = 0; t < T; ++t) {
        float acc = conv_w[c * 4 + 3] * nrm_scratch[(size_t)t * HCD + c];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int d = (3 - k) * 3, tt = t - d, p = pos + tt;
            if (p < 0) continue;
            acc += conv_w[c * 4 + k] * (tt >= 0 ? nrm_scratch[(size_t)tt * HCD + c] : ring[(p & 15) * HCD + c]);
        }
        const float gated = value[(size_t)t * NE + j] * st[t * 8 + s];
        res[(size_t)t * HCD + c] += gated + siluf_(acc);
    }
    for (int t = max(0, T - 16); t < T; ++t) ring[((pos + t) & 15) * HCD + c] = nrm_scratch[(size_t)t * HCD + c];
}

// counts per expert from ids (dev1 side)
__global__ void k_count_b(const int* ids, int n, int* counts) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n) atomicAdd(&counts[ids[p]], 1);
}
// identity list (shared expert as a one-expert group)
__global__ void k_iota(int* list, int* counts, int* offs, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) list[i] = i;
    if (i == 0) { counts[0] = n; offs[0] = 0; }
}

// ---------------------------------------------------------------------------------------------- QSA (prefill)
// per token: indexer query (when the token needs selection) and the raw key into the cache. grid (T, 5) x 128
__global__ void __launch_bounds__(128) k_idx_prep_b(const float* qraw, const float* kraw, const float* qn_w, int pos0,
                                                    float base, int n_rot, __half* raw_cache, float* qout) {
    __shared__ float xs[128], red[4];
    const int t = blockIdx.x, b = blockIdx.y, i = threadIdx.x;
    const int pos = pos0 + t;
    if (b < 4) {
        if ((pos + 1) / 4 <= QSA_TOPB) return;
        const float x = qraw[(size_t)t * 512 + b * 128 + i];
        const float r = rms128(x, red, i);
        qout[(size_t)t * 512 + b * 128 + i] = rope128(x * r * qn_w[i], xs, i, pos, base, n_rot);
        return;
    }
    raw_cache[(size_t)pos * 128 + i] = __float2half(kraw[(size_t)t * 128 + i]);
}
// pool the blocks that complete inside the chunk: grid n_blocks x 128, block index b = b_first + blockIdx.x
template <typename PT>
__global__ void __launch_bounds__(128) k_idx_pool_b(const __half* raw_cache, const float* kn_w, int b_first, float base,
                                                    int n_rot, PT* pool_cache) {
    __shared__ float xs[128], red[4];
    const int blk = b_first + blockIdx.x, i = threadIdx.x;
    float m = 0.f;
    for (int k = 0; k < 4; ++k) m += __half2float(raw_cache[(size_t)(blk * 4 + k) * 128 + i]);
    m *= 0.25f;
    const float r = rms128(m, red, i);
    pool_put(pool_cache, (size_t)blk * 128 + i, rope128(m * r * kn_w[i], xs, i, blk * 4, base, n_rot));
}
// scores[t][b] for the blocks visible to token t: grid (ceil(max_nv/128), T) x 128
template <typename PT>
__global__ void __launch_bounds__(128) k_qsa_score_b(const float* q, const PT* pool_cache, int pos0, int ld, float* scores) {
    __shared__ float qs[512];
    const int t = blockIdx.y, nv = (pos0 + t + 1) / 4;
    if (nv <= QSA_TOPB || blockIdx.x * 128 >= nv) return;
    for (int i = threadIdx.x; i < 512; i += 128) qs[i] = q[(size_t)t * 512 + i];
    __syncthreads();
    const int b = blockIdx.x * 128 + threadIdx.x;
    if (b >= nv) return;
    const PT* kp = pool_cache + (size_t)b * 128;
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d = 0.f;
#pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            const float4 k4 = pool_get4(kp, i);
            d += qs[h * 128 + 4 * i] * k4.x + qs[h * 128 + 4 * i + 1] * k4.y + qs[h * 128 + 4 * i + 2] * k4.z + qs[h * 128 + 4 * i + 3] * k4.w;
        }
        s += fmaxf(d, 0.f);
    }
    scores[(size_t)t * ld + b] = s * 0.08838834764831845f;
}
__global__ void __launch_bounds__(1024) k_qsa_topk_b(const float* scores, int pos0, int ld, int* sel, int* nsel) {
    const int t = blockIdx.x, pos = pos0 + t, nv = (pos + 1) / 4;
    if (nv <= QSA_TOPB) { if (threadIdx.x == 0) nsel[t] = 0; return; }
    qsa_select_block(scores + (size_t)t * ld, nv, pos, sel + (size_t)t * QSA_SEL, nsel + t);
}
// causal prefill attention with optional per-token selection lists (nsel[t] > 0)
template <typename KT>
__global__ void __launch_bounds__(256) k_attn_prefill_sel(const float* q, const KT* kc, const KT* vc, const __half* ksc,
                                                          const __half* vsc, const float* qkv, int pos, int T,
                                                          float scale, const int* sel, const int* nsel, float* att) {
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.y * 8 + warp;
    if (t >= T) return;
    const int kvh = h >> 3;
    const int ns = nsel ? nsel[t] : 0;
    const int n = ns > 0 ? ns : pos + t + 1;
    const int* sl = sel + (size_t)t * QSA_SEL;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[((size_t)t * 16 + h) * 256 + lane * 8 + i] * scale;
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int ii = 0; ii < n; ++ii) {
        const int kk = ns > 0 ? sl[ii] : ii;
        const size_t row = (size_t)kk * 2 + kvh;
        float kf[8];
        kv_get8(kc, ksc, row, lane, kf);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * kf[i];
        s = warp_sum(s);
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), p = __expf(s - mn);
        l = l * corr + p;
        float vf[8];
        kv_get8(vc, vsc, row, lane, vf);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * corr + p * vf[i];
        m = mn;
    }
    const float* gate = qkv + (size_t)t * 9216 + h * 512 + 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) att[(size_t)t * 4096 + h * 256 + lane * 8 + i] = acc[i] / l * sigmoidf_(gate[i]);
}

// ---------------------------------------------------------------------------------------------- int8 tensor-core GEMM
DEVI void mma16816(int (&c)[4], int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
template <int TW>
DEVI W32 unpack_seg(const uint8_t* row, int item) { return unpack_item<TW>(row, item); }

// out[token-or-pair][row] = W . x over quantized weights (types T0..T2 per segment, boundaries multiples of 64)
// GROUPED: tokens are the pairs list[offs[e] + i] of expert e = blockIdx.z; activation row = pair >> shift;
//          weights offset by e * estride; output yp[pair * ld + row].
// Not grouped: out(t, out_index, v).
// Block 128 threads = 2x2 warps, tile 64 rows x BN tokens, K in superblocks of 256.
template <int K, int BN, int T0, int T1, int T2, bool GROUPED, class Out>
__global__ void __launch_bounds__(128) k_mmq(Segs segs, int rows_total, int T, Q8B in, Out out, const int* counts,
                                             const int* offs, const int* list, int shift, size_t estride, float* yp, int ld,
                                             const int* work = nullptr, const int* nwork = nullptr) {
    constexpr int BM = 64, SW = 256 + 16, NT = BN / 16;
    constexpr bool TWO = (T0 == 14 || T1 == 14 || T2 == 14);  // Q6_K: a scale per 16
    __shared__ __align__(16) int8_t sw[BM * SW];
    __shared__ __align__(16) int8_t sx[BN * SW];
    __shared__ float swa[BM * 8], swa2[BM * 8], swb[BM * 8], sxd[BN * 8], sxs[BN * 8];
    __shared__ int srow[BN];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    int nt, e = 0;
    int t0 = blockIdx.x * BN;
    const int r0 = blockIdx.y * BM;
    if (GROUPED) {
        e = blockIdx.z;
        if (work) {
            if ((int)blockIdx.x >= *nwork) return;
            const int item = work[blockIdx.x];
            e = item >> 16;
            t0 = (item & 0xFFFF) * BN;
        }
        const int n = counts[e];
        if (t0 >= n) return;
        nt = min(BN, n - t0);
        if (tid < BN) srow[tid] = tid < nt ? list[offs[e] + t0 + tid] : -1;
    } else {
        nt = min(BN, T - t0);
        if (tid < BN) srow[tid] = tid < nt ? t0 + tid : -1;
    }
    int si = 0, rb = r0;
    while (si < segs.n - 1 && rb >= segs.s[si].rows) { rb -= segs.s[si].rows; ++si; }
    const Seg sg = segs.s[si];
    const uint8_t* Wb = sg.W + (GROUPED ? e * estride : 0);
    const int rows_here = min(BM, sg.rows - rb);
    float acc[2][NT][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[m][n][q] = 0.f;
    __syncthreads();
    for (int sb = 0; sb < K / 256; ++sb) {
        for (int i = tid; i < BM * 8; i += 128) {
            const int r = i >> 3, it = i & 7;
            W32 w;
            if (r < rows_here) {
                const uint8_t* wr = Wb + (size_t)(rb + r) * sg.row_bytes;
                if (si == 0) w = unpack_seg<T0>(wr, sb * 8 + it);
                else if (si == 1) w = unpack_seg<T1>(wr, sb * 8 + it);
                else w = unpack_seg<T2>(wr, sb * 8 + it);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) w.q[k] = 0;
                w.a = w.a2 = w.b = 0.f;
            }
            *(int4*)(sw + r * SW + it * 32) = make_int4(w.q[0], w.q[1], w.q[2], w.q[3]);
            *(int4*)(sw + r * SW + it * 32 + 16) = make_int4(w.q[4], w.q[5], w.q[6], w.q[7]);
            swa[i] = w.a; swa2[i] = w.a2; swb[i] = w.b;
        }
        for (int i = tid; i < BN * 16; i += 128) {
            const int t = i >> 4, c = i & 15, pr = srow[t];
            int4 v = make_int4(0, 0, 0, 0);
            if (pr >= 0) v = ((const int4*)(in.q + (size_t)(GROUPED ? (pr >> shift) : pr) * K + sb * 256))[c];
            *(int4*)(sx + t * SW + c * 16) = v;
        }
        for (int i = tid; i < BN * 8; i += 128) {
            const int t = i >> 3, it = i & 7, pr = srow[t];
            const size_t a = (size_t)(GROUPED ? (pr >> shift) : pr) * (K / 32) + sb * 8 + it;
            sxd[i] = pr >= 0 ? in.d[a] : 0.f;
            sxs[i] = pr >= 0 ? in.s[a] : 0.f;
        }
        __syncthreads();
#pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            int ci[2][NT][4];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int n = 0; n < NT; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) ci[m][n][q] = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int k0 = it * 32 + h * 16 + tig * 4;
                int a[2][2], b[NT];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    a[m][0] = *(const int*)(sw + (wm * 32 + m * 16 + g) * SW + k0);
                    a[m][1] = *(const int*)(sw + (wm * 32 + m * 16 + g + 8) * SW + k0);
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) b[n] = *(const int*)(sx + (wn * (BN / 2) + n * 8 + g) * SW + k0);
                if constexpr (TWO) {
#pragma unroll
                    for (int m = 0; m < 2; ++m)
#pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            int c[4] = {0, 0, 0, 0};
                            mma16816(c, a[m][0], a[m][1], b[n]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int row = wm * 32 + m * 16 + g + (q >= 2 ? 8 : 0);
                                const int tok = wn * (BN / 2) + n * 8 + 2 * tig + (q & 1);
                                const float ws = h ? swa2[row * 8 + it] : swa[row * 8 + it];
                                acc[m][n][q] += (float)c[q] * ws * sxd[tok * 8 + it];
                            }
                        }
                } else {
#pragma unroll
                    for (int m = 0; m < 2; ++m)
#pragma unroll
                        for (int n = 0; n < NT; ++n) mma16816(ci[m][n], a[m][0], a[m][1], b[n]);
                }
            }
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = wm * 32 + m * 16 + g + (q >= 2 ? 8 : 0);
                    const float wa = swa[row * 8 + it], wbv = swb[row * 8 + it];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int tok = wn * (BN / 2) + n * 8 + 2 * tig + (q & 1);
                        if constexpr (!TWO) acc[m][n][q] += (float)ci[m][n][q] * wa * sxd[tok * 8 + it];
                        acc[m][n][q] -= wbv * sxs[tok * 8 + it];
                    }
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int row = wm * 32 + m * 16 + g + (q >= 2 ? 8 : 0);
                const int tok = wn * (BN / 2) + n * 8 + 2 * tig + (q & 1);
                if (row >= rows_here || tok >= nt) continue;
                if (GROUPED) yp[(size_t)srow[tok] * ld + sg.out_off + rb + row] = acc[m][n][q];
                else out(srow[tok], sg.out_off + rb + row, acc[m][n][q]);
            }
}
struct OutNone {
    DEVI void operator()(int, int, float) const {}
};
// silu(gate) * up from a [P][1024] gate|up buffer, quantized: grid (16 blocks of 32, P), warp per block of 32
__global__ void k_moe_act(const float* gu, Q8B h) {
    const int p = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= 16) return;
    const float g = gu[(size_t)p * 1024 + b * 32 + lane], u = gu[(size_t)p * 1024 + 512 + b * 32 + lane];
    const float v = siluf_(g) * u;
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    h.q[(size_t)p * 512 + b * 32 + lane] = q;
    if (lane == 0) { h.d[p * 16 + b] = d; h.s[p * 16 + b] = s; }
}

// ---------------------------------------------------------------------------------------------- hc mixing on tensor cores
// xn = res * rstd * gamma, quantized: [T][8192]. grid (8192/32/8, T), block 256 (warp per 32-block)
__global__ void k_hc_xn_b(const float* res, const float* gamma, const float* rstd, Q8B out) {
    const int t = blockIdx.y, b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int k = b * 32 + lane, s = k / NE;
    const float v = res[(size_t)t * HCD + k] * rstd[t * 4 + s] * gamma[k];
    int8_t q; float d, sm;
    quant_block_warp(v, q, d, sm);
    out.q[(size_t)t * HCD + k] = q;
    if (lane == 0) { out.d[(size_t)t * 256 + b] = d; out.s[(size_t)t * 256 + b] = sm; }
}
// lo [T][260] (scaled by 1/HC) -> lo_f, and silu(lo[0..255]) quantized [T][256]. grid T, block 256
__global__ void k_hc_lo_b(const float* lo_raw, int rows_lo, float* lo_f, Q8B out) {
    const int t = blockIdx.x, i = threadIdx.x, lane = i & 31, b = i >> 5;
    const float v = lo_raw[(size_t)t * rows_lo + i] * (1.f / HC);
    lo_f[t * 260 + i] = v;
    if (i < rows_lo - 256) lo_f[t * 260 + 256 + i] = lo_raw[(size_t)t * rows_lo + 256 + i] * (1.f / HC);
    int8_t q; float d, sm;
    quant_block_warp(siluf_(v), q, d, sm);
    out.q[(size_t)t * 256 + i] = q;
    if (lane == 0) { out.d[t * 8 + b] = d; out.s[t * 8 + b] = sm; }
}
// mixed[t][j] = mean_s xn_s[j] * sigmoid(gate[t][s*2048+j]), plus its Q8B. grid (2048/256, T), block 256
__global__ void k_hc_mix_b(const float* gate, const float* res, const float* gamma, const float* rstd, float* mixed, Q8B mq) {
    const int t = blockIdx.y, j = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31;
    float v = 0.f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int k = s * NE + j;
        v += res[(size_t)t * HCD + k] * rstd[t * 4 + s] * gamma[k] * sigmoidf_(gate[(size_t)t * HCD + k]);
    }
    v *= (1.f / HC);
    mixed[(size_t)t * NE + j] = v;
    int8_t q; float d, sm;
    quant_block_warp(v, q, d, sm);
    mq.q[(size_t)t * NE + j] = q;
    if (lane == 0) { mq.d[t * 64 + (j >> 5)] = d; mq.s[t * 64 + (j >> 5)] = sm; }
}

// ---------------------------------------------------------------------------------------------- attention v2 (prefill)
// grid (T, 2 kv heads), block 256 = 8 warps = the 8 query heads of one kv head for one query token.
// Keys in tiles of 32: lane = key for q.k (q in smem), then lanes = dims for p.v (p broadcast by shuffle).
template <typename KT>
__global__ void __launch_bounds__(256) k_attn_prefill2(const float* q, const KT* kc, const KT* vc, const __half* ksc,
                                                       const __half* vsc, const float* qkv, int pos, float scale,
                                                       const int* sel, const int* nsel, float* att) {
    const int t = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + warp;
    __shared__ __align__(16) float qs[8][256];
    for (int i = lane; i < 256; i += 32) qs[warp][i] = q[((size_t)t * 16 + h) * 256 + i] * scale;
    __syncwarp();
    const int ns = nsel ? nsel[t] : 0;
    const int n = ns > 0 ? ns : pos + t + 1;
    const int* sl = sel + (size_t)t * QSA_SEL;
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < n; k0 += 32) {
        const int ii = k0 + lane;
        float s = -INFINITY;
        int kk = 0;
        if (ii < n) {
            kk = ns > 0 ? sl[ii] : ii;
            float d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if constexpr (std::is_same<KT, int8_t>::value) {
                const size_t row = (size_t)kk * 2 + kvh;
                const uint2* kp = (const uint2*)(kc + row * 256);
#pragma unroll
                for (int bl = 0; bl < 8; ++bl) {  // 32-value scale blocks
                    const float sc = __half2float(ksc[row * 8 + bl]);
#pragma unroll
                    for (int c4 = 0; c4 < 4; ++c4) {
                        const int c = bl * 4 + c4;
                        const uint2 u = kp[c];
                        const int8_t* k8 = (const int8_t*)&u;
                        const float4 qa = *(const float4*)&qs[warp][c * 8], qb = *(const float4*)&qs[warp][c * 8 + 4];
                        d[0] += qa.x * ((float)k8[0] * sc); d[1] += qa.y * ((float)k8[1] * sc);
                        d[2] += qa.z * ((float)k8[2] * sc); d[3] += qa.w * ((float)k8[3] * sc);
                        d[4] += qb.x * ((float)k8[4] * sc); d[5] += qb.y * ((float)k8[5] * sc);
                        d[6] += qb.z * ((float)k8[6] * sc); d[7] += qb.w * ((float)k8[7] * sc);
                    }
                }
            } else {
                const uint4* kp = (const uint4*)(kc + ((size_t)kk * 2 + kvh) * 256);
#pragma unroll 8
                for (int c = 0; c < 32; ++c) {
                    const uint4 u = kp[c];
                    const __half2* h2 = (const __half2*)&u;
                    const float4 qa = *(const float4*)&qs[warp][c * 8], qb = *(const float4*)&qs[warp][c * 8 + 4];
                    const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]), f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
                    d[0] += qa.x * f0.x; d[1] += qa.y * f0.y; d[2] += qa.z * f1.x; d[3] += qa.w * f1.y;
                    d[4] += qb.x * f2.x; d[5] += qb.y * f2.y; d[6] += qb.z * f3.x; d[7] += qb.w * f3.y;
                }
            }
            s = ((d[0] + d[1]) + (d[2] + d[3])) + ((d[4] + d[5]) + (d[6] + d[7]));
        }
        const float tmax = warp_max(s);
        const float mn = fmaxf(m, tmax);
        const float corr = __expf(m - mn);
        const float p = ii < n ? __expf(s - mn) : 0.f;
        l = l * corr + warp_sum(p);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= corr;
        const int cnt = min(32, n - k0);
        for (int j = 0; j < cnt; ++j) {
            const float pj = __shfl_sync(0xffffffffu, p, j);
            const int kj = __shfl_sync(0xffffffffu, kk, j);
            if constexpr (std::is_same<KT, int8_t>::value) {
                float vf[8];
                kv_get8(vc, vsc, (size_t)kj * 2 + kvh, lane, vf);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += pj * vf[i];
            } else {
                const uint4 vu = *(const uint4*)(vc + ((size_t)kj * 2 + kvh) * 256 + lane * 8);
                const __half2* v2 = (const __half2*)&vu;
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const float2 f = __half22float2(v2[z]);
                    acc[2 * z] += pj * f.x;
                    acc[2 * z + 1] += pj * f.y;
                }
            }
        }
        m = mn;
    }
    const float* gate = qkv + (size_t)t * 9216 + h * 512 + 256 + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) att[(size_t)t * 4096 + h * 256 + lane * 8 + i] = acc[i] / l * sigmoidf_(gate[i]);
}
// float -> half conversion of a buffer
__global__ void k_f2h(const float* x, __half* y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void k_h2f(const __half* x, float* y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(x[i]);
}
