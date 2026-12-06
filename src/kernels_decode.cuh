// Decode-step kernels for Qwen4 (qwen4exp). One token per step unless stated.
#pragma once
#include "quant.cuh"
#include <type_traits>

constexpr int NE = 2048;     // n_embd
constexpr int HC = 4;        // hyper-connection streams
constexpr int HCD = NE * HC; // 8192
constexpr int NEXP = 256, NUSED = 8;
constexpr int FFE = 512;     // expert ffn size (routed and shared)

DEVI float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
DEVI float siluf_(float x) { return x / (1.f + __expf(-x)); }

// ============================================================================ generic quantized GEMV
struct Seg {
    const uint8_t* W = nullptr;
    int rows = 0;
    int row_bytes = 0;
    int out_off = 0;
};
struct Segs {
    Seg s[3];
    int n = 1;
};

// ---- input functors: prep() once per block (all threads), x(k) element k
struct InVec {
    const float* v;
    DEVI void prep(float*) const {}
    DEVI float x(int k, const float*) const { return v[k]; }
};
struct InHcNorm {  // x = res[k] * rstd(stream) * gamma[k]
    const float* res;
    const float* gamma;
    float eps;
    float* rstd_out;  // block 0 writes the 4 rstd values (may be null)
    DEVI void prep(float* sh) const {
        __shared__ float part[8][HC];
        const int tid = threadIdx.x;
        float acc[HC] = {0, 0, 0, 0};
        for (int k = tid; k < NE; k += 256) {
#pragma unroll
            for (int s = 0; s < HC; ++s) { float v = res[s * NE + k]; acc[s] += v * v; }
        }
#pragma unroll
        for (int s = 0; s < HC; ++s) acc[s] = warp_sum(acc[s]);
        if ((tid & 31) == 0) for (int s = 0; s < HC; ++s) part[tid >> 5][s] = acc[s];
        __syncthreads();
        if (tid < HC) {
            float t = 0; for (int w = 0; w < 8; ++w) t += part[w][tid];
            float r = rsqrtf(t / NE + eps);
            sh[tid] = r;
            if (rstd_out && blockIdx.x == 0) rstd_out[tid] = r;
        }
    }
    DEVI float x(int k, const float* sh) const { return res[k] * sh[k / NE] * gamma[k]; }
};
struct InSilu {
    const float* v;
    DEVI void prep(float*) const {}
    DEVI float x(int k, const float*) const { return siluf_(v[k]); }
};
struct InAttnGate {  // a[k] * sigmoid(gate), gate from the q|gate projection
    const float* a;
    const float* qg;
    DEVI void prep(float*) const {}
    DEVI float x(int k, const float*) const { return a[k] * sigmoidf_(qg[(k >> 8) * 512 + 256 + (k & 255)]); }
};
struct InGdnNorm {  // per-head RMS norm * w * sigmoid(z)
    const float* o;
    const float* z;
    const float* w;
    float eps;
    DEVI void prep(float* sh) const {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int h = warp; h < 32; h += 8) {
            float acc = 0;
            for (int i = lane; i < 128; i += 32) { float v = o[h * 128 + i]; acc += v * v; }
            acc = warp_sum(acc);
            if (lane == 0) sh[h] = rsqrtf(acc / 128.f + eps);
        }
    }
    DEVI float x(int k, const float* sh) const { return o[k] * sh[k >> 7] * w[k & 127] * sigmoidf_(z[k]); }
};

// ---- output functors
struct OutStore {
    float* y;
    float scale;
    DEVI void operator()(int r, float v) const { y[r] = v * scale; }
};
struct OutCombine {  // res[s][j] += v * 2 sigmoid(inject[s])
    float* res;
    const float* inject;
    DEVI void operator()(int j, float v) const {
#pragma unroll
        for (int s = 0; s < HC; ++s) res[s * NE + j] = __fmaf_rn(v * 2.f, sigmoidf_(inject[s]), res[s * NE + j]);
    }
};

template <int K, int T0, int T1, int T2, class In, class Out>
__global__ void __launch_bounds__(256) k_gemv(Segs segs, int rows_total, In in, Out out) {
    constexpr int NB = K / 32;
    constexpr int LPR = NB >= 32 ? 32 : NB;
    constexpr int RPW = 32 / LPR;
    constexpr int IPL = NB / LPR;
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[NB], xs[NB];
    __shared__ float scratch[64];

    in.prep(scratch);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int b = warp; b < NB; b += 8) {
        float v = in.x(b * 32 + lane, scratch);
        int8_t q; float d, s;
        quant_block_warp(v, q, d, s);
        xq[b * 32 + lane] = q;
        if (lane == 0) { xd[b] = d; xs[b] = s; }
    }
    __syncthreads();

    const int g = lane / LPR, gl = lane % LPR;
    const int row = (blockIdx.x * 8 + warp) * RPW + g;
    const bool valid = row < rows_total;
    int si = 0, r = valid ? row : 0;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    const Seg sg = segs.s[si];
    const uint8_t* wrow = sg.W + (size_t)r * sg.row_bytes;
    float acc = 0.f;
    if (valid) {
#pragma unroll
        for (int i = 0; i < IPL; ++i) {
            const int it = gl + i * LPR;
            const int4* p4 = (const int4*)(xq + it * 32);
            int4 a = p4[0], b = p4[1];
            int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (si == 0) acc += dot_item<T0>(wrow, it, xv, xd[it], xs[it]);
            else if (si == 1) acc += dot_item<T1>(wrow, it, xv, xd[it], xs[it]);
            else acc += dot_item<T2>(wrow, it, xv, xd[it], xs[it]);
        }
    }
    if constexpr (LPR == 32) acc = warp_sum(acc);
    else acc = group_sum<LPR>(acc);
    if (valid && gl == 0) out(sg.out_off + r, acc);
}

// ============================================================================ float-weight GEMV (F32 / BF16)
// y[r] = W[r,:] . x   (x float in global; one warp per row)
template <bool BF16>
__global__ void __launch_bounds__(256) k_gemv_float(const void* W, int rows, int K, const float* x, float* y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    float acc = 0.f;
    if (BF16) {
        const __nv_bfloat16* w = (const __nv_bfloat16*)W + (size_t)r * K;
        for (int k = lane * 8; k < K; k += 256) {
            uint4 u = *(const uint4*)(w + k);
            const __nv_bfloat16* wb = (const __nv_bfloat16*)&u;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc += __bfloat162float(wb[i]) * x[k + i];
        }
    } else {
        const float* w = (const float*)W + (size_t)r * K;
        for (int k = lane * 4; k < K; k += 128) {
            float4 a = *(const float4*)(w + k);
            acc += a.x * x[k] + a.y * x[k + 1] + a.z * x[k + 2] + a.w * x[k + 3];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// ============================================================================ hc up + mix
// gate rows j + NE*s (s = 0..3) of the up matrix [K=256 -> 8192]; mixed[j] = mean_s xn_s[j] * sigmoid(gate_s[j])
template <int T>
__global__ void __launch_bounds__(256) k_hc_up_mix(const uint8_t* W, int row_bytes, const float* lo, const float* res,
                                                   const float* gamma, const float* rstd, float* mixed) {
    __shared__ __align__(16) int8_t xq[256];
    __shared__ float xd[8], xs[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {
        float v = siluf_(lo[warp * 32 + lane]);
        int8_t q; float d, s;
        quant_block_warp(v, q, d, s);
        xq[warp * 32 + lane] = q;
        if (lane == 0) { xd[warp] = d; xs[warp] = s; }
    }
    __syncthreads();
    const int j = blockIdx.x * 8 + warp;
    const int s = lane >> 3, it = lane & 7;
    const int4* p4 = (const int4*)(xq + it * 32);
    int4 a = p4[0], b = p4[1];
    int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const uint8_t* wrow = W + (size_t)(j + NE * s) * row_bytes;
    float g = group_sum<8>(dot_item<T>(wrow, it, xv, xd[it], xs[it]));
    // lanes 0, 8, 16, 24 hold stream 0..3 results
    float term = 0.f;
    if (it == 0) {
        const int k = s * NE + j;
        term = res[k] * rstd[s] * gamma[k] * sigmoidf_(g);
    }
    term = warp_sum(term);
    if (lane == 0) mixed[j] = term * (1.f / HC);
}

// ============================================================================ token embedding into the hc streams
__global__ void k_embed(const float* e, float* res) {
    e += blockIdx.y * 2 * NE; res += blockIdx.y * HCD;  // multi-token: in rows [embed|ple], res rows
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < NE) {
        float v = e[j];
#pragma unroll
        for (int s = 0; s < HC; ++s) res[s * NE + j] = v;
    }
}

// ============================================================================ gated DeltaNet step
// qkvz: [q 2048 | k 2048 | v 4096 | z 4096]; ba: [beta 32 | alpha 32]
// conv_w: [8192][4] (ggml {4, 8192}); ring: [4][8192] past conv inputs, slot p&3 holds token p
// S: [32][128 i][128 j] fp32; out o: [32*128]
// grid (32 heads, 4 column chunks), block 128 = 4 warps (warp w: rows i in [32w, 32w+32), lane: column)
__global__ void __launch_bounds__(128) k_gdn(const float* qkvz, const float* ba, const float* conv_w, float* ring,
                                             const float* dt_bias, const float* ssm_a, float* S, float* o,
                                             const int* pos_p, float eps) {
    const int h = blockIdx.x, c = blockIdx.y;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos = *pos_p;
    __shared__ float qs[128], ks[128], red[4][32], red2[4];
    __shared__ float vs[32];

    auto conv = [&](int ch, float x) -> float {
        const float* w = conv_w + ch * 4;
        float acc = w[3] * x;
#pragma unroll
        for (int i = 1; i <= 3; ++i) {
            const int p = pos - i;
            if (p >= 0) acc += w[3 - i] * ring[(p & 3) * 8192 + ch];
        }
        return siluf_(acc);
    };
    // q, k channels (t = 0..127)
    {
        const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
        const float xq_ = qkvz[chq], xk_ = qkvz[chk];
        float qv = conv(chq, xq_), kv = conv(chk, xk_);
        qs[t] = qv; ks[t] = kv;
        if (h < 16 && c == 0) { ring[(pos & 3) * 8192 + chq] = xq_; ring[(pos & 3) * 8192 + chk] = xk_; }
    }
    if (t < 32) {
        const int chv = 4096 + h * 128 + c * 32 + t;
        const float xv_ = qkvz[chv];
        vs[t] = conv(chv, xv_);
        ring[(pos & 3) * 8192 + chv] = xv_;
    }
    __syncthreads();
    // l2 norms of q and k
    {
        float a = qs[t] * qs[t], b = ks[t] * ks[t];
        a = warp_sum(a); b = warp_sum(b);
        if (lane == 0) { red[warp][0] = a; red[warp][1] = b; }
        __syncthreads();
        float sq = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        float sk = red[0][1] + red[1][1] + red[2][1] + red[3][1];
        __syncthreads();
        qs[t] = qs[t] * rsqrtf(sq + eps) * rsqrtf(128.f);  // fold the 1/sqrt(d) output scale into q
        ks[t] = ks[t] * rsqrtf(sk + eps);
    }
    __syncthreads();
    const float beta = sigmoidf_(ba[h]);
    const float alpha = ba[32 + h] + dt_bias[h];
    const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
    const float g = __expf(sp * ssm_a[h]);

    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
    float kvp = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        sreg[r] = Sp[r * 128];
        kvp += sreg[r] * ks[warp * 32 + r];
    }
    red[warp][lane] = kvp;
    __syncthreads();
    const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
    const float delta = (vs[lane] - kvj) * beta;
    float op = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        float sn = g * sreg[r] + ks[warp * 32 + r] * delta;
        Sp[r * 128] = sn;
        op += sn * qs[warp * 32 + r];
    }
    __syncthreads();
    red[warp][lane] = op;
    __syncthreads();
    if (warp == 0) o[h * 128 + col] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
    (void)red2;
}

// ============================================================================ attention cache element types
// Rows of 256 values per (position, kv head), row index pos * 2 + kv head. Either __half, or int8 with an fp16 scale
// per 32 values (as llama.cpp's q8_0 cache): scales at [row * 8 + value / 32], value = q * scale, |q| <= 127.
DEVI void kv_put(__half* c, __half*, size_t row, int t, float x) { c[row * 256 + t] = __float2half(x); }
// int8: warp-cooperative, the calling warp holds values 32w..32w+31 of the row (t = value index)
DEVI void kv_put(int8_t* c, __half* sc, size_t row, int t, float x) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const __half dh = __float2half(a * (1.f / 127.f));
    const float d = __half2float(dh);
    int q = d > 0.f ? __float2int_rn(x / d) : 0;
    q = max(-127, min(127, q));
    c[row * 256 + t] = (int8_t)q;
    if ((t & 31) == 0) sc[row * 8 + (t >> 5)] = dh;
}
// values [lane * 8, lane * 8 + 8) of a row as floats
DEVI void kv_get8(const __half* c, const __half*, size_t row, int lane, float (&f)[8]) {
    const uint4 u = *(const uint4*)(c + row * 256 + lane * 8);
    const __half* h = (const __half*)&u;
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = __half2float(h[i]);
}
DEVI void kv_get8(const int8_t* c, const __half* sc, size_t row, int lane, float (&f)[8]) {
    const uint2 u = *(const uint2*)(c + row * 256 + lane * 8);
    const int8_t* q = (const int8_t*)&u;
    const float d = __half2float(sc[row * 8 + (lane >> 2)]);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float)q[i] * d;
}
// pooled indexer keys (128 values per 4-token block): float, or __half
DEVI void pool_put(float* p, size_t i, float x) { p[i] = x; }
DEVI void pool_put(__half* p, size_t i, float x) { p[i] = __float2half(x); }
DEVI float4 pool_get4(const float* kp, int i) { return ((const float4*)kp)[i]; }  // values 4i..4i+3
DEVI float4 pool_get4(const __half* kp, int i) {
    const uint2 u = ((const uint2*)kp)[i];
    const __half2* h = (const __half2*)&u;
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

// ============================================================================ QSA attention (dense for now)
// qg: [16][512] (q | gate per head), k/v raw [2][256]; writes normed+roped q to qout [16][256],
// normed+roped k and v into the cache at pos (KT: __half, or int8 with scales ksc/vsc). grid 18 blocks x 256 threads.
template <typename KT>
__global__ void __launch_bounds__(256) k_qk_prep(const float* qg, const float* kraw, const float* vraw,
                                                 const float* qn_w, const float* kn_w, float* qout, KT* kc,
                                                 KT* vc, __half* ksc, __half* vsc, const int* pos_p, float eps,
                                                 float rope_base, int n_rot) {
    const int b = blockIdx.x, t = threadIdx.x;
    qg += blockIdx.y * 9216; kraw += blockIdx.y * 9216; vraw += blockIdx.y * 9216; qout += blockIdx.y * 4096;
    const int pos = *pos_p + blockIdx.y;
    __shared__ float xs[256], red[8];
    float x;
    const float* w;
    if (b < 16) { x = qg[b * 512 + t]; w = qn_w; }
    else { x = kraw[(b - 16) * 256 + t]; w = kn_w; }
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
        const float theta = (float)pos * powf(rope_base, -2.f * (float)i / (float)n_rot);
        float sn, cs; sincosf(theta, &sn, &cs);
        if (t < half) y = xs[t] * cs - xs[t + half] * sn;
        else y = xs[t - half] * sn + xs[t] * cs;
    }
    if (b < 16) qout[b * 256 + t] = y;
    else {
        const int kvh = b - 16;
        kv_put(kc, ksc, (size_t)pos * 2 + kvh, t, y);
        kv_put(vc, vsc, (size_t)pos * 2 + kvh, t, vraw[kvh * 256 + t]);
    }
}

// Split-K decode attention. grid (2 kv heads, NSPLIT), block 256 = 8 warps = the 8 q heads of the kv head.
// part_m/l: [16][NSPLIT], part_o: [16][NSPLIT][256]
constexpr int ATT_NSPLIT = 32;
__global__ void __launch_bounds__(256) k_attn(const float* q, const __half* kc, const __half* vc, const int* pos_p,
                                              float scale, float* part_m, float* part_l, float* part_o) {
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + warp;
    const int n = *pos_p + 1;
    const int chunk = (n + ATT_NSPLIT - 1) / ATT_NSPLIT;
    const int k0 = sp * chunk, k1 = min(n, k0 + chunk);
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[h * 256 + lane * 8 + i] * scale;
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kk = k0; kk < k1; ++kk) {
        const __half* kp = kc + ((size_t)kk * 2 + kvh) * 256 + lane * 8;
        uint4 ku = *(const uint4*)kp;
        const __half* kh8 = (const __half*)&ku;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += qv[i] * __half2float(kh8[i]);
        s = warp_sum(s);
        const float mn = fmaxf(m, s);
        const float corr = __expf(m - mn), p = __expf(s - mn);
        l = l * corr + p;
        const __half* vp = vc + ((size_t)kk * 2 + kvh) * 256 + lane * 8;
        uint4 vu = *(const uint4*)vp;
        const __half* vh8 = (const __half*)&vu;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * corr + p * __half2float(vh8[i]);
        m = mn;
    }
    if (lane == 0) { part_m[h * ATT_NSPLIT + sp] = m; part_l[h * ATT_NSPLIT + sp] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i) part_o[((size_t)h * ATT_NSPLIT + sp) * 256 + lane * 8 + i] = acc[i];
}
// combine: grid 16 heads, block 256 (one dim per thread)
__global__ void k_attn_combine(const float* part_m, const float* part_l, const float* part_o, float* out) {
    const int h = blockIdx.x, t = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < ATT_NSPLIT; ++s) M = fmaxf(M, part_m[h * ATT_NSPLIT + s]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < ATT_NSPLIT; ++s) {
        const float ms = part_m[h * ATT_NSPLIT + s];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - M);
        L += part_l[h * ATT_NSPLIT + s] * w;
        o += part_o[((size_t)h * ATT_NSPLIT + s) * 256 + t] * w;
    }
    out[h * 256 + t] = o / L;
}

// ============================================================================ MoE
// router: logits = Wr . x (F32 [256][2048]) plus the shared-expert gate row; the last block to finish does
// softmax + top-8 + renormalisation and quantizes x into xq_out (for the expert GEMVs).
struct MoeRoute {
    int ids[NUSED];
    float w[NUSED];
    float shared_gate;
};
__global__ void __launch_bounds__(256) k_router(const float* Wr, const float* Wsg, const float* x, float* logits,
                                                unsigned int* ticket, MoeRoute* route, int8_t* xq_out, float* xd_out,
                                                float* xs_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;  // 0..256 (256 = shared gate)
    if (r <= NEXP) {
        const float* w = r < NEXP ? Wr + (size_t)r * NE : Wsg;
        float acc = 0.f;
        for (int k = lane * 4; k < NE; k += 128) {
            float4 a = *(const float4*)(w + k);
            float4 b = *(const float4*)(x + k);
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[r] = acc;
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = (atomicAdd(ticket, 1u) == gridDim.x - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    // quantize x (all 8 warps), route (warp 0)
    for (int b = warp; b < NE / 32; b += 8) {
        float v = x[b * 32 + lane];
        int8_t q; float d, s;
        quant_block_warp(v, q, d, s);
        xq_out[b * 32 + lane] = q;
        if (lane == 0) { xd_out[b] = d; xs_out[b] = s; }
    }
    if (warp == 0) {
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = ((volatile float*)logits)[lane * 8 + i]; mx = fmaxf(mx, v[i]); }
        mx = warp_max(mx);
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = __expf(v[i] - mx); sum += v[i]; }
        sum = warp_sum(sum);
        float wsel = 0.f;
        int idsel = 0;
        for (int kk = 0; kk < NUSED; ++kk) {
            // argmax over the 256 probabilities, lowest index wins ties
            float bv = -1.f; int bi = 1 << 30;
#pragma unroll
            for (int i = 0; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == kk) { wsel = bv / sum; idsel = bi; }
            if ((bi >> 3) == lane) v[bi & 7] = -2.f;
        }
        float ws = wsel;
        float tot = 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, lane < NUSED ? ws : 0.f, o);
        // (above sums only lanes < 8 because others contribute 0)
        tot = 0.f;
        for (int i = 0; i < NUSED; ++i) tot += __shfl_sync(0xffffffffu, wsel, i);
        tot = fmaxf(tot, 6.103515625e-5f);
        if (lane < NUSED) { route->ids[lane] = idsel; route->w[lane] = wsel / tot; }
        if (lane == 0) { route->shared_gate = sigmoidf_(((volatile float*)logits)[NEXP]); *ticket = 0; }
    }
}

// Expert gate/up: grid (32 row-chunks of 16 rows, n_exp), block 256 = 8 warps x 2 rows.
// e < n_routed: routed expert route->ids[e] (type TR); e == n_routed: shared expert (type TS).
// Writes h[e][r] = silu(gate . x) * (up . x), quantized per 32 rows into hq/hd/hs.
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_gateup(const uint8_t* gate_r, const uint8_t* up_r, int rb_r,
                                                    size_t estride_r, const uint8_t* gate_s, const uint8_t* up_s,
                                                    int rb_s, const MoeRoute* route, int n_routed,
                                                    const int8_t* xq_g, const float* xd_g, const float* xs_g,
                                                    int8_t* hq, float* hd, float* hs) {
    __shared__ __align__(16) int8_t xq[NE];
    __shared__ float xd[64], xs[64];
    __shared__ float hrow[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < NE / 16; i += 256) ((int4*)xq)[i] = ((const int4*)xq_g)[i];
    if (threadIdx.x < 64) { xd[threadIdx.x] = xd_g[threadIdx.x]; xs[threadIdx.x] = xs_g[threadIdx.x]; }
    __syncthreads();
    const int e = blockIdx.y;
    const bool shared = e == n_routed;
    const uint8_t *G, *U;
    int rb;
    if (shared) { G = gate_s; U = up_s; rb = rb_s; }
    else {
        const size_t off = (size_t)route->ids[e] * estride_r;
        G = gate_r + off; U = up_r + off; rb = rb_r;
    }
    // 2 items per lane (K = 2048 -> 64 items), 2 rows per warp sequentially
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int rl = warp * 2 + rr;          // 0..15 local row
        const int r = blockIdx.x * 16 + rl;    // 0..511
        const uint8_t* gw = G + (size_t)r * rb;
        const uint8_t* uw = U + (size_t)r * rb;
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = lane + 32 * i;
            const int4* p4 = (const int4*)(xq + it * 32);
            int4 a = p4[0], b = p4[1];
            int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (shared) { ag += dot_item<TS>(gw, it, xv, xd[it], xs[it]); au += dot_item<TS>(uw, it, xv, xd[it], xs[it]); }
            else { ag += dot_item<TR>(gw, it, xv, xd[it], xs[it]); au += dot_item<TR>(uw, it, xv, xd[it], xs[it]); }
        }
        ag = warp_sum(ag); au = warp_sum(au);
        if (lane == 0) hrow[rl] = siluf_(ag) * au;
    }
    __syncthreads();
    // 16 rows = half a 32-block; quantize per 16-row half-block pair: two blocks share one q8 block, so use
    // per-16 scales: store as its own q8 block of 32 where the other half is written by the neighbour block.
    // Simpler: each block writes floats; the down kernel quantizes (see k_moe_down). Store floats in hd as h.
    if (threadIdx.x < 16) hd[(size_t)e * FFE + blockIdx.x * 16 + threadIdx.x] = hrow[threadIdx.x];
    (void)hq; (void)hs;
}

// Expert down + weighted sum + combine. grid 256 blocks x 8 warps (one output row j per warp).
// h: [n_exp][512] floats (from gateup). Routed experts (type TR, row K=512) weighted by route->w,
// shared (type TS) by sigmoid(shared_gate). mode bit0: include routed, bit1: include shared,
// bit2: add ext[j] (routed partial from the other GPU). Result either combined into res (res != null)
// or stored to out_partial.
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_down(const uint8_t* down_r, int rb_r, size_t estride_r,
                                                  const uint8_t* down_s, int rb_s, const MoeRoute* route, int n_routed,
                                                  const float* h, int mode, const float* ext, float* res,
                                                  const float* inject, float* out_partial) {
    constexpr int NIT = FFE / 32;  // 16 items
    __shared__ __align__(16) int8_t xq[(NUSED + 1) * FFE];
    __shared__ float xd[(NUSED + 1) * NIT], xs[(NUSED + 1) * NIT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool do_r = mode & 1, do_s = mode & 2;
    const int e0 = do_r ? 0 : n_routed, e1 = do_s ? n_routed + 1 : n_routed;
    for (int b = warp; b < (e1 - e0) * NIT; b += 8) {
        const int e = e0 + b / NIT, ib = b % NIT;
        float v = h[(size_t)e * FFE + ib * 32 + lane];
        int8_t q; float d, s;
        quant_block_warp(v, q, d, s);
        xq[e * FFE + ib * 32 + lane] = q;
        if (lane == 0) { xd[e * NIT + ib] = d; xs[e * NIT + ib] = s; }
    }
    __syncthreads();
    const int j = blockIdx.x * 8 + warp;
    const int g = lane >> 4, it = lane & 15;
    float acc = 0.f;
    for (int e = e0 + g; e < e1; e += 2) {
        const bool shared = e == n_routed;
        const int4* p4 = (const int4*)(xq + e * FFE + it * 32);
        int4 a = p4[0], b = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float v;
        if (shared) v = dot_item<TS>(down_s + (size_t)j * rb_s, it, xv, xd[e * NIT + it], xs[e * NIT + it]) * route->shared_gate;
        else v = dot_item<TR>(down_r + route->ids[e] * estride_r + (size_t)j * rb_r, it, xv, xd[e * NIT + it], xs[e * NIT + it]) * route->w[e];
        acc += v;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (mode & 4) acc += ext[j];
        if (res) {
#pragma unroll
            for (int s = 0; s < HC; ++s) res[s * NE + j] += acc * 2.f * sigmoidf_(inject[s]);
        } else {
            out_partial[j] = acc;
        }
    }
}

// ============================================================================ PLE (n-gram embedding) block
// key [8192], value [2048] = projections of the gathered rows; res [4][2048] updated in place.
// ring: [16][8192] past normalized gated values; slot p&15 holds token p.
// k_ple_stats: one block of 256 computes gate[4] and the rms of value -> st[0..3]=gate, st[4]=rstd(value)
__global__ void __launch_bounds__(256) k_ple_stats(const float* key, const float* value, const float* res,
                                                   const float* nk, const float* nq, float eps, float* st) {
    __shared__ float red[8][16];
    key += blockIdx.x * HCD; value += blockIdx.x * NE; res += blockIdx.x * HCD; st += blockIdx.x * 8;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    float kk[HC] = {0, 0, 0, 0}, qq[HC] = {0, 0, 0, 0}, kq[HC] = {0, 0, 0, 0}, vv = 0.f;
    for (int j = t; j < NE; j += 256) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float a = key[s * NE + j] * nk[s * NE + j];   // gamma applied later is per element: keep products
            const float b = res[s * NE + j] * nq[s * NE + j];
            const float a0 = key[s * NE + j], b0 = res[s * NE + j];
            kk[s] += a0 * a0; qq[s] += b0 * b0; kq[s] += a * b;
        }
        vv += value[j] * value[j];
    }
#pragma unroll
    for (int s = 0; s < HC; ++s) { kk[s] = warp_sum(kk[s]); qq[s] = warp_sum(qq[s]); kq[s] = warp_sum(kq[s]); }
    vv = warp_sum(vv);
    if (lane == 0) {
        for (int s = 0; s < HC; ++s) { red[warp][s] = kk[s]; red[warp][4 + s] = qq[s]; red[warp][8 + s] = kq[s]; }
        red[warp][12] = vv;
    }
    __syncthreads();
    if (t < HC) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < 8; ++w) { a += red[w][t]; b += red[w][4 + t]; c += red[w][8 + t]; }
        const float rk = rsqrtf(a / NE + eps), rq = rsqrtf(b / NE + eps);
        const float s_ = c * rk * rq / sqrtf((float)NE);
        const float sg = s_ > 0.f ? 1.f : (s_ < 0.f ? -1.f : 0.f);
        st[t] = sigmoidf_(sg * sqrtf(fmaxf(fabsf(s_), 1e-6f)));
    }
    if (t == 0) {
        float v = 0; for (int w = 0; w < 8; ++w) v += red[w][12];
        st[4] = v / NE;  // mean square of value
    }
}
// k_ple_apply: grid 32 x 256 threads over the 8192 channels
__global__ void k_ple_apply(const float* value, const float* st, const float* ncv, const float* conv_w /*[8192][4] f32*/,
                            float* ring, float* res, const int* pos_p, float eps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = c / NE, j = c % NE;
    const int pos = *pos_p;
    const float gate = st[s];
    const float gated = value[j] * gate;
    // rms of the gated stream = |gate| * rms(value)
    const float rstd = rsqrtf(gate * gate * st[4] + eps);
    const float nrm = gated * rstd * ncv[c];
    float acc = conv_w[c * 4 + 3] * nrm;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = pos - (3 - k) * 3;
        if (p >= 0) acc += conv_w[c * 4 + k] * ring[(p & 15) * HCD + c];
    }
    ring[(pos & 15) * HCD + c] = nrm;
    res[c] += gated + siluf_(acc);
}

// ============================================================================ argmax over logits
__global__ void k_argmax(const float* logits, int n, unsigned long long* best) {
    logits += (size_t)blockIdx.y * n; best += blockIdx.y;
    float bv = -INFINITY; int bi = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((threadIdx.x & 31) == 0) {
        unsigned int u = __float_as_uint(bv);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        unsigned long long key = ((unsigned long long)u << 32) | (unsigned int)(0xFFFFFFFFu - (unsigned)bi);
        atomicMax(best, key);
    }
}

// ============================================================================ v2: activations quantized once by their producer
struct Q8 {      // a quantized activation vector (K/32 blocks)
    int8_t* q;
    float* d;
    float* s;
};
// copy a pre-quantized vector (K values) to shared memory
template <int K>
DEVI void load_q8(const Q8& in, int8_t* xq, float* xd, float* xs) {
    for (int i = threadIdx.x; i < K / 16; i += blockDim.x) ((int4*)xq)[i] = ((const int4*)in.q)[i];
    for (int i = threadIdx.x; i < K / 32; i += blockDim.x) { xd[i] = in.d[i]; xs[i] = in.s[i]; }
}
// warp-cooperative: quantize 32 values (one per lane) into block b of out
DEVI void store_q8_block(const Q8& out, int b, float v) {
    int8_t q; float d, s;
    quant_block_warp(v, q, d, s);
    out.q[b * 32 + (threadIdx.x & 31)] = q;
    if ((threadIdx.x & 31) == 0) { out.d[b] = d; out.s[b] = s; }
}

// GEMV over a pre-quantized input. With K >= 1024 each warp computes RW=2 rows (loads of both rows in flight).
template <int K, int T0, int T1, int T2>
DEVI float seg_dot(const Segs& segs, int row, int gl, const int8_t* xq, const float* xd, const float* xs, int& out_idx) {
    constexpr int NB = K / 32;
    constexpr int LPR = NB >= 32 ? 32 : NB;
    constexpr int IPL = NB / LPR;
    int si = 0, r = row;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    const Seg& sg = segs.s[si];
    out_idx = sg.out_off + r;
    const uint8_t* wrow = sg.W + (size_t)r * sg.row_bytes;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = gl + i * LPR;
        const int4* p4 = (const int4*)(xq + it * 32);
        int4 a = p4[0], b = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        if (si == 0) acc += dot_item<T0>(wrow, it, xv, xd[it], xs[it]);
        else if (si == 1) acc += dot_item<T1>(wrow, it, xv, xd[it], xs[it]);
        else acc += dot_item<T2>(wrow, it, xv, xd[it], xs[it]);
    }
    return acc;
}
template <int K>
struct GemvShape {
    static constexpr int NB = K / 32;
    static constexpr int LPR = NB >= 32 ? 32 : NB;
    static constexpr int RPW = 32 / LPR;
    static constexpr int RW = LPR == 32 ? 2 : 1;
    static constexpr int ROWS_PER_BLOCK = 8 * RPW * RW;
};
template <int K, int T0, int T1, int T2, class Out>
__global__ void __launch_bounds__(256) k_gemvq(Segs segs, int rows_total, Q8 in, Out out) {
    using S = GemvShape<K>;
    __shared__ __align__(16) int8_t xq[K];
    __shared__ float xd[S::NB], xs[S::NB];
    load_q8<K>(in, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane / S::LPR, gl = lane % S::LPR;
    const int row0 = ((blockIdx.x * 8 + warp) * S::RPW + g) * S::RW;
    float acc[S::RW];
    int oi[S::RW];
#pragma unroll
    for (int q = 0; q < S::RW; ++q) {
        const int row = row0 + q;
        acc[q] = row < rows_total ? seg_dot<K, T0, T1, T2>(segs, row, gl, xq, xd, xs, oi[q]) : 0.f;
    }
#pragma unroll
    for (int q = 0; q < S::RW; ++q) {
        float v = acc[q];
        if constexpr (S::LPR == 32) v = warp_sum(v);
        else v = group_sum<S::LPR>(v);
        if (row0 + q < rows_total && gl == 0) out(oi[q], v);
    }
}

// hc down (+inject) projection, split along K into 8 slices of 1024 (half a stream each).
// grid (8, ceil(rows/32)), block 256: warp w computes rows blockIdx.y*32 + 4w .. +3 for its slice.
// part: [8][rows] partial sums (unscaled). rstd: written by the slice-0/2/4/6 blocks of row-block 0.
template <int T>
__global__ void __launch_bounds__(256) k_hc_down(const uint8_t* W, int rows, int row_bytes, const float* res,
                                                 const float* gamma, float eps, float* part, float* rstd_out) {
    __shared__ __align__(16) int8_t xq[1024];
    __shared__ float xd[32], xs[32], red[8];
    res += blockIdx.z * HCD; part += (size_t)blockIdx.z * 8 * rows; rstd_out += blockIdx.z * 4;
    const int slice = blockIdx.x, s = slice >> 1, half = slice & 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* rs = res + s * NE;
    float acc = 0.f;
    for (int k = threadIdx.x; k < NE; k += 256) { float v = rs[k]; acc += v * v; }
    acc = warp_sum(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float rstd = rsqrtf(tot / NE + eps);
    if (blockIdx.y == 0 && half == 0 && threadIdx.x == 0) rstd_out[s] = rstd;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = warp + 8 * i;  // 0..31
        const int k = half * 1024 + b * 32 + lane;
        float v = rs[k] * rstd * gamma[s * NE + k];
        int8_t q; float d, sm;
        quant_block_warp(v, q, d, sm);
        xq[b * 32 + lane] = q;
        if (lane == 0) { xd[b] = d; xs[b] = sm; }
    }
    __syncthreads();
    const int4* p4 = (const int4*)(xq + lane * 32);
    int4 a = p4[0], bq = p4[1];
    int xv[8] = {a.x, a.y, a.z, a.w, bq.x, bq.y, bq.z, bq.w};
    const float dd = xd[lane], ss = xs[lane];
    const int item = slice * 32 + lane;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = blockIdx.y * 32 + warp * 4 + i;
        v[i] = r < rows ? dot_item<T>(W + (size_t)r * row_bytes, item, xv, dd, ss) : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = blockIdx.y * 32 + warp * 4 + i;
        const float t = warp_sum(v[i]);
        if (lane == 0 && r < rows) part[slice * rows + r] = t;
    }
}

// hc up + mix, reading the 8 partials of the down projection. grid 64 blocks x 256 (32 j per block).
// lo_final (if non-null, block 0): the summed and 1/HC-scaled down outputs (incl. inject) for later kernels.
template <int T>
__global__ void __launch_bounds__(256) k_hc_up2(const uint8_t* W, int row_bytes, const float* part, int rows_lo,
                                                const float* res, const float* gamma, const float* rstd, float* mixed,
                                                Q8 mixed_q, float* lo_final) {
    __shared__ __align__(16) int8_t xq[256];
    __shared__ float xd[8], xs[8], mx[32];
    {
        const int t = blockIdx.y;
        part += (size_t)t * 8 * rows_lo; res += t * HCD; rstd += t * 4; mixed += t * NE; lo_final += t * 260;
        mixed_q.q += t * NE; mixed_q.d += t * (NE / 32); mixed_q.s += t * (NE / 32);
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {
        const int k = warp * 32 + lane;
        float v = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) v += part[p * rows_lo + k];
        v *= (1.f / HC);
        if (blockIdx.x == 0) lo_final[k] = v;
        v = siluf_(v);
        int8_t q; float d, s;
        quant_block_warp(v, q, d, s);
        xq[k] = q;
        if (lane == 0) { xd[warp] = d; xs[warp] = s; }
        if (blockIdx.x == 0 && threadIdx.x < rows_lo - 256) {
            float u = 0.f;
            for (int p = 0; p < 8; ++p) u += part[p * rows_lo + 256 + threadIdx.x];
            lo_final[256 + threadIdx.x] = u * (1.f / HC);
        }
    }
    __syncthreads();
    const int s = lane >> 3, it = lane & 7;
    const int4* p4 = (const int4*)(xq + it * 32);
    int4 a = p4[0], b = p4[1];
    int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const float dd = xd[it], ss = xs[it];
    const float rs = rstd[s];
    float gv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = blockIdx.x * 32 + warp * 4 + i;
        gv[i] = dot_item<T>(W + (size_t)(j + NE * s) * row_bytes, it, xv, dd, ss);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int jl = warp * 4 + i, j = blockIdx.x * 32 + jl;
        float g = group_sum<8>(gv[i]);
        float term = 0.f;
        if (it == 0) { const int k = s * NE + j; term = res[k] * rs * gamma[k] * sigmoidf_(g); }
        term = warp_sum(term) * (1.f / HC);
        if (lane == 0) mx[jl] = term;
    }
    __syncthreads();
    if (warp == 0) {
        const float v = mx[lane];
        mixed[blockIdx.x * 32 + lane] = v;
        store_q8_block(mixed_q, blockIdx.x, v);
    }
}

// GDN output: per-head RMS norm * w * sigmoid(z), quantized. grid 32 heads x 128 threads.
__global__ void __launch_bounds__(128) k_gdn_post(const float* o, const float* z, const float* w, float eps, Q8 out,
                                                  int zstride = 0) {
    __shared__ float red[4];
    o += blockIdx.y * 4096; z += blockIdx.y * zstride;
    out.q += blockIdx.y * 4096; out.d += blockIdx.y * 128; out.s += blockIdx.y * 128;
    const int h = blockIdx.x, t = threadIdx.x, warp = t >> 5;
    const float v = o[h * 128 + t];
    float sq = warp_sum(v * v);
    if ((t & 31) == 0) red[warp] = sq;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + eps);
    const float y = v * rstd * w[t] * sigmoidf_(z[h * 128 + t]);
    store_q8_block(out, h * 4 + warp, y);
}

// attention combine + output gate + quantize. grid 16 heads x 256.
__global__ void k_attn_combine2(const float* part_m, const float* part_l, const float* part_o, const float* qg, Q8 out) {
    part_m += blockIdx.y * 16 * ATT_NSPLIT; part_l += blockIdx.y * 16 * ATT_NSPLIT;
    part_o += (size_t)blockIdx.y * 16 * ATT_NSPLIT * 256; qg += blockIdx.y * 9216;
    out.q += blockIdx.y * 4096; out.d += blockIdx.y * 128; out.s += blockIdx.y * 128;
    const int h = blockIdx.x, t = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < ATT_NSPLIT; ++s) M = fmaxf(M, part_m[h * ATT_NSPLIT + s]);
    float L = 0.f, o = 0.f;
    for (int s = 0; s < ATT_NSPLIT; ++s) {
        const float ms = part_m[h * ATT_NSPLIT + s];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - M);
        L += part_l[h * ATT_NSPLIT + s] * w;
        o += part_o[((size_t)h * ATT_NSPLIT + s) * 256 + t] * w;
    }
    const float y = (o / L) * sigmoidf_(qg[h * 512 + 256 + t]);
    store_q8_block(out, h * 8 + (t >> 5), y);
}

// router: 257 rows (256 experts + shared gate), one warp per row, 4 warps per block; last block routes.
__global__ void __launch_bounds__(128) k_router2(const float* Wr, const float* Wsg, const float* x, float* logits,
                                                 unsigned int* ticket, MoeRoute* route) {
    x += blockIdx.y * NE; logits += blockIdx.y * 260; ticket += blockIdx.y; route += blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r <= NEXP) {
        const float* w = r < NEXP ? Wr + (size_t)r * NE : Wsg;
        float acc = 0.f;
#pragma unroll 4
        for (int k = lane * 4; k < NE; k += 128) {
            float4 a = *(const float4*)(w + k);
            float4 b = *(const float4*)(x + k);
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[r] = acc;
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = (atomicAdd(ticket, 1u) == gridDim.x - 1);
    __syncthreads();
    if (!last || warp != 0) return;
    __threadfence();
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = ((volatile float*)logits)[lane * 8 + i]; mx = fmaxf(mx, v[i]); }
    mx = warp_max(mx);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = __expf(v[i] - mx); sum += v[i]; }
    sum = warp_sum(sum);
    float wsel = 0.f;
    int idsel = 0;
    for (int kk = 0; kk < NUSED; ++kk) {
        float bv = -1.f; int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == kk) { wsel = bv / sum; idsel = bi; }
#pragma unroll
        for (int i = 0; i < 8; ++i) if (lane * 8 + i == bi) v[i] = -2.f;
    }
    float tot = 0.f;
    for (int i = 0; i < NUSED; ++i) tot += __shfl_sync(0xffffffffu, wsel, i);
    tot = fmaxf(tot, 6.103515625e-5f);
    if (lane < NUSED) { route->ids[lane] = idsel; route->w[lane] = wsel / tot; }
    if (lane == 0) { route->shared_gate = sigmoidf_(((volatile float*)logits)[NEXP]); *ticket = 0; }
}

// expert gate/up over a pre-quantized x; 32 rows per block (8 warps x 4 rows); h quantized per block.
// grid (16, n_exp). e < n_routed: routed (TR), e == n_routed: shared (TS). h block index: e*16 + blockIdx.x
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_gateup2(const uint8_t* gate_r, const uint8_t* up_r, int rb_r,
                                                     size_t estride_r, const uint8_t* gate_s, const uint8_t* up_s,
                                                     int rb_s, const MoeRoute* route, int n_routed, Q8 x, Q8 h) {
    __shared__ __align__(16) int8_t xq[NE];
    __shared__ float xd[64], xs[64], hrow[32];
    {
        const int t = blockIdx.z;
        route += t; x.q += t * NE; x.d += t * 64; x.s += t * 64;
        h.q += t * (NUSED + 1) * FFE; h.d += t * (NUSED + 1) * 16; h.s += t * (NUSED + 1) * 16;
    }
    load_q8<NE>(x, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y;
    const bool shared = e == n_routed;
    const uint8_t *G, *U;
    int rb;
    if (shared) { G = gate_s; U = up_s; rb = rb_s; }
    else { const size_t off = (size_t)route->ids[e] * estride_r; G = gate_r + off; U = up_r + off; rb = rb_r; }
    int xv[2][8];
    float dd[2], ss[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int it = lane + 32 * i;
        const int4* p4 = (const int4*)(xq + it * 32);
        int4 a = p4[0], b = p4[1];
        xv[i][0] = a.x; xv[i][1] = a.y; xv[i][2] = a.z; xv[i][3] = a.w;
        xv[i][4] = b.x; xv[i][5] = b.y; xv[i][6] = b.z; xv[i][7] = b.w;
        dd[i] = xd[it]; ss[i] = xs[it];
    }
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int rl = warp * 4 + rr;
        const int r = blockIdx.x * 32 + rl;
        const uint8_t* gw = G + (size_t)r * rb;
        const uint8_t* uw = U + (size_t)r * rb;
        float ag = 0.f, au = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int it = lane + 32 * i;
            if (shared) { ag += dot_item<TS>(gw, it, xv[i], dd[i], ss[i]); au += dot_item<TS>(uw, it, xv[i], dd[i], ss[i]); }
            else { ag += dot_item<TR>(gw, it, xv[i], dd[i], ss[i]); au += dot_item<TR>(uw, it, xv[i], dd[i], ss[i]); }
        }
        ag = warp_sum(ag); au = warp_sum(au);
        if (lane == 0) hrow[rl] = siluf_(ag) * au;
    }
    __syncthreads();
    if (warp == 0) store_q8_block(h, e * 16 + blockIdx.x, hrow[lane]);
}

// expert down over pre-quantized h; same modes as k_moe_down.
template <int TR, int TS>
__global__ void __launch_bounds__(256) k_moe_down2(const uint8_t* down_r, int rb_r, size_t estride_r,
                                                   const uint8_t* down_s, int rb_s, const MoeRoute* route, int n_routed,
                                                   Q8 h, int mode, const float* ext, float* res, const float* inject,
                                                   float* out_partial) {
    constexpr int NIT = FFE / 32;
    __shared__ __align__(16) int8_t xq[(NUSED + 1) * FFE];
    __shared__ float xd[(NUSED + 1) * NIT], xs[(NUSED + 1) * NIT];
    __shared__ int ids_s[NUSED];
    __shared__ float w_s[NUSED + 1];
    {
        const int t = blockIdx.y;
        route += t; h.q += t * (NUSED + 1) * FFE; h.d += t * (NUSED + 1) * 16; h.s += t * (NUSED + 1) * 16;
        if (ext) ext += t * NE;
        if (res) res += t * HCD;
        if (inject) inject += t * 260;
        if (out_partial) out_partial += t * NE;
    }
    const bool do_r = mode & 1, do_s = mode & 2;
    const int e0 = do_r ? 0 : n_routed, e1 = do_s ? n_routed + 1 : n_routed;
    for (int i = threadIdx.x + e0 * FFE / 16; i < e1 * FFE / 16; i += 256) ((int4*)xq)[i] = ((const int4*)h.q)[i];
    for (int i = threadIdx.x + e0 * NIT; i < e1 * NIT; i += 256) { xd[i] = h.d[i]; xs[i] = h.s[i]; }
    if (threadIdx.x < NUSED) { ids_s[threadIdx.x] = route->ids[threadIdx.x]; w_s[threadIdx.x] = route->w[threadIdx.x]; }
    if (threadIdx.x == 0) w_s[NUSED] = route->shared_gate;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + warp;
    const int g = lane >> 4, it = lane & 15;
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < 5; ++u) {
        const int e = e0 + g + 2 * u;
        if (e < e1) {
            const bool shared = e == n_routed;
            const int4* p4 = (const int4*)(xq + e * FFE + it * 32);
            int4 a = p4[0], b = p4[1];
            int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            if (shared) acc += dot_item<TS>(down_s + (size_t)j * rb_s, it, xv, xd[e * NIT + it], xs[e * NIT + it]) * w_s[NUSED];
            else acc += dot_item<TR>(down_r + ids_s[e] * estride_r + (size_t)j * rb_r, it, xv, xd[e * NIT + it], xs[e * NIT + it]) * w_s[e];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if (mode & 4) acc += ext[j];
        if (res) {
#pragma unroll
            for (int s = 0; s < HC; ++s) res[s * NE + j] += acc * 2.f * sigmoidf_(inject[s]);
        } else {
            out_partial[j] = acc;
        }
    }
}

// ============================================================================ cross-GPU exchange through mapped host memory
struct alignas(128) XchSlot {
    int8_t xq[NE];
    float xd[64], xs[64];
    MoeRoute route;
    alignas(16) float out[NE];
    unsigned int seq_in;
    unsigned int pad0[31];
    unsigned int seq_out;
    unsigned int pad1[31];
};
DEVI unsigned int ld_acquire_sys(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
DEVI void st_release_sys(unsigned int* p, unsigned int v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEVI bool spin_until(const unsigned int* flag, unsigned int want, unsigned int* err) {
    const long long t0 = clock64();
    while (ld_acquire_sys(flag) != want) {
        if (clock64() - t0 > (1ll << 32)) { atomicExch(err, want); return false; }
        __nanosleep(64);
    }
    return true;
}
// GPU0 -> slot: x (quantized) and the route, then the flag
__global__ void k_xsend(Q8 x, const MoeRoute* route, XchSlot* slot, const unsigned int* step, int il) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    for (int i = threadIdx.x; i < NE / 16; i += blockDim.x) ((int4*)slot->xq)[i] = ((const int4*)x.q)[i];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) { slot->xd[i] = x.d[i]; slot->xs[i] = x.s[i]; }
    if (threadIdx.x < (int)(sizeof(MoeRoute) / 4)) ((unsigned int*)&slot->route)[threadIdx.x] = ((const unsigned int*)route)[threadIdx.x];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys(&slot->seq_in, seq);
}
// GPU1: wait for the slot, copy it to device buffers
__global__ void k_xrecv(XchSlot* slot, const unsigned int* step, int il, Q8 x, MoeRoute* route, unsigned int* err) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) ok = spin_until(&slot->seq_in, seq, err);
    __syncthreads();
    for (int i = threadIdx.x; i < NE / 16; i += blockDim.x) ((int4*)x.q)[i] = __ldcv((const int4*)slot->xq + i);
    for (int i = threadIdx.x; i < 64; i += blockDim.x) { x.d[i] = __ldcv(slot->xd + i); x.s[i] = __ldcv(slot->xs + i); }
    if (threadIdx.x < (int)(sizeof(MoeRoute) / 4)) ((unsigned int*)route)[threadIdx.x] = __ldcv((const unsigned int*)&slot->route + threadIdx.x);
}
// GPU1: partial result -> slot, flag
__global__ void k_xreply(const float* part, XchSlot* slot, const unsigned int* step, int il) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    for (int i = threadIdx.x; i < NE / 4; i += blockDim.x) ((float4*)slot->out)[i] = ((const float4*)part)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys(&slot->seq_out, seq);
}
// GPU0: wait for the reply, copy it to ext
__global__ void k_xwait(XchSlot* slot, const unsigned int* step, int il, float* ext, unsigned int* err) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) ok = spin_until(&slot->seq_out, seq, err);
    __syncthreads();
    for (int i = threadIdx.x; i < NE / 4; i += blockDim.x) ((float4*)ext)[i] = __ldcv((const float4*)slot->out + i);
}

// ============================================================================ QSA (sparse attention indexer)
constexpr int QSA_TOPB = 512;                    // pooled blocks kept (budget 2048 tokens / 4)
constexpr int QSA_SEL = QSA_TOPB * 4 + 3;        // selected positions: top blocks + tail
DEVI unsigned int f2key(float f) {               // order-preserving float -> uint
    const unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// BF16 GEMV gated on the position: skipped (writes nothing) while (pos+1)/4 <= min_blocks
__global__ void __launch_bounds__(256) k_gemv_bf16_gated(const __nv_bfloat16* W, int rows, int K, const float* x, float* y,
                                                         const int* pos_p, int min_blocks) {
    x += blockIdx.y * K; y += blockIdx.y * rows;
    if (min_blocks >= 0 && (*pos_p + (int)blockIdx.y + 1) / 4 <= min_blocks) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const __nv_bfloat16* w = W + (size_t)r * K;
    float acc = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 u = *(const uint4*)(w + k);
        const __nv_bfloat16* wb = (const __nv_bfloat16*)&u;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += __bfloat162float(wb[i]) * x[k + i];
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}
// rotate the first n_rot dims (neox halves) of a 128-wide vector held one value per thread (128 threads)
DEVI float rope128(float x, float* xs, int t, int pos, float base, int n_rot) {
    xs[t] = x;
    __syncthreads();
    float y = x;
    const int half = n_rot / 2;
    if (t < n_rot) {
        const int i = t < half ? t : t - half;
        const float theta = (float)pos * powf(base, -2.f * (float)i / (float)n_rot);
        float sn, cs; sincosf(theta, &sn, &cs);
        y = t < half ? xs[t] * cs - xs[t + half] * sn : xs[t - half] * sn + xs[t] * cs;
    }
    __syncthreads();
    return y;
}
DEVI float rms128(float x, float* red, int t) {
    float sq = warp_sum(x * x);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    const float r = rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.f + 1e-6f);
    __syncthreads();
    return r;
}
// decode: store the raw indexer key, pool a block when it completes, prepare the indexer query (gated).
// grid 5 blocks x 128: block 0..3 = query heads, block 4 = key/pool
template <typename PT>
__global__ void __launch_bounds__(128) k_idx_prep(const float* qraw, const float* kraw, const float* qn_w, const float* kn_w,
                                                  float eps, float base, int n_rot, const int* pos_p, __half* raw_cache,
                                                  PT* pool_cache, float* qout, bool pool = true) {
    __shared__ float xs[128], red[4];
    const int b = blockIdx.x, t = threadIdx.x;
    qraw += blockIdx.y * 512; kraw += blockIdx.y * 128; qout += blockIdx.y * 512;
    const int pos = *pos_p + blockIdx.y;
    if (b < 4) {
        if ((pos + 1) / 4 <= QSA_TOPB) return;
        const float x = qraw[b * 128 + t];
        const float r = rms128(x, red, t);
        qout[b * 128 + t] = rope128(x * r * qn_w[t], xs, t, pos, base, n_rot);
        return;
    }
    const float k = kraw[t];
    raw_cache[(size_t)pos * 128 + t] = __float2half(k);
    if (!pool || (pos + 1) % 4 != 0) return;
    const int blk = pos / 4;
    float m = k;
    for (int i = 1; i < 4; ++i) m += __half2float(raw_cache[(size_t)(pos - i) * 128 + t]);
    m = __half2float(__float2half(k)) + (m - k);  // the current key as stored (f16), like the cached members
    m *= 0.25f;
    const float r = rms128(m, red, t);
    pool_put(pool_cache, (size_t)blk * 128 + t, rope128(m * r * kn_w[t], xs, t, blk * 4, base, n_rot));
    (void)eps;
}
// decode: scores of the visible blocks (gated). grid ceil(max_blocks/128) x 128
template <typename PT>
__global__ void __launch_bounds__(128) k_qsa_score(const float* q, const PT* pool_cache, const int* pos_p, float* scores,
                                                   int ld = 0) {
    __shared__ float qs[512];
    q += blockIdx.y * 512; scores += (size_t)blockIdx.y * ld;
    const int pos = *pos_p + blockIdx.y, nv = (pos + 1) / 4;
    if (nv <= QSA_TOPB) return;
    const int b = blockIdx.x * 128 + threadIdx.x;
    if (blockIdx.x * 128 >= nv) return;
    for (int i = threadIdx.x; i < 512; i += 128) qs[i] = q[i];
    __syncthreads();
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
    scores[b] = s * 0.08838834764831845f;  // 1/sqrt(128)
}
// top-512 blocks of n scores by radix select, then the position list (blocks' members + tail). One block of 1024.
// Writes nsel (0 = dense) and sel[QSA_SEL].
DEVI void qsa_select_block(const float* scores, int n, int pos, int* sel, int* nsel_out) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int prefix, prefix_mask, need;
    __shared__ int cnt_gt, cnt_eq;
    const int tid = threadIdx.x, nt = blockDim.x;
    if (tid == 0) { prefix = 0; prefix_mask = 0; need = QSA_TOPB; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += nt) {
            const unsigned int k = f2key(scores[i]);
            if ((k & prefix_mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int acc = 0;
            int d = 255;
            for (; d >= 0; --d) { if (acc + hist[d] >= need) break; acc += hist[d]; }
            if (d < 0) d = 0;
            need -= acc;
            prefix |= (unsigned int)d << shift;
            prefix_mask |= 255u << shift;
        }
        __syncthreads();
    }
    // prefix = threshold key; take every key > threshold and the first `need` keys == threshold (index order)
    if (tid == 0) { cnt_gt = 0; cnt_eq = 0; }
    __syncthreads();
    const unsigned int thr = prefix;
    for (int i0 = 0; i0 < n; i0 += nt) {
        const int i = i0 + tid;
        unsigned int k = i < n ? f2key(scores[i]) : 0u;
        const bool gt = i < n && k > thr, eq = i < n && k == thr;
        // both lists in index order (warp-ballot prefix per chunk), so the selection, and the order attention visits
        // it in, are the same on every run
        const unsigned int bal = __ballot_sync(0xffffffffu, eq), balg = __ballot_sync(0xffffffffu, gt);
        __shared__ int warp_eq[32], warp_gt[32];
        if ((tid & 31) == 0) { warp_eq[tid >> 5] = __popc(bal); warp_gt[tid >> 5] = __popc(balg); }
        __syncthreads();
        if (gt) {
            int before = 0;
            for (int w = 0; w < (tid >> 5); ++w) before += warp_gt[w];
            before += __popc(balg & ((1u << (tid & 31)) - 1));
            const int s = cnt_gt + before;
            for (int m = 0; m < 4; ++m) sel[s * 4 + m] = i * 4 + m;
        }
        if (eq) {
            int before = 0;
            for (int w = 0; w < (tid >> 5); ++w) before += warp_eq[w];
            before += __popc(bal & ((1u << (tid & 31)) - 1));
            const int r = cnt_eq + before;
            if (r < (int)need) {
                const int s = QSA_TOPB - (int)need + r;  // ties fill the slots after the strictly-greater ones
                for (int m = 0; m < 4; ++m) sel[s * 4 + m] = i * 4 + m;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int te = 0, tg = 0;
            for (int w = 0; w < (nt + 31) / 32; ++w) { te += warp_eq[w]; tg += warp_gt[w]; }
            cnt_eq += te; cnt_gt += tg;
        }
        __syncthreads();
    }
    const int n_tail = (pos + 1) % 4;
    if (tid < n_tail) sel[QSA_TOPB * 4 + tid] = pos - tid;
    if (tid == 0) *nsel_out = QSA_TOPB * 4 + n_tail;
}
__global__ void __launch_bounds__(1024) k_qsa_topk(const float* scores, const int* pos_p, int* sel, int* nsel, int min_blocks,
                                                    int ld = 0) {
    scores += (size_t)blockIdx.x * ld; sel += blockIdx.x * QSA_SEL; nsel += blockIdx.x;
    const int pos = *pos_p + blockIdx.x, nv = (pos + 1) / 4;
    if (nv <= min_blocks) { if (threadIdx.x == 0) *nsel = 0; return; }
    qsa_select_block(scores, nv, pos, sel, nsel);
}
// decode attention over either all positions (nsel == 0) or the selected list (KT: cache type, see kv_get8)
template <typename KT>
__global__ void __launch_bounds__(256) k_attn_sel(const float* q, const KT* kc, const KT* vc, const __half* ksc,
                                                  const __half* vsc, const int* pos_p, const int* sel,
                                                  const int* nsel_p, float scale, float* part_m, float* part_l,
                                                  float* part_o) {
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kvh * 8 + warp;
    {
        const int t = blockIdx.z;
        q += t * 4096; sel += t * QSA_SEL; nsel_p += t;
        part_m += t * 16 * ATT_NSPLIT; part_l += t * 16 * ATT_NSPLIT; part_o += (size_t)t * 16 * ATT_NSPLIT * 256;
    }
    const int nsel = *nsel_p;
    const int n = nsel > 0 ? nsel : *pos_p + (int)blockIdx.z + 1;
    const int chunk = (n + ATT_NSPLIT - 1) / ATT_NSPLIT;
    const int k0 = sp * chunk, k1 = min(n, k0 + chunk);
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[h * 256 + lane * 8 + i] * scale;
    float m = -INFINITY, l = 0.f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int ii = k0; ii < k1; ++ii) {
        const int kk = nsel > 0 ? sel[ii] : ii;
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
    if (lane == 0) { part_m[h * ATT_NSPLIT + sp] = m; part_l[h * ATT_NSPLIT + sp] = l; }
#pragma unroll
    for (int i = 0; i < 8; ++i) part_o[((size_t)h * ATT_NSPLIT + sp) * 256 + lane * 8 + i] = acc[i];
}
