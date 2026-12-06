// Multi-token decode ("verify") kernels for speculative decoding with the MTP draft head, and the MTP's own kernels.
// A verify pass runs NT <= NTV tokens (the last accepted token plus drafts) through the trunk in one pass. Per token
// every result is computed with the same arithmetic, in the same order, as the single-token decode kernels, so a
// verify of N tokens gives the same numbers as N decode steps.
#pragma once
#include "kernels_prefill.cuh"

constexpr int NTV = 4;       // max tokens per verify pass (1 + max drafts)
constexpr int KVS = 8256;    // per token per GDN layer saved for the commit: k[32][128] v[32][128] g[32] beta[32]

// ============================================================================ weight items loaded once, dotted with NT vectors
// WI<T>::dot reproduces dot_item<T> bit for bit (same integer sums, same float expression).
template <int T> struct WI;
template <> struct WI<T_Q8R_ID> {
    float d; int4 a, c;
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 272;
        const int sub = item & 7;
        d = __half2float(*(const __half*)(b + 2 * sub));
        const int4* q4 = (const int4*)(b + 16 + 32 * sub);
        a = q4[0]; c = q4[1];
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
        s = dp4a(a.x, xq[0], s); s = dp4a(a.y, xq[1], s); s = dp4a(a.z, xq[2], s); s = dp4a(a.w, xq[3], s);
        s = dp4a(c.x, xq[4], s); s = dp4a(c.y, xq[5], s); s = dp4a(c.z, xq[6], s); s = dp4a(c.w, xq[7], s);
        return __fmul_rn(d * xd, (float)s);
    }
};
template <> struct WI<12> {  // Q4_K
    float d, dmin; int sc, m; int q[8];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 144;
        const int j = item & 7;
        d = h2f(b); dmin = h2f(b + 2);
        scale_min_k4(j, b + 4, sc, m);
        const int4* qs4 = (const int4*)(b + 16 + 32 * (j >> 1));
        const int4 qa = qs4[0], qb = qs4[1];
        const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int sh = 4 * (j & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = (qv[i] >> sh) & 0x0F0F0F0F;
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = dp4a(q[i], xq[i], s);
        return __fmaf_rn(d * (float)sc * xd, (float)s, -(dmin * (float)m * xs));
    }
};
template <> struct WI<13> {  // Q5_K
    float d, dmin; int sc, m; int q[8];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 176;
        const int j = item & 7;
        d = h2f(b); dmin = h2f(b + 2);
        scale_min_k4(j, b + 4, sc, m);
        const int4* qh4 = (const int4*)(b + 16);
        const int4* qs4 = (const int4*)(b + 48 + 32 * (j >> 1));
        const int4 ha = qh4[0], hb = qh4[1], qa = qs4[0], qb = qs4[1];
        const int hv[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
        const int qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
        const int sh = 4 * (j & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = ((qv[i] >> sh) & 0x0F0F0F0F) | (((hv[i] >> j) & 0x01010101) << 4);
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = dp4a(q[i], xq[i], s);
        return __fmaf_rn(d * (float)sc * xd, (float)s, -(dmin * (float)m * xs));
    }
};
template <> struct WI<14> {  // Q6_K
    float d; float sc0, sc1; int q[8];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 210;
        const int it = item & 7;
        const int n = it >> 2, mm = it & 3;
        const uint8_t* ql = b + n * 64 + ((mm & 1) ? 32 : 0);
        const uint8_t* qh = b + 128 + n * 32;
        const int8_t* scs = (const int8_t*)(b + 192) + n * 8 + 2 * mm;
        d = h2f(b + 208);
        sc0 = (float)scs[0]; sc1 = (float)scs[1];
        const int shl = (mm >= 2) ? 4 : 0;
        const int shh = 2 * mm;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lo = (ld_b2(ql + 4 * i) >> shl) & 0x0F0F0F0F;
            int hi = ((ld_b2(qh + 4 * i) >> shh) & 0x03030303) << 4;
            q[i] = __vsubss4(lo | hi, 0x20202020);
        }
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { if (i < 4) s0 = dp4a(q[i], xq[i], s0); else s1 = dp4a(q[i], xq[i], s1); }
        return __fmul_rn(d * xd, __fmaf_rn(sc0, (float)s0, __fmul_rn(sc1, (float)s1)));
    }
};
template <> struct WI<23> {  // IQ4_XS
    float d; int ls; int vx[4], vy[4];
    DEVI void load(const uint8_t* row, int item) {
        const uint8_t* b = row + (item >> 3) * 136;
        const int ib = item & 7;
        d = h2f(b);
        const uint16_t sh = (uint16_t)b[2] | ((uint16_t)b[3] << 8);
        ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const uint8_t* qs = b + 8 + 16 * ib;
        const uint32_t* t32 = (const uint32_t*)kvalues_iq4nl_c;
#pragma unroll
        for (int i = 0; i < 4; ++i) { int2 v = nib_table16(ld_b4(qs + 4 * i), t32); vx[i] = v.x; vy[i] = v.y; }
    }
    DEVI float dot(const int* xq, float xd, float xs) const {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { s = dp4a(vx[i], xq[i], s); s = dp4a(vy[i], xq[i + 4], s); }
        return __fmul_rn(d * (float)(ls - 32) * xd, (float)s);
    }
};

template <int T, int NT, int K>
DEVI void dot_n(const uint8_t* wrow, int it, const int8_t* xq, const float* xd, const float* xs, float* acc) {
    WI<T> w;
    w.load(wrow, it);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int4* p4 = (const int4*)(xq + t * K + it * 32);
        int4 a = p4[0], b = p4[1];
        int xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        acc[t] += w.dot(xv, xd[t * (K / 32) + it], xs[t * (K / 32) + it]);
    }
}
template <int K, int NT, int T0, int T1, int T2>
DEVI void seg_dot_v(const Segs& segs, int row, int gl, const int8_t* xq, const float* xd, const float* xs, int& out_idx,
                    float* acc) {
    constexpr int NB = K / 32;
    constexpr int LPR = NB >= 32 ? 32 : NB;
    constexpr int IPL = NB / LPR;
    int si = 0, r = row;
    while (si < segs.n - 1 && r >= segs.s[si].rows) { r -= segs.s[si].rows; ++si; }
    const Seg& sg = segs.s[si];
    out_idx = sg.out_off + r;
    const uint8_t* wrow = sg.W + (size_t)r * sg.row_bytes;
#pragma unroll
    for (int i = 0; i < IPL; ++i) {
        const int it = gl + i * LPR;
        if (si == 0) dot_n<T0, NT, K>(wrow, it, xq, xd, xs, acc);
        else if (si == 1) dot_n<T1, NT, K>(wrow, it, xq, xd, xs, acc);
        else dot_n<T2, NT, K>(wrow, it, xq, xd, xs, acc);
    }
}

struct OutStoreV {  // y[t][r]
    float* y;
    int ld;
    float scale;
    DEVI void operator()(int t, int r, float v) const { y[(size_t)t * ld + r] = v * scale; }
};
struct OutCombineV {  // res[t][s][j] += v * 2 sigmoid(inject[t][s]), inject rows 260 apart
    float* res;
    const float* inject;
    DEVI void operator()(int t, int j, float v) const {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float* r = res + t * HCD + s * NE + j;
            *r = __fmaf_rn(v * 2.f, sigmoidf_(inject[t * 260 + s]), *r);  // as OutCombine
        }
    }
};

// NT pre-quantized input rows (Q8B, K each); the weights are read once per block of rows.
template <int K, int NT, int T0, int T1, int T2, class Out>
__global__ void __launch_bounds__(256) k_gemvq_v(Segs segs, int rows_total, Q8B in, Out out) {
    using S = GemvShape<K>;
    __shared__ __align__(16) int8_t xq[NT * K];
    __shared__ float xd[NT * S::NB], xs[NT * S::NB];
    load_q8<NT * K>(Q8{in.q, in.d, in.s}, xq, xd, xs);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane / S::LPR, gl = lane % S::LPR;
    const int row0 = ((blockIdx.x * 8 + warp) * S::RPW + g) * S::RW;
    float acc[S::RW][NT];
    int oi[S::RW];
#pragma unroll
    for (int q = 0; q < S::RW; ++q) {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[q][t] = 0.f;
        oi[q] = 0;
        const int row = row0 + q;
        if (row < rows_total) seg_dot_v<K, NT, T0, T1, T2>(segs, row, gl, xq, xd, xs, oi[q], acc[q]);
    }
#pragma unroll
    for (int q = 0; q < S::RW; ++q) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float v = acc[q][t];
            if constexpr (S::LPR == 32) v = warp_sum(v);
            else v = group_sum<S::LPR>(v);
            if (row0 + q < rows_total && gl == 0) out(t, oi[q], v);
        }
    }
}

// BF16 weights, NT float inputs (x rows xld apart), y[t][rows]; per token the same sum as k_gemv_float<true>
template <int NT>
__global__ void __launch_bounds__(256) k_gemv_bf16_v(const void* W, int rows, int K, const float* x, int xld, float* y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.f;
    const __nv_bfloat16* w = (const __nv_bfloat16*)W + (size_t)r * K;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 u = *(const uint4*)(w + k);
        const __nv_bfloat16* wb = (const __nv_bfloat16*)&u;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t] += __bfloat162float(wb[i]) * x[(size_t)t * xld + k + i];
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * rows + r] = v;
    }
}

// PLE gated conv for NT consecutive tokens (thread per channel, tokens in order: same as NT k_ple_apply launches)
__global__ void k_ple_apply_v(const float* value, const float* st, const float* ncv, const float* conv_w, float* ring,
                              float* res, const int* pos_p, float eps, int NT) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = c / NE, j = c % NE;
    for (int t = 0; t < NT; ++t) {
        const int pos = *pos_p + t;
        const float gate = st[t * 8 + s];
        const float gated = value[t * NE + j] * gate;
        const float rstd = rsqrtf(gate * gate * st[t * 8 + 4] + eps);
        const float nrm = gated * rstd * ncv[c];
        float acc = conv_w[c * 4 + 3] * nrm;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int p = pos - (3 - k) * 3;
            if (p >= 0) acc += conv_w[c * 4 + k] * ring[(p & 15) * HCD + c];
        }
        ring[(pos & 15) * HCD + c] = nrm;
        res[t * HCD + c] += gated + siluf_(acc);
    }
}

// ============================================================================ gated DeltaNet over NT tokens
// Like k_gdn, token by token. The state after token 0 and token 0's conv input are written (token 0 is always
// accepted); later tokens only produce outputs, and their normalized k, conv'd v, g and beta go to kvs for k_gdn_commit.
// qkvz: [NT][12352] (ba at +12288); o: [NT][4096]; kvs: [NT][KVS]
__global__ void __launch_bounds__(128) k_gdn_v(const float* qkvz, const float* conv_w, float* ring, const float* dt_bias,
                                               const float* ssm_a, float* S, float* o, float* kvs, const int* pos_p,
                                               int NT, float eps) {
    const int h = blockIdx.x, c = blockIdx.y;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos0 = *pos_p;
    __shared__ float qs[128], ks[128], red[4][32];
    __shared__ float vs[32];
    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];

    for (int tok = 0; tok < NT; ++tok) {
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        const float* ba = x + 12288;
        auto conv = [&](int ch, float xv) -> float {
            const float* w = conv_w + ch * 4;
            float acc = w[3] * xv;
#pragma unroll
            for (int i = 1; i <= 3; ++i) {
                const int p = pos - i;
                if (p >= 0) acc += w[3 - i] * (p >= pos0 ? qkvz[(size_t)(p - pos0) * 12352 + ch] : ring[(p & 3) * 8192 + ch]);
            }
            return siluf_(acc);
        };
        {
            const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
            const float xq_ = x[chq], xk_ = x[chk];
            float qv = conv(chq, xq_), kv = conv(chk, xk_);
            qs[t] = qv; ks[t] = kv;
            if (tok == 0 && h < 16 && c == 0) { ring[(pos & 3) * 8192 + chq] = xq_; ring[(pos & 3) * 8192 + chk] = xk_; }
        }
        if (t < 32) {
            const int chv = 4096 + h * 128 + c * 32 + t;
            const float xv_ = x[chv];
            vs[t] = conv(chv, xv_);
            if (tok == 0) ring[(pos & 3) * 8192 + chv] = xv_;
        }
        __syncthreads();
        {
            float a = qs[t] * qs[t], b = ks[t] * ks[t];
            a = warp_sum(a); b = warp_sum(b);
            if (lane == 0) { red[warp][0] = a; red[warp][1] = b; }
            __syncthreads();
            float sq = red[0][0] + red[1][0] + red[2][0] + red[3][0];
            float sk = red[0][1] + red[1][1] + red[2][1] + red[3][1];
            __syncthreads();
            qs[t] = qs[t] * rsqrtf(sq + eps) * rsqrtf(128.f);
            ks[t] = ks[t] * rsqrtf(sk + eps);
        }
        __syncthreads();
        const float beta = sigmoidf_(ba[h]);
        const float alpha = ba[32 + h] + dt_bias[h];
        const float sp = alpha > 20.f ? alpha : log1pf(__expf(alpha));
        const float g = __expf(sp * ssm_a[h]);
        if (tok > 0) {  // what the commit needs
            float* kv_ = kvs + (size_t)tok * KVS;
            if (c == 0) kv_[h * 128 + t] = ks[t];
            if (warp == 0) kv_[4096 + h * 128 + col] = vs[lane];
            if (c == 0 && t == 0) { kv_[8192 + h] = g; kv_[8224 + h] = beta; }
        }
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
            float sn = g * sreg[r] + ks[warp * 32 + r] * delta;
            sreg[r] = sn;
            op += sn * qs[warp * 32 + r];
        }
        if (tok == 0) {
#pragma unroll
            for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
        }
        __syncthreads();
        red[warp][lane] = op;
        __syncthreads();
        if (warp == 0) o[(size_t)tok * 4096 + h * 128 + col] = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
        __syncthreads();
    }
}

// Apply the accepted drafts (tokens 1..a of the last verify) to every GDN layer's state and conv ring.
// grid (32 heads, 4 column chunks, n_gdn layers), block 128. acc[0] = a.
__global__ void __launch_bounds__(128) k_gdn_commit(float* S_all, float* ring_all, const float* qkvz_all, const float* kvs_all,
                                                    const int* acc, const int* pos_p) {
    const int a = acc[0];
    if (a <= 0) return;
    const int h = blockIdx.x, c = blockIdx.y, l = blockIdx.z;
    const int kh = h & 15;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int pos0 = *pos_p;
    float* S = S_all + (size_t)l * 32 * 16384;
    float* ring = ring_all + (size_t)l * 4 * 8192;
    const float* qkvz = qkvz_all + (size_t)l * NTV * 12352;
    const float* kvs = kvs_all + (size_t)l * NTV * KVS;
    __shared__ float ks[128], vs[32], red[4][32];
    const int col = c * 32 + lane;
    float* Sp = S + (size_t)h * 16384 + (size_t)(warp * 32) * 128 + col;
    float sreg[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) sreg[r] = Sp[r * 128];
    for (int tok = 1; tok <= a; ++tok) {
        const float* kv_ = kvs + (size_t)tok * KVS;
        ks[t] = kv_[h * 128 + t];
        if (t < 32) vs[t] = kv_[4096 + h * 128 + c * 32 + t];
        const float g = kv_[8192 + h], beta = kv_[8224 + h];
        __syncthreads();
        float kvp = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) kvp += sreg[r] * ks[warp * 32 + r];
        red[warp][lane] = kvp;
        __syncthreads();
        const float kvj = g * (red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane]);
        const float delta = (vs[lane] - kvj) * beta;
#pragma unroll
        for (int r = 0; r < 32; ++r) sreg[r] = g * sreg[r] + ks[warp * 32 + r] * delta;
        // conv inputs of this position into the ring (same channel ownership as k_gdn)
        const int pos = pos0 + tok;
        const float* x = qkvz + (size_t)tok * 12352;
        if (h < 16 && c == 0) {
            const int chq = kh * 128 + t, chk = 2048 + kh * 128 + t;
            ring[(pos & 3) * 8192 + chq] = x[chq];
            ring[(pos & 3) * 8192 + chk] = x[chk];
        }
        if (t < 32) { const int chv = 4096 + h * 128 + c * 32 + t; ring[(pos & 3) * 8192 + chv] = x[chv]; }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) Sp[r * 128] = sreg[r];
}

// QSA indexer: pool the blocks completed by the NT tokens (after k_idx_prep wrote every raw key; pool = false there).
// Same arithmetic as the pooling in k_idx_prep (the current key in fp32 from kraw). grid NT x 128.
template <typename PT>
__global__ void __launch_bounds__(128) k_idx_pool_v(const float* kraw, const float* kn_w, float base, int n_rot,
                                                    const int* pos_p, const __half* raw_cache, PT* pool_cache) {
    __shared__ float xs[128], red[4];
    const int t = threadIdx.x;
    const int pos = *pos_p + blockIdx.x;
    if ((pos + 1) % 4 != 0) return;
    const float k = kraw[blockIdx.x * 128 + t];
    const int blk = pos / 4;
    float m = k;
    for (int i = 1; i < 4; ++i) m += __half2float(raw_cache[(size_t)(pos - i) * 128 + t]);
    m = __half2float(__float2half(k)) + (m - k);
    m *= 0.25f;
    const float r = rms128(m, red, t);
    pool_put(pool_cache, (size_t)blk * 128 + t, rope128(m * r * kn_w[t], xs, t, blk * 4, base, n_rot));
}

// ============================================================================ cross-GPU exchange, NT tokens
struct alignas(128) XchSlotV {
    int8_t xq[NTV * NE];
    float xd[NTV * 64], xs[NTV * 64];
    MoeRoute route[NTV];
    alignas(16) float out[NTV * NE];
    unsigned int seq_in;
    unsigned int pad0[31];
    unsigned int seq_out;
    unsigned int pad1[31];
};
__global__ void k_xsend_v(Q8 x, const MoeRoute* route, XchSlotV* slot, const unsigned int* step, int il, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    for (int i = threadIdx.x; i < NT * NE / 16; i += blockDim.x) ((int4*)slot->xq)[i] = ((const int4*)x.q)[i];
    for (int i = threadIdx.x; i < NT * 64; i += blockDim.x) { slot->xd[i] = x.d[i]; slot->xs[i] = x.s[i]; }
    const int nw = NT * (int)(sizeof(MoeRoute) / 4);
    for (int i = threadIdx.x; i < nw; i += blockDim.x) ((unsigned int*)slot->route)[i] = ((const unsigned int*)route)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys(&slot->seq_in, seq);
}
__global__ void k_xrecv_v(XchSlotV* slot, const unsigned int* step, int il, Q8 x, MoeRoute* route, unsigned int* err, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) ok = spin_until(&slot->seq_in, seq, err);
    __syncthreads();
    for (int i = threadIdx.x; i < NT * NE / 16; i += blockDim.x) ((int4*)x.q)[i] = __ldcv((const int4*)slot->xq + i);
    for (int i = threadIdx.x; i < NT * 64; i += blockDim.x) { x.d[i] = __ldcv(slot->xd + i); x.s[i] = __ldcv(slot->xs + i); }
    const int nw = NT * (int)(sizeof(MoeRoute) / 4);
    for (int i = threadIdx.x; i < nw; i += blockDim.x) ((unsigned int*)route)[i] = __ldcv((const unsigned int*)slot->route + i);
}
__global__ void k_xreply_v(const float* part, XchSlotV* slot, const unsigned int* step, int il, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    for (int i = threadIdx.x; i < NT * NE / 4; i += blockDim.x) ((float4*)slot->out)[i] = ((const float4*)part)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys(&slot->seq_out, seq);
}
__global__ void k_xwait_v(XchSlotV* slot, const unsigned int* step, int il, float* ext, unsigned int* err, int NT) {
    const unsigned int seq = (*step) * 64u + (unsigned)il + 1u;
    __shared__ bool ok;
    if (threadIdx.x == 0) ok = spin_until(&slot->seq_out, seq, err);
    __syncthreads();
    for (int i = threadIdx.x; i < NT * NE / 4; i += blockDim.x) ((float4*)ext)[i] = __ldcv((const float4*)slot->out + i);
}

// ============================================================================ MTP head
DEVI int argmax_id(unsigned long long k) { return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu)); }

// the MTP input of one row: x_s = [enorm(e) ; hnorm(h)_s] (4096) for the 4 hc streams, quantized as 4 rows of a Q8B.
// e: 2048 floats in shared memory (filled by the caller), h: the 8192-float hc residual of the previous position.
DEVI void mtp_prep_core(const float* e, const float* h, const float* enorm_w, const float* hnorm_w, float eps, Q8B out,
                        int row, int s) {
    __shared__ float red[8], rr[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float se = 0.f, sh = 0.f;
    for (int k = tid; k < NE; k += 256) { se += e[k] * e[k]; const float v = h[s * NE + k]; sh += v * v; }
    se = warp_sum(se); sh = warp_sum(sh);
    if (lane == 0) red[warp] = se;
    __syncthreads();
    if (tid == 0) { float a = 0; for (int w = 0; w < 8; ++w) a += red[w]; rr[0] = rsqrtf(a / NE + eps); }
    __syncthreads();
    if (lane == 0) red[warp] = sh;
    __syncthreads();
    if (tid == 0) { float a = 0; for (int w = 0; w < 8; ++w) a += red[w]; rr[1] = rsqrtf(a / NE + eps); }
    __syncthreads();
    const Q8 o{out.q + (size_t)row * 4096, out.d + (size_t)row * 128, out.s + (size_t)row * 128};
    for (int b = warp; b < 128; b += 8) {
        float v;
        if (b < 64) { const int k = b * 32 + lane; v = e[k] * rr[0] * enorm_w[k]; }
        else { const int k = (b - 64) * 32 + lane; v = h[s * NE + k] * rr[1] * hnorm_w[s * NE + k]; }
        store_q8_block(o, b, v);
    }
}
// decode row: token from *tok_p, embedding dequantized from the Q5_K table (host-mapped). grid 4 (streams) x 256.
__global__ void __launch_bounds__(256) k_mtp_prep(const uint8_t* emb_tab, int row_bytes, const int* tok_p, const float* h,
                                                  const float* enorm_w, const float* hnorm_w, float eps, Q8B out) {
    __shared__ float e[NE];
    const uint8_t* rowp = emb_tab + (size_t)(*tok_p) * row_bytes;
    for (int v = threadIdx.x; v < NE; v += 256) {  // Q5_K dequant, as dequantize_row_q5_K
        const uint8_t* b = rowp + (v >> 8) * 176;
        const int w = v & 255, j = w >> 5, l = w & 31;
        int sc, m; scale_min_k4(j, b + 4, sc, m);
        const float d1 = h2f(b) * sc, m1 = h2f(b + 2) * m;
        const uint8_t ql = b[48 + (j >> 1) * 32 + l];
        const int q = ((j & 1) ? (ql >> 4) : (ql & 0xF)) + ((b[16 + l] >> j) & 1 ? 16 : 0);
        e[v] = d1 * q - m1;
    }
    __syncthreads();
    mtp_prep_core(e, h, enorm_w, hnorm_w, eps, out, blockIdx.x, blockIdx.x);
}
// prefill rows: e[t] from the chunk's dequantized embeddings, h = previous final residual (hprev for t = 0).
// grid (4 streams, T) x 256 -> rows t*4+s
__global__ void __launch_bounds__(256) k_mtp_prep_b(const float* emb, const float* res, const float* hprev,
                                                    const float* enorm_w, const float* hnorm_w, float eps, Q8B out) {
    __shared__ float e[NE];
    const int t = blockIdx.y, s = blockIdx.x;
    for (int v = threadIdx.x; v < NE; v += 256) e[v] = emb[(size_t)t * NE + v];
    __syncthreads();
    const float* h = t == 0 ? hprev : res + (size_t)(t - 1) * HCD;
    mtp_prep_core(e, h, enorm_w, hnorm_w, eps, out, t * 4 + s, s);
}

// after a verify pass: accepted drafts a, bonus token b, positions of the MTP rows, the residual the draft starts from.
// io[0] = a, io[1] = b, io[2 + j] = draft j (written later). cpos[i]: catch-up row i (1..NT-1) position or a scratch
// slot past max_ctx when rejected; dpos[j]: draft row j position.
__global__ void k_accept(const unsigned long long* best, const int* toks, int NT, const float* res_v, int* io, int* cpos,
                         int* dpos, float* mtp_h, float* mtp_hprev, const int* pos_p, int max_ctx) {
    __shared__ int a_s;
    if (threadIdx.x == 0) {
        int a = 0;
        while (a < NT - 1 && argmax_id(best[a]) == toks[a + 1]) ++a;
        const int pos = *pos_p;
        io[0] = a; io[1] = argmax_id(best[a]);
        for (int i = 1; i < NTV; ++i) cpos[i] = i <= a ? pos + i : max_ctx + i;
        for (int j = 0; j < NTV; ++j) dpos[j] = pos + a + 1 + j;
        a_s = a;
    }
    __syncthreads();
    const float* src = res_v + (size_t)a_s * HCD;
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) { const float v = src[i]; mtp_h[i] = v; mtp_hprev[i] = v; }
}
// after draft row j: the drafted token, and the MTP residual as the next row's h
__global__ void k_draft_store(const unsigned long long* best, int j, int* drafts, int* io, const float* res_m, float* mtp_h) {
    if (threadIdx.x == 0) { const int id = argmax_id(*best); drafts[j] = id; io[2 + j] = id; }
    for (int i = threadIdx.x; i < HCD; i += blockDim.x) mtp_h[i] = res_m[i];
}
__global__ void k_copy_f(const float* src, float* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// ---- confidence-based draft length
// io layout after a verify pass: io[0] = accepted drafts, io[1] = bonus token, io[2 + j] = draft j,
// io[IO_CONF + j] = chain confidence after draft j (float bits: product of the drafts' softmax probabilities),
// io[IO_GO + j] = 1 if draft row j was computed (row 0 always; flag j written by the confidence kernel of row j - 1).
constexpr int IO_CONF = 16, IO_GO = 32, IO_INTS = 64;
constexpr int SUMEXP_BLOCKS = 128;
DEVI float key2f(unsigned long long k) {  // inverse of the argmax key's order-preserving float map
    const unsigned int u = (unsigned int)(k >> 32);
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}
// softmax denominator of a draft row's logits relative to their max (from the argmax key), per-block partial sums
// (fixed order: deterministic, no atomics)
__global__ void __launch_bounds__(256) k_sumexp(const float* logits, int n, const unsigned long long* best, float* part) {
    const float mx = key2f(*best);
    float s = 0.f;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) s += __expf(logits[i] - mx);
    s = warp_sum(s);
    __shared__ float w[8];
    if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < 8; ++i) t += w[i];
        part[blockIdx.x] = t;
    }
}
// after draft row j: p_j = 1 / sum, chain_j = chain_{j-1} * p_j; draft row j + 1 is computed iff chain_j >= par[0]
// (graph mode: through the conditional handle of row j + 1; otherwise rows always run and only the flag counts)
__global__ void k_conf(const float* part, int j, int K, int* io, const float* par, cudaGraphConditionalHandle h, int use_h) {
    if (threadIdx.x != 0) return;
    float t = 0.f;
    for (int i = 0; i < SUMEXP_BLOCKS; ++i) t += part[i];
    const float prev = j == 0 ? 1.f : __int_as_float(io[IO_CONF + j - 1]);
    const float chain = prev * (1.f / t);
    io[IO_CONF + j] = __float_as_int(chain);
    if (j + 1 < K) {
        const int go = chain >= par[0] ? 1 : 0;
        io[IO_GO + j + 1] = go;
        if (use_h) cudaGraphSetConditional(h, go);
    }
}
