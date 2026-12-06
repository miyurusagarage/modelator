// modelator engine: loading, GPU placement, CUDA graphs and every forward pass (see engine.h for the public API).
//
// Map of this file (search for the "// ----" banners):
//   CPU dequantization ........ GGUF rows the host needs at load time (embeddings, repacking)
//   Engine::Impl .............. all state: weights per layer (Layer), buffers, streams, graphs, caches
//   Impl::Impl / alloc_buffers  loading: reads the GGUFs, decides the split (which layers' routed experts go to the
//                               second GPU), uploads weights, allocates caches sized by max_ctx
//   launch helpers ............ one decode step: enqueue() records the main GPU's sequence, enqueue_dev1() the second
//                               GPU's; layer_moe/remote_moe hand a layer's experts to the second GPU through pinned host
//                               memory and device-side flags; captured as one CUDA graph per GPU
//   chunked prefill ........... prompt reading: prefill_chunk() runs up to 1,024 tokens per pass on int8 tensor cores
//                               (mmq), then selftest() compares those kernels with the decode ones
//   cache kernel launches ..... l_* helpers that pick the fp16 or int8 attention cache / fp16 or fp32 pooled keys
//   hot experts, moe_test ..... optional expert copies on the main GPU and the check of the dedup MoE kernels
//   MTP head and verify passes  speculative decoding: load_mtp, enqueue_v (a verify pass of NT tokens, bit-identical to
//                               NT steps), the draft rows and their confidence, run_verify
//   public API ................ Engine:: methods (reset, step, prefill, spec_begin / spec_step, debug helpers)
//
// Kernels live in kernels_decode.cuh (one token), kernels_prefill.cuh (many tokens), kernels_verify.cuh (verify passes
// and the MTP head) and kernels_moe.cuh (MoE kernels that read each expert once per pass); weight formats in quant.cuh.
#include "engine.h"
#include "gguf.h"
#include "kernels_moe.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <map>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
            throw std::runtime_error("cuda");                                                              \
        }                                                                                                  \
    } while (0)

namespace {

// ------------------------------------------------------------------ CPU dequantization (embedding rows)
float h2f_host(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; --e; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); }
    } else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}
uint16_t rd16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }

// Host dequantization (load time): scale_min_k4_h, deq_q4_k, deq_q5_k and deq_iq4_nl follow ggml's
// get_scale_min_k4, dequantize_row_q4_K / q5_K / iq4_nl and its kvalues_iq4nl table (ggml-quants.c, ggml-common.h),
// MIT License, Copyright (c) 2023-2026 The ggml authors; see THIRD_PARTY_NOTICES.md.
void scale_min_k4_h(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
void deq_q5_k(const uint8_t* b, float* y, int n) {
    for (int sb = 0; sb < n / 256; ++sb, b += 176) {
        const float d = h2f_host(rd16(b)), dmin = h2f_host(rd16(b + 2));
        const uint8_t* sc = b + 4; const uint8_t* qh = b + 16; const uint8_t* ql = b + 48;
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            int s, m; scale_min_k4_h(is, sc, s, m); const float d1 = d * s, m1 = dmin * m;
            scale_min_k4_h(is + 1, sc, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}
void deq_q4_k(const uint8_t* b, float* y, int n) {
    for (int sb = 0; sb < n / 256; ++sb, b += 144) {
        const float d = h2f_host(rd16(b)), dmin = h2f_host(rd16(b + 2));
        const uint8_t* sc = b + 4; const uint8_t* q = b + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            int s, m; scale_min_k4_h(is, sc, s, m); const float d1 = d * s, m1 = dmin * m;
            scale_min_k4_h(is + 1, sc, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}
void deq_q8_0(const uint8_t* b, float* y, int n) {
    for (int i = 0; i < n / 32; ++i, b += 34) {
        const float d = h2f_host(rd16(b));
        for (int j = 0; j < 32; ++j) *y++ = d * (int8_t)b[2 + j];
    }
}
const int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
void deq_iq4_nl(const uint8_t* b, float* y, int n) {
    for (int i = 0; i < n / 32; ++i, b += 18) {
        const float d = h2f_host(rd16(b));
        for (int j = 0; j < 16; ++j) { y[j] = d * kv_iq4nl[b[2 + j] & 15]; y[j + 16] = d * kv_iq4nl[b[2 + j] >> 4]; }
        y += 32;
    }
}
void deq_row(uint32_t type, const uint8_t* row, float* y, int n) {
    switch (type) {
        case T_Q5_K: deq_q5_k(row, y, n); break;
        case T_Q4_K: deq_q4_k(row, y, n); break;
        case T_Q8_0: deq_q8_0(row, y, n); break;
        case T_IQ4_NL: deq_iq4_nl(row, y, n); break;
        case T_F32: memcpy(y, row, n * 4); break;
        default: throw std::runtime_error(std::string("deq_row: unsupported type ") + type_name(type));
    }
}

struct DT {  // device tensor
    const uint8_t* d = nullptr;
    uint32_t type = 0;
    int64_t ne[3] = {1, 1, 1};
    int row_bytes = 0;
    size_t estride = 0;  // bytes per expert (3D tensors)
    const float* f() const { return (const float*)d; }
};

struct Layer {
    bool recur = false;
    DT hc_an, hc_adi, hc_aup, hc_fn, hc_fdi, hc_fup;
    DT qkvz, ba, conv, dt, a, ssm_norm, ssm_out;
    DT wq, wk, wv, wo, qn, kn;
    DT iq, ik, iqn, ikn;  // QSA indexer
    DT ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv;
    DT router, sg, gate_e, up_e, down_e, gate_s, up_s, down_s;
    int moe_dev = 0;       // 0: dev0, 1: dev1
    int attn_idx = -1;     // index into the KV cache
    int gdn_idx = -1;      // index into the recurrent states
    // hot experts (a dev1 layer): n_hot experts copied to dev0 (same row layout as gate_e/up_e/down_e);
    // hmap0/hmap1: expert id -> hot slot or -1, on dev0 / dev1
    DT hot_g, hot_u, hot_d;
    int n_hot = 0;
    const int *hmap0 = nullptr, *hmap1 = nullptr;
};

}  // namespace

struct Engine::Impl {
    EngineConfig cfg;
    std::unique_ptr<GgufFile> trunk, engram;
    const GgufTensor* tok_embd = nullptr;
    const GgufTensor* ple_tab = nullptr;
    const uint8_t* ple_data = nullptr;   // resident copy of the n-gram table
    const uint8_t* tok_data = nullptr;   // resident copy of the token embedding
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64, ple_layer = 1, n_layer = 40;
    int64_t ple_eos = 248044;
    uint64_t ple_mult[3] = {};
    int64_t ple_off[16] = {}, ple_voc[16] = {};
    int n_vocab = 248320;
    std::vector<Layer> L;
    DT out_hc_norm, out_hc_down, out_hc_up, output;
    size_t bytes_dev[2] = {0, 0};

    // ---- device buffers (dev0)
    float *res, *mixed, *lo, *rstd, *qkvz, *o, *qkv, *qatt, *att, *pm, *pl, *po, *rlog, *h, *ext, *pkey, *pval, *pst;
    float *logits, *in_dev;  // in_dev: [embed 2048 | ple_emb 2048]
    int* pos_dev;
    unsigned int* ticket;
    unsigned long long* best;
    MoeRoute* route;
    int8_t* xq; float *xd, *xs;
    float *gdn_S, *gdn_ring, *ple_ring;
    void *kc, *vc;                             // attention cache: __half, or int8 (cfg.kv8) with scales kcs/vcs
    __half *kcs = nullptr, *vcs = nullptr;
    __half* idx_raw; void* idx_pool;           // pooled indexer keys: float, or __half (cfg.pool16)
    float *qi_raw, *ki_raw, *qi, *qsa_scores; int *qsa_sel, *qsa_nsel;
    // ---- dev1 buffers
    int8_t* xq1; float *xd1, *xs1, *h1, *part1; MoeRoute* route1;
    // ---- pinned host
    float* in_host;     // [embed | ple_emb]
    int* pos_host;
    unsigned long long* best_host;
    uint8_t* xch;       // exchange: xq 2048 | xd 64 f | xs 64 f | route
    float* xch_part;    // 2048
    // ---- v2 buffers
    float *part, *lo_f;          // [8][260] hc down partials, final lo/inject
    Q8 mixed_q, o_q, att_q, h_q; // dev0 quantized activations
    Q8 x1_q, h1_q;               // dev1
    unsigned int *step_dev0, *step_dev1, *step_host, *xerr;
    XchSlot* slots = nullptr;    // mapped host memory, one per offloaded layer
    std::vector<int> slot_of;    // layer -> slot index
    cudaGraphExec_t graph1 = nullptr;
    unsigned int step_counter = 0;
    int n_remote = 0;
    cudaStream_t s0 = nullptr, s1 = nullptr;
    cudaEvent_t ev_to1 = nullptr, ev_to0 = nullptr;
    cudaGraphExec_t graph = nullptr;
    int pos = 0;
    int n_attn = 0, n_gdn = 0;
    std::vector<int> hist;  // tokens so far (for the n-gram hash)
    bool dump = false;
    std::vector<float> dumpbuf;
    int dbg_layer = -1;  // when dumping, also tap the intermediates of this layer
    std::vector<std::pair<std::string, std::vector<float>>> taps;
    void tap(const char* name, const void* dptr, int n, bool is_int = false) {
        if (!dump || dbg_layer < 0) return;
        CK(cudaStreamSynchronize(s0));
        CK(cudaStreamSynchronize(s1));
        std::vector<float> v(n);
        if (is_int) {
            std::vector<int> iv(n);
            CK(cudaMemcpy(iv.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) v[i] = (float)iv[i];
        } else {
            CK(cudaMemcpy(v.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
        }
        taps.push_back({name, std::move(v)});
    }
    // verify-path tap (token 0): syncs s0 only, since dev1's stream waits on s0's next layer in flags mode
    void tap_v(const char* name, const void* dptr, int n, bool is_int = false) {
        if (!dump || dbg_layer < 0) return;
        CK(cudaStreamSynchronize(s0));
        std::vector<float> v(n);
        if (is_int) {
            std::vector<int> iv(n);
            CK(cudaMemcpy(iv.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) v[i] = (float)iv[i];
        } else {
            CK(cudaMemcpy(v.data(), dptr, n * 4, cudaMemcpyDeviceToHost));
        }
        taps.push_back({name, std::move(v)});
    }
    // profiling (non-graph mode): events after each launch, attributed to labels
    bool prof = false;
    std::vector<std::pair<const char*, cudaEvent_t>> marks;
    std::vector<cudaEvent_t> evpool;
    std::map<std::string, double> prof_ms;
    int prof_steps = 0;
    void mark(const char* label) {
        if (!prof) return;
        if (marks.size() >= evpool.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); evpool.push_back(e); }
        cudaEvent_t e = evpool[marks.size()];
        cudaStreamCaptureStatus cs;
        CK(cudaStreamIsCapturing(s0, &cs));
        if (cs == cudaStreamCaptureStatusActive) CK(cudaEventRecordWithFlags(e, s0, cudaEventRecordExternal));
        else CK(cudaEventRecord(e, s0));
        marks.push_back({label, e});
    }
    void prof_collect() {
        for (size_t i = 1; i < marks.size(); ++i) {
            float ms; CK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
            prof_ms[marks[i].first] += ms;
        }
        marks.clear();
        ++prof_steps;
    }

    explicit Impl(const EngineConfig& c);
    ~Impl();
    DT upload(const std::string& name, int dev, bool to_f32 = false);
    void alloc_buffers();
    void enqueue(bool dump_layers);
    void prepare_inputs(int token);
    void layer_moe(int il);
    void remote_moe(int il);
    void enqueue_dev1();
    void bench_kernels();
    // ---- chunked prefill
    struct PB {
        float *emb, *ple, *res, *rstd, *part, *lo, *mixed, *qkvz, *conv, *qn, *kn, *gb, *o, *qkv, *qatt, *att, *rlog, *wts,
            *sg, *hp, *yp, *hsh, *ysh, *ext, *pkey, *pval, *pst, *nrm;
        int *ids, *counts, *offs, *fill, *list, *ilist, *icount, *ioffs;
        Q8B mq, oq, aq, hq, hshq;
        float *qib_raw, *kib_raw, *qib, *scores; int *sel, *nsel;
        float *gu, *gush, *gu1;  // [pairs][1024] gate|up
        Q8B xnq, loq; float *lo_raw, *hgate;
        int *work, *nwork, *work1, *nwork1;
        // dev1
        Q8B x1; int *ids1, *counts1, *offs1, *fill1, *list1; float *wts1, *hp1, *yp1, *part1; Q8B hq1;
        // pinned host
        float* in_host;   // [T][embed 2048 | ple 2048]
        uint8_t* xh;      // x quantized + ids + wts for dev1
        float* parth;     // [T][2048]
    } pb;
    bool pb_ready = false;
    int pb_T = 0;  // tokens per chunk the prefill buffers hold (cfg.prefill_chunk, at most TMAX)
    bool qsa_on = getenv("MODELATOR_DENSE") == nullptr;
    bool use_mmq = getenv("MODELATOR_DP4A") == nullptr;
    bool all_logits = false;
    std::vector<float> all_logits_buf;
    void alloc_prefill();
    int prefill_chunk(const int* toks, int T);
    // ---- attention cache / indexer pool access and launches for either element type (cfg.kv8, cfg.pool16)
    struct KvL { void* k; void* v; __half* ks; __half* vs; };
    KvL kv_at(int attn_idx) const {
        const size_t e = (size_t)attn_idx * cfg.max_ctx * 512, sc = (size_t)attn_idx * cfg.max_ctx * 16;
        if (cfg.kv8) return {(int8_t*)kc + e, (int8_t*)vc + e, kcs + sc, vcs + sc};
        return {(__half*)kc + e, (__half*)vc + e, nullptr, nullptr};
    }
    KvL kv_mtp() const { return {kc_m, vc_m, kcs_m, vcs_m}; }
    void* pool_at(int attn_idx) const {
        return (uint8_t*)idx_pool + (size_t)attn_idx * (cfg.max_ctx / 4 + 1) * 128 * (cfg.pool16 ? 2 : 4);
    }
    void l_qk_prep(dim3 grid, const float* qg, const Layer& y, float* qout, const KvL& c, const int* pos_p);
    void l_attn_sel(dim3 grid, const float* q, const KvL& c, const int* pos_p, const int* sel, const int* nsel,
                    float* pm, float* pl, float* po);
    void l_qk_prep_b(int T, const float* qkv, const Layer& y, float* qout, const KvL& c, int pos0);
    void l_attn_prefill(int T, bool v2, const float* q, const KvL& c, const float* qkv, int pos0, const int* sel,
                        const int* nsel, float* att);
    void l_idx_prep(dim3 grid, const float* qraw, const float* kraw, const Layer& y, const int* pos_p, __half* raw,
                    void* pool, float* qout, bool do_pool = true);
    void l_idx_pool_v(int NT, const float* kraw, const Layer& y, const int* pos_p, const __half* raw, void* pool);
    void l_idx_pool_b(int nblk, const __half* raw, const Layer& y, int b_first, void* pool);
    void l_qsa_score(dim3 grid, const float* q, const void* pool, const int* pos_p, float* scores, int ld = 0);
    void l_qsa_score_b(dim3 grid, const float* q, const void* pool, int pos0, int ld, float* scores);
    void selftest(int T);
    void bench_moe(int T);
    bool use_flags_now = false;
    bool last_graphs = false;
    bool graph_prof_built = false;
    std::vector<std::pair<const char*, cudaEvent_t>> graph_marks;

    // ---- MTP head (blk.40) and speculative decoding
    bool mtp_on = false;
    Layer M;
    DT m_eh, m_enorm, m_hnorm, m_hhn, m_hhd, m_hhu;
    int draft_vocab = 0;
    const uint8_t* tok_map = nullptr;          // token embedding, host memory mapped for the device
    void *kc_m = nullptr, *vc_m = nullptr;     // the MTP head's cache, same types as kc/vc and idx_pool
    __half *kcs_m = nullptr, *vcs_m = nullptr, *raw_m = nullptr;
    void* pool_m = nullptr;
    float *mtp_h = nullptr, *mtp_hprev = nullptr, *res_m = nullptr;
    Q8B mq4{};
    int *cpos = nullptr, *dpos = nullptr, *drafts_dev = nullptr, *io_dev = nullptr, *tok_dev = nullptr;
    unsigned long long* best_m = nullptr;
    // verify buffers, dev0 (NTV tokens)
    float *in_dev_v, *res_v, *mixed_v, *part_v, *rstd_v, *lo_fv, *qkvz_v, *kvs_v, *o_v, *qkv_v, *qatt_v, *qi_raw_v,
        *ki_raw_v, *qi_v, *scores_v, *pm_v, *pl_v, *po_v, *rlog_v, *ext_v, *pkey_v, *pval_v, *pst_v, *logits_v;
    int *sel_v, *nsel_v, *toks_v;
    unsigned int* ticket_v;
    MoeRoute* route_v;
    unsigned long long* best_v;
    Q8 mixed_qv{}, o_qv{}, att_qv{}, h_qv{};
    // dev1
    Q8 x1v{}, h1v{};
    MoeRoute* route1v = nullptr;
    float* part1v = nullptr;
    XchSlotV* slots_v = nullptr;
    // pinned host
    float* in_host_v = nullptr;
    int *toks_host = nullptr, *io_host = nullptr, *tokin_host = nullptr;
    cudaGraphExec_t gv[NTV + 1] = {}, gv1[NTV + 1] = {};
    // speculative state
    int spec_next = -1;
    std::vector<int> spec_drafts;
    bool spec_need0 = true;      // the MTP entry of the pending token's position is not written yet
    bool spec_rand = false;
    unsigned long long rng = 88172645463325252ull;
    long long spec_drafted = 0, spec_accepted = 0;
    // confidence-based draft length
    float* conf_part = nullptr;  // [SUMEXP_BLOCKS] softmax partial sums of the current draft row
    float* conf_par = nullptr;   // [0]: p_draft (device, read by k_conf)
    bool conf_on() const { return cfg.spec_p_draft > 0.f || cfg.spec_p_verify > 0.f; }  // confidence kernels in the pass
    bool cond_on() const { return cfg.spec_cond && cfg.spec_k > 1 && cfg.spec_p_draft > 0.f; }  // rows skipped in graphs
    cudaStream_t sb = nullptr;   // capture stream of the conditional draft rows' bodies
    bool capturing_v = false;    // enqueue_v is being captured into a graph
    long long spec_passes = 0, spec_verified = 0, spec_rows = 0;
    void draft_row_conf(int j, cudaGraphConditionalHandle h, bool use_h);
    int take_drafts();           // after a verify pass: drafts to verify next (spec_drafts), returns their count
    // routing statistics
    int* rstat = nullptr;        // [40][256] counts (dev0)
    bool rstat_on = false;
    void drop_graphs();
    // MoE through the dedup kernels (kernels_moe.cuh); hot_w: the layer's hot copies (dev0) instead of its experts
    void gu_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode, const int* hmap,
              int side, const Q8& x, const Q8& h);
    void dn_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode, const int* hmap,
              int side, const Q8& h, const float* ext, float* res, const float* inject, float* part);
    void load_hot();
    std::vector<std::vector<int>> hot_ids;  // per layer: the experts with copies on dev0 (hot slot order)
    int moe_test();
    void load_mtp();
    void alloc_spec();
    void prepare_row(int token, int64_t p1, int64_t p2, float* dst);
    void enqueue_v(int NT);
    void enqueue_v_dev1(int NT);
    void layer_moe_v(int il, int NT);
    void mtp_kv_row(const int* tok_p, const float* h, const int* pos_p);
    void mtp_draft_row(int j);
    int run_verify(const int* toks, int NT);
};

static void* dmalloc(size_t n) { void* p; CK(cudaMalloc(&p, n)); CK(cudaMemset(p, 0, n)); return p; }

DT Engine::Impl::upload(const std::string& name, int dev, bool to_f32) {
    const GgufTensor& t = trunk->get(name);
    DT r;
    r.type = t.type;
    for (int i = 0; i < 3; ++i) r.ne[i] = t.ne[i];
    r.row_bytes = (int)t.row_bytes();
    r.estride = t.ne[2] > 1 ? t.row_bytes() * t.ne[1] : 0;
    CK(cudaSetDevice(dev == 0 ? cfg.dev0 : cfg.dev1));
    if (to_f32 && t.type == T_F16) {
        size_t n = t.ne[0] * t.ne[1] * t.ne[2];
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = h2f_host(rd16(t.data + 2 * i));
        void* p = dmalloc(n * 4);
        CK(cudaMemcpy(p, tmp.data(), n * 4, cudaMemcpyHostToDevice));
        r.d = (const uint8_t*)p; r.type = T_F32; r.row_bytes = (int)(t.ne[0] * 4);
        bytes_dev[dev] += n * 4;
    } else if (t.type == T_Q8_0 && t.ne[0] % 256 == 0) {
        // repack Q8_0 rows into Q8R superblocks {half d[8]; int8 qs[256]} (same size, 16-byte aligned quants)
        const size_t nrows = (size_t)(t.ne[1] * t.ne[2]), rb = t.row_bytes();
        std::vector<uint8_t> tmp(t.nbytes());
        for (size_t r_ = 0; r_ < nrows; ++r_) {
            const uint8_t* src = t.data + r_ * rb;
            uint8_t* dst = tmp.data() + r_ * rb;
            for (int64_t sb = 0; sb < t.ne[0] / 256; ++sb) {
                uint8_t* o = dst + sb * 272;
                for (int k = 0; k < 8; ++k) {
                    const uint8_t* blk = src + (sb * 8 + k) * 34;
                    o[2 * k] = blk[0]; o[2 * k + 1] = blk[1];
                    memcpy(o + 16 + 32 * k, blk + 2, 32);
                }
            }
        }
        void* p = dmalloc(t.nbytes());
        CK(cudaMemcpy(p, tmp.data(), t.nbytes(), cudaMemcpyHostToDevice));
        r.d = (const uint8_t*)p;
        r.type = T_Q8R_ID;
        bytes_dev[dev] += t.nbytes();
    } else {
        void* p = dmalloc(t.nbytes());
        // copy in 256 MB pieces from the map
        const size_t piece = 256ull << 20;
        for (size_t off = 0; off < t.nbytes(); off += piece)
            CK(cudaMemcpy((uint8_t*)p + off, t.data + off, std::min(piece, t.nbytes() - off), cudaMemcpyHostToDevice));
        r.d = (const uint8_t*)p;
        bytes_dev[dev] += t.nbytes();
    }
    CK(cudaSetDevice(cfg.dev0));
    return r;
}

void tune_process_for_latency(bool verbose);
void* read_file_region(const char* path, unsigned long long offset, size_t n, bool verbose);

Engine::Impl::Impl(const EngineConfig& c) : cfg(c) {
    tune_process_for_latency(c.verbose);
    auto t0 = std::chrono::steady_clock::now();
    trunk = std::make_unique<GgufFile>(cfg.trunk_path);
    engram = std::make_unique<GgufFile>(cfg.engram_path);
    if (trunk->kv("general.architecture").s != "qwen4exp") throw std::runtime_error("not a qwen4exp model");
    eps = (float)trunk->kv_float("qwen4exp.attention.layer_norm_rms_epsilon");
    rope_base = (float)trunk->kv_float("qwen4exp.rope.freq_base");
    n_rot = (int)trunk->kv_int("qwen4exp.rope.dimension_count");
    ple_layer = (int)trunk->kv("qwen4exp.ple.layers").ai[0];
    ple_eos = trunk->kv_int("qwen4exp.ple.eos_token_id");
    for (int i = 0; i < 3; ++i) ple_mult[i] = (uint64_t)trunk->kv("qwen4exp.ple.layer_multipliers").ai[i];
    for (int i = 0; i < 16; ++i) {
        ple_off[i] = trunk->kv("qwen4exp.ple.head_offsets").ai[i];
        ple_voc[i] = trunk->kv("qwen4exp.ple.head_vocab_sizes").ai[i];
    }
    tok_embd = &trunk->get("token_embd.weight");
    n_vocab = (int)tok_embd->ne[1];
    ple_tab = &engram->get("per_layer_token_embd.weight");
    // the n-gram rows are random reads: keep the whole table (and the embedding) in RAM, not behind the file map
    ple_data = (const uint8_t*)read_file_region(cfg.engram_path.c_str(), (unsigned long long)(ple_tab->data - engram->base()),
                                                ple_tab->nbytes(), cfg.verbose);
    if (!ple_data) { fprintf(stderr, "[modelator] warning: n-gram table not loaded into RAM, using the file map\n"); ple_data = ple_tab->data; }
    tok_data = (const uint8_t*)read_file_region(cfg.trunk_path.c_str(), (unsigned long long)(tok_embd->data - trunk->base()),
                                                tok_embd->nbytes(), cfg.verbose);
    if (!tok_data) tok_data = tok_embd->data;
    const auto& rec = trunk->kv("qwen4exp.attention.recurrent_layers").ai;

    // ---- placement: routed experts of layers >= split on dev1
    size_t exp_bytes = 0;
    for (const char* n : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) exp_bytes += trunk->get(std::string("blk.0.") + n + ".weight").nbytes();
    int split = cfg.split_layer;
    size_t free0, tot0, free1 = 0, tot1 = 0;
    CK(cudaSetDevice(cfg.dev1)); CK(cudaMemGetInfo(&free1, &tot1));
    CK(cudaSetDevice(cfg.dev0)); CK(cudaMemGetInfo(&free0, &tot0));
    if (split < 0) {
        // everything that is not a routed expert of blocks 0..39 (no MTP, no token_embd) goes to dev0
        size_t dense = 0;
        for (auto& t : trunk->tensors()) {
            const bool mtp_t = t.name.rfind("blk.40.", 0) == 0;
            if ((mtp_t && !cfg.mtp) || t.name == "token_embd.weight") continue;
            if (!mtp_t && t.name.find("_exps.") != std::string::npos) continue;
            dense += t.nbytes();
        }
        size_t kv = (size_t)cfg.max_ctx * 20480;
        if (cfg.mtp) kv += (size_t)(cfg.max_ctx + 8) * 2304 + (48ull << 20);  // MTP KV + indexer caches, verify buffers
        if (cfg.kv8 || cfg.pool16) {
            // per token: attention cache, indexer raw keys + pooled keys, prefill block scores (one per chunk token)
            const size_t per_tok = (cfg.kv8 ? 10880 : 20480) + 2560 + (cfg.pool16 ? 640 : 1280) +
                                   (size_t)std::max(1, std::min(TMAX, cfg.prefill_chunk));
            kv = (size_t)cfg.max_ctx * per_tok;
            if (cfg.mtp) kv += (size_t)(cfg.max_ctx + 8) * ((cfg.kv8 ? 1088 : 2048) + 256 + (cfg.pool16 ? 64 : 128)) +
                               (48ull << 20);
        }
        const size_t state = 30ull * (2ull << 20) + (8ull << 20);
        size_t reserve = 900ull << 20;
        if (cfg.kv8 || cfg.pool16) {
            // ~373 MiB of other buffers and headroom + the prefill buffers (~527 MiB at 1,024-token chunks, scaling
            // with the chunk); same 900 MiB at the default chunk
            const int ch = std::max(1, std::min(TMAX, cfg.prefill_chunk));
            reserve = (373ull << 20) + (527ull << 20) * (size_t)ch / TMAX;
        }
        const size_t avail0 = free0 > dense + kv + state + reserve ? free0 - dense - kv - state - reserve : 0;
        int n0 = (int)std::min<size_t>(40, avail0 / exp_bytes);
        split = n0;
        const size_t need1 = (size_t)(40 - n0) * exp_bytes + (400ull << 20);
        if (need1 > free1)
            throw std::runtime_error("model does not fit on the two GPUs at this context size (the main GPU would keep " +
                                     std::to_string(n0) + " layers' experts, the second GPU holds at most " +
                                     std::to_string((int)((free1 - std::min(free1, (size_t)(400ull << 20))) / exp_bytes)) +
                                     "; try kv8 + pool16, a smaller prefill chunk, no MTP head, or a smaller context)");
    }
    if (cfg.verbose)
        fprintf(stderr, "[modelator] free VRAM dev0 %.2f GiB dev1 %.2f GiB; experts per layer %.1f MiB; layers 0-%d experts on dev0, %d-39 on dev1\n",
                free0 / 1073741824.0, free1 / 1073741824.0, exp_bytes / 1048576.0, split - 1, split);

    L.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        auto nm = [&](const char* s) { return "blk." + std::to_string(il) + "." + s; };
        y.recur = rec[il] != 0;
        y.hc_an = upload(nm("hc_attn_norm.weight"), 0);
        y.hc_adi = upload(nm("hc_attn_down_inject.weight"), 0);
        y.hc_aup = upload(nm("hc_attn_up.weight"), 0);
        y.hc_fn = upload(nm("hc_ffn_norm.weight"), 0);
        y.hc_fdi = upload(nm("hc_ffn_down_inject.weight"), 0);
        y.hc_fup = upload(nm("hc_ffn_up.weight"), 0);
        if (y.recur) {
            y.gdn_idx = n_gdn++;
            y.qkvz = upload(nm("attn_qkv_gate.weight"), 0);
            y.ba = upload(nm("ssm_beta_alpha.weight"), 0);
            y.conv = upload(nm("ssm_conv1d.weight"), 0);
            y.dt = upload(nm("ssm_dt.bias"), 0);
            y.a = upload(nm("ssm_a"), 0);
            y.ssm_norm = upload(nm("ssm_norm.weight"), 0);
            y.ssm_out = upload(nm("ssm_out.weight"), 0);
        } else {
            y.attn_idx = n_attn++;
            y.wq = upload(nm("attn_q.weight"), 0);
            y.wk = upload(nm("attn_k.weight"), 0);
            y.wv = upload(nm("attn_v.weight"), 0);
            y.wo = upload(nm("attn_output.weight"), 0);
            y.qn = upload(nm("attn_q_norm.weight"), 0);
            y.kn = upload(nm("attn_k_norm.weight"), 0);
            y.iq = upload(nm("indexer.q_proj.weight"), 0);
            y.ik = upload(nm("indexer.k_proj.weight"), 0);
            y.iqn = upload(nm("indexer.q_norm.weight"), 0);
            y.ikn = upload(nm("indexer.k_norm.weight"), 0);
            if (y.iq.type != T_BF16 || y.ik.type != T_BF16) throw std::runtime_error("indexer weights not BF16");
        }
        if (il == ple_layer) {
            y.ple_key = upload(nm("ple_key.weight"), 0);
            y.ple_val = upload(nm("ple_value.weight"), 0);
            y.ple_nk = upload(nm("ple_norm_key.weight"), 0);
            y.ple_nq = upload(nm("ple_norm_query.weight"), 0);
            y.ple_nc = upload(nm("ple_norm_conv.weight"), 0);
            y.ple_conv = upload(nm("ple_conv1d.weight"), 0, true);
        }
        y.router = upload(nm("ffn_gate_inp.weight"), 0);
        y.sg = upload(nm("ffn_gate_inp_shexp.weight"), 0);
        y.gate_s = upload(nm("ffn_gate_shexp.weight"), 0);
        y.up_s = upload(nm("ffn_up_shexp.weight"), 0);
        y.down_s = upload(nm("ffn_down_shexp.weight"), 0);
        y.moe_dev = il >= split ? 1 : 0;
        y.gate_e = upload(nm("ffn_gate_exps.weight"), y.moe_dev);
        y.up_e = upload(nm("ffn_up_exps.weight"), y.moe_dev);
        y.down_e = upload(nm("ffn_down_exps.weight"), y.moe_dev);
        // type checks for the kernels instantiated below
        if (y.gate_e.type != T_IQ4_XS || y.up_e.type != T_IQ4_XS || y.down_e.type != T_Q4_K)
            throw std::runtime_error("layer " + std::to_string(il) + ": expert types not IQ4_XS/IQ4_XS/Q4_K (this build)");
        if (y.gate_s.type != T_Q8R_ID || y.down_s.type != T_Q8R_ID || y.hc_adi.type != T_Q8R_ID || y.hc_aup.type != T_Q6_K)
            throw std::runtime_error("layer " + std::to_string(il) + ": unexpected dense types");
        if (y.recur && (y.qkvz.type != T_Q5_K || y.ba.type != T_Q8R_ID || y.ssm_out.type != T_Q8R_ID))
            throw std::runtime_error("unexpected GDN types");
        if (!y.recur && (y.wq.type != T_Q8R_ID || y.wk.type != T_Q8R_ID || y.wv.type != T_Q8R_ID || y.wo.type != T_Q8R_ID))
            throw std::runtime_error("unexpected attention types");
    }
    if (cfg.mtp) load_mtp();
    out_hc_norm = upload("output_hc_norm.weight", 0);
    out_hc_down = upload("output_hc_down.weight", 0);
    out_hc_up = upload("output_hc_up.weight", 0);
    output = upload("output.weight", 0);
    if (out_hc_down.type != T_Q8R_ID || out_hc_up.type != T_Q8R_ID || output.type != T_Q6_K)
        throw std::runtime_error("unexpected head types");
    alloc_buffers();
    if (mtp_on) alloc_spec();
    if (cfg.hot_mb > 0 && !cfg.hot_path.empty()) load_hot();
    auto t1 = std::chrono::steady_clock::now();
    if (cfg.verbose)
        fprintf(stderr, "[modelator] loaded in %.1f s: dev0 %.2f GiB weights, dev1 %.2f GiB weights, ctx %d\n",
                std::chrono::duration<double>(t1 - t0).count(), bytes_dev[0] / 1073741824.0, bytes_dev[1] / 1073741824.0,
                cfg.max_ctx);
}

void Engine::Impl::alloc_buffers() {
    CK(cudaSetDevice(cfg.dev0));
    auto q8 = [](int K) { Q8 q; q.q = (int8_t*)dmalloc(K); q.d = (float*)dmalloc(K / 32 * 4); q.s = (float*)dmalloc(K / 32 * 4); return q; };
    res = (float*)dmalloc(HCD * 4); mixed = (float*)dmalloc(NE * 4); lo = (float*)dmalloc(512 * 4); rstd = (float*)dmalloc(64);
    qkvz = (float*)dmalloc((12288 + 64) * 4); o = (float*)dmalloc(4096 * 4); qkv = (float*)dmalloc(9216 * 4);
    qatt = (float*)dmalloc(4096 * 4); att = (float*)dmalloc(4096 * 4);
    pm = (float*)dmalloc(16 * ATT_NSPLIT * 4); pl = (float*)dmalloc(16 * ATT_NSPLIT * 4);
    po = (float*)dmalloc((size_t)16 * ATT_NSPLIT * 256 * 4);
    rlog = (float*)dmalloc(260 * 4); h = (float*)dmalloc(9 * FFE * 4); ext = (float*)dmalloc(NE * 4);
    pkey = (float*)dmalloc(HCD * 4); pval = (float*)dmalloc(NE * 4); pst = (float*)dmalloc(64);
    logits = (float*)dmalloc((size_t)n_vocab * 4); in_dev = (float*)dmalloc(2 * NE * 4);
    pos_dev = (int*)dmalloc(16); ticket = (unsigned int*)dmalloc(16); best = (unsigned long long*)dmalloc(16);
    route = (MoeRoute*)dmalloc(sizeof(MoeRoute));
    xq = (int8_t*)dmalloc(NE); xd = (float*)dmalloc(64 * 4); xs = (float*)dmalloc(64 * 4);
    part = (float*)dmalloc(8 * 260 * 4); lo_f = (float*)dmalloc(260 * 4);
    mixed_q = q8(NE); o_q = q8(4096); att_q = q8(4096); h_q = q8(9 * FFE);
    step_dev0 = (unsigned int*)dmalloc(16);
    gdn_S = (float*)dmalloc((size_t)n_gdn * 32 * 128 * 128 * 4);
    gdn_ring = (float*)dmalloc((size_t)n_gdn * 4 * 8192 * 4);
    ple_ring = (float*)dmalloc((size_t)16 * HCD * 4);
    idx_raw = (__half*)dmalloc((size_t)n_attn * cfg.max_ctx * 128 * 2);
    idx_pool = dmalloc((size_t)n_attn * (cfg.max_ctx / 4 + 1) * 128 * (cfg.pool16 ? 2 : 4));
    qi_raw = (float*)dmalloc(512 * 4); ki_raw = (float*)dmalloc(128 * 4); qi = (float*)dmalloc(512 * 4);
    qsa_scores = (float*)dmalloc((size_t)(cfg.max_ctx / 4 + 1) * 4);
    qsa_sel = (int*)dmalloc(QSA_SEL * 4); qsa_nsel = (int*)dmalloc(16);
    kc = dmalloc((size_t)n_attn * cfg.max_ctx * 512 * (cfg.kv8 ? 1 : 2));
    vc = dmalloc((size_t)n_attn * cfg.max_ctx * 512 * (cfg.kv8 ? 1 : 2));
    if (cfg.kv8) {  // an fp16 scale per 32 values: 2 kv heads x 8 per position
        kcs = (__half*)dmalloc((size_t)n_attn * cfg.max_ctx * 16 * 2);
        vcs = (__half*)dmalloc((size_t)n_attn * cfg.max_ctx * 16 * 2);
    }
    CK(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_to1, cudaEventDisableTiming));
    CK(cudaSetDevice(cfg.dev1));
    xq1 = (int8_t*)dmalloc(NE); xd1 = (float*)dmalloc(64 * 4); xs1 = (float*)dmalloc(64 * 4);
    h1 = (float*)dmalloc(9 * FFE * 4); part1 = (float*)dmalloc(NE * 4); route1 = (MoeRoute*)dmalloc(sizeof(MoeRoute));
    x1_q = q8(NE); h1_q = q8(9 * FFE);
    step_dev1 = (unsigned int*)dmalloc(16);
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_to0, cudaEventDisableTiming));
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaHostAlloc(&in_host, 2 * NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&pos_host, 16, cudaHostAllocPortable));
    CK(cudaHostAlloc(&best_host, 16, cudaHostAllocPortable));
    CK(cudaHostAlloc(&xch, NE + 128 * 4 + sizeof(MoeRoute) + 64, cudaHostAllocPortable));
    CK(cudaHostAlloc(&xch_part, NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&step_host, 16, cudaHostAllocPortable));
    CK(cudaHostAlloc(&xerr, 16, cudaHostAllocPortable | cudaHostAllocMapped));
    *xerr = 0;
    slot_of.assign(n_layer, -1);
    for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) slot_of[il] = n_remote++;
    if (n_remote) {
        CK(cudaHostAlloc(&slots, sizeof(XchSlot) * n_remote, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(slots, 0, sizeof(XchSlot) * n_remote);
    }
    CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
}

Engine::Impl::~Impl() {
    if (graph) cudaGraphExecDestroy(graph);
    if (graph1) cudaGraphExecDestroy(graph1);
}

// ------------------------------------------------------------------ launch helpers
template <int K, int T0, int T1 = T0, int T2 = T0, class Out>
static void gemvq(cudaStream_t st, const Segs& sg, const Q8& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    const int rows_per_block = GemvShape<K>::ROWS_PER_BLOCK;
    k_gemvq<K, T0, T1, T2, Out><<<(rows + rows_per_block - 1) / rows_per_block, 256, 0, st>>>(sg, rows, in, out);
}
static Segs seg1(const DT& t, int out_off = 0) {
    Segs s; s.n = 1; s.s[0] = {t.d, (int)t.ne[1], t.row_bytes, out_off}; return s;
}

// [embedding | n-gram rows] of a token whose two predecessors are p1, p2 (-1: none)
void Engine::Impl::prepare_row(int token, int64_t p1, int64_t p2, float* dst) {
    deq_row(tok_embd->type, tok_data + (size_t)token * tok_embd->row_bytes(), dst, NE);
    int64_t ctx[3];
    ctx[0] = token;
    bool cut = false;
    const int64_t prev[2] = {p1, p2};
    for (int s = 1; s < 3; ++s) {
        int64_t t = prev[s - 1];
        cut = cut || t < 0 || t == ple_eos;
        ctx[s] = cut ? ple_eos : t;
    }
    float* pe = dst + NE;
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed_ = (uint64_t)ctx[0] * ple_mult[0];
        for (int j = 1; j < n; ++j) mixed_ ^= (uint64_t)ctx[j] * ple_mult[j];
        for (int g = 0; g < 8; ++g) {
            const int hh = (n - 2) * 8 + g;
            const int64_t row = (int64_t)(mixed_ % (uint64_t)ple_voc[hh]) + ple_off[hh];
            deq_row(ple_tab->type, ple_data + (size_t)row * ple_tab->row_bytes(), pe + hh * 128, 128);
        }
    }
}

void Engine::Impl::prepare_inputs(int token) {
    const size_t n = hist.size();
    prepare_row(token, n >= 1 ? hist[n - 1] : -1, n >= 2 ? hist[n - 2] : -1, in_host);
    hist.push_back(token);
    *pos_host = pos;
    *step_host = ++step_counter;
    if (tokin_host) *tokin_host = token;
}

// hc mixing: res -> mixed (+ its quantized copy) and lo_f (lo | inject, scaled)
template <int TD, int TU>
static void hc_mix(cudaStream_t st, const DT& norm, const DT& down, const DT& up, const float* res, float eps, float* part,
                   float* rstd, float* lo_f, float* mixed, const Q8& mixed_q) {
    const int rows = (int)down.ne[1];
    k_hc_down<TD><<<dim3(8, (rows + 31) / 32), 256, 0, st>>>(down.d, rows, down.row_bytes, res, norm.f(), eps, part, rstd);
    k_hc_up2<TU><<<NE / 32, 256, 0, st>>>(up.d, up.row_bytes, part, rows, res, norm.f(), rstd, mixed, mixed_q, lo_f);
}

// dev1 side of an offloaded MoE layer (captured into graph1, or launched directly)
void Engine::Impl::layer_moe(int il) {
    Layer& y = L[il];
    k_router2<<<(NEXP + 1 + 3) / 4, 128, 0, s0>>>(y.router.f(), y.sg.f(), mixed, rlog, ticket, route);
    if (rstat_on) k_route_count<<<1, 32, 0, s0>>>(route, 1, rstat + il * NEXP);
    mark("router");
    const float* inject = lo_f + 256;
    const bool dd = cfg.moe_dedup == 1, hot = y.n_hot > 0;
    if (y.moe_dev == 0 && dd) {
        gu_d(s0, y, false, route, 1, 3, nullptr, 0, mixed_q, h_q);
        mark("moe_gateup");
        dn_d(s0, y, false, route, 1, 3, nullptr, 0, h_q, nullptr, res, inject, nullptr);
        mark("moe_down");
        return;
    }
    if (y.moe_dev == 0) {
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(
            y.gate_e.d, y.up_e.d, y.gate_e.row_bytes, y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route,
            NUSED, mixed_q, h_q);
        mark("moe_gateup");
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
                                                           y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, inject, nullptr);
        mark("moe_down");
        return;
    }
    const bool flags = use_flags_now;
    XchSlot* slot = slots + slot_of[il];
    if (flags) {
        k_xsend<<<1, 256, 0, s0>>>(mixed_q, route, slot, step_dev0, il);
    } else {
        uint8_t* hx = xch;
        CK(cudaMemcpyAsync(hx, mixed_q.q, NE, cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(hx + NE, mixed_q.d, 64 * 4, cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(hx + NE + 256, mixed_q.s, 64 * 4, cudaMemcpyDeviceToHost, s0));
        CK(cudaMemcpyAsync(hx + NE + 512, route, sizeof(MoeRoute), cudaMemcpyDeviceToHost, s0));
        CK(cudaEventRecord(ev_to1, s0));
        CK(cudaStreamWaitEvent(s1, ev_to1, 0));
        CK(cudaSetDevice(cfg.dev1));
        CK(cudaMemcpyAsync(x1_q.q, hx, NE, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(x1_q.d, hx + NE, 64 * 4, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(x1_q.s, hx + NE + 256, 64 * 4, cudaMemcpyHostToDevice, s1));
        CK(cudaMemcpyAsync(route1, hx + NE + 512, sizeof(MoeRoute), cudaMemcpyHostToDevice, s1));
        remote_moe(il);
        CK(cudaMemcpyAsync(xch_part, part1, NE * 4, cudaMemcpyDeviceToHost, s1));
        CK(cudaEventRecord(ev_to0, s1));
        CK(cudaSetDevice(cfg.dev0));
    }
    // shared expert (and the hot routed experts) on dev0 meanwhile
    if (dd) gu_d(s0, y, true, route, 1, hot ? 3 : 2, y.hmap0, 1, mixed_q, h_q);
    else k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, 1), 256, 0, s0>>>(nullptr, nullptr, 0, 0, y.gate_s.d, y.up_s.d,
                                                                      y.gate_s.row_bytes, route, 0, mixed_q, h_q);
    if (flags) {
        k_xwait<<<1, 256, 0, s0>>>(slot, step_dev0, il, ext, xerr);
    } else {
        CK(cudaStreamWaitEvent(s0, ev_to0, 0));
        CK(cudaMemcpyAsync(ext, xch_part, NE * 4, cudaMemcpyHostToDevice, s0));
    }
    if (dd) dn_d(s0, y, true, route, 1, (hot ? 3 : 2) | 4, y.hmap0, 1, h_q, ext, res, inject, nullptr);
    else k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes, route, 0, h_q,
                                                            2 | 4, ext, res, inject, nullptr);
    mark("moe_remote");
}

void Engine::Impl::gu_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode,
                        const int* hmap, int side, const Q8& x, const Q8& h) {
    const DT& g = hot_w ? y.hot_g : y.gate_e;
    const DT& u = hot_w ? y.hot_u : y.up_e;
    const int ny = ((mode & 1) ? NT * NUSED : 0) + ((mode & 2) ? 1 : 0);
    k_moe_gu_d<T_IQ4_XS, T_Q8R_ID><<<dim3(16, ny), 256, NT * MOE_GU_SMEM_PER_T, st>>>(
        g.d, u.d, g.row_bytes, g.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NT, mode, hmap, side, x, h);
}
void Engine::Impl::dn_d(cudaStream_t st, const Layer& y, bool hot_w, const MoeRoute* route, int NT, int mode,
                        const int* hmap, int side, const Q8& h, const float* ext, float* res, const float* inject,
                        float* part) {
    const DT& d = hot_w ? y.hot_d : y.down_e;
    k_moe_dn_d<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, NT * MOE_DN_SMEM_PER_T, st>>>(
        d.d, d.row_bytes, d.estride, y.down_s.d, y.down_s.row_bytes, route, NT, mode, hmap, side, h, ext, res, inject, part);
}

// routed experts of layer il on dev1, from x1_q/route1 into part1 (stream s1, current device dev1)
void Engine::Impl::remote_moe(int il) {
    Layer& y = L[il];
    if (cfg.moe_dedup == 1) {
        const int side = y.n_hot > 0 ? 2 : 0;
        gu_d(s1, y, false, route1, 1, 1, y.hmap1, side, x1_q, h1_q);
        dn_d(s1, y, false, route1, 1, 1, y.hmap1, side, h1_q, nullptr, nullptr, nullptr, part1);
        return;
    }
    k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED), 256, 0, s1>>>(
        y.gate_e.d, y.up_e.d, y.gate_e.row_bytes, y.gate_e.estride, nullptr, nullptr, 0, route1, NUSED, x1_q, h1_q);
    k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, nullptr, 0,
                                                       route1, NUSED, h1_q, 1, nullptr, nullptr, nullptr, part1);
}

// the whole dev1 sequence for one token (flags mode)
void Engine::Impl::enqueue_dev1() {
    CK(cudaSetDevice(cfg.dev1));
    CK(cudaMemcpyAsync(step_dev1, step_host, 4, cudaMemcpyHostToDevice, s1));
    for (int il = 0; il < n_layer; ++il) {
        if (slot_of[il] < 0) continue;
        XchSlot* slot = slots + slot_of[il];
        k_xrecv<<<1, 256, 0, s1>>>(slot, step_dev1, il, x1_q, route1, xerr);
        remote_moe(il);
        k_xreply<<<1, 256, 0, s1>>>(part1, slot, step_dev1, il);
    }
    CK(cudaSetDevice(cfg.dev0));
}

void Engine::Impl::enqueue(bool dump_layers) {
    CK(cudaMemcpyAsync(in_dev, in_host, 2 * NE * 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(pos_dev, pos_host, 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(step_dev0, step_host, 4, cudaMemcpyHostToDevice, s0));
    if (mtp_on) CK(cudaMemcpyAsync(tok_dev, tokin_host, 4, cudaMemcpyHostToDevice, s0));
    mark("start");
    k_embed<<<NE / 256, 256, 0, s0>>>(in_dev, res);
    mark("embed");
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        const bool T_ = il == dbg_layer || dbg_layer == 1000;
        if (T_) tap("res_in", res, HCD);
        if (il == ple_layer) {
            if (T_) tap("ple_emb", in_dev + NE, NE);
            k_gemv_float<true><<<HCD / 8, 256, 0, s0>>>(y.ple_key.d, HCD, NE, in_dev + NE, pkey);
            k_gemv_float<true><<<NE / 8, 256, 0, s0>>>(y.ple_val.d, NE, NE, in_dev + NE, pval);
            k_ple_stats<<<1, 256, 0, s0>>>(pkey, pval, res, y.ple_nk.f(), y.ple_nq.f(), eps, pst);
            k_ple_apply<<<HCD / 256, 256, 0, s0>>>(pval, pst, y.ple_nc.f(), y.ple_conv.f(), ple_ring, res, pos_dev, eps);
            mark("ple");
            if (T_) tap("res_after_ple", res, HCD);
        }
        // ---- token mixer
        hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res, eps, part, rstd, lo_f, mixed, mixed_q);
        mark("hc_mix");
        if (T_) { tap("attn_lo", lo_f, 260); tap("attn_mixed", mixed, NE); }
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f});
            mark("gdn_in");
            if (T_) tap("qkvz", qkvz, 12288 + 64);
            float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
            float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
            k_gdn<<<dim3(32, 4), 128, 0, s0>>>(qkvz, qkvz + 12288, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o, pos_dev, eps);
            k_gdn_post<<<32, 128, 0, s0>>>(o, qkvz + 8192, y.ssm_norm.f(), eps, o_q);
            mark("gdn_core");
            if (T_) tap("gdn_o", o, 4096);
            gemvq<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), o_q, OutCombine{res, lo_f + 256});
            mark("gdn_out");
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            gemvq<NE, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkv, 1.f});
            mark("attn_in");
            if (T_) tap("qkv", qkv, 9216);
            const KvL kvl = kv_at(y.attn_idx);
            l_qk_prep(18, qkv, y, qatt, kvl, pos_dev);
            {
                __half* rawl = idx_raw + (size_t)y.attn_idx * cfg.max_ctx * 128;
                void* pooll = pool_at(y.attn_idx);
                k_gemv_bf16_gated<<<512 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, NE, mixed, qi_raw, pos_dev, QSA_TOPB);
                k_gemv_bf16_gated<<<128 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed, ki_raw, pos_dev, -1);
                l_idx_prep(5, qi_raw, ki_raw, y, pos_dev, rawl, pooll, qi);
                l_qsa_score((cfg.max_ctx / 4 + 127) / 128, qi, pooll, pos_dev, qsa_scores);
                k_qsa_topk<<<1, 1024, 0, s0>>>(qsa_scores, pos_dev, qsa_sel, qsa_nsel, qsa_on ? QSA_TOPB : 1 << 30);
                const int nv = (pos + 1) / 4;
                if (T_ && nv > QSA_TOPB) {
                    if (!cfg.pool16) tap("pool_last", (float*)pooll + (size_t)(nv - 1) * 128, 128);
                    tap("qi", qi, 512);
                    tap("scores", qsa_scores, nv);
                    tap("nsel", qsa_nsel, 1, true);
                    tap("sel", qsa_sel, QSA_SEL, true);
                }
            }
            l_attn_sel(dim3(2, ATT_NSPLIT), qatt, kvl, pos_dev, qsa_sel, qsa_nsel, pm, pl, po);
            k_attn_combine2<<<16, 256, 0, s0>>>(pm, pl, po, qkv, att_q);
            mark("attn_core");
            gemvq<4096, T_Q8R_ID>(s0, seg1(y.wo), att_q, OutCombine{res, lo_f + 256});
            mark("attn_out");
        }
        if (T_) tap("res_mid", res, HCD);
        // ---- MoE
        hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res, eps, part, rstd, lo_f, mixed, mixed_q);
        mark("hc_mix");
        if (T_) { tap("ffn_lo", lo_f, 260); tap("ffn_mixed", mixed, NE); }
        layer_moe(il);
        if (T_) { tap("route", route, sizeof(MoeRoute) / 4); tap("res_out", res, HCD); }
        if (dump_layers) {
            CK(cudaStreamSynchronize(s0));
            size_t off = dumpbuf.size();
            dumpbuf.resize(off + HCD);
            CK(cudaMemcpy(dumpbuf.data() + off, res, HCD * 4, cudaMemcpyDeviceToHost));
        }
    }
    // ---- head
    hc_mix<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res, eps, part, rstd, lo_f, mixed, mixed_q);
    mark("head_mix");
    gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
    mark("lm_head");
    CK(cudaMemsetAsync(best, 0, 8, s0));
    k_argmax<<<128, 256, 0, s0>>>(logits, n_vocab, best);
    CK(cudaMemcpyAsync(best_host, best, 8, cudaMemcpyDeviceToHost, s0));
    mark("argmax");
    if (mtp_on) {  // MTP cache entry of this position: (h of the previous position, this token); then h <- this res
        mtp_kv_row(tok_dev, mtp_hprev, pos_dev);
        CK(cudaMemcpyAsync(mtp_hprev, res, HCD * 4, cudaMemcpyDeviceToDevice, s0));
        mark("mtp_kv");
    }
}


// time one launch sequence: captured REP times into a graph, replayed 3x, best time per repetition
template <class F>
static double time_us(cudaStream_t st, F&& f, int rep = 100) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < rep; ++i) f();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int k = 0; k < 4; ++k) {
        CK(cudaEventRecord(a, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        if (k) best = std::min(best, ms * 1000.0 / rep);
    }
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g); cudaEventDestroy(a); cudaEventDestroy(b);
    return best;
}

void Engine::Impl::bench_kernels() {
    CK(cudaSetDevice(cfg.dev0));
    auto rep = [](const char* n, double us, double mb) {
        fprintf(stderr, "  %-22s %8.2f us  %7.2f MB  %7.1f GB/s\n", n, us, mb, mb / us * 1e-3 * 1e3);
    };
    int il = 0; while (!L[il].recur || L[il].moe_dev != 0) ++il;
    Layer& y = L[il];
    auto mb = [](const DT& t) { return (double)t.row_bytes * t.ne[1] * (t.ne[2] > 1 ? 1 : 1) / 1e6; };
    fprintf(stderr, "kernel micro-benchmarks (layer %d):\n", il);
    rep("hc_down (8192->260)", time_us(s0, [&] { const int rows = (int)y.hc_adi.ne[1];
        k_hc_down<T_Q8R_ID><<<dim3(8, (rows + 31) / 32), 256, 0, s0>>>(y.hc_adi.d, rows, y.hc_adi.row_bytes, res, y.hc_an.f(), eps, part, rstd); }), mb(y.hc_adi));
    rep("hc_up2 (256->8192)", time_us(s0, [&] {
        k_hc_up2<T_Q6_K><<<NE / 32, 256, 0, s0>>>(y.hc_aup.d, y.hc_aup.row_bytes, part, 260, res, y.hc_an.f(), rstd, mixed, mixed_q, lo_f); }), mb(y.hc_aup));
    Segs sg; sg.n = 2;
    sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
    sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
    rep("gdn_in Q5_K 2048->12352", time_us(s0, [&] { gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f}); }), mb(y.qkvz) + mb(y.ba));
    float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
    float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
    rep("k_gdn", time_us(s0, [&] { k_gdn<<<dim3(32, 4), 128, 0, s0>>>(qkvz, qkvz + 12288, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o, pos_dev, eps); }), 4.2);
    rep("k_gdn_post", time_us(s0, [&] { k_gdn_post<<<32, 128, 0, s0>>>(o, qkvz + 8192, y.ssm_norm.f(), eps, o_q); }), 0.05);
    rep("ssm_out Q8R 4096->2048", time_us(s0, [&] { gemvq<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), o_q, OutCombine{res, lo_f + 256}); }), mb(y.ssm_out));
    rep("router F32", time_us(s0, [&] { k_router2<<<(NEXP + 1 + 3) / 4, 128, 0, s0>>>(y.router.f(), y.sg.f(), mixed, rlog, ticket, route); }), 2.1);
    rep("moe_gateup (8+1)", time_us(s0, [&] { k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(
            y.gate_e.d, y.up_e.d, y.gate_e.row_bytes, y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q); }),
        8 * 2 * 512 * y.gate_e.row_bytes / 1e6 + 2 * mb(y.gate_s));
    rep("moe_down (8+1)", time_us(s0, [&] { k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
            y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr); }), 8 * 2048 * y.down_e.row_bytes / 1e6 + mb(y.down_s));
    rep("lm_head Q6_K", time_us(s0, [&] { gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f}); }, 10), mb(output));
    int ia = 0; while (L[ia].recur) ++ia;
    Layer& ya = L[ia];
    Segs sa; sa.n = 3;
    sa.s[0] = {ya.wq.d, (int)ya.wq.ne[1], ya.wq.row_bytes, 0};
    sa.s[1] = {ya.wk.d, (int)ya.wk.ne[1], ya.wk.row_bytes, 8192};
    sa.s[2] = {ya.wv.d, (int)ya.wv.ne[1], ya.wv.row_bytes, 8704};
    rep("attn_in Q8R 2048->9216", time_us(s0, [&] { gemvq<NE, T_Q8R_ID>(s0, sa, mixed_q, OutStore{qkv, 1.f}); }), mb(ya.wq) + mb(ya.wk) + mb(ya.wv));
    const KvL kva = kv_at(ya.attn_idx);
    rep("qk_prep", time_us(s0, [&] { l_qk_prep(18, qkv, ya, qatt, kva, pos_dev); }), 0.04);
    if (!cfg.kv8)
        rep("attn (split)", time_us(s0, [&] { k_attn<<<dim3(2, ATT_NSPLIT), 256, 0, s0>>>(qatt, (const __half*)kva.k,
            (const __half*)kva.v, pos_dev, 1.f / 16.f, pm, pl, po); }), 0.0);
    rep("attn_combine2", time_us(s0, [&] { k_attn_combine2<<<16, 256, 0, s0>>>(pm, pl, po, qkv, att_q); }), 0.5);
    rep("attn_out Q8R 4096->2048", time_us(s0, [&] { gemvq<4096, T_Q8R_ID>(s0, seg1(ya.wo), att_q, OutCombine{res, lo_f + 256}); }), mb(ya.wo));
    rep("empty kernel", time_us(s0, [&] { k_embed<<<1, 32, 0, s0>>>(in_dev, ext); }), 0);
    // cold-cache versions: cycle through every layer's weights (far more than the L2)
    {
        std::vector<int> gl; for (int i = 0; i < n_layer; ++i) if (L[i].recur) gl.push_back(i);
        int k = 0;
        rep("COLD gdn_in (all GDN layers)", time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]];
            Segs q; q.n = 2; q.s[0] = {z.qkvz.d, (int)z.qkvz.ne[1], z.qkvz.row_bytes, 0}; q.s[1] = {z.ba.d, (int)z.ba.ne[1], z.ba.row_bytes, 12288};
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, q, mixed_q, OutStore{qkvz, 1.f}); }, 120), mb(y.qkvz) + mb(y.ba));
        k = 0;
        rep("COLD ssm_out", time_us(s0, [&] { Layer& z = L[gl[k++ % gl.size()]]; gemvq<4096, T_Q8R_ID>(s0, seg1(z.ssm_out), o_q, OutCombine{res, lo_f + 256}); }, 120), mb(y.ssm_out));
        k = 0;
        rep("COLD hc_down", time_us(s0, [&] { Layer& z = L[k++ % n_layer]; const int rows = (int)z.hc_adi.ne[1];
            k_hc_down<T_Q8R_ID><<<dim3(8, (rows + 31) / 32), 256, 0, s0>>>(z.hc_adi.d, rows, z.hc_adi.row_bytes, res, z.hc_an.f(), eps, part, rstd); }, 120), mb(y.hc_adi));
        k = 0;
        rep("COLD hc_up2", time_us(s0, [&] { Layer& z = L[k++ % n_layer];
            k_hc_up2<T_Q6_K><<<NE / 32, 256, 0, s0>>>(z.hc_aup.d, z.hc_aup.row_bytes, part, 260, res, z.hc_an.f(), rstd, mixed, mixed_q, lo_f); }, 120), mb(y.hc_aup));
        k = 0;
        rep("COLD router", time_us(s0, [&] { Layer& z = L[k++ % n_layer];
            k_router2<<<(NEXP + 1 + 3) / 4, 128, 0, s0>>>(z.router.f(), z.sg.f(), mixed, rlog, ticket, route); }, 120), 2.1);
        std::vector<int> ll; for (int i = 0; i < n_layer; ++i) if (L[i].moe_dev == 0) ll.push_back(i);
        k = 0;
        rep("COLD moe_gateup", time_us(s0, [&] { Layer& z = L[ll[k++ % ll.size()]];
            k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(z.gate_e.d, z.up_e.d, z.gate_e.row_bytes, z.gate_e.estride,
                z.gate_s.d, z.up_s.d, z.gate_s.row_bytes, route, NUSED, mixed_q, h_q); }, 120), 8 * 2 * 512 * y.gate_e.row_bytes / 1e6 + 2 * mb(y.gate_s));
        k = 0;
        rep("COLD moe_down", time_us(s0, [&] { Layer& z = L[ll[k++ % ll.size()]];
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(z.down_e.d, z.down_e.row_bytes, z.down_e.estride, z.down_s.d,
                z.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr); }, 120), 8 * 2048 * y.down_e.row_bytes / 1e6 + mb(y.down_s));
    }

}
void Engine::bench_kernels() { p_->bench_kernels(); }


// ------------------------------------------------------------------ chunked prefill
void Engine::Impl::alloc_prefill() {
    const size_t T = (size_t)std::max(1, std::min(TMAX, cfg.prefill_chunk));  // smaller chunks: smaller buffers
    pb_T = (int)T;
    CK(cudaSetDevice(cfg.dev0));
    auto f = [](size_t n) { return (float*)dmalloc(n * 4); };
    auto q8b = [](size_t rows, size_t K) { Q8B q; q.q = (int8_t*)dmalloc(rows * K); q.d = (float*)dmalloc(rows * K / 32 * 4); q.s = (float*)dmalloc(rows * K / 32 * 4); return q; };
    pb.emb = f(T * NE); pb.ple = f(T * NE); pb.res = f(T * HCD); pb.rstd = f(T * 4); pb.part = f(8 * T * 260);
    pb.lo = f(T * 260); pb.mixed = f(T * NE); pb.qkvz = f(T * 12352); pb.conv = f(T * 8192); pb.qn = f(T * 2048);
    pb.kn = f(T * 2048); pb.gb = f(T * 64); pb.o = f(T * 4096); pb.qkv = f(T * 9216); pb.qatt = f(T * 4096);
    pb.att = f(T * 4096); pb.rlog = f(T * 260); pb.wts = f(T * 8); pb.sg = f(T); pb.hp = f(T * 8 * FFE);
    pb.yp = f(T * 8 * NE); pb.hsh = f(T * FFE); pb.ysh = f(T * NE); pb.ext = f(T * NE); pb.pkey = f(T * HCD);
    pb.pval = f(T * NE); pb.pst = f(T * 8); pb.nrm = f(T * HCD);
    pb.ids = (int*)dmalloc(T * 8 * 4); pb.counts = (int*)dmalloc(256 * 4); pb.offs = (int*)dmalloc(256 * 4);
    pb.fill = (int*)dmalloc(256 * 4); pb.list = (int*)dmalloc(T * 8 * 4); pb.ilist = (int*)dmalloc(T * 4);
    pb.icount = (int*)dmalloc(16); pb.ioffs = (int*)dmalloc(16);
    pb.gu = f(T * 8 * 1024); pb.gush = f(T * 1024);
    pb.work = (int*)dmalloc((T * 8 / 32 + 256) * 4); pb.nwork = (int*)dmalloc(16);
    pb.xnq = q8b(T, HCD); pb.loq = q8b(T, 256); pb.lo_raw = f(T * 260); pb.hgate = f(T * HCD);
    pb.qib_raw = f(T * 512); pb.kib_raw = f(T * 128); pb.qib = f(T * 512);
    pb.scores = f(T * (size_t)(cfg.max_ctx / 4 + 1)); pb.sel = (int*)dmalloc(T * QSA_SEL * 4); pb.nsel = (int*)dmalloc(T * 4);
    pb.mq = q8b(T, NE); pb.oq = q8b(T, 4096); pb.aq = q8b(T, 4096); pb.hq = q8b(T * 8, FFE); pb.hshq = q8b(T, FFE);
    CK(cudaSetDevice(cfg.dev1));
    pb.x1 = q8b(T, NE); pb.ids1 = (int*)dmalloc(T * 8 * 4); pb.counts1 = (int*)dmalloc(256 * 4);
    pb.offs1 = (int*)dmalloc(256 * 4); pb.fill1 = (int*)dmalloc(256 * 4); pb.list1 = (int*)dmalloc(T * 8 * 4);
    pb.gu1 = f(T * 8 * 1024);
    pb.work1 = (int*)dmalloc((T * 8 / 32 + 256) * 4); pb.nwork1 = (int*)dmalloc(16);
    pb.wts1 = f(T * 8); pb.hp1 = f(T * 8 * FFE); pb.yp1 = f(T * 8 * NE); pb.part1 = f(T * NE); pb.hq1 = q8b(T * 8, FFE);
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaHostAlloc(&pb.in_host, T * 2 * NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&pb.xh, T * (NE + 128 * 4 + 64), cudaHostAllocPortable));
    CK(cudaHostAlloc(&pb.parth, T * NE * 4, cudaHostAllocPortable));
    CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
    pb_ready = true;
}

template <int K, int TT, int T0, int T1 = T0, int T2 = T0, class Out>
static void gemmq(cudaStream_t st, const Segs& sg, int T, const Q8B& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    k_gemm_q<K, TT, T0, T1, T2, Out><<<dim3((T + TT - 1) / TT, (rows + GemmB<TT>::ROWS - 1) / GemmB<TT>::ROWS), 256, 0, st>>>(sg, rows, T, in, out);
}
template <int K, int BN, int T0, int T1 = T0, int T2 = T0, class Out>
static void mmq(cudaStream_t st, const Segs& sg, int T, const Q8B& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    k_mmq<K, BN, T0, T1, T2, false, Out><<<dim3((T + BN - 1) / BN, (rows + 63) / 64), 128, 0, st>>>(
        sg, rows, T, in, out, nullptr, nullptr, nullptr, 0, 0, nullptr, 0);
}
// grouped (per-expert pair lists): yp[pair][ld]. With a work list (from k_scan_work) only real tiles are launched:
// max_items = total_pairs / BN + n_exp.
template <int K, int BN, int T0>
static void mmq_g(cudaStream_t st, const Segs& sg, int max_pairs, int n_exp, const Q8B& in, const int* counts, const int* offs,
                  const int* list, int shift, size_t estride, float* yp, int ld, const int* work = nullptr,
                  const int* nwork = nullptr, int max_items = 0) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    if (work) {
        k_mmq<K, BN, T0, T0, T0, true, OutNone><<<dim3(max_items, (rows + 63) / 64, 1), 128, 0, st>>>(
            sg, rows, 0, in, OutNone{}, counts, offs, list, shift, estride, yp, ld, work, nwork);
        return;
    }
    k_mmq<K, BN, T0, T0, T0, true, OutNone><<<dim3((max_pairs + BN - 1) / BN, (rows + 63) / 64, n_exp), 128, 0, st>>>(
        sg, rows, 0, in, OutNone{}, counts, offs, list, shift, estride, yp, ld);
}
static Segs seg2(const DT& a, const DT& b) {
    Segs s; s.n = 2;
    s.s[0] = {a.d, (int)a.ne[1], a.row_bytes, 0};
    s.s[1] = {b.d, (int)b.ne[1], b.row_bytes, (int)a.ne[1]};
    return s;
}

template <int TD, int TU>
static void hc_mix_b(cudaStream_t st, const DT& norm, const DT& down, const DT& up, float* res, float eps, int T,
                     Engine::Impl::PB& pb) {
    const int rows = (int)down.ne[1];
    k_rstd_b<<<T, 128, 0, st>>>(res, eps, pb.rstd);
    if (getenv("MODELATOR_DP4A") == nullptr) {  // tensor cores: quantize xn once, two GEMMs, then the mix
        k_hc_xn_b<<<dim3(HCD / 32 / 8, T), 256, 0, st>>>(res, norm.f(), pb.rstd, pb.xnq);
        mmq<HCD, 64, TD>(st, seg1(down), T, pb.xnq, OutStoreB{pb.lo_raw, rows});
        k_hc_lo_b<<<T, 256, 0, st>>>(pb.lo_raw, rows, pb.lo, pb.loq);
        mmq<256, 64, TU>(st, seg1(up), T, pb.loq, OutStoreB{pb.hgate, HCD});
        k_hc_mix_b<<<dim3(NE / 256, T), 256, 0, st>>>(pb.hgate, res, norm.f(), pb.rstd, pb.mixed, pb.mq);
        return;
    }
    k_hc_down_b<TD><<<dim3((T + 7) / 8, (rows + 31) / 32, 8), 256, 0, st>>>(down.d, rows, down.row_bytes, res, norm.f(), pb.rstd, T, pb.part);
    k_hc_up_b<TU><<<dim3((T + 7) / 8, NE / 32), 256, 0, st>>>(up.d, up.row_bytes, pb.part, rows, res, norm.f(), pb.rstd, T, pb.mixed, pb.mq, pb.lo);
}

int Engine::Impl::prefill_chunk(const int* toks, int T) {
    if (!pb_ready) alloc_prefill();
    if (T > pb_T) throw std::runtime_error("prefill chunk larger than the prefill buffers");
    CK(cudaSetDevice(cfg.dev0));
    if (dump) dumpbuf.clear();
    const int pos0 = pos;
    // host inputs: embeddings and n-gram rows
    for (int t = 0; t < T; ++t) {
        prepare_inputs(toks[t]);  // writes in_host (embed | ple) and appends to hist
        memcpy(pb.in_host + (size_t)t * 2 * NE, in_host, 2 * NE * 4);
    }
    CK(cudaMemcpy2DAsync(pb.emb, NE * 4, pb.in_host, 2 * NE * 4, NE * 4, T, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpy2DAsync(pb.ple, NE * 4, pb.in_host + NE, 2 * NE * 4, NE * 4, T, cudaMemcpyHostToDevice, s0));
    mark("p_start");
    k_embed_b<<<dim3(NE / 256, T), 256, 0, s0>>>(pb.emb, T, pb.res);
    k_iota<<<(T + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, T);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        if (il == ple_layer) {
            k_gemm_bf16_b<<<dim3((T + 3) / 4, HCD / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ple_key.d, HCD, pb.ple, T, pb.pkey);
            k_gemm_bf16_b<<<dim3((T + 3) / 4, NE / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ple_val.d, NE, pb.ple, T, pb.pval);
            k_ple_stats_b<<<T, 256, 0, s0>>>(pb.pkey, pb.pval, pb.res, y.ple_nk.f(), y.ple_nq.f(), eps, pb.pst);
            k_ple_apply_b<<<HCD / 256, 256, 0, s0>>>(pb.pval, pb.pst, y.ple_nc.f(), y.ple_conv.f(), ple_ring, pb.nrm, pb.res, pos0, T, eps);
            mark("p_ple");
        }
        mark("p_misc");
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, pb.res, eps, T, pb);
        mark("p_hcmix");
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            if (use_mmq) mmq<NE, 64, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
            else gemmq<NE, 16, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
            mark("p_gdn_in");
            float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
            float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
            k_gdn_conv_b<<<8192 / 256, 256, 0, s0>>>(pb.qkvz, y.conv.f(), ring, pos0, T, pb.conv);
            k_gdn_prep_b<<<T, 256, 0, s0>>>(pb.conv, pb.qkvz, y.dt.f(), y.a.f(), eps, pb.qn, pb.kn, pb.gb);
            mark("p_gdn_conv");
            k_gdn_seq<<<dim3(32, 4), 128, 0, s0>>>(pb.qn, pb.kn, pb.conv, pb.gb, S, T, pb.o);
            mark("p_gdn_seq");
            k_gdn_post_b<<<dim3(T, 32), 128, 0, s0>>>(pb.o, pb.qkvz, y.ssm_norm.f(), eps, pb.oq);
            mark("p_gdn_post");
            if (use_mmq) mmq<4096, 64, T_Q8R_ID>(s0, seg1(y.ssm_out), T, pb.oq, OutCombineB{pb.res, pb.lo});
            else gemmq<4096, 8, T_Q8R_ID>(s0, seg1(y.ssm_out), T, pb.oq, OutCombineB{pb.res, pb.lo});
            mark("p_gdn_out");
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            if (use_mmq) mmq<NE, 64, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkv, 9216});
            else gemmq<NE, 16, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkv, 9216});
            mark("p_attn_in");
            const KvL kvl = kv_at(y.attn_idx);
            l_qk_prep_b(T, pb.qkv, y, pb.qatt, kvl, pos0);
            {
                __half* rawl = idx_raw + (size_t)y.attn_idx * cfg.max_ctx * 128;
                void* pooll = pool_at(y.attn_idx);
                const int ld = cfg.max_ctx / 4 + 1;
                const bool any_sel = qsa_on && (pos0 + T) / 4 > QSA_TOPB;
                k_gemm_bf16_b<<<dim3((T + 3) / 4, 128 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, pb.mixed, T, pb.kib_raw);
                if (any_sel) k_gemm_bf16_b<<<dim3((T + 3) / 4, 512 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, pb.mixed, T, pb.qib_raw);
                k_idx_prep_b<<<dim3(T, any_sel ? 5 : 5), 128, 0, s0>>>(pb.qib_raw, pb.kib_raw, y.iqn.f(), pos0, rope_base, n_rot, rawl, pb.qib);
                const int b_first = pos0 / 4, b_end = (pos0 + T) / 4;  // blocks whose last member (4b+3) is in the chunk
                if (b_end > b_first) l_idx_pool_b(b_end - b_first, rawl, y, b_first, pooll);
                if (any_sel) {
                    l_qsa_score_b(dim3(((pos0 + T) / 4 + 127) / 128, T), pb.qib, pooll, pos0, ld, pb.scores);
                    k_qsa_topk_b<<<T, 1024, 0, s0>>>(pb.scores, pos0, ld, pb.sel, pb.nsel);
                }
                mark("p_qsa_select");
                l_attn_prefill(T, getenv("MODELATOR_ATTN2") != nullptr, pb.qatt, kvl, pb.qkv, pos0, pb.sel,
                               any_sel ? pb.nsel : nullptr, pb.att);
                mark("p_attn_kernel");
            }
            k_quant_rows<<<dim3(4096 / 32 / 8, T), 256, 0, s0>>>(pb.att, 4096, pb.aq);
            mark("p_attn_core");
            if (use_mmq) mmq<4096, 64, T_Q8R_ID>(s0, seg1(y.wo), T, pb.aq, OutCombineB{pb.res, pb.lo});
            else gemmq<4096, 8, T_Q8R_ID>(s0, seg1(y.wo), T, pb.aq, OutCombineB{pb.res, pb.lo});
            mark("p_attn_out");
        }
        // ---- MoE
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, T, pb);
        mark("p_hcmix");
        k_router_b<<<dim3((T + 3) / 4, (NEXP + 1 + 3) / 4), 128, 0, s0>>>(y.router.f(), y.sg.f(), pb.mixed, T, pb.rlog);
        const bool local = y.moe_dev == 0;
        if (local) CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(T + 7) / 8, 256, 0, s0>>>(pb.rlog, T, pb.ids, pb.wts, pb.sg, local ? pb.counts : nullptr);
        mark("p_router");
        if (!local) {
            // ship x and the routes to dev1
            const size_t xb = (size_t)T * NE, sb = (size_t)T * 64 * 4;
            CK(cudaMemcpyAsync(pb.xh, pb.mq.q, xb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb, pb.mq.d, sb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + sb, pb.mq.s, sb, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + 2 * sb, pb.ids, T * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaMemcpyAsync(pb.xh + xb + 2 * sb + T * 32, pb.wts, T * 8 * 4, cudaMemcpyDeviceToHost, s0));
            CK(cudaEventRecord(ev_to1, s0));
            CK(cudaStreamWaitEvent(s1, ev_to1, 0));
            CK(cudaSetDevice(cfg.dev1));
            CK(cudaMemcpyAsync(pb.x1.q, pb.xh, xb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.x1.d, pb.xh + xb, sb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.x1.s, pb.xh + xb + sb, sb, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.ids1, pb.xh + xb + 2 * sb, T * 8 * 4, cudaMemcpyHostToDevice, s1));
            CK(cudaMemcpyAsync(pb.wts1, pb.xh + xb + 2 * sb + T * 32, T * 8 * 4, cudaMemcpyHostToDevice, s1));
            CK(cudaMemsetAsync(pb.counts1, 0, 256 * 4, s1));
            k_count_b<<<(T * 8 + 255) / 256, 256, 0, s1>>>(pb.ids1, T * 8, pb.counts1);
            k_scan_work<<<1, 256, 0, s1>>>(pb.counts1, pb.offs1, pb.fill1, pb.work1, pb.nwork1, 32);
            k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s1>>>(pb.ids1, T, pb.offs1, pb.fill1, pb.list1);
            if (use_mmq) {
                const int mi = T * 8 / 32 + NEXP;
                mmq_g<NE, 32, T_IQ4_XS>(s1, seg2(y.gate_e, y.up_e), T, NEXP, pb.x1, pb.counts1, pb.offs1, pb.list1, 3, y.gate_e.estride, pb.gu1, 1024, pb.work1, pb.nwork1, mi);
                k_moe_act<<<dim3(2, T * 8), 256, 0, s1>>>(pb.gu1, pb.hq1);
                mmq_g<FFE, 32, T_Q4_K>(s1, seg1(y.down_e), T, NEXP, pb.hq1, pb.counts1, pb.offs1, pb.list1, 0, y.down_e.estride, pb.yp1, NE, pb.work1, pb.nwork1, mi);
            } else {
            k_moe_gateup_b<T_IQ4_XS><<<dim3((T + 15) / 16, FFE / 8, NEXP), 256, 0, s1>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, pb.counts1, pb.offs1, pb.list1, pb.x1, pb.hp1, 3);
            k_quant_rows<<<dim3(FFE / 32 / 8, T * 8), 256, 0, s1>>>(pb.hp1, FFE, pb.hq1);
            k_moe_down_b<T_Q4_K><<<dim3((T + 15) / 16, NE / 16, NEXP), 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
                pb.counts1, pb.offs1, pb.list1, pb.hq1, pb.yp1);
            }
            k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s1>>>(pb.yp1, pb.wts1, nullptr, nullptr, nullptr, nullptr, nullptr, pb.part1);
            CK(cudaMemcpyAsync(pb.parth, pb.part1, (size_t)T * NE * 4, cudaMemcpyDeviceToHost, s1));
            CK(cudaEventRecord(ev_to0, s1));
            CK(cudaSetDevice(cfg.dev0));
        } else {
            k_scan_work<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill, pb.work, pb.nwork, 32);
            k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, T, pb.offs, pb.fill, pb.list);
            mark("p_moe_group");
            if (use_mmq) {
                const int mi = T * 8 / 32 + NEXP;
                mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024, pb.work, pb.nwork, mi);
                k_moe_act<<<dim3(2, T * 8), 256, 0, s0>>>(pb.gu, pb.hq);
                mark("p_moe_gateup");
                mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE, pb.work, pb.nwork, mi);
            } else {
            k_moe_gateup_b<T_IQ4_XS><<<dim3((T + 15) / 16, FFE / 8, NEXP), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, pb.counts, pb.offs, pb.list, pb.mq, pb.hp, 3);
            mark("p_moe_gateup");
            k_quant_rows<<<dim3(FFE / 32 / 8, T * 8), 256, 0, s0>>>(pb.hp, FFE, pb.hq);
            k_moe_down_b<T_Q4_K><<<dim3((T + 15) / 16, NE / 16, NEXP), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
                pb.counts, pb.offs, pb.list, pb.hq, pb.yp);
            }
            mark("p_moe_down");
        }
        // shared expert (dev0) as a one-expert group over all tokens
        if (use_mmq) {
            mmq_g<NE, 64, T_Q8R_ID>(s0, seg2(y.gate_s, y.up_s), T, 1, pb.mq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.gush, 1024);
            k_moe_act<<<dim3(2, T), 256, 0, s0>>>(pb.gush, pb.hshq);
            mmq_g<FFE, 64, T_Q8R_ID>(s0, seg1(y.down_s), T, 1, pb.hshq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.ysh, NE);
        } else {
        k_moe_gateup_b<T_Q8R_ID><<<dim3((T + 15) / 16, FFE / 8, 1), 256, 0, s0>>>(y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.mq, pb.hsh, 0);
        k_quant_rows<<<dim3(FFE / 32 / 8, T), 256, 0, s0>>>(pb.hsh, FFE, pb.hshq);
        k_moe_down_b<T_Q8R_ID><<<dim3((T + 15) / 16, NE / 16, 1), 256, 0, s0>>>(y.down_s.d, y.down_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.hshq, pb.ysh);
        }
        mark("p_shared");
        if (local) {
            k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        } else {
            CK(cudaStreamWaitEvent(s0, ev_to0, 0));
            CK(cudaMemcpyAsync(pb.ext, pb.parth, (size_t)T * NE * 4, cudaMemcpyHostToDevice, s0));
            k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(nullptr, nullptr, pb.sg, pb.ysh, pb.ext, pb.lo, pb.res, nullptr);
            mark("p_moe_remote_wait");
        }
        mark("p_combine");
        if (dump) {
            CK(cudaStreamSynchronize(s0));
            size_t off = dumpbuf.size();
            dumpbuf.resize(off + HCD);
            CK(cudaMemcpy(dumpbuf.data() + off, pb.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToHost));
        }
    }
    if (mtp_on) {
        // MTP cache entries of the chunk's positions: (final residual of the previous position, token). Only K/V and
        // the indexer keys are needed (no attention, MoE or head). pb.yp and pb.pkey are free at this point.
        Layer& y = M;
        Q8B mx;
        mx.q = (int8_t*)pb.yp;
        mx.d = (float*)((int8_t*)pb.yp + (size_t)T * 16384);
        mx.s = mx.d + (size_t)T * 512;
        k_mtp_prep_b<<<dim3(4, T), 256, 0, s0>>>(pb.emb, pb.res, mtp_hprev, m_enorm.f(), m_hnorm.f(), eps, mx);
        mmq<4096, 64, T_Q5_K>(s0, seg1(m_eh), 4 * T, mx, OutStoreB{pb.pkey, NE});
        hc_mix_b<T_Q5_K, T_Q5_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, pb.pkey, eps, T, pb);
        Segs sg; sg.n = 3;
        sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
        sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
        sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
        mmq<NE, 64, T_Q5_K>(s0, sg, T, pb.mq, OutStoreB{pb.qkv, 9216});
        l_qk_prep_b(T, pb.qkv, y, pb.qatt, kv_mtp(), pos0);
        k_gemm_bf16_b<<<dim3((T + 3) / 4, 128 / 8), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, pb.mixed, T, pb.kib_raw);
        k_idx_prep_b<<<dim3(T, 5), 128, 0, s0>>>(pb.qib_raw, pb.kib_raw, y.iqn.f(), pos0, rope_base, n_rot, raw_m, pb.qib);
        const int b_first = pos0 / 4, b_end = (pos0 + T) / 4;
        if (b_end > b_first) l_idx_pool_b(b_end - b_first, raw_m, y, b_first, pool_m);
        CK(cudaMemcpyAsync(mtp_hprev, pb.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, s0));
        mark("p_mtp");
        spec_need0 = true;
    }
    if (all_logits) {  // debug: logits for every position of the chunk
        hc_mix_b<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, pb.res, eps, T, pb);
        float* lg_all = (float*)dmalloc((size_t)T * n_vocab * 4);
        CK(cudaDeviceSynchronize());  // dmalloc's memset runs on the legacy stream
        gemmq<NE, 16, T_Q6_K>(s0, seg1(output), T, pb.mq, OutStoreB{lg_all, n_vocab});
        const size_t off = all_logits_buf.size();
        all_logits_buf.resize(off + (size_t)T * n_vocab);
        CK(cudaMemcpy(all_logits_buf.data() + off, lg_all, (size_t)T * n_vocab * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(lg_all));
    }
    // head on the last token, through the decode kernels
    CK(cudaMemcpyAsync(res, pb.res + (size_t)(T - 1) * HCD, HCD * 4, cudaMemcpyDeviceToDevice, s0));
    hc_mix<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res, eps, part, rstd, lo_f, mixed, mixed_q);
    gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
    CK(cudaMemsetAsync(best, 0, 8, s0));
    k_argmax<<<128, 256, 0, s0>>>(logits, n_vocab, best);
    CK(cudaMemcpyAsync(best_host, best, 8, cudaMemcpyDeviceToHost, s0));
    CK(cudaStreamSynchronize(s0));
    if (prof) prof_collect();
    pos = pos0 + T;
    unsigned long long k = *best_host;
    return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu));
}


// self-test: batched kernels vs decode kernels on the same inputs (after a chunked prefill of T tokens)
void Engine::Impl::selftest(int T) {
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    std::vector<float> mb((size_t)T * NE), md(NE), lb((size_t)T * 260), ld(260), yb((size_t)T * 9216), yd(9216);
    // batched hc mix (head weights) over pb.res
    hc_mix_b<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, pb.res, eps, T, pb);
    Segs sa; Layer& ya = L[3]; sa.n = 3;
    sa.s[0] = {ya.wq.d, (int)ya.wq.ne[1], ya.wq.row_bytes, 0};
    sa.s[1] = {ya.wk.d, (int)ya.wk.ne[1], ya.wk.row_bytes, 8192};
    sa.s[2] = {ya.wv.d, (int)ya.wv.ne[1], ya.wv.row_bytes, 8704};
    gemmq<NE, 16, T_Q8R_ID>(s0, sa, T, pb.mq, OutStoreB{pb.qkv, 9216});
    CK(cudaStreamSynchronize(s0));
    CK(cudaMemcpy(mb.data(), pb.mixed, mb.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lb.data(), pb.lo, lb.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(yb.data(), pb.qkv, yb.size() * 4, cudaMemcpyDeviceToHost));
    double worst_m = 0, worst_l = 0, worst_y = 0;
    for (int t = 0; t < T; ++t) {
        CK(cudaMemcpy(res, pb.res + (size_t)t * HCD, HCD * 4, cudaMemcpyDeviceToDevice));
        hc_mix<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res, eps, part, rstd, lo_f, mixed, mixed_q);
        gemvq<NE, T_Q8R_ID>(s0, sa, mixed_q, OutStore{qkv, 1.f});
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(md.data(), mixed, NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ld.data(), lo_f, 256 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yd.data(), qkv, 9216 * 4, cudaMemcpyDeviceToHost));
        double em = 0, nm = 0, el = 0, nl = 0, ey = 0, ny = 0;
        for (int j = 0; j < NE; ++j) { double d = mb[(size_t)t * NE + j] - md[j]; em += d * d; nm += (double)md[j] * md[j]; }
        for (int j = 0; j < 256; ++j) { double d = lb[(size_t)t * 260 + j] - ld[j]; el += d * d; nl += (double)ld[j] * ld[j]; }
        for (int j = 0; j < 9216; ++j) { double d = yb[(size_t)t * 9216 + j] - yd[j]; ey += d * d; ny += (double)yd[j] * yd[j]; }
        const double rm = sqrt(em / nm), rl = sqrt(el / nl), ry = sqrt(ey / ny);
        worst_m = std::max(worst_m, rm); worst_l = std::max(worst_l, rl); worst_y = std::max(worst_y, ry);
        if (t < 10 || rm > 1e-3 || rl > 1e-3 || ry > 1e-2) fprintf(stderr, "  t=%3d  lo %.2e  mixed %.2e  qkv-gemm %.2e\n", t, rl, rm, ry);
    }
    fprintf(stderr, "selftest: worst rel err lo %.2e mixed %.2e qkv-gemm %.2e\n", worst_l, worst_m, worst_y);
    // ---- lm_head (Q6_K) and gdn_in (Q5_K) GEMMs vs GEMV, on the head mixed rows
    {
        const int V = n_vocab;
        float* lg_all = (float*)dmalloc((size_t)T * V * 4);
        CK(cudaDeviceSynchronize());
        gemmq<NE, 16, T_Q6_K>(s0, seg1(output), T, pb.mq, OutStoreB{lg_all, V});
        Segs sg; Layer& y0 = L[0]; sg.n = 2;
        sg.s[0] = {y0.qkvz.d, (int)y0.qkvz.ne[1], y0.qkvz.row_bytes, 0};
        sg.s[1] = {y0.ba.d, (int)y0.ba.ne[1], y0.ba.row_bytes, 12288};
        gemmq<NE, 16, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
        CK(cudaStreamSynchronize(s0));
        std::vector<float> A((size_t)V), B((size_t)V), C(12352), D(12352);
        double wl = 0, wq = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(mixed_q.q, pb.mq.q + (size_t)t * NE, NE, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.d, pb.mq.d + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.s, pb.mq.s + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f});
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(A.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(B.data(), lg_all + (size_t)t * V, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(C.data(), qkvz, 12352 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(D.data(), pb.qkvz + (size_t)t * 12352, 12352 * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0, e2 = 0, n2 = 0;
            for (int i = 0; i < V; ++i) { double d = A[i] - B[i]; e1 += d * d; n1 += (double)A[i] * A[i]; }
            for (int i = 0; i < 12352; ++i) { double d = C[i] - D[i]; e2 += d * d; n2 += (double)C[i] * C[i]; }
            wl = std::max(wl, sqrt(e1 / n1)); wq = std::max(wq, sqrt(e2 / n2));
        }
        cudaFree(lg_all);
        fprintf(stderr, "selftest: worst rel err lm_head Q6_K gemm %.2e, gdn_in Q5_K gemm %.2e\n", wl, wq);
    }
    // ---- MoE of layer 0 (local experts): batched grouped path vs decode path, compared as res updates
    {
        Layer& y = L[0];
        std::vector<float> r0((size_t)T * HCD), rb((size_t)T * HCD), rd(HCD);
        CK(cudaMemcpy(r0.data(), pb.res, r0.size() * 4, cudaMemcpyDeviceToHost));
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, T, pb);
        k_router_b<<<dim3((T + 3) / 4, (NEXP + 1 + 3) / 4), 128, 0, s0>>>(y.router.f(), y.sg.f(), pb.mixed, T, pb.rlog);
        CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(T + 7) / 8, 256, 0, s0>>>(pb.rlog, T, pb.ids, pb.wts, pb.sg, pb.counts);
        k_scan256<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill);
        k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, T, pb.offs, pb.fill, pb.list);
        k_moe_gateup_b<T_IQ4_XS><<<dim3((T + 15) / 16, FFE / 8, NEXP), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, pb.counts, pb.offs, pb.list, pb.mq, pb.hp, 3);
        k_quant_rows<<<dim3(FFE / 32 / 8, T * 8), 256, 0, s0>>>(pb.hp, FFE, pb.hq);
        k_moe_down_b<T_Q4_K><<<dim3((T + 15) / 16, NE / 16, NEXP), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            pb.counts, pb.offs, pb.list, pb.hq, pb.yp);
        k_iota<<<(T + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, T);
        k_moe_gateup_b<T_Q8R_ID><<<dim3((T + 15) / 16, FFE / 8, 1), 256, 0, s0>>>(y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.mq, pb.hsh, 0);
        k_quant_rows<<<dim3(FFE / 32 / 8, T), 256, 0, s0>>>(pb.hsh, FFE, pb.hshq);
        k_moe_down_b<T_Q8R_ID><<<dim3((T + 15) / 16, NE / 16, 1), 256, 0, s0>>>(y.down_s.d, y.down_s.row_bytes, 0,
            pb.icount, pb.ioffs, pb.ilist, pb.hshq, pb.ysh);
        k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(rb.data(), pb.res, rb.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(res, r0.data() + (size_t)t * HCD, HCD * 4, cudaMemcpyHostToDevice));
            hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res, eps, part, rstd, lo_f, mixed, mixed_q);
            k_router2<<<(NEXP + 1 + 3) / 4, 128, 0, s0>>>(y.router.f(), y.sg.f(), mixed, rlog, ticket, route);
            k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q);
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
                y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr);
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(rd.data(), res, HCD * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0;
            for (int i = 0; i < HCD; ++i) {
                const double dd = rd[i] - r0[(size_t)t * HCD + i], db = rb[(size_t)t * HCD + i] - r0[(size_t)t * HCD + i];
                e1 += (dd - db) * (dd - db); n1 += dd * dd;
            }
            const double rel = sqrt(e1 / n1);
            worst = std::max(worst, rel);
            if (rel > 1e-3) fprintf(stderr, "  moe t=%d rel err of the update %.3e\n", t, rel);
        }
        fprintf(stderr, "selftest: worst rel err MoE update %.2e\n", worst);
    }
    // ---- tensor-core GEMM vs decode GEMV, per element (gdn_in Q5_K+Q8R, lm_head Q6_K two-scale path)
    {
        const int V = n_vocab;
        float* lg_all = (float*)dmalloc((size_t)T * V * 4);
        CK(cudaDeviceSynchronize());
        mmq<NE, 64, T_Q6_K>(s0, seg1(output), T, pb.mq, OutStoreB{lg_all, V});
        Segs sg; Layer& y0 = L[0]; sg.n = 2;
        sg.s[0] = {y0.qkvz.d, (int)y0.qkvz.ne[1], y0.qkvz.row_bytes, 0};
        sg.s[1] = {y0.ba.d, (int)y0.ba.ne[1], y0.ba.row_bytes, 12288};
        mmq<NE, 64, T_Q5_K, T_Q8R_ID>(s0, sg, T, pb.mq, OutStoreB{pb.qkvz, 12352});
        CK(cudaStreamSynchronize(s0));
        std::vector<float> A((size_t)V), B((size_t)V), C(12352), D(12352);
        double wl = 0, wq = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(mixed_q.q, pb.mq.q + (size_t)t * NE, NE, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.d, pb.mq.d + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(mixed_q.s, pb.mq.s + (size_t)t * 64, 256, cudaMemcpyDeviceToDevice));
            gemvq<NE, T_Q6_K>(s0, seg1(output), mixed_q, OutStore{logits, 1.f});
            gemvq<NE, T_Q5_K, T_Q8R_ID>(s0, sg, mixed_q, OutStore{qkvz, 1.f});
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(A.data(), logits, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(B.data(), lg_all + (size_t)t * V, (size_t)V * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(C.data(), qkvz, 12352 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(D.data(), pb.qkvz + (size_t)t * 12352, 12352 * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0, e2 = 0, n2 = 0;
            for (int i = 0; i < V; ++i) { double d = A[i] - B[i]; e1 += d * d; n1 += (double)A[i] * A[i]; }
            for (int i = 0; i < 12352; ++i) { double d = C[i] - D[i]; e2 += d * d; n2 += (double)C[i] * C[i]; }
            wl = std::max(wl, sqrt(e1 / n1)); wq = std::max(wq, sqrt(e2 / n2));
        }
        cudaFree(lg_all);
        fprintf(stderr, "selftest: worst rel err MMQ lm_head Q6_K %.2e, MMQ gdn_in Q5_K %.2e\n", wl, wq);
    }
    // ---- grouped MMQ MoE (layer 0) vs the decode path, as res updates
    {
        Layer& y = L[0];
        std::vector<float> r0((size_t)T * HCD), rb((size_t)T * HCD), rd(HCD);
        CK(cudaMemcpy(r0.data(), pb.res, r0.size() * 4, cudaMemcpyDeviceToHost));
        hc_mix_b<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, pb.res, eps, T, pb);
        k_router_b<<<dim3((T + 3) / 4, (NEXP + 1 + 3) / 4), 128, 0, s0>>>(y.router.f(), y.sg.f(), pb.mixed, T, pb.rlog);
        CK(cudaMemsetAsync(pb.counts, 0, 256 * 4, s0));
        k_topk_b<<<(T + 7) / 8, 256, 0, s0>>>(pb.rlog, T, pb.ids, pb.wts, pb.sg, pb.counts);
        k_scan256<<<1, 256, 0, s0>>>(pb.counts, pb.offs, pb.fill);
        k_scatter_b<<<(T * 8 + 255) / 256, 256, 0, s0>>>(pb.ids, T, pb.offs, pb.fill, pb.list);
        mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024);
        k_moe_act<<<dim3(2, T * 8), 256, 0, s0>>>(pb.gu, pb.hq);
        mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE);
        k_iota<<<(T + 255) / 256, 256, 0, s0>>>(pb.ilist, pb.icount, pb.ioffs, T);
        mmq_g<NE, 64, T_Q8R_ID>(s0, seg2(y.gate_s, y.up_s), T, 1, pb.mq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.gush, 1024);
        k_moe_act<<<dim3(2, T), 256, 0, s0>>>(pb.gush, pb.hshq);
        mmq_g<FFE, 64, T_Q8R_ID>(s0, seg1(y.down_s), T, 1, pb.hshq, pb.icount, pb.ioffs, pb.ilist, 0, 0, pb.ysh, NE);
        k_moe_combine_b<<<dim3(T, NE / 256), 256, 0, s0>>>(pb.yp, pb.wts, pb.sg, pb.ysh, nullptr, pb.lo, pb.res, nullptr);
        CK(cudaStreamSynchronize(s0));
        CK(cudaMemcpy(rb.data(), pb.res, rb.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            CK(cudaMemcpy(res, r0.data() + (size_t)t * HCD, HCD * 4, cudaMemcpyHostToDevice));
            hc_mix<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res, eps, part, rstd, lo_f, mixed, mixed_q);
            k_router2<<<(NEXP + 1 + 3) / 4, 128, 0, s0>>>(y.router.f(), y.sg.f(), mixed, rlog, ticket, route);
            k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
                y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q);
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
                y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res, lo_f + 256, nullptr);
            CK(cudaStreamSynchronize(s0));
            CK(cudaMemcpy(rd.data(), res, HCD * 4, cudaMemcpyDeviceToHost));
            double e1 = 0, n1 = 0;
            for (int i = 0; i < HCD; ++i) {
                const double dd = rd[i] - r0[(size_t)t * HCD + i], db = rb[(size_t)t * HCD + i] - r0[(size_t)t * HCD + i];
                e1 += (dd - db) * (dd - db); n1 += dd * dd;
            }
            worst = std::max(worst, sqrt(e1 / n1));
        }
        fprintf(stderr, "selftest: worst rel err MMQ MoE update %.2e\n", worst);
    }
}
void Engine::selftest(int T) { p_->selftest(T); }

// ---- launches of the cache kernels for the configured element types (on s0, the current stream)
void Engine::Impl::l_qk_prep(dim3 grid, const float* qg, const Layer& y, float* qout, const KvL& c, const int* pos_p) {
    if (cfg.kv8)
        k_qk_prep<int8_t><<<grid, 256, 0, s0>>>(qg, qg + 8192, qg + 8704, y.qn.f(), y.kn.f(), qout, (int8_t*)c.k,
                                                (int8_t*)c.v, c.ks, c.vs, pos_p, eps, rope_base, n_rot);
    else
        k_qk_prep<__half><<<grid, 256, 0, s0>>>(qg, qg + 8192, qg + 8704, y.qn.f(), y.kn.f(), qout, (__half*)c.k,
                                                (__half*)c.v, nullptr, nullptr, pos_p, eps, rope_base, n_rot);
}
void Engine::Impl::l_attn_sel(dim3 grid, const float* q, const KvL& c, const int* pos_p, const int* sel,
                              const int* nsel, float* pm_, float* pl_, float* po_) {
    if (cfg.kv8)
        k_attn_sel<int8_t><<<grid, 256, 0, s0>>>(q, (const int8_t*)c.k, (const int8_t*)c.v, c.ks, c.vs, pos_p, sel, nsel,
                                                 1.f / 16.f, pm_, pl_, po_);
    else
        k_attn_sel<__half><<<grid, 256, 0, s0>>>(q, (const __half*)c.k, (const __half*)c.v, nullptr, nullptr, pos_p, sel,
                                                 nsel, 1.f / 16.f, pm_, pl_, po_);
}
void Engine::Impl::l_qk_prep_b(int T, const float* qkv_, const Layer& y, float* qout, const KvL& c, int pos0) {
    if (cfg.kv8)
        k_qk_prep_b<int8_t><<<dim3(T, 18), 256, 0, s0>>>(qkv_, y.qn.f(), y.kn.f(), qout, (int8_t*)c.k, (int8_t*)c.v,
                                                         c.ks, c.vs, pos0, eps, rope_base, n_rot);
    else
        k_qk_prep_b<__half><<<dim3(T, 18), 256, 0, s0>>>(qkv_, y.qn.f(), y.kn.f(), qout, (__half*)c.k, (__half*)c.v,
                                                         nullptr, nullptr, pos0, eps, rope_base, n_rot);
}
void Engine::Impl::l_attn_prefill(int T, bool v2, const float* q, const KvL& c, const float* qkv_, int pos0,
                                  const int* sel, const int* nsel, float* att_) {
    if (cfg.kv8) {
        const int8_t *k = (const int8_t*)c.k, *v = (const int8_t*)c.v;
        if (v2) k_attn_prefill2<int8_t><<<dim3(T, 2), 256, 0, s0>>>(q, k, v, c.ks, c.vs, qkv_, pos0, 1.f / 16.f, sel, nsel, att_);
        else k_attn_prefill_sel<int8_t><<<dim3(16, (T + 7) / 8), 256, 0, s0>>>(q, k, v, c.ks, c.vs, qkv_, pos0, T,
                                                                              1.f / 16.f, sel, nsel, att_);
    } else {
        const __half *k = (const __half*)c.k, *v = (const __half*)c.v;
        if (v2) k_attn_prefill2<__half><<<dim3(T, 2), 256, 0, s0>>>(q, k, v, nullptr, nullptr, qkv_, pos0, 1.f / 16.f, sel,
                                                                   nsel, att_);
        else k_attn_prefill_sel<__half><<<dim3(16, (T + 7) / 8), 256, 0, s0>>>(q, k, v, nullptr, nullptr, qkv_, pos0, T,
                                                                              1.f / 16.f, sel, nsel, att_);
    }
}
void Engine::Impl::l_idx_prep(dim3 grid, const float* qraw, const float* kraw, const Layer& y, const int* pos_p,
                              __half* raw, void* pool, float* qout, bool do_pool) {
    if (cfg.pool16)
        k_idx_prep<__half><<<grid, 128, 0, s0>>>(qraw, kraw, y.iqn.f(), y.ikn.f(), eps, rope_base, n_rot, pos_p, raw,
                                                 (__half*)pool, qout, do_pool);
    else
        k_idx_prep<float><<<grid, 128, 0, s0>>>(qraw, kraw, y.iqn.f(), y.ikn.f(), eps, rope_base, n_rot, pos_p, raw,
                                                (float*)pool, qout, do_pool);
}
void Engine::Impl::l_idx_pool_v(int NT, const float* kraw, const Layer& y, const int* pos_p, const __half* raw,
                                void* pool) {
    if (cfg.pool16) k_idx_pool_v<__half><<<NT, 128, 0, s0>>>(kraw, y.ikn.f(), rope_base, n_rot, pos_p, raw, (__half*)pool);
    else k_idx_pool_v<float><<<NT, 128, 0, s0>>>(kraw, y.ikn.f(), rope_base, n_rot, pos_p, raw, (float*)pool);
}
void Engine::Impl::l_idx_pool_b(int nblk, const __half* raw, const Layer& y, int b_first, void* pool) {
    if (cfg.pool16) k_idx_pool_b<__half><<<nblk, 128, 0, s0>>>(raw, y.ikn.f(), b_first, rope_base, n_rot, (__half*)pool);
    else k_idx_pool_b<float><<<nblk, 128, 0, s0>>>(raw, y.ikn.f(), b_first, rope_base, n_rot, (float*)pool);
}
void Engine::Impl::l_qsa_score(dim3 grid, const float* q, const void* pool, const int* pos_p, float* scores, int ld) {
    if (cfg.pool16) k_qsa_score<__half><<<grid, 128, 0, s0>>>(q, (const __half*)pool, pos_p, scores, ld);
    else k_qsa_score<float><<<grid, 128, 0, s0>>>(q, (const float*)pool, pos_p, scores, ld);
}
void Engine::Impl::l_qsa_score_b(dim3 grid, const float* q, const void* pool, int pos0, int ld, float* scores) {
    if (cfg.pool16) k_qsa_score_b<__half><<<grid, 128, 0, s0>>>(q, (const __half*)pool, pos0, ld, scores);
    else k_qsa_score_b<float><<<grid, 128, 0, s0>>>(q, (const float*)pool, pos0, ld, scores);
}

// hot experts: copies on dev0 of listed experts of the dev1 layers, up to cfg.hot_mb MiB and what dev0 has free once
// every buffer (prefill's included) exists, less a margin (WDDM would spill to shared memory instead of failing).
// The list (cfg.hot_path): lines "layer expert [count]", most used first; entries of layers not on dev1 are skipped.
// The set is fixed for the engine's lifetime (the hot/cold split decides the summation grouping, so the output bits).
void Engine::Impl::load_hot() {
    if (cfg.moe_dedup != 1) throw std::runtime_error("hot experts need moe_dedup = 1");
    hot_ids.assign(n_layer, {});
    if (!pb_ready) alloc_prefill();
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaDeviceSynchronize());
    size_t free0 = 0, tot0 = 0;
    CK(cudaMemGetInfo(&free0, &tot0));
    const char* me = getenv("MODELATOR_HOT_MARGIN_MB");  // what dev0 keeps free (default 640 MiB)
    const size_t margin = (size_t)(me ? atoi(me) : 640) << 20;
    const size_t avail = free0 > margin ? free0 - margin : 0;
    const size_t budget = std::min(avail, (size_t)cfg.hot_mb << 20);
    int l1 = -1;
    for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) { l1 = il; break; }
    if (l1 < 0) { fprintf(stderr, "[modelator] hot experts: no layer on dev1\n"); return; }
    const size_t eb = L[l1].gate_e.estride + L[l1].up_e.estride + L[l1].down_e.estride;
    const int max_n = (int)(budget / eb);
    FILE* f = fopen(cfg.hot_path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read the hot expert list " + cfg.hot_path);
    std::vector<char> seen((size_t)n_layer * NEXP, 0);
    char line[256];
    int n = 0;
    while (n < max_n && fgets(line, sizeof line, f)) {
        int il = -1, id = -1;
        if (line[0] == '#' || sscanf(line, "%d %d", &il, &id) != 2) continue;
        if (il < 0 || il >= n_layer || id < 0 || id >= NEXP || L[il].moe_dev != 1 || seen[(size_t)il * NEXP + id]) continue;
        seen[(size_t)il * NEXP + id] = 1;
        hot_ids[il].push_back(id);
        ++n;
    }
    fclose(f);
    if (cfg.verbose)
        fprintf(stderr, "[modelator] hot experts: dev0 free %.0f MiB after all buffers, budget %.0f MiB -> %d experts (%.1f MiB each)\n",
                free0 / 1048576.0, budget / 1048576.0, n, eb / 1048576.0);
    if (n == 0) return;
    std::vector<int> hm((size_t)n_layer * NEXP, -1);
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        const int k = (int)hot_ids[il].size();
        if (!k) continue;
        auto nm = [&](const char* s) { return "blk." + std::to_string(il) + "." + s; };
        const DT* src[3] = {&y.gate_e, &y.up_e, &y.down_e};
        const GgufTensor* tt[3] = {&trunk->get(nm("ffn_gate_exps.weight")), &trunk->get(nm("ffn_up_exps.weight")),
                                   &trunk->get(nm("ffn_down_exps.weight"))};
        DT* dst[3] = {&y.hot_g, &y.hot_u, &y.hot_d};
        for (int w = 0; w < 3; ++w) {
            const size_t es = src[w]->estride;
            uint8_t* p = (uint8_t*)dmalloc((size_t)k * es);
            for (int s = 0; s < k; ++s)
                CK(cudaMemcpy(p + (size_t)s * es, tt[w]->data + (size_t)hot_ids[il][s] * es, es, cudaMemcpyHostToDevice));
            *dst[w] = *src[w];  // same row layout and expert stride
            dst[w]->d = p;
            dst[w]->ne[2] = k;
        }
        for (int s = 0; s < k; ++s) hm[(size_t)il * NEXP + hot_ids[il][s]] = s;
        y.n_hot = k;
        bytes_dev[0] += (size_t)k * eb;
    }
    int* h0 = (int*)dmalloc(hm.size() * 4);
    CK(cudaMemcpy(h0, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaSetDevice(cfg.dev1));
    int* h1 = (int*)dmalloc(hm.size() * 4);
    CK(cudaMemcpy(h1, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(cfg.dev0));
    for (int il = 0; il < n_layer; ++il)
        if (L[il].n_hot) { L[il].hmap0 = h0 + (size_t)il * NEXP; L[il].hmap1 = h1 + (size_t)il * NEXP; }
    if (cfg.verbose) {
        fprintf(stderr, "[modelator] hot experts per dev1 layer:");
        for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) fprintf(stderr, " %d", L[il].n_hot);
        fprintf(stderr, "\n");
    }
}

// --moe-test: the dedup MoE kernels on real weights (layer 0 on dev0; the first dev1 layer on dev1) with 4 tokens whose
// routes overlap: token 2 has token 0's experts in another order, token 1 shares six of them, token 3 none.
// Must hold: a token's output from a 4-token pass equals its output from a 1-token pass bit for bit; the output is close
// to the per-token kernels' (other summation grouping); with hot experts, hot (dev0) + cold (dev1) is close to all on dev1.
int Engine::Impl::moe_test() {
    constexpr int NT = 4;
    int fails = 0;
    unsigned long long rng = 777;
    auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0; };
    auto make_routes = [&](const int (*ids)[NUSED]) {
        std::vector<MoeRoute> rt(NT);
        for (int t = 0; t < NT; ++t) {
            double s = 0; float w[NUSED];
            for (int e = 0; e < NUSED; ++e) { w[e] = (float)(0.1 + rnd()); s += w[e]; }
            for (int e = 0; e < NUSED; ++e) { rt[t].ids[e] = ids[t][e]; rt[t].w[e] = (float)(w[e] / s); }
            rt[t].shared_gate = (float)(0.3 + 0.5 * rnd());
        }
        return rt;
    };
    const int ids_a[NT][NUSED] = {{3, 17, 42, 99, 128, 200, 7, 255}, {17, 3, 42, 99, 5, 201, 7, 254},
                                  {255, 7, 200, 128, 99, 42, 17, 3}, {10, 11, 12, 13, 14, 15, 16, 18}};
    std::vector<float> xh((size_t)NT * NE);
    for (auto& v : xh) v = (float)(rnd() * 2 - 1);
    struct Bufs { Q8 x, h; MoeRoute* rt; float *xf, *p_old, *p1, *p4, *ext; };
    auto alloc = [&](int dev) {
        CK(cudaSetDevice(dev));
        auto q8 = [](size_t K) { Q8 q; q.q = (int8_t*)dmalloc(K); q.d = (float*)dmalloc(K / 32 * 4); q.s = (float*)dmalloc(K / 32 * 4); return q; };
        Bufs b;
        b.x = q8((size_t)NT * NE); b.h = q8((size_t)NT * (NUSED + 1) * FFE);
        b.rt = (MoeRoute*)dmalloc(NT * sizeof(MoeRoute));
        b.xf = (float*)dmalloc((size_t)NT * NE * 4);
        b.p_old = (float*)dmalloc((size_t)NT * NE * 4); b.p1 = (float*)dmalloc((size_t)NT * NE * 4);
        b.p4 = (float*)dmalloc((size_t)NT * NE * 4); b.ext = (float*)dmalloc((size_t)NT * NE * 4);
        CK(cudaMemcpy(b.xf, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        k_quant_rows<<<dim3(NE / 256, NT), 256>>>(b.xf, NE, b.x);
        CK(cudaDeviceSynchronize());
        return b;
    };
    auto tok = [](const Q8& q, int t, size_t K) { return Q8{q.q + (size_t)t * K, q.d + (size_t)t * (K / 32), q.s + (size_t)t * (K / 32)}; };
    auto get = [](const float* d, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost)); return v; };
    auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
        double e = 0, n = 0;
        for (size_t i = 0; i < a.size(); ++i) { e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); n += (double)b[i] * b[i]; }
        return sqrt(e / std::max(n, 1e-30));
    };
    // gate/up output h of the 4 tokens (quants, scales, sums) as bytes; h_diff compares the used slots
    auto get_h = [&](const Q8& h) {
        const size_t nq = (size_t)NT * (NUSED + 1) * FFE, nb = nq / 32;
        std::vector<uint8_t> v(nq + 8 * nb);
        CK(cudaMemcpy(v.data(), h.q, nq, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data() + nq, h.d, nb * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data() + nq + 4 * nb, h.s, nb * 4, cudaMemcpyDeviceToHost));
        return v;
    };
    auto h_diff = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, bool shared) {
        const size_t nq = (size_t)NT * (NUSED + 1) * FFE, nb = nq / 32;
        const int ns = NUSED + (shared ? 1 : 0);
        int n = 0;
        for (int t = 0; t < NT; ++t)
            for (int e = 0; e < ns; ++e) {
                const size_t sl = (size_t)t * (NUSED + 1) + e;
                for (size_t i = 0; i < (size_t)FFE; ++i) n += a[sl * FFE + i] != b[sl * FFE + i];
                for (size_t i = 0; i < 64; ++i) {
                    n += a[nq + sl * 64 + i] != b[nq + sl * 64 + i];
                    n += a[nq + 4 * nb + sl * 64 + i] != b[nq + 4 * nb + sl * 64 + i];
                }
            }
        return n;
    };
    auto ndiff = [](const std::vector<float>& a, const std::vector<float>& b) {
        int n = 0;
        for (size_t i = 0; i < a.size(); ++i) n += memcmp(&a[i], &b[i], 4) != 0;
        return n;
    };
    // the per-token kernels against the dedup kernels on one card; mode 3 (routed + shared) on dev0, 1 on dev1
    auto check = [&](int dev, cudaStream_t st, const Layer& y, int mode, const char* what, const std::vector<MoeRoute>& rt) {
        Bufs b = alloc(dev);
        CK(cudaMemcpy(b.rt, rt.data(), NT * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        const bool sh = mode & 2;
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + (sh ? 1 : 0), NT), 256, 0, st>>>(y.gate_e.d, y.up_e.d,
            y.gate_e.row_bytes, y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, b.rt, NUSED, b.x, b.h);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, st>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            y.down_s.d, y.down_s.row_bytes, b.rt, NUSED, b.h, mode, nullptr, nullptr, nullptr, b.p_old);
        CK(cudaStreamSynchronize(st));
        const auto h_old = get_h(b.h);
        for (int t = 0; t < NT; ++t) {
            const Q8 ht = tok(b.h, t, (size_t)(NUSED + 1) * FFE);
            gu_d(st, y, false, b.rt + t, 1, mode, nullptr, 0, tok(b.x, t, NE), ht);
            dn_d(st, y, false, b.rt + t, 1, mode, nullptr, 0, ht, nullptr, nullptr, nullptr, b.p1 + (size_t)t * NE);
        }
        gu_d(st, y, false, b.rt, NT, mode, nullptr, 0, b.x, b.h);
        CK(cudaStreamSynchronize(st));
        const int hd = h_diff(h_old, get_h(b.h), sh);
        dn_d(st, y, false, b.rt, NT, mode, nullptr, 0, b.h, nullptr, nullptr, nullptr, b.p4);
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        const auto po = get(b.p_old, (size_t)NT * NE), p1 = get(b.p1, (size_t)NT * NE), p4 = get(b.p4, (size_t)NT * NE);
        const int nd = ndiff(p1, p4);
        const double r = rel(p4, po);
        printf("moe test, %-28s: 4-token pass vs 1-token passes: %d of %d values differ; vs per-token kernels: rel err %.2e\n",
               what, nd, NT * NE, r);
        printf("moe test, %-28s: gate/up output: %d bytes differ from the per-token kernel\n", what, hd);
        if (nd || hd || !(r < 1e-5)) ++fails;
        CK(cudaSetDevice(cfg.dev0));
    };
    const std::vector<MoeRoute> rt_a = make_routes(ids_a);
    check(cfg.dev0, s0, L[0], 3, "layer 0 (dev0), 3 overlaps", rt_a);
    int l1 = -1;
    for (int il = 0; il < n_layer; ++il) if (L[il].moe_dev == 1) { l1 = il; break; }
    if (l1 >= 0) check(cfg.dev1, s1, L[l1], 1, "first dev1 layer, routed", rt_a);
    // hot split on a dev1 layer with hot experts: tokens mixing hot and cold experts
    int lh = -1;
    for (int il = 0; il < n_layer; ++il) if (L[il].n_hot >= 4) { lh = il; break; }
    if (lh >= 0) {
        const Layer& y = L[lh];
        const std::vector<int>& hi = hot_ids[lh];
        std::vector<int> cold;
        for (int id = 0; id < NEXP && (int)cold.size() < 12; ++id)
            if (std::find(hi.begin(), hi.end(), id) == hi.end()) cold.push_back(id);
        const int H = (int)std::min<size_t>(hi.size(), 8);
        int ids_h[NT][NUSED];
        for (int e = 0; e < NUSED; ++e) {
            ids_h[0][e] = e < 4 ? hi[e % H] : cold[e - 4];                 // 4 hot, 4 cold
            ids_h[1][e] = e < 2 ? hi[(e + 1) % H] : cold[(e + 2) % 12];    // overlaps token 0
            ids_h[2][e] = ids_h[0][NUSED - 1 - e];                          // token 0's experts reversed
            ids_h[3][e] = e < H ? hi[e] : cold[4 + e];                      // mostly hot
        }
        // ids within a token must be distinct
        for (int t = 0; t < NT; ++t)
            for (int a = 0; a < NUSED; ++a)
                for (int c = a + 1; c < NUSED; ++c)
                    if (ids_h[t][a] == ids_h[t][c]) ids_h[t][c] = cold[11 - (c % 4)];
        const std::vector<MoeRoute> rt_h = make_routes(ids_h);
        Bufs b1 = alloc(cfg.dev1);
        Bufs b0 = alloc(cfg.dev0);
        CK(cudaSetDevice(cfg.dev1));
        CK(cudaMemcpy(b1.rt, rt_h.data(), NT * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        CK(cudaSetDevice(cfg.dev0));
        CK(cudaMemcpy(b0.rt, rt_h.data(), NT * sizeof(MoeRoute), cudaMemcpyHostToDevice));
        // run(n): n-token passes over all 4 tokens; hot: dev1 cold part + dev0 hot + shared, else dev1 all + dev0 shared
        auto run = [&](bool hot, int n, float* out0) {
            for (int t0 = 0; t0 < NT; t0 += n) {
                CK(cudaSetDevice(cfg.dev1));
                const Q8 h1 = tok(b1.h, t0, (size_t)(NUSED + 1) * FFE);
                gu_d(s1, y, false, b1.rt + t0, n, 1, y.hmap1, hot ? 2 : 0, tok(b1.x, t0, NE), h1);
                dn_d(s1, y, false, b1.rt + t0, n, 1, y.hmap1, hot ? 2 : 0, h1, nullptr, nullptr, nullptr, b1.p1 + (size_t)t0 * NE);
                CK(cudaStreamSynchronize(s1));
                CK(cudaSetDevice(cfg.dev0));
                CK(cudaMemcpy(b0.ext + (size_t)t0 * NE, b1.p1 + (size_t)t0 * NE, (size_t)n * NE * 4, cudaMemcpyDefault));
                const Q8 h0 = tok(b0.h, t0, (size_t)(NUSED + 1) * FFE);
                gu_d(s0, y, true, b0.rt + t0, n, hot ? 3 : 2, y.hmap0, 1, tok(b0.x, t0, NE), h0);
                dn_d(s0, y, true, b0.rt + t0, n, (hot ? 3 : 2) | 4, y.hmap0, 1, h0, b0.ext + (size_t)t0 * NE, nullptr,
                     nullptr, out0 + (size_t)t0 * NE);
                CK(cudaStreamSynchronize(s0));
            }
            CK(cudaGetLastError());
        };
        run(false, NT, b0.p_old);
        run(true, 1, b0.p1);
        run(true, NT, b0.p4);
        const auto ref = get(b0.p_old, (size_t)NT * NE), p1 = get(b0.p1, (size_t)NT * NE), p4 = get(b0.p4, (size_t)NT * NE);
        const int nd = ndiff(p1, p4);
        const double r = rel(p4, ref);
        printf("moe test, layer %d hot split (%d hot): 4-token pass vs 1-token passes: %d of %d values differ; vs no split: rel err %.2e\n",
               lh, y.n_hot, nd, NT * NE, r);
        if (nd || !(r < 1e-5)) ++fails;
    } else {
        printf("moe test: no dev1 layer with 4+ hot experts loaded, hot split not tested\n");
    }
    printf(fails ? "MOE TEST FAILED (%d)\n" : "moe test passed\n", fails);
    return fails ? 3 : 0;
}


// grouped-MoE timing with the routing of the last prefill chunk (layer 0 weights), and with every expert empty
void Engine::Impl::bench_moe(int T) {
    CK(cudaSetDevice(cfg.dev0));
    Layer& y = L[0];
    auto run = [&] {
        mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024);
        mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE);
    };
    auto gu_only = [&] { mmq_g<NE, 32, T_IQ4_XS>(s0, seg2(y.gate_e, y.up_e), T, NEXP, pb.mq, pb.counts, pb.offs, pb.list, 3, y.gate_e.estride, pb.gu, 1024); };
    auto dn_only = [&] { mmq_g<FFE, 32, T_Q4_K>(s0, seg1(y.down_e), T, NEXP, pb.hq, pb.counts, pb.offs, pb.list, 0, y.down_e.estride, pb.yp, NE); };
    std::vector<int> cnt(256);
    CK(cudaMemcpy(cnt.data(), pb.counts, 1024, cudaMemcpyDeviceToHost));
    int tot = 0, mx = 0; for (int c : cnt) { tot += c; mx = std::max(mx, c); }
    fprintf(stderr, "bench_moe: T=%d pairs %d (max per expert %d)\n", T, tot, mx);
    fprintf(stderr, "  real routing:  gate/up %.3f ms  down %.3f ms  both %.3f ms\n", time_us(s0, gu_only, 5) / 1000, time_us(s0, dn_only, 5) / 1000, time_us(s0, run, 5) / 1000);
    std::vector<int> saved = cnt;
    CK(cudaMemset(pb.counts, 0, 1024)); CK(cudaDeviceSynchronize());
    fprintf(stderr, "  all empty:     gate/up %.3f ms  down %.3f ms\n", time_us(s0, gu_only, 5) / 1000, time_us(s0, dn_only, 5) / 1000);
    CK(cudaMemcpy(pb.counts, saved.data(), 1024, cudaMemcpyHostToDevice));
}
void Engine::bench_moe(int T) { p_->bench_moe(T); }

// ------------------------------------------------------------------ MTP head and verify passes
void Engine::Impl::load_mtp() {
    if (!trunk->find("blk.40.nextn.eh_proj.weight")) throw std::runtime_error("this GGUF has no MTP block (blk.40)");
    Layer& y = M;
    auto nm = [](const char* s) { return std::string("blk.40.") + s; };
    y.hc_an = upload(nm("hc_attn_norm.weight"), 0);
    y.hc_adi = upload(nm("hc_attn_down_inject.weight"), 0);
    y.hc_aup = upload(nm("hc_attn_up.weight"), 0);
    y.hc_fn = upload(nm("hc_ffn_norm.weight"), 0);
    y.hc_fdi = upload(nm("hc_ffn_down_inject.weight"), 0);
    y.hc_fup = upload(nm("hc_ffn_up.weight"), 0);
    y.wq = upload(nm("attn_q.weight"), 0);
    y.wk = upload(nm("attn_k.weight"), 0);
    y.wv = upload(nm("attn_v.weight"), 0);
    y.wo = upload(nm("attn_output.weight"), 0);
    y.qn = upload(nm("attn_q_norm.weight"), 0);
    y.kn = upload(nm("attn_k_norm.weight"), 0);
    y.iq = upload(nm("indexer.q_proj.weight"), 0);
    y.ik = upload(nm("indexer.k_proj.weight"), 0);
    y.iqn = upload(nm("indexer.q_norm.weight"), 0);
    y.ikn = upload(nm("indexer.k_norm.weight"), 0);
    y.router = upload(nm("ffn_gate_inp.weight"), 0);
    y.sg = upload(nm("ffn_gate_inp_shexp.weight"), 0);
    y.gate_s = upload(nm("ffn_gate_shexp.weight"), 0);
    y.up_s = upload(nm("ffn_up_shexp.weight"), 0);
    y.down_s = upload(nm("ffn_down_shexp.weight"), 0);
    y.gate_e = upload(nm("ffn_gate_exps.weight"), 0);
    y.up_e = upload(nm("ffn_up_exps.weight"), 0);
    y.down_e = upload(nm("ffn_down_exps.weight"), 0);
    m_eh = upload(nm("nextn.eh_proj.weight"), 0);
    m_enorm = upload(nm("nextn.enorm.weight"), 0);
    m_hnorm = upload(nm("nextn.hnorm.weight"), 0);
    m_hhn = upload(nm("nextn.hc_head_norm.weight"), 0);
    m_hhd = upload(nm("nextn.hc_head_down.weight"), 0);
    m_hhu = upload(nm("nextn.hc_head_up.weight"), 0);
    for (const DT* t : {&y.hc_adi, &y.hc_aup, &y.hc_fdi, &y.hc_fup, &y.wq, &y.wk, &y.wv, &y.wo, &y.gate_s, &y.up_s, &y.down_s,
                        &y.gate_e, &y.up_e, &y.down_e, &m_eh, &m_hhd, &m_hhu})
        if (t->type != T_Q5_K) throw std::runtime_error("MTP block: expected Q5_K weights (this build)");
    if (y.router.type != T_F32 || y.iq.type != T_BF16 || y.ik.type != T_BF16 || m_hhd.ne[1] != 256)
        throw std::runtime_error("MTP block: unexpected router/indexer/head types");
    draft_vocab = cfg.draft_vocab > 0 ? std::min(cfg.draft_vocab, n_vocab) : n_vocab;
    mtp_on = true;
}

void Engine::Impl::alloc_spec() {
    if (cfg.spec_k < 1 || cfg.spec_k > NTV - 1) throw std::runtime_error("spec_k must be 1.." + std::to_string(NTV - 1));
    CK(cudaSetDevice(cfg.dev0));
    auto f = [](size_t n) { return (float*)dmalloc(n * 4); };
    auto q8 = [](size_t K) { Q8 q; q.q = (int8_t*)dmalloc(K); q.d = (float*)dmalloc(K / 32 * 4); q.s = (float*)dmalloc(K / 32 * 4); return q; };
    const size_t C = (size_t)cfg.max_ctx + 8;  // positions max_ctx.. are scratch slots for rejected rows
    kc_m = dmalloc(C * 512 * (cfg.kv8 ? 1 : 2)); vc_m = dmalloc(C * 512 * (cfg.kv8 ? 1 : 2));
    if (cfg.kv8) { kcs_m = (__half*)dmalloc(C * 16 * 2); vcs_m = (__half*)dmalloc(C * 16 * 2); }
    raw_m = (__half*)dmalloc(C * 128 * 2);
    pool_m = dmalloc((C / 4 + 1) * 128 * (cfg.pool16 ? 2 : 4));
    mtp_h = f(HCD); mtp_hprev = f(HCD); res_m = f(HCD);
    mq4.q = (int8_t*)dmalloc(4 * 4096); mq4.d = f(4 * 128); mq4.s = f(4 * 128);
    cpos = (int*)dmalloc(64); dpos = (int*)dmalloc(64); drafts_dev = (int*)dmalloc(64); io_dev = (int*)dmalloc(IO_INTS * 4);
    tok_dev = (int*)dmalloc(64); best_m = (unsigned long long*)dmalloc(16);
    conf_part = f(SUMEXP_BLOCKS); conf_par = f(4);
    {
        const float par[4] = {cfg.spec_p_draft, 0.f, 0.f, 0.f};
        CK(cudaMemcpy(conf_par, par, sizeof par, cudaMemcpyHostToDevice));
    }
    CK(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));
    const size_t N = NTV, ld = (size_t)cfg.max_ctx / 4 + 1;
    in_dev_v = f(N * 2 * NE); res_v = f(N * HCD); mixed_v = f(N * NE); part_v = f(N * 8 * 260); rstd_v = f(N * 4);
    lo_fv = f(N * 260); qkvz_v = f((size_t)std::max(1, n_gdn) * N * 12352); kvs_v = f((size_t)std::max(1, n_gdn) * N * KVS);
    o_v = f(N * 4096); qkv_v = f(N * 9216); qatt_v = f(N * 4096); qi_raw_v = f(N * 512); ki_raw_v = f(N * 128); qi_v = f(N * 512);
    scores_v = f(N * ld); pm_v = f(N * 16 * ATT_NSPLIT); pl_v = f(N * 16 * ATT_NSPLIT); po_v = f(N * 16 * ATT_NSPLIT * 256);
    rlog_v = f(N * 260); ext_v = f(N * NE); pkey_v = f(N * HCD); pval_v = f(N * NE); pst_v = f(N * 8);
    logits_v = f(N * (size_t)n_vocab);
    sel_v = (int*)dmalloc(N * QSA_SEL * 4); nsel_v = (int*)dmalloc(N * 4); toks_v = (int*)dmalloc(64);
    ticket_v = (unsigned int*)dmalloc(N * 4); route_v = (MoeRoute*)dmalloc(N * sizeof(MoeRoute));
    best_v = (unsigned long long*)dmalloc(N * 8);
    mixed_qv = q8(N * NE); o_qv = q8(N * 4096); att_qv = q8(N * 4096); h_qv = q8(N * 9 * FFE);
    CK(cudaSetDevice(cfg.dev1));
    x1v = q8(N * NE); h1v = q8(N * 9 * FFE); route1v = (MoeRoute*)dmalloc(N * sizeof(MoeRoute)); part1v = f(N * NE);
    CK(cudaSetDevice(cfg.dev0));
    CK(cudaHostAlloc(&in_host_v, N * 2 * NE * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&toks_host, 64, cudaHostAllocPortable));
    CK(cudaHostAlloc(&io_host, IO_INTS * 4, cudaHostAllocPortable));
    CK(cudaHostAlloc(&tokin_host, 64, cudaHostAllocPortable));
    memset(toks_host, 0, 64); memset(io_host, 0, IO_INTS * 4); memset(tokin_host, 0, 64);
    if (n_remote) {
        CK(cudaHostAlloc(&slots_v, sizeof(XchSlotV) * n_remote, cudaHostAllocPortable | cudaHostAllocMapped));
        memset(slots_v, 0, sizeof(XchSlotV) * n_remote);
    }
    // the MTP embeds tokens it drafted itself: map the token embedding (held in RAM) for the device
    if (tok_data == tok_embd->data) throw std::runtime_error("MTP needs the token embedding in RAM");
    CK(cudaHostRegister((void*)tok_data, tok_embd->nbytes(), cudaHostRegisterMapped | cudaHostRegisterPortable));
    void* dp = nullptr;
    CK(cudaHostGetDevicePointer(&dp, (void*)tok_data, 0));
    tok_map = (const uint8_t*)dp;
    CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
}

template <int K, int T0, int T1 = T0, int T2 = T0, class Out>
static void gemvq_v(cudaStream_t st, const Segs& sg, int NT, const Q8& in, Out out) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.s[i].rows;
    const int grid = (rows + GemvShape<K>::ROWS_PER_BLOCK - 1) / GemvShape<K>::ROWS_PER_BLOCK;
    const Q8B b{in.q, in.d, in.s};
    switch (NT) {
        case 1: k_gemvq_v<K, 1, T0, T1, T2, Out><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 2: k_gemvq_v<K, 2, T0, T1, T2, Out><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        case 3: k_gemvq_v<K, 3, T0, T1, T2, Out><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
        default: k_gemvq_v<K, 4, T0, T1, T2, Out><<<grid, 256, 0, st>>>(sg, rows, b, out); break;
    }
}
template <int TD, int TU>
static void hc_mix_v(cudaStream_t st, const DT& norm, const DT& down, const DT& up, const float* res, float eps, float* part,
                     float* rstd, float* lo_f, float* mixed, const Q8& mixed_q, int NT) {
    const int rows = (int)down.ne[1];
    k_hc_down<TD><<<dim3(8, (rows + 31) / 32, NT), 256, 0, st>>>(down.d, rows, down.row_bytes, res, norm.f(), eps, part, rstd);
    k_hc_up2<TU><<<dim3(NE / 32, NT), 256, 0, st>>>(up.d, up.row_bytes, part, rows, res, norm.f(), rstd, mixed, mixed_q, lo_f);
}

// one MTP row that only writes its cache entries (K/V and the indexer key) at *pos_p: (h of the previous position, token)
void Engine::Impl::mtp_kv_row(const int* tok_p, const float* h, const int* pos_p) {
    Layer& y = M;
    k_mtp_prep<<<4, 256, 0, s0>>>(tok_map, (int)tok_embd->row_bytes(), tok_p, h, m_enorm.f(), m_hnorm.f(), eps, mq4);
    gemvq_v<4096, T_Q5_K>(s0, seg1(m_eh), 4, Q8{mq4.q, mq4.d, mq4.s}, OutStoreV{res_m, NE, 1.f});
    hc_mix<T_Q5_K, T_Q5_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
    Segs sg; sg.n = 2;
    sg.s[0] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
    sg.s[1] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
    gemvq<NE, T_Q5_K>(s0, sg, mixed_q, OutStore{qkv, 1.f});
    l_qk_prep(18, qkv, y, qatt, kv_mtp(), pos_p);
    k_gemv_bf16_gated<<<128 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed, ki_raw, pos_p, -1);
    l_idx_prep(5, qi_raw, ki_raw, y, pos_p, raw_m, pool_m, qi);
}

// draft row j: token (bonus token for j = 0, else draft j-1) at dpos[j] with h = mtp_h; drafts the next token
void Engine::Impl::mtp_draft_row(int j) {
    Layer& y = M;
    const int* tok_p = j == 0 ? io_dev + 1 : drafts_dev + (j - 1);
    const int* pos_p = dpos + j;
    k_mtp_prep<<<4, 256, 0, s0>>>(tok_map, (int)tok_embd->row_bytes(), tok_p, mtp_h, m_enorm.f(), m_hnorm.f(), eps, mq4);
    gemvq_v<4096, T_Q5_K>(s0, seg1(m_eh), 4, Q8{mq4.q, mq4.d, mq4.s}, OutStoreV{res_m, NE, 1.f});
    hc_mix<T_Q5_K, T_Q5_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
    Segs sg; sg.n = 3;
    sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
    sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
    sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
    gemvq<NE, T_Q5_K>(s0, sg, mixed_q, OutStore{qkv, 1.f});
    l_qk_prep(18, qkv, y, qatt, kv_mtp(), pos_p);
    k_gemv_bf16_gated<<<512 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, NE, mixed, qi_raw, pos_p, QSA_TOPB);
    k_gemv_bf16_gated<<<128 / 8, 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed, ki_raw, pos_p, -1);
    l_idx_prep(5, qi_raw, ki_raw, y, pos_p, raw_m, pool_m, qi);
    l_qsa_score((cfg.max_ctx / 4 + 127) / 128, qi, pool_m, pos_p, qsa_scores);
    k_qsa_topk<<<1, 1024, 0, s0>>>(qsa_scores, pos_p, qsa_sel, qsa_nsel, qsa_on ? QSA_TOPB : 1 << 30);
    l_attn_sel(dim3(2, ATT_NSPLIT), qatt, kv_mtp(), pos_p, qsa_sel, qsa_nsel, pm, pl, po);
    k_attn_combine2<<<16, 256, 0, s0>>>(pm, pl, po, qkv, att_q);
    gemvq<4096, T_Q5_K>(s0, seg1(y.wo), att_q, OutCombine{res_m, lo_f + 256});
    hc_mix<T_Q5_K, T_Q5_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
    k_router2<<<(NEXP + 1 + 3) / 4, 128, 0, s0>>>(y.router.f(), y.sg.f(), mixed, rlog, ticket, route);
    k_moe_gateup2<T_Q5_K, T_Q5_K><<<dim3(16, NUSED + 1), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
        y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route, NUSED, mixed_q, h_q);
    k_moe_down2<T_Q5_K, T_Q5_K><<<NE / 8, 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride, y.down_s.d,
        y.down_s.row_bytes, route, NUSED, h_q, 3, nullptr, res_m, lo_f + 256, nullptr);
    hc_mix<T_Q5_K, T_Q5_K>(s0, m_hhn, m_hhd, m_hhu, res_m, eps, part, rstd, lo_f, mixed, mixed_q);
    Segs so; so.n = 1; so.s[0] = {output.d, draft_vocab, output.row_bytes, 0};
    gemvq<NE, T_Q6_K>(s0, so, mixed_q, OutStore{logits, 1.f});
    CK(cudaMemsetAsync(best_m, 0, 8, s0));
    k_argmax<<<128, 256, 0, s0>>>(logits, draft_vocab, best_m);
    k_draft_store<<<1, 256, 0, s0>>>(best_m, j, drafts_dev, io_dev, res_m, mtp_h);
}

void Engine::Impl::layer_moe_v(int il, int NT) {
    Layer& y = L[il];
    k_router2<<<dim3((NEXP + 1 + 3) / 4, NT), 128, 0, s0>>>(y.router.f(), y.sg.f(), mixed_v, rlog_v, ticket_v, route_v);
    if (rstat_on) k_route_count<<<1, 32, 0, s0>>>(route_v, NT, rstat + il * NEXP);
    if (cfg.moe_dedup == 2 && y.moe_dev == 0) {  // dedup gate/up, then the per-token down kernel
        gu_d(s0, y, false, route_v, NT, 3, nullptr, 0, mixed_qv, h_qv);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            y.down_s.d, y.down_s.row_bytes, route_v, NUSED, h_qv, 3, nullptr, res_v, lo_fv + 256, nullptr);
        return;
    }
    if (cfg.moe_dedup == 1) {
        if (y.moe_dev == 0) {
            gu_d(s0, y, false, route_v, NT, 3, nullptr, 0, mixed_qv, h_qv);
            dn_d(s0, y, false, route_v, NT, 3, nullptr, 0, h_qv, nullptr, res_v, lo_fv + 256, nullptr);
            return;
        }
        const bool hot = y.n_hot > 0;
        XchSlotV* slot = slots_v + slot_of[il];
        k_xsend_v<<<1, 256, 0, s0>>>(mixed_qv, route_v, slot, step_dev0, il, NT);
        gu_d(s0, y, true, route_v, NT, hot ? 3 : 2, y.hmap0, 1, mixed_qv, h_qv);
        k_xwait_v<<<1, 256, 0, s0>>>(slot, step_dev0, il, ext_v, xerr, NT);
        dn_d(s0, y, true, route_v, NT, (hot ? 3 : 2) | 4, y.hmap0, 1, h_qv, ext_v, res_v, lo_fv + 256, nullptr);
        return;
    }
    if (y.moe_dev == 0) {
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED + 1, NT), 256, 0, s0>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, y.gate_s.d, y.up_s.d, y.gate_s.row_bytes, route_v, NUSED, mixed_qv, h_qv);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            y.down_s.d, y.down_s.row_bytes, route_v, NUSED, h_qv, 3, nullptr, res_v, lo_fv + 256, nullptr);
        return;
    }
    XchSlotV* slot = slots_v + slot_of[il];
    k_xsend_v<<<1, 256, 0, s0>>>(mixed_qv, route_v, slot, step_dev0, il, NT);
    k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, 1, NT), 256, 0, s0>>>(nullptr, nullptr, 0, 0, y.gate_s.d, y.up_s.d,
        y.gate_s.row_bytes, route_v, 0, mixed_qv, h_qv);
    k_xwait_v<<<1, 256, 0, s0>>>(slot, step_dev0, il, ext_v, xerr, NT);
    k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s0>>>(nullptr, 0, 0, y.down_s.d, y.down_s.row_bytes, route_v, 0,
        h_qv, 2 | 4, ext_v, res_v, lo_fv + 256, nullptr);
}

void Engine::Impl::enqueue_v_dev1(int NT) {
    CK(cudaSetDevice(cfg.dev1));
    CK(cudaMemcpyAsync(step_dev1, step_host, 4, cudaMemcpyHostToDevice, s1));
    for (int il = 0; il < n_layer; ++il) {
        if (slot_of[il] < 0) continue;
        Layer& y = L[il];
        XchSlotV* slot = slots_v + slot_of[il];
        k_xrecv_v<<<1, 256, 0, s1>>>(slot, step_dev1, il, x1v, route1v, xerr, NT);
        if (cfg.moe_dedup == 2) {
            gu_d(s1, y, false, route1v, NT, 1, nullptr, 0, x1v, h1v);
            k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
                nullptr, 0, route1v, NUSED, h1v, 1, nullptr, nullptr, nullptr, part1v);
            k_xreply_v<<<1, 256, 0, s1>>>(part1v, slot, step_dev1, il, NT);
            continue;
        }
        if (cfg.moe_dedup == 1) {
            const int side = y.n_hot > 0 ? 2 : 0;
            gu_d(s1, y, false, route1v, NT, 1, y.hmap1, side, x1v, h1v);
            dn_d(s1, y, false, route1v, NT, 1, y.hmap1, side, h1v, nullptr, nullptr, nullptr, part1v);
            k_xreply_v<<<1, 256, 0, s1>>>(part1v, slot, step_dev1, il, NT);
            continue;
        }
        k_moe_gateup2<T_IQ4_XS, T_Q8R_ID><<<dim3(16, NUSED, NT), 256, 0, s1>>>(y.gate_e.d, y.up_e.d, y.gate_e.row_bytes,
            y.gate_e.estride, nullptr, nullptr, 0, route1v, NUSED, x1v, h1v);
        k_moe_down2<T_Q4_K, T_Q8R_ID><<<dim3(NE / 8, NT), 256, 0, s1>>>(y.down_e.d, y.down_e.row_bytes, y.down_e.estride,
            nullptr, 0, route1v, NUSED, h1v, 1, nullptr, nullptr, nullptr, part1v);
        k_xreply_v<<<1, 256, 0, s1>>>(part1v, slot, step_dev1, il, NT);
    }
    CK(cudaSetDevice(cfg.dev0));
}

// verify pass over NT tokens at positions pos..pos+NT-1, then acceptance, state commit, MTP catch-up and drafts
void Engine::Impl::enqueue_v(int NT) {
    CK(cudaMemcpyAsync(in_dev_v, in_host_v, (size_t)NT * 2 * NE * 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(pos_dev, pos_host, 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(step_dev0, step_host, 4, cudaMemcpyHostToDevice, s0));
    CK(cudaMemcpyAsync(toks_v, toks_host, 64, cudaMemcpyHostToDevice, s0));
    // the MTP entry of the first position when it is missing (toks[8]: its position, or a scratch slot)
    mtp_kv_row(toks_v, mtp_hprev, toks_v + 8);
    k_embed<<<dim3(NE / 256, NT), 256, 0, s0>>>(in_dev_v, res_v);
    const int ld = cfg.max_ctx / 4 + 1;
    for (int il = 0; il < n_layer; ++il) {
        Layer& y = L[il];
        const bool T_ = dump && (il == dbg_layer || dbg_layer == 1000);  // same taps as the step path (token 0)
        if (T_) tap_v("res_in", res_v, HCD);
        if (il == ple_layer) {
            if (T_) tap_v("ple_emb", in_dev_v + NE, NE);
            switch (NT) {
                case 1: k_gemv_bf16_v<1><<<HCD / 8, 256, 0, s0>>>(y.ple_key.d, HCD, NE, in_dev_v + NE, 2 * NE, pkey_v);
                        k_gemv_bf16_v<1><<<NE / 8, 256, 0, s0>>>(y.ple_val.d, NE, NE, in_dev_v + NE, 2 * NE, pval_v); break;
                case 2: k_gemv_bf16_v<2><<<HCD / 8, 256, 0, s0>>>(y.ple_key.d, HCD, NE, in_dev_v + NE, 2 * NE, pkey_v);
                        k_gemv_bf16_v<2><<<NE / 8, 256, 0, s0>>>(y.ple_val.d, NE, NE, in_dev_v + NE, 2 * NE, pval_v); break;
                case 3: k_gemv_bf16_v<3><<<HCD / 8, 256, 0, s0>>>(y.ple_key.d, HCD, NE, in_dev_v + NE, 2 * NE, pkey_v);
                        k_gemv_bf16_v<3><<<NE / 8, 256, 0, s0>>>(y.ple_val.d, NE, NE, in_dev_v + NE, 2 * NE, pval_v); break;
                default: k_gemv_bf16_v<4><<<HCD / 8, 256, 0, s0>>>(y.ple_key.d, HCD, NE, in_dev_v + NE, 2 * NE, pkey_v);
                         k_gemv_bf16_v<4><<<NE / 8, 256, 0, s0>>>(y.ple_val.d, NE, NE, in_dev_v + NE, 2 * NE, pval_v); break;
            }
            k_ple_stats<<<NT, 256, 0, s0>>>(pkey_v, pval_v, res_v, y.ple_nk.f(), y.ple_nq.f(), eps, pst_v);
            k_ple_apply_v<<<HCD / 256, 256, 0, s0>>>(pval_v, pst_v, y.ple_nc.f(), y.ple_conv.f(), ple_ring, res_v, pos_dev, eps, NT);
            if (T_) tap_v("res_after_ple", res_v, HCD);
        }
        hc_mix_v<T_Q8R_ID, T_Q6_K>(s0, y.hc_an, y.hc_adi, y.hc_aup, res_v, eps, part_v, rstd_v, lo_fv, mixed_v, mixed_qv, NT);
        if (T_) { tap_v("attn_lo", lo_fv, 260); tap_v("attn_mixed", mixed_v, NE); }
        if (y.recur) {
            Segs sg; sg.n = 2;
            sg.s[0] = {y.qkvz.d, (int)y.qkvz.ne[1], y.qkvz.row_bytes, 0};
            sg.s[1] = {y.ba.d, (int)y.ba.ne[1], y.ba.row_bytes, 12288};
            float* qz = qkvz_v + (size_t)y.gdn_idx * NTV * 12352;
            gemvq_v<NE, T_Q5_K, T_Q8R_ID>(s0, sg, NT, mixed_qv, OutStoreV{qz, 12352, 1.f});
            if (T_) tap_v("qkvz", qz, 12288 + 64);
            float* S = gdn_S + (size_t)y.gdn_idx * 32 * 128 * 128;
            float* ring = gdn_ring + (size_t)y.gdn_idx * 4 * 8192;
            k_gdn_v<<<dim3(32, 4), 128, 0, s0>>>(qz, y.conv.f(), ring, y.dt.f(), y.a.f(), S, o_v,
                                                  kvs_v + (size_t)y.gdn_idx * NTV * KVS, pos_dev, NT, eps);
            k_gdn_post<<<dim3(32, NT), 128, 0, s0>>>(o_v, qz + 8192, y.ssm_norm.f(), eps, o_qv, 12352);
            if (T_) tap_v("gdn_o", o_v, 4096);
            gemvq_v<4096, T_Q8R_ID>(s0, seg1(y.ssm_out), NT, o_qv, OutCombineV{res_v, lo_fv + 256});
        } else {
            Segs sg; sg.n = 3;
            sg.s[0] = {y.wq.d, (int)y.wq.ne[1], y.wq.row_bytes, 0};
            sg.s[1] = {y.wk.d, (int)y.wk.ne[1], y.wk.row_bytes, 8192};
            sg.s[2] = {y.wv.d, (int)y.wv.ne[1], y.wv.row_bytes, 8704};
            gemvq_v<NE, T_Q8R_ID>(s0, sg, NT, mixed_qv, OutStoreV{qkv_v, 9216, 1.f});
            if (T_) tap_v("qkv", qkv_v, 9216);
            const KvL kvl = kv_at(y.attn_idx);
            l_qk_prep(dim3(18, NT), qkv_v, y, qatt_v, kvl, pos_dev);
            __half* rawl = idx_raw + (size_t)y.attn_idx * cfg.max_ctx * 128;
            void* pooll = pool_at(y.attn_idx);
            k_gemv_bf16_gated<<<dim3(512 / 8, NT), 256, 0, s0>>>((const __nv_bfloat16*)y.iq.d, 512, NE, mixed_v, qi_raw_v, pos_dev, QSA_TOPB);
            k_gemv_bf16_gated<<<dim3(128 / 8, NT), 256, 0, s0>>>((const __nv_bfloat16*)y.ik.d, 128, NE, mixed_v, ki_raw_v, pos_dev, -1);
            l_idx_prep(dim3(5, NT), qi_raw_v, ki_raw_v, y, pos_dev, rawl, pooll, qi_v, false);
            l_idx_pool_v(NT, ki_raw_v, y, pos_dev, rawl, pooll);
            l_qsa_score(dim3((cfg.max_ctx / 4 + 127) / 128, NT), qi_v, pooll, pos_dev, scores_v, ld);
            k_qsa_topk<<<NT, 1024, 0, s0>>>(scores_v, pos_dev, sel_v, nsel_v, qsa_on ? QSA_TOPB : 1 << 30, ld);
            const int nv = (pos + 1) / 4;  // token 0
            if (T_ && nv > QSA_TOPB) {
                if (!cfg.pool16) tap_v("pool_last", (float*)pooll + (size_t)(nv - 1) * 128, 128);
                tap_v("qi", qi_v, 512);
                tap_v("scores", scores_v, nv);
                tap_v("nsel", nsel_v, 1, true);
                tap_v("sel", sel_v, QSA_SEL, true);
            }
            l_attn_sel(dim3(2, ATT_NSPLIT, NT), qatt_v, kvl, pos_dev, sel_v, nsel_v, pm_v, pl_v, po_v);
            k_attn_combine2<<<dim3(16, NT), 256, 0, s0>>>(pm_v, pl_v, po_v, qkv_v, att_qv);
            gemvq_v<4096, T_Q8R_ID>(s0, seg1(y.wo), NT, att_qv, OutCombineV{res_v, lo_fv + 256});
        }
        if (T_) tap_v("res_mid", res_v, HCD);
        hc_mix_v<T_Q8R_ID, T_Q6_K>(s0, y.hc_fn, y.hc_fdi, y.hc_fup, res_v, eps, part_v, rstd_v, lo_fv, mixed_v, mixed_qv, NT);
        if (T_) { tap_v("ffn_lo", lo_fv, 260); tap_v("ffn_mixed", mixed_v, NE); }
        layer_moe_v(il, NT);
        if (T_) { tap_v("route", route_v, sizeof(MoeRoute) / 4); tap_v("res_out", res_v, HCD); }
    }
    hc_mix_v<T_Q8R_ID, T_Q8R_ID>(s0, out_hc_norm, out_hc_down, out_hc_up, res_v, eps, part_v, rstd_v, lo_fv, mixed_v, mixed_qv, NT);
    gemvq_v<NE, T_Q6_K>(s0, seg1(output), NT, mixed_qv, OutStoreV{logits_v, n_vocab, 1.f});
    CK(cudaMemsetAsync(best_v, 0, (size_t)NT * 8, s0));
    k_argmax<<<dim3(128, NT), 256, 0, s0>>>(logits_v, n_vocab, best_v);
    k_accept<<<1, 256, 0, s0>>>(best_v, toks_v, NT, res_v, io_dev, cpos, dpos, mtp_h, mtp_hprev, pos_dev, cfg.max_ctx);
    if (n_gdn) k_gdn_commit<<<dim3(32, 4, n_gdn), 128, 0, s0>>>(gdn_S, gdn_ring, qkvz_v, kvs_v, io_dev, pos_dev);
    for (int i = 1; i < NT; ++i) mtp_kv_row(toks_v + i, res_v + (size_t)(i - 1) * HCD, cpos + i);
    // draft rows: row 0 always; row j >= 1 only while the chain confidence after row j-1 >= p_draft. In a graph each
    // row j >= 1 sits in a conditional node whose handle the confidence kernel of row j-1 sets (default 0 each launch,
    // so a skipped row also skips every later one). Without graphs all rows run and only the flags count.
    const int K = cfg.spec_k;
    if (!conf_on()) {  // thresholds 0: every pass computes spec_k drafts and verifies them all
        for (int j = 0; j < K; ++j) mtp_draft_row(j);
        CK(cudaMemcpyAsync(io_host, io_dev, IO_INTS * 4, cudaMemcpyDeviceToHost, s0));
        return;
    }
    const bool cond = capturing_v && cond_on();
    cudaGraphConditionalHandle hc[NTV + 1] = {};
    if (cond) {
        cudaStreamCaptureStatus st;
        cudaGraph_t cg;
        CK(cudaStreamGetCaptureInfo(s0, &st, nullptr, &cg, nullptr, nullptr, nullptr));
        for (int j = 1; j < K; ++j) CK(cudaGraphConditionalHandleCreate(&hc[j], cg, 0, cudaGraphCondAssignDefault));
    }
    draft_row_conf(0, hc[1], cond);
    for (int j = 1; j < K; ++j) {
        if (!cond) { draft_row_conf(j, 0, false); continue; }
        cudaStreamCaptureStatus st;
        cudaGraph_t cg;
        const cudaGraphNode_t* deps = nullptr;
        size_t nd = 0;
        CK(cudaStreamGetCaptureInfo(s0, &st, nullptr, &cg, &deps, nullptr, &nd));
        cudaGraphNodeParams np;
        memset(&np, 0, sizeof np);
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = hc[j];
        np.conditional.type = cudaGraphCondTypeIf;
        np.conditional.size = 1;
        cudaGraphNode_t node;
        CK(cudaGraphAddNode(&node, cg, deps, nullptr, nd, &np));
        cudaGraph_t body = np.conditional.phGraph_out[0];
        CK(cudaStreamUpdateCaptureDependencies(s0, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
        CK(cudaStreamBeginCaptureToGraph(sb, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
        std::swap(s0, sb);  // the row's launches go to s0: capture them into the body
        draft_row_conf(j, hc[j + 1], j + 1 < K);
        std::swap(s0, sb);
        cudaGraph_t done;
        CK(cudaStreamEndCapture(sb, &done));
    }
    CK(cudaMemcpyAsync(io_host, io_dev, IO_INTS * 4, cudaMemcpyDeviceToHost, s0));
}

// draft row j, then its confidence (k_conf sets the handle of row j+1 when use_h)
void Engine::Impl::draft_row_conf(int j, cudaGraphConditionalHandle h, bool use_h) {
    mtp_draft_row(j);
    k_sumexp<<<SUMEXP_BLOCKS, 256, 0, s0>>>(logits, draft_vocab, best_m, conf_part);
    k_conf<<<1, 32, 0, s0>>>(conf_part, j, cfg.spec_k, io_dev, conf_par, h, use_h ? 1 : 0);
}

// after a verify pass: drafts computed (row 0, then rows whose flag the previous row's confidence set); the first
// draft always goes into the next pass (even unlikely ones pay: checking one more token costs far less than a pass),
// the further ones while their chain confidence >= p_verify
int Engine::Impl::take_drafts() {
    const int K = cfg.spec_k;
    if (!conf_on()) {
        spec_rows += K;
        spec_drafts.assign(io_host + 2, io_host + 2 + K);
        return K;
    }
    int produced = 1;
    while (produced < K && io_host[IO_GO + produced] == 1) ++produced;
    spec_rows += produced;
    int n = 0;
    while (n < produced) {
        float c;
        memcpy(&c, &io_host[IO_CONF + n], 4);
        if (n > 0 && !(c >= cfg.spec_p_verify)) break;
        ++n;
    }
    spec_drafts.assign(io_host + 2, io_host + 2 + n);
    return n;
}

void Engine::Impl::drop_graphs() {
    CK(cudaSetDevice(cfg.dev0)); CK(cudaDeviceSynchronize());
    if (graph) { cudaGraphExecDestroy(graph); graph = nullptr; }
    for (int i = 0; i <= NTV; ++i) if (gv[i]) { cudaGraphExecDestroy(gv[i]); gv[i] = nullptr; }
    CK(cudaSetDevice(cfg.dev1)); CK(cudaDeviceSynchronize());
    if (graph1) { cudaGraphExecDestroy(graph1); graph1 = nullptr; }
    for (int i = 0; i <= NTV; ++i) if (gv1[i]) { cudaGraphExecDestroy(gv1[i]); gv1[i] = nullptr; }
    CK(cudaSetDevice(cfg.dev0));
}

// host side of one verify pass: inputs, launch (graphs per NT), wait. Returns the accepted draft count; io_host holds
// {a, bonus token, drafts...}. Updates pos and the token history.
int Engine::Impl::run_verify(const int* toks, int NT) {
    if (!mtp_on) throw std::runtime_error("speculative decoding needs the MTP head (cfg.mtp)");
    if (NT < 1 || NT > NTV) throw std::runtime_error("verify: bad token count");
    if (pos + NT + cfg.spec_k + 1 > cfg.max_ctx) throw std::runtime_error("context full");
    CK(cudaSetDevice(cfg.dev0));
    for (int t = 0; t < NT; ++t) {
        auto prev = [&](int k) -> int64_t {  // k-th token before toks[t] (k = 1, 2)
            const int i = t - k;
            if (i >= 0) return toks[i];
            const int hi = (int)hist.size() + i;
            return hi >= 0 ? hist[hi] : -1;
        };
        prepare_row(toks[t], prev(1), prev(2), in_host_v + (size_t)t * 2 * NE);
        toks_host[t] = toks[t];
    }
    toks_host[8] = spec_need0 ? pos : cfg.max_ctx;
    *pos_host = pos;
    *step_host = ++step_counter;
    const bool graphs = cfg.use_graphs && !dump;
    if (dump) { dumpbuf.clear(); taps.clear(); }
    if (graphs && !gv[NT]) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeRelaxed));
        capturing_v = true;
        enqueue_v(NT);
        capturing_v = false;
        CK(cudaStreamEndCapture(s0, &g));
        CK(cudaGraphInstantiate(&gv[NT], g, 0));
        CK(cudaGraphDestroy(g));
        if (n_remote) {
            CK(cudaSetDevice(cfg.dev1));
            cudaGraph_t g1;
            CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeRelaxed));
            enqueue_v_dev1(NT);
            CK(cudaSetDevice(cfg.dev1));
            CK(cudaStreamEndCapture(s1, &g1));
            CK(cudaGraphInstantiate(&gv1[NT], g1, 0));
            CK(cudaGraphDestroy(g1));
            CK(cudaSetDevice(cfg.dev0));
        }
    }
    if (n_remote) {
        CK(cudaSetDevice(cfg.dev1));
        if (graphs) CK(cudaGraphLaunch(gv1[NT], s1));
        else enqueue_v_dev1(NT);
        cudaStreamQuery(s1);
        CK(cudaSetDevice(cfg.dev0));
    }
    if (graphs) CK(cudaGraphLaunch(gv[NT], s0));
    else enqueue_v(NT);
    CK(cudaStreamSynchronize(s0));
    if (n_remote) { CK(cudaSetDevice(cfg.dev1)); CK(cudaStreamSynchronize(s1)); CK(cudaSetDevice(cfg.dev0)); }
    if (*xerr) { fprintf(stderr, "cross-GPU exchange timed out (seq %u)\n", *xerr); *xerr = 0; }
    const int a = io_host[0];
    for (int t = 0; t <= a; ++t) hist.push_back(toks[t]);
    pos += a + 1;
    spec_need0 = false;
    return a;
}

// ------------------------------------------------------------------ public API
Engine::Engine(const EngineConfig& cfg) : p_(new Impl(cfg)) {}
Engine::~Engine() = default;

void Engine::reset() {
    auto& p = *p_;
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(p.gdn_S, 0, (size_t)p.n_gdn * 32 * 128 * 128 * 4));
    CK(cudaMemset(p.gdn_ring, 0, (size_t)p.n_gdn * 4 * 8192 * 4));
    CK(cudaMemset(p.ple_ring, 0, (size_t)16 * HCD * 4));
    if (p.mtp_on) CK(cudaMemset(p.mtp_hprev, 0, HCD * 4));  // h of "position -1" is zero
    p.pos = 0;
    p.hist.clear();
    p.spec_need0 = true;
    p.spec_drafts.clear();
    p.spec_next = -1;
}

void Engine::step_launch(int token) {
    auto& p = *p_;
    if (p.pos >= p.cfg.max_ctx) throw std::runtime_error("context full");
    p.spec_need0 = true;  // the next position's MTP entry is not written by a plain step
    CK(cudaSetDevice(p.cfg.dev0));
    p.prepare_inputs(token);
    if (p.dump) { p.dumpbuf.clear(); p.taps.clear(); }
    const bool graphs = p.cfg.use_graphs && !p.dump;
    if (graphs && p.prof && !p.graph_prof_built) {
        // rebuild the graphs with event-record nodes between kernels
        if (p.graph) { cudaGraphExecDestroy(p.graph); p.graph = nullptr; }
        if (p.graph1) { cudaGraphExecDestroy(p.graph1); p.graph1 = nullptr; }
        p.graph_prof_built = true;
    }
    if (graphs) {
        if (!p.graph) {
            p.use_flags_now = true;
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(p.s0, cudaStreamCaptureModeRelaxed));
            p.marks.clear();
            p.enqueue(false);
            p.graph_marks = p.marks;
            p.marks.clear();
            CK(cudaStreamEndCapture(p.s0, &g));
            CK(cudaGraphInstantiate(&p.graph, g, 0));
            CK(cudaGraphDestroy(g));
            if (p.n_remote) {
                CK(cudaSetDevice(p.cfg.dev1));
                cudaGraph_t g1;
                CK(cudaStreamBeginCapture(p.s1, cudaStreamCaptureModeRelaxed));
                p.enqueue_dev1();
                CK(cudaSetDevice(p.cfg.dev1));
                CK(cudaStreamEndCapture(p.s1, &g1));
                CK(cudaGraphInstantiate(&p.graph1, g1, 0));
                CK(cudaGraphDestroy(g1));
                CK(cudaSetDevice(p.cfg.dev0));
            }
        }
        if (p.graph1) {
            CK(cudaSetDevice(p.cfg.dev1));
            CK(cudaGraphLaunch(p.graph1, p.s1));
            cudaStreamQuery(p.s1);  // flush the WDDM queue so dev1 is waiting before dev0 needs it
            CK(cudaSetDevice(p.cfg.dev0));
        }
        CK(cudaGraphLaunch(p.graph, p.s0));
    } else {
        p.use_flags_now = false;
        p.enqueue(p.dump);
    }
    p.last_graphs = graphs;
}

int Engine::step_wait(float* logits_out) {
    auto& p = *p_;
    const bool graphs = p.last_graphs;
    CK(cudaStreamSynchronize(p.s0));
    if (p.graph1 && graphs) { CK(cudaSetDevice(p.cfg.dev1)); CK(cudaStreamSynchronize(p.s1)); CK(cudaSetDevice(p.cfg.dev0)); }
    if (*p.xerr) { fprintf(stderr, "cross-GPU exchange timed out (seq %u)\n", *p.xerr); *p.xerr = 0; }
    if (p.prof) {
        if (graphs) { p.marks = p.graph_marks; p.prof_collect(); p.graph_marks = p.marks.empty() ? p.graph_marks : p.graph_marks; }
        else p.prof_collect();
    }
    if (logits_out) CK(cudaMemcpy(logits_out, p.logits, (size_t)p.n_vocab * 4, cudaMemcpyDeviceToHost));
    p.pos++;
    unsigned long long k = *p.best_host;
    return (int)(0xFFFFFFFFu - (unsigned)(k & 0xFFFFFFFFu));
}

int Engine::step(int token, float* logits_out) {
    step_launch(token);
    return step_wait(logits_out);
}

int Engine::prefill(const std::vector<int>& tokens) {
    auto& p = *p_;
    if (p.pos + (int)tokens.size() > p.cfg.max_ctx) throw std::runtime_error("context full");
    int nxt = -1;
    const int ch = std::max(1, std::min(TMAX, p.cfg.prefill_chunk));
    for (size_t i = 0; i < tokens.size(); i += ch) {
        const int n = (int)std::min<size_t>(ch, tokens.size() - i);
        nxt = p.prefill_chunk(tokens.data() + i, n);
    }
    return nxt;
}
int Engine::position() const { return p_->pos; }

void Engine::spec_begin(int next) {
    auto& p = *p_;
    p.spec_next = next;
    p.spec_drafts.clear();
    p.spec_drafted = p.spec_accepted = 0;
    p.spec_passes = p.spec_verified = p.spec_rows = 0;
}
int Engine::spec_step(int* out) {
    auto& p = *p_;
    const int K = p.cfg.spec_k;
    if (p.spec_next < 0) throw std::runtime_error("spec_step before spec_begin");
    if (p.pos + 2 * K + 3 >= p.cfg.max_ctx) {  // near the end of the context: plain steps
        const int nxt = step(p.spec_next);
        p.spec_need0 = true;
        p.spec_drafts.clear();
        out[0] = p.spec_next = nxt;
        return 1;
    }
    int toks[NTV];
    toks[0] = p.spec_next;
    int NT = 1;
    for (int d : p.spec_drafts) {
        if (p.spec_rand) { p.rng ^= p.rng << 13; p.rng ^= p.rng >> 7; p.rng ^= p.rng << 17; d = (int)(p.rng % 150000ull); }
        toks[NT++] = d;
    }
    const int a = p.run_verify(toks, NT);
    p.spec_passes++;
    p.spec_verified += NT;
    p.spec_drafted += NT - 1;
    p.spec_accepted += a;
    for (int t = 1; t <= a; ++t) out[t - 1] = toks[t];
    out[a] = p.io_host[1];
    p.spec_next = p.io_host[1];
    p.take_drafts();
    return a + 1;
}
int Engine::verify(const int* toks, int NT, float* logits, int* drafts_out) {
    auto& p = *p_;
    const int a = p.run_verify(toks, NT);
    if (logits) CK(cudaMemcpy(logits, p.logits_v, (size_t)NT * p.n_vocab * 4, cudaMemcpyDeviceToHost));
    if (drafts_out) for (int j = 0; j < p.cfg.spec_k; ++j) drafts_out[j] = p.io_host[2 + j];
    p.spec_next = p.io_host[1];
    p.take_drafts();
    return a;
}
void Engine::spec_resync() { p_->spec_need0 = true; }
void Engine::set_spec_random_drafts(bool on) { p_->spec_rand = on; }
int Engine::spec_k() const { return p_->cfg.spec_k; }
double Engine::spec_accept_rate() const {
    return p_->spec_drafted ? (double)p_->spec_accepted / (double)p_->spec_drafted : 0.0;
}
void Engine::set_spec_thresholds(float p_draft, float p_verify) {
    auto& p = *p_;
    const bool ck0 = p.conf_on(), c0 = p.cond_on();
    p.cfg.spec_p_draft = p_draft;
    p.cfg.spec_p_verify = p_verify;
    if ((ck0 != p.conf_on() || c0 != p.cond_on()) && p.mtp_on) p.drop_graphs();  // the verify graphs bake these in
    if (p.conf_par) {
        const float par[4] = {p_draft, 0.f, 0.f, 0.f};
        CK(cudaSetDevice(p.cfg.dev0));
        CK(cudaMemcpy(p.conf_par, par, sizeof par, cudaMemcpyHostToDevice));
    }
}
int Engine::moe_test() { return p_->moe_test(); }
void Engine::set_spec(int k, float p_draft, float p_verify) {
    auto& p = *p_;
    if (!p.mtp_on) throw std::runtime_error("drafting needs the MTP head (load with mtp)");
    if (k < 1 || k > NTV - 1) throw std::runtime_error("spec_k must be 1.." + std::to_string(NTV - 1));
    if (k != p.cfg.spec_k) {
        p.cfg.spec_k = k;
        p.drop_graphs();  // the verify graphs bake in the number of draft rows
        if ((int)p.spec_drafts.size() > k) p.spec_drafts.resize(k);
    }
    set_spec_thresholds(p_draft, p_verify);
}
void Engine::set_route_stats(bool on) {
    auto& p = *p_;
    CK(cudaSetDevice(p.cfg.dev0));
    if (on && !p.rstat) p.rstat = (int*)dmalloc((size_t)p.n_layer * NEXP * 4);
    if (on) CK(cudaMemset(p.rstat, 0, (size_t)p.n_layer * NEXP * 4));
    if (on != p.rstat_on) p.drop_graphs();  // recaptured with or without the counting kernels
    p.rstat_on = on;
}
void Engine::write_route_stats(const char* path) {
    auto& p = *p_;
    if (!p.rstat) return;
    CK(cudaSetDevice(p.cfg.dev0));
    CK(cudaDeviceSynchronize());
    std::vector<int> c((size_t)p.n_layer * NEXP);
    CK(cudaMemcpy(c.data(), p.rstat, c.size() * 4, cudaMemcpyDeviceToHost));
    FILE* f = fopen(path, "wb");
    if (!f) return;
    for (int il = 0; il < p.n_layer; ++il) {
        for (int e = 0; e < NEXP; ++e) fprintf(f, e ? " %d" : "%d", c[(size_t)il * NEXP + e]);
        fprintf(f, "\n");
    }
    fclose(f);
}
void Engine::spec_stats(double* out) const {
    const auto& p = *p_;
    out[0] = (double)p.spec_passes; out[1] = (double)p.spec_verified; out[2] = (double)p.spec_rows;
    out[3] = (double)p.spec_accepted;
}
void Engine::read_residual(float* out) {
    CK(cudaSetDevice(p_->cfg.dev0));
    CK(cudaMemcpy(out, p_->res, HCD * 4, cudaMemcpyDeviceToHost));
}
void Engine::set_dump_layers(bool on) { p_->dump = on; }
void Engine::set_all_logits(bool on) { p_->all_logits = on; p_->all_logits_buf.clear(); }
const std::vector<float>& Engine::all_logits() const { return p_->all_logits_buf; }
void Engine::read_logits(float* out) {
    CK(cudaSetDevice(p_->cfg.dev0));
    CK(cudaMemcpy(out, p_->logits, (size_t)p_->n_vocab * 4, cudaMemcpyDeviceToHost));
}
void Engine::set_debug_layer(int il) { p_->dbg_layer = il; }
std::vector<std::pair<std::string, std::vector<float>>> Engine::get_taps() const { return p_->taps; }
void Engine::write_taps(const char* path) {
    FILE* f = fopen(path, "wb");
    for (auto& t : p_->taps) {
        int n = (int)t.first.size(); fwrite(&n, 4, 1, f); fwrite(t.first.data(), 1, n, f);
        int m = (int)t.second.size(); fwrite(&m, 4, 1, f); fwrite(t.second.data(), 4, m, f);
    }
    fclose(f);
}
void Engine::set_profile(bool on) { p_->prof = on; p_->prof_ms.clear(); p_->prof_steps = 0; }
void Engine::print_profile() {
    auto& p = *p_;
    double tot = 0;
    for (auto& kv : p.prof_ms) tot += kv.second;
    fprintf(stderr, "profile over %d steps: %.3f ms/step\n", p.prof_steps, tot / std::max(1, p.prof_steps));
    std::vector<std::pair<double, std::string>> v;
    for (auto& kv : p.prof_ms) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (auto& x : v) fprintf(stderr, "  %-12s %8.3f ms/step  %5.1f%%\n", x.second.c_str(), x.first / std::max(1, p.prof_steps), 100 * x.first / tot);
}
const std::vector<float>& Engine::layer_dump() const { return p_->dumpbuf; }
