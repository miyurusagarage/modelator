// C API for the Python server (ctypes).
#include "engine.h"

#include <cstdio>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string g_err;  // the last create error (mdl_last_error)

extern "C" {

// API version: 5 = mdl_create_kv, mdl_last_error, mdl_version
__declspec(dllexport) int mdl_version() { return 5; }
__declspec(dllexport) const char* mdl_last_error() { return g_err.c_str(); }

// Creates the engine from "key=value" lines (unknown keys are an error). Keys: model, ngram, ctx, split, graphs,
// gpu0, gpu1, prefill_chunk, mtp (load the MTP head), spec_k (most drafts a step, 1..3), draft_vocab, p_draft,
// p_verify, spec_cond, dedup, hot_list, hot_mb, kv8, pool16, verbose. Booleans: 0/1. Null on failure (mdl_last_error).
__declspec(dllexport) void* mdl_create_kv(const char* text) {
    try {
        EngineConfig c;
        std::istringstream in(text ? text : "");
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            const size_t eq = line.find('=');
            if (eq == std::string::npos) throw std::runtime_error("bad setting line: " + line);
            const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
            auto I = [&]() { return std::stoi(v); };
            auto F = [&]() { return std::stof(v); };
            auto B = [&]() { return v == "1" || v == "true"; };
            if (k == "model") c.trunk_path = v;
            else if (k == "ngram") c.engram_path = v;
            else if (k == "ctx") c.max_ctx = I();
            else if (k == "split") c.split_layer = I();
            else if (k == "graphs") c.use_graphs = B();
            else if (k == "gpu0") c.dev0 = I();
            else if (k == "gpu1") c.dev1 = I();
            else if (k == "prefill_chunk") c.prefill_chunk = I();
            else if (k == "mtp") c.mtp = B();
            else if (k == "spec_k") c.spec_k = I();
            else if (k == "draft_vocab") c.draft_vocab = I();
            else if (k == "p_draft") c.spec_p_draft = F();
            else if (k == "p_verify") c.spec_p_verify = F();
            else if (k == "spec_cond") c.spec_cond = B();
            else if (k == "dedup") c.moe_dedup = I();
            else if (k == "hot_list") c.hot_path = v;
            else if (k == "hot_mb") c.hot_mb = I();
            else if (k == "kv8") c.kv8 = B();
            else if (k == "pool16") c.pool16 = B();
            else if (k == "verbose") c.verbose = B();
            else throw std::runtime_error("unknown setting: " + k);
        }
        if (c.trunk_path.empty() || c.engram_path.empty()) throw std::runtime_error("model and ngram paths are needed");
        if (c.dev0 == c.dev1) throw std::runtime_error("gpu0 and gpu1 must be two different CUDA devices");
        if (!c.hot_path.empty() && c.hot_mb > 0) c.moe_dedup = 1;  // hot experts run on the dedup kernels
        g_err.clear();
        return new Engine(c);
    } catch (const std::exception& e) {
        g_err = e.what();
        fprintf(stderr, "mdl_create_kv: %s\n", e.what());
        return nullptr;
    }
}

__declspec(dllexport) void* mdl_create(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create: %s\n", e.what());
        return nullptr;
    }
}
// with the MTP head for speculative decoding: spec_k drafts per step (0: no MTP), draft_vocab (0: all ids)
__declspec(dllexport) void* mdl_create2(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs,
                                        int spec_k, int draft_vocab) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        c.mtp = spec_k > 0;
        if (spec_k > 0) c.spec_k = spec_k;
        c.draft_vocab = draft_vocab;
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create2: %s\n", e.what());
        return nullptr;
    }
}
// mdl_create2 plus: confidence thresholds of the draft length (p_draft, p_verify; 0: fixed spec_k drafts), dedup MoE
// kernels (moe_dedup: 0 off, 1 full, 2 verify gate/up only), hot experts (hot_path may be null or empty; hot_mb: budget in MiB, 0: none)
__declspec(dllexport) void* mdl_create3(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs,
                                        int spec_k, int draft_vocab, float p_draft, float p_verify, int moe_dedup,
                                        const char* hot_path, int hot_mb) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        c.mtp = spec_k > 0;
        if (spec_k > 0) c.spec_k = spec_k;
        c.draft_vocab = draft_vocab;
        c.spec_p_draft = p_draft;
        c.spec_p_verify = p_verify;
        c.moe_dedup = moe_dedup;
        if (hot_path && *hot_path && hot_mb > 0) { c.hot_path = hot_path; c.hot_mb = hot_mb; c.moe_dedup = 1; }
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create3: %s\n", e.what());
        return nullptr;
    }
}
// mdl_create3 plus long-context options: flags bit 0 = int8 attention cache (kv8), bit 1 = fp16 pooled indexer keys
// (pool16); prefill_chunk = tokens per prefill chunk, which also sizes the prefill buffers (0: 1024)
__declspec(dllexport) void* mdl_create4(const char* trunk, const char* engram, int max_ctx, int split_layer, int use_graphs,
                                        int spec_k, int draft_vocab, float p_draft, float p_verify, int moe_dedup,
                                        const char* hot_path, int hot_mb, int flags, int prefill_chunk) {
    try {
        EngineConfig c;
        c.trunk_path = trunk;
        c.engram_path = engram;
        c.max_ctx = max_ctx;
        c.split_layer = split_layer;
        c.use_graphs = use_graphs != 0;
        c.mtp = spec_k > 0;
        if (spec_k > 0) c.spec_k = spec_k;
        c.draft_vocab = draft_vocab;
        c.spec_p_draft = p_draft;
        c.spec_p_verify = p_verify;
        c.moe_dedup = moe_dedup;
        if (hot_path && *hot_path && hot_mb > 0) { c.hot_path = hot_path; c.hot_mb = hot_mb; c.moe_dedup = 1; }
        c.kv8 = (flags & 1) != 0;
        c.pool16 = (flags & 2) != 0;
        if (prefill_chunk > 0) c.prefill_chunk = prefill_chunk;
        return new Engine(c);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_create4: %s\n", e.what());
        return nullptr;
    }
}
__declspec(dllexport) void mdl_destroy(void* h) { delete (Engine*)h; }
__declspec(dllexport) void mdl_spec_thresholds(void* h, float p_draft, float p_verify) {
    ((Engine*)h)->set_spec_thresholds(p_draft, p_verify);
}
// drafting settings while running (between requests): k = most drafts a step (1..3); 0 on success, -1 on error
__declspec(dllexport) int mdl_spec_set(void* h, int k, float p_draft, float p_verify) {
    try { ((Engine*)h)->set_spec(k, p_draft, p_verify); return 0; }
    catch (const std::exception& e) { fprintf(stderr, "mdl_spec_set: %s\n", e.what()); return -1; }
}
// out[0] passes, out[1] tokens verified, out[2] draft rows computed, out[3] drafts accepted (since the last spec_begin)
__declspec(dllexport) void mdl_spec_stats(void* h, double* out) { ((Engine*)h)->spec_stats(out); }
__declspec(dllexport) void mdl_spec_begin(void* h, int next) { ((Engine*)h)->spec_begin(next); }
// feeds the pending token and its drafts; writes the new tokens (1..spec_k+1) to out, returns their count (-1: error)
__declspec(dllexport) int mdl_spec_step(void* h, int* out) {
    try { return ((Engine*)h)->spec_step(out); } catch (const std::exception& e) { fprintf(stderr, "mdl_spec_step: %s\n", e.what()); return -1; }
}
__declspec(dllexport) double mdl_spec_accept_rate(void* h) { return ((Engine*)h)->spec_accept_rate(); }
__declspec(dllexport) void mdl_reset(void* h) { ((Engine*)h)->reset(); }
__declspec(dllexport) int mdl_position(void* h) { return ((Engine*)h)->position(); }
// feeds n tokens, returns the greedy next token (or -1 on error)
__declspec(dllexport) int mdl_feed(void* h, const int* tokens, int n) {
    try {
        int nxt = -1;
        for (int i = 0; i < n; ++i) nxt = ((Engine*)h)->step(tokens[i]);
        return nxt;
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_feed: %s\n", e.what());
        return -1;
    }
}
__declspec(dllexport) int mdl_prefill(void* h, const int* tokens, int n) {
    try { return ((Engine*)h)->prefill(std::vector<int>(tokens, tokens + n)); }
    catch (const std::exception& e) { fprintf(stderr, "mdl_prefill: %s\n", e.what()); return -1; }
}
__declspec(dllexport) int mdl_launch(void* h, int token) {
    try { ((Engine*)h)->step_launch(token); return 0; } catch (const std::exception& e) { fprintf(stderr, "mdl_launch: %s\n", e.what()); return -1; }
}
__declspec(dllexport) int mdl_wait(void* h) {
    try { return ((Engine*)h)->step_wait(nullptr); } catch (const std::exception& e) { fprintf(stderr, "mdl_wait: %s\n", e.what()); return -1; }
}
__declspec(dllexport) int mdl_step_logits(void* h, int token, float* logits) {
    try {
        return ((Engine*)h)->step(token, logits);
    } catch (const std::exception& e) {
        fprintf(stderr, "mdl_step_logits: %s\n", e.what());
        return -1;
    }
}
}
