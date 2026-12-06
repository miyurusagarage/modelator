// modelator: a single-stream Qwen4-35B-A3B (qwen4exp GGUF) inference engine for two NVIDIA GPUs.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct EngineConfig {
    std::string trunk_path;      // GGUF shard with the transformer weights
    std::string engram_path;     // GGUF with per_layer_token_embd (Q8_0 or IQ4_NL)
    int max_ctx = 32768;
    int dev0 = 0, dev1 = 1;      // dev0: dense weights + state; dev1: routed experts of the last layers
    int split_layer = -1;        // first layer whose routed experts live on dev1 (-1: auto, 40: none)
    bool use_graphs = true;
    int prefill_chunk = 1024;    // tokens per prefill chunk (max TMAX)
    bool verbose = true;
    bool mtp = false;            // load the MTP head (blk.40) for speculative decoding
    int spec_k = 2;              // drafts per speculative step (1..3): the most drafts a step may use
    int draft_vocab = 0;         // MTP logits over the first N token ids only (0: all)
    // confidence-based draft length (chain confidence after draft j = product of the drafts' softmax probabilities):
    float spec_p_draft = 0.f;    // compute draft j+1 only while the chain after draft j >= this (0: always spec_k drafts)
    float spec_p_verify = 0.f;   // verify draft j only while the chain after draft j >= this (0: every computed draft)
    bool spec_cond = true;       // skip the drafts not computed inside the CUDA graph (conditional nodes); false: compute
                                 // all spec_k and drop them afterwards (same tokens and pass lengths, for checking)
    // MoE kernels: 0 = per-token kernels (the verified ones); 1 = one read of each expert for all tokens of a pass that
    // route to it, gate/up and down, in decode and verify (needed for hot experts; other summation grouping than 0);
    // 2 = only the verify passes' gate/up deduplicated (same arithmetic as 0, so decode output is unchanged)
    int moe_dedup = 0;
    // hot experts: copies of the most used routed experts of the 3070's layers on the 5070 Ti (that card computes
    // them, the 3070 the rest). hot_path: list "layer expert count" (most used first, from --route-stats); hot_mb: budget
    std::string hot_path;
    int hot_mb = 0;
    // long contexts: the attention cache (10 layers + the MTP head) in int8 with an fp16 scale per 32 values (as
    // llama.cpp's q8_0 cache; 10.6 instead of 20 KB per token), and the pooled indexer keys in fp16 instead of fp32.
    // Both off = the verified path. Either on also sizes the GPU split with every per-token buffer counted.
    bool kv8 = false;
    bool pool16 = false;
};

struct StepTimings {
    double ms = 0;
};

class Engine {
public:
    explicit Engine(const EngineConfig& cfg);
    ~Engine();

    // Reset the sequence state (KV cache, recurrent state, histories).
    void reset();
    // Feed one token at position pos (must be the next position). Returns the greedy next token.
    // If logits != nullptr, copies the 248320 logits there.
    int step(int token, float* logits = nullptr);
    // asynchronous form: launch one step, do host work, then wait for the greedy next token
    void step_launch(int token);
    int step_wait(float* logits = nullptr);
    // Feed a prompt token by token; returns greedy prediction after the last one.
    int prefill(const std::vector<int>& tokens);
    int position() const;

    // ---- speculative decoding with the MTP head (needs cfg.mtp), greedy.
    // After prefill()/step() returned `next` (the token to feed next): spec_begin(next), then spec_step() repeatedly.
    // Each spec_step feeds the pending token and its drafts in one verify pass and writes the new tokens to out
    // (1..spec_k+1 of them; the last one is the next pending token). Returns the count.
    void spec_begin(int next);
    int spec_step(int* out);
    // debug: one verify pass over toks[0..NT-1] (toks[0] = the pending token, the rest drafts). Returns the number of
    // drafts accepted; logits (if non-null) receives NT x 248320 floats; drafts_out (if non-null) the new MTP drafts.
    int verify(const int* toks, int NT, float* logits, int* drafts_out = nullptr);
    // debug: the next verify's toks[0] is not the bonus token of the last verify (teacher forcing): rewrite its MTP entry
    void spec_resync();
    void set_spec_random_drafts(bool on);  // test: replace MTP drafts with random tokens
    int spec_k() const;
    double spec_accept_rate() const;       // accepted drafts / drafted, since the last spec_begin
    // thresholds of the confidence-based draft length (see EngineConfig); takes effect from the next pass
    void set_spec_thresholds(float p_draft, float p_verify);
    // drafting settings while running (between requests): k = most drafts a step (1..3), thresholds as above.
    // Any setting gives the same tokens; only the speed changes.
    void set_spec(int k, float p_draft, float p_verify);
    // since the last spec_begin: out[0] passes, out[1] tokens verified, out[2] draft rows computed, out[3] drafts accepted
    void spec_stats(double* out) const;
    // routing statistics: count the routed experts of every decode/verify token per layer (write: 40 lines x 256 counts)
    void set_route_stats(bool on);
    void write_route_stats(const char* path);
    // checks of the dedup MoE kernels (and the hot split, if hot experts are loaded) on real weights; 0: passed
    int moe_test();

    // debugging: copy the hc residual (4*2048 floats) after the last step
    void read_residual(float* out);
    void read_logits(float* out);
    void set_all_logits(bool on);  // chunked prefill: keep logits of every position (debug)
    const std::vector<float>& all_logits() const;
    void set_dump_layers(bool on);  // record res after every layer during the next step
    const std::vector<float>& layer_dump() const;
    void set_profile(bool on);
    void set_debug_layer(int il);  // with set_dump_layers: tap this layer's intermediates (1000: every layer)
    void write_taps(const char* path);
    std::vector<std::pair<std::string, std::vector<float>>> get_taps() const;
    void print_profile();
    void bench_kernels();
    void selftest(int T);
    void bench_moe(int T);

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};
