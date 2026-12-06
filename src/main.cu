// modelator CLI: correctness dumps and greedy generation benchmarks.
#include "engine.h"

#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

constexpr int NTV_MAX = 4;

// token ids separated by commas, spaces or newlines
static std::vector<int> parse_ids(const char* s) {
    std::vector<int> v;
    while (*s) {
        while (*s && !(isdigit((unsigned char)*s) || *s == '-')) ++s;
        if (!*s) break;
        v.push_back(atoi(s));
        if (*s == '-') ++s;
        while (isdigit((unsigned char)*s)) ++s;
    }
    return v;
}

// Checks of the speculative path against plain greedy decoding (same prompt, N generated tokens):
// verify passes must reproduce the step logits exactly, for full accepts, rejected drafts and partial accepts, and
// speculative decoding must reproduce the greedy tokens.
static int run_spec_test(Engine& eng, const std::vector<int>& prompt, int N) {
    const int V = 248320, K = eng.spec_k();
    std::vector<int> g;
    std::vector<std::vector<float>> L;
    eng.reset();
    g.push_back(eng.prefill(prompt));
    std::vector<float> lg(V);
    for (int i = 0; i < N + K + 1; ++i) {
        g.push_back(eng.step(g[i], lg.data()));
        L.push_back(lg);
    }
    printf("plain greedy: %d tokens\n", (int)g.size());
    auto cmp = [&](const float* a, const std::vector<float>& b, double& worst) {
        int nd = 0;
        for (int i = 0; i < V; ++i) { const double d = fabs((double)a[i] - b[i]); if (d > 0) ++nd; worst = std::max(worst, d); }
        return nd;
    };
    std::vector<float> lv((size_t)NTV_MAX * V);
    unsigned long long rng = 12345;
    auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (int)(rng % 150000ull); };
    int fails = 0;
    for (int mode = 0; mode < 3; ++mode) {  // 0: drafts = greedy continuation, 1: random drafts, 2: one good draft
        eng.reset();
        const int first = eng.prefill(prompt);
        if (first != g[0]) { printf("prefill token differs\n"); ++fails; }
        int i = 0, steps = 0, acc_tot = 0, ndiff = 0, nlog = 0;
        double worst = 0;
        while (i + K + 1 <= N) {
            int toks[NTV_MAX];
            toks[0] = g[i];
            for (int t = 1; t <= K; ++t) toks[t] = mode == 0 ? g[i + t] : (mode == 2 && t == 1 ? g[i + 1] : rnd());
            const int a = eng.verify(toks, K + 1, lv.data());
            const int expect = mode == 0 ? K : (mode == 2 ? (K >= 1 ? 1 : 0) : 0);
            if (a < expect || (mode != 0 && a > expect && toks[a] != g[i + a])) { printf("mode %d step %d: accepted %d, expected %d\n", mode, steps, a, expect); ++fails; }
            for (int t = 0; t <= a; ++t) { const int nd = cmp(lv.data() + (size_t)t * V, L[i + t], worst); ndiff += nd > 0; ++nlog; }
            acc_tot += a;
            i += a + 1;
            ++steps;
        }
        const char* names[3] = {"all drafts right", "random drafts", "first draft right"};
        printf("verify, %-17s: %d passes, %d accepted, %d of %d logit vectors differ from the steps (max |diff| %.3g)\n",
               names[mode], steps, acc_tot, ndiff, nlog, worst);
        if (ndiff) ++fails;
    }
    // speculative decoding vs greedy, with MTP drafts and with random drafts
    for (int r = 0; r < 2; ++r) {
        eng.reset();
        eng.set_spec_random_drafts(r == 1);
        std::vector<int> out{eng.prefill(prompt)};
        eng.spec_begin(out[0]);
        int buf[8];
        while ((int)out.size() < N) { const int n = eng.spec_step(buf); for (int k = 0; k < n; ++k) out.push_back(buf[k]); }
        int same = 0;
        while (same < N && out[same] == g[same]) ++same;
        printf("speculative (%s drafts): first %d of %d tokens equal greedy, draft acceptance %.3f\n", r ? "random" : "MTP", same, N,
               eng.spec_accept_rate());
        if (same < N) ++fails;
    }
    eng.set_spec_random_drafts(false);
    printf(fails ? "SPEC TEST FAILED (%d)\n" : "spec test passed\n", fails);
    return fails ? 3 : 0;
}

// A 1-token verify pass against a plain step at the same position (prefill of all but the last token, then that token),
// intermediate by intermediate over every layer: prints the first taps that differ.
static int run_vcmp(Engine& eng, const std::vector<int>& toks) {
    const int n = (int)toks.size() - 1, V = 248320;
    const std::vector<int> head(toks.begin(), toks.begin() + n);
    std::vector<float> ls(V), lv((size_t)NTV_MAX * V);
    eng.set_debug_layer(1000);
    eng.reset(); eng.prefill(head);
    eng.set_dump_layers(true); eng.step(toks[n], ls.data()); eng.set_dump_layers(false);
    const auto a = eng.get_taps();
    eng.reset(); eng.prefill(head);
    eng.spec_resync();
    eng.set_dump_layers(true); eng.verify(&toks[n], 1, lv.data()); eng.set_dump_layers(false);
    const auto b = eng.get_taps();
    eng.set_debug_layer(-1);
    printf("taps: step %zu, verify %zu\n", a.size(), b.size());
    int layer = -1, shown = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (a[i].first == "res_in") ++layer;
        if (a[i].first != b[i].first) { printf("tap %zu: names differ (%s / %s)\n", i, a[i].first.c_str(), b[i].first.c_str()); break; }
        const size_t m = std::min(a[i].second.size(), b[i].second.size());
        double w = 0;
        int nd = 0;
        for (size_t k = 0; k < m; ++k) {
            const double d = fabs((double)a[i].second[k] - b[i].second[k]);
            nd += d > 0 || (a[i].second[k] != b[i].second[k]);
            w = std::max(w, d);
        }
        if (nd && shown < 16) { printf("layer %2d %-14s %6d of %6zu differ, max |diff| %.3g\n", layer, a[i].first.c_str(), nd, m, w); ++shown; }
    }
    double w = 0;
    for (int k = 0; k < V; ++k) w = std::max(w, fabs((double)ls[k] - lv[k]));
    printf("logits: max |diff| %.3g%s\n", w, shown ? "" : "  (every tap identical)");
    return 0;
}

static std::vector<std::vector<int>> read_id_lines(const char* path) {
    std::vector<std::vector<int>> rows;
    FILE* f = fopen(path, "rb");
    if (!f) return rows;
    std::string s; char buf[4096]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    fclose(f);
    for (size_t i = 0; i < s.size();) {
        size_t j = s.find('\n', i);
        if (j == std::string::npos) j = s.size();
        std::string line = s.substr(i, j - i);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) rows.push_back(parse_ids(line.c_str()));
        i = j + 1;
    }
    return rows;
}

// The MTP head against the NumPy reference (ref_impl/mtp_ref.py, exported by mtp_export.py), teacher-forced over its
// text, with the MTP cache written three ways: (0) prefill, then NT=1 verifies; (1) plain steps from the start, then plain
// steps alternating with NT=1 verifies; (2) prefill, NT=K+1 verifies, a prefill in the middle, more verifies. Main-model
// logits must equal plain steps on the same schedule exactly. Drafts are compared with the reference rows where the main
// model's token equals the text (there the reference row is exactly the draft's situation).
static int run_mtp_check(Engine& eng, const char* path) {
    const auto rows = read_id_lines(path);
    if (rows.size() < 5) { fprintf(stderr, "bad --mtp-check file\n"); return 1; }
    const int np = rows[0][0];
    const std::vector<int>& toks = rows[1];
    const std::vector<int>& am_main = rows[2];
    const std::vector<int>& am_c = rows[3];
    const std::vector<int>& am_2 = rows[4];
    const int T = (int)toks.size(), V = 248320, K = eng.spec_k(), PF = 16;
    const int M = np + (T - np) / 2;
    auto argmax = [&](const float* l) { int b = 0; for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i; return b; };
    auto start = [&](int variant) {
        eng.reset();
        if (variant == 1) { for (int i = 0; i < np; ++i) eng.step(toks[i]); }
        else eng.prefill(std::vector<int>(toks.begin(), toks.begin() + np));
    };
    const char* names[3] = {"prefill + 1-token verifies", "steps + alternating verifies", "prefill + K+1 verifies + prefill"};
    std::vector<float> lv((size_t)NTV_MAX * V);
    int fails = 0;
    for (int variant = 0; variant < 3; ++variant) {
        std::vector<std::vector<float>> got(T), ref(T);
        int v1 = 0, h1 = 0, v2 = 0, h2 = 0, mid = -1, nverify = 0;
        start(variant);
        for (int p = np; p < T - 1;) {
            if (variant == 2 && mid < 0 && p >= M && p + PF < T - 1) {
                eng.prefill(std::vector<int>(toks.begin() + p, toks.begin() + p + PF));
                mid = p; p += PF;
                continue;
            }
            if (variant == 1 && (p - np) % 2 == 0) {
                got[p].resize(V);
                eng.step(toks[p], got[p].data());
                ++p;
                continue;
            }
            const int NT = variant == 2 ? std::min(K + 1, T - 1 - p) : 1;
            int drafts[NTV_MAX] = {};
            eng.spec_resync();
            const int a = eng.verify(toks.data() + p, NT, lv.data(), drafts);
            ++nverify;
            for (int t = 0; t <= a; ++t) got[p + t].assign(lv.begin() + (size_t)t * V, lv.begin() + (size_t)(t + 1) * V);
            const int q = p + a + 1, b = argmax(lv.data() + (size_t)a * V);  // the drafts continue from token b at q
            if (q < T - 1 && b == toks[q]) {
                ++v1; h1 += drafts[0] == am_c[q];
                if (K >= 2 && drafts[0] == am_c[q] && q < (int)am_2.size()) { ++v2; h2 += drafts[1] == am_2[q]; }
            }
            p = q;
        }
        // plain steps on the same schedule
        start(variant);
        for (int i = np; i < T - 1;) {
            if (i == mid) { eng.prefill(std::vector<int>(toks.begin() + i, toks.begin() + i + PF)); i += PF; continue; }
            ref[i].resize(V);
            eng.step(toks[i], ref[i].data());
            ++i;
        }
        int nd = 0, nl = 0, missing = 0, top = 0;
        double worst = 0;
        for (int i = np; i < T - 1; ++i) {
            if (mid >= 0 && i >= mid && i < mid + PF) continue;
            if (got[i].empty()) { ++missing; continue; }
            bool diff = false;
            for (int k = 0; k < V; ++k) {
                const double d = fabs((double)got[i][k] - ref[i][k]);
                if (d > 0) diff = true;
                worst = std::max(worst, d);
            }
            nd += diff; ++nl;
            top += argmax(got[i].data()) == am_main[i];
        }
        printf("mtp check, %-34s: %d verifies, %d logit vectors, %d differ from plain steps (max |diff| %.3g), %d missing; "
               "target argmax == NumPy %.3f; draft 1 == NumPy %d/%d (%.3f), draft 2 == NumPy %d/%d (%.3f)\n",
               names[variant], nverify, nl, nd, worst, missing, nl ? (double)top / nl : 0.0, h1, v1, v1 ? (double)h1 / v1 : 0.0,
               h2, v2, v2 ? (double)h2 / v2 : 0.0);
        fflush(stdout);
        if (nd || missing) ++fails;
        if (v1 && (double)h1 / v1 < 0.9) { printf("  draft 1 agreement with the NumPy reference is low\n"); ++fails; }
    }
    printf(fails ? "MTP CHECK FAILED (%d)\n" : "mtp check passed\n", fails);
    return fails ? 3 : 0;
}

static const char* USAGE = R"(modelator: command-line engine for Qwen4-35B-A3B (benchmarks and correctness checks).
The server and the web UI use modelator.dll; this program loads its own copy of the model.

usage: modelator --trunk MODEL.gguf --engram NGRAM.gguf_file --tokens-file IDS.txt [options]
  Model files can also come from the MODELATOR_MODEL / MODELATOR_NGRAM environment variables. Token files hold
  token ids separated by commas, spaces or newlines (the web UI's Tests page writes them to .work\).

Model and memory (the same settings as docs/SETTINGS.md)
  --ctx N                context length (default 32768)
  --split N              first layer whose routed experts live on the second GPU (default: automatic)
  --gpu0 N / --gpu1 N    CUDA devices of the main and the second GPU (default 0 / 1)
  --kv8                  int8 attention cache            --pool16        fp16 pooled index keys
  --prefill-chunk N      tokens per prompt-reading pass (default 1024)
  --no-graphs            no CUDA graphs (slow; debugging)
  --dedup | --dedup2     MoE kernels that read each expert once per pass (all passes | verify gate/up only)
  --hot LIST --hot-mb N  copies of the listed experts of second-GPU layers on the main GPU

Running
  --tokens LIST | --tokens-file FILE   the prompt
  --gen N                generate N tokens after the prompt and print speed and ids
  --chunked              read the prompt in chunks (as the server does) instead of token by token
  --chunk N              the same with N-token chunks
  --repeat N             run N times (the first run includes CUDA graph capture)
  --mtp                  load the MTP draft head without drafting
  --spec K               draft up to K tokens a step with the MTP head (1..3)
  --spec-p P --spec-pv V confidence thresholds to draft / verify another draft (0: always)
  --draft-vocab N        drafts score only the first N token ids (151643 recommended)

Checks (exit code 0 = passed)
  --spec-test N          verify passes == single steps bit for bit, drafting == plain greedy (N tokens)
  --vcmp                 one verify pass vs one step, every intermediate value
  --mtp-check FILE       MTP drafts vs the NumPy reference (server/test_data/mtp_ref_ids.txt)
  --moe-test             the dedup MoE kernels (and hot experts) vs the per-token kernels
  --selftest             batched prompt-reading kernels vs decode kernels (prints relative errors)

Debugging and analysis
  --logits-out FILE      logits of every position (float32), for ref_impl/compare.py
  --chunk-upto N         read the first N tokens in chunks, then step through the rest writing logits
  --dump-layers POS FILE residual after every layer at position POS     --dump-final FILE  final residual + logits
  --debug-layer L FILE   intermediates of layer L (1000: all) at the --dump-layers position
  --profile              per-kernel times      --bench-kernels   kernel micro-benchmarks   --bench-moe   MoE timings
  --route-stats FILE     count routed experts per layer (for bench/hot/make_hot.py)
  --spec-sweep "P,V;P,V" try several confidence thresholds in one run    --no-cond   compute every draft row
  --help                 this text
)";

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { fputs(USAGE, stdout); return 0; }
    EngineConfig cfg;
    // model files: --trunk / --engram, or the MODELATOR_MODEL / MODELATOR_NGRAM environment variables
    if (const char* e = getenv("MODELATOR_MODEL")) cfg.trunk_path = e;
    if (const char* e = getenv("MODELATOR_NGRAM")) cfg.engram_path = e;
    std::vector<int> tokens;
    std::string logits_out, layers_out;
    int dump_pos = -1, gen = 0, repeat = 1;
    bool profile = false;
    bool chunked = false;
    int chunk_upto = -1;  // chunked prefill of the first N tokens, then step through the rest writing logits
    bool selftest = false;
    bool bench_moe = false;
    std::string final_out;
    bool bench_k = false;
    int dbg_layer = -1;
    std::string taps_out;
    bool spec = false;
    int spec_test = 0;
    std::string mtp_check;
    bool vcmp = false;
    bool moe_test = false;
    std::string route_stats;
    std::vector<std::pair<float, float>> sweep;  // --spec-sweep "pd,pv;pd,pv;..."
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value (modelator --help lists the options)\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if (a == "--trunk") cfg.trunk_path = next();
        else if (a == "--engram") cfg.engram_path = next();
        else if (a == "--tokens") tokens = parse_ids(next());
        else if (a == "--tokens-file") {
            const char* path = next();
            FILE* f = fopen(path, "rb");
            if (!f) { fprintf(stderr, "cannot open token file %s\n", path); return 1; }
            std::string s; char buf[4096]; size_t n;
            while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
            fclose(f);
            tokens = parse_ids(s.c_str());
        }
        else if (a == "--ctx") cfg.max_ctx = atoi(next());
        else if (a == "--split") cfg.split_layer = atoi(next());
        else if (a == "--no-graphs") cfg.use_graphs = false;
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--dump-layers") { dump_pos = atoi(next()); layers_out = next(); }
        else if (a == "--gen") gen = atoi(next());
        else if (a == "--repeat") repeat = atoi(next());
        else if (a == "--profile") profile = true;
        else if (a == "--chunked") chunked = true;
        else if (a == "--chunk-upto") { chunk_upto = atoi(next()); }
        else if (a == "--chunk") { chunked = true; cfg.prefill_chunk = atoi(next()); }
        else if (a == "--selftest") selftest = true;
        else if (a == "--bench-moe") bench_moe = true;
        else if (a == "--dump-final") final_out = next();
        else if (a == "--bench-kernels") bench_k = true;
        else if (a == "--debug-layer") { dbg_layer = atoi(next()); taps_out = next(); }
        else if (a == "--mtp") cfg.mtp = true;
        else if (a == "--spec") { cfg.mtp = true; spec = true; cfg.spec_k = atoi(next()); }
        else if (a == "--draft-vocab") cfg.draft_vocab = atoi(next());
        else if (a == "--spec-test") { cfg.mtp = true; spec_test = atoi(next()); }
        else if (a == "--mtp-check") { cfg.mtp = true; mtp_check = next(); }
        else if (a == "--vcmp") { cfg.mtp = true; vcmp = true; }
        else if (a == "--spec-p") cfg.spec_p_draft = (float)atof(next());
        else if (a == "--spec-pv") cfg.spec_p_verify = (float)atof(next());
        else if (a == "--no-cond") cfg.spec_cond = false;
        else if (a == "--spec-sweep") {
            for (const char* q = next(); *q;) {
                float pd = 0, pv = 0;
                if (sscanf(q, "%f,%f", &pd, &pv) == 2) sweep.push_back({pd, pv});
                while (*q && *q != ';') ++q;
                if (*q == ';') ++q;
            }
        }
        else if (a == "--dedup") cfg.moe_dedup = 1;
        else if (a == "--dedup2") cfg.moe_dedup = 2;
        else if (a == "--hot") { cfg.moe_dedup = 1; cfg.hot_path = next(); if (!cfg.hot_mb) cfg.hot_mb = 512; }
        else if (a == "--hot-mb") cfg.hot_mb = atoi(next());
        else if (a == "--route-stats") route_stats = next();
        else if (a == "--moe-test") moe_test = true;
        else if (a == "--kv8") cfg.kv8 = true;          // int8 attention cache (q8_0-style), long contexts
        else if (a == "--pool16") cfg.pool16 = true;    // fp16 pooled indexer keys
        else if (a == "--prefill-chunk") cfg.prefill_chunk = atoi(next());  // tokens per prefill chunk (buffers too)
        else if (a == "--gpu0") cfg.dev0 = atoi(next());  // CUDA device of the dense weights and caches
        else if (a == "--gpu1") cfg.dev1 = atoi(next());  // CUDA device of the last layers' routed experts
        else { fprintf(stderr, "unknown option %s (modelator --help lists the options)\n", a.c_str()); return 1; }
    }
    if (cfg.trunk_path.empty() || cfg.engram_path.empty()) {
        fprintf(stderr, "need the model files: --trunk MODEL.gguf --engram NGRAM.gguf (or MODELATOR_MODEL / MODELATOR_NGRAM)\n");
        return 1;
    }
    if (tokens.empty() && mtp_check.empty() && !moe_test) {
        fprintf(stderr, "need a prompt: --tokens LIST or --tokens-file FILE (modelator --help lists the options)\n");
        return 1;
    }
    try {
        Engine eng(cfg);
        eng.set_debug_layer(dbg_layer);
        if (moe_test) return eng.moe_test();
        if (!route_stats.empty()) eng.set_route_stats(true);
        if (!mtp_check.empty()) return run_mtp_check(eng, mtp_check.c_str());
        if (vcmp) return run_vcmp(eng, tokens);
        if (spec_test > 0) return run_spec_test(eng, tokens, spec_test);
        const int n_sweep = sweep.empty() ? 1 : (int)sweep.size();
        for (int rep = 0; rep < repeat * n_sweep; ++rep) {
            if (!sweep.empty()) {
                const auto& sw = sweep[rep % n_sweep];
                eng.set_spec_thresholds(sw.first, sw.second);
                printf("p_draft %.2f p_verify %.2f: ", sw.first, sw.second);
            }
            eng.reset();
            FILE* lf = logits_out.empty() ? nullptr : fopen(logits_out.c_str(), "wb");
            std::vector<float> lg(248320);
            auto t0 = std::chrono::steady_clock::now();
            int nxt = -1;
            if (chunk_upto > 0) {
                std::vector<int> head(tokens.begin(), tokens.begin() + chunk_upto);
                nxt = eng.prefill(head);
                if (lf) { eng.read_logits(lg.data()); fwrite(lg.data(), 4, lg.size(), lf); }
                for (size_t i = chunk_upto; i < tokens.size(); ++i) {
                    nxt = eng.step(tokens[i], lf ? lg.data() : nullptr);
                    if (lf) fwrite(lg.data(), 4, lg.size(), lf);
                }
            } else if (chunked) {
                if (!layers_out.empty()) eng.set_dump_layers(true);
                if (lf) eng.set_all_logits(true);
                if (profile) eng.set_profile(true);
                nxt = eng.prefill(tokens);
                if (profile) { eng.print_profile(); eng.set_profile(false); }
                if (lf) { fwrite(eng.all_logits().data(), 4, eng.all_logits().size(), lf); eng.set_all_logits(false); }
                if (!layers_out.empty()) {
                    FILE* df = fopen(layers_out.c_str(), "wb");
                    fwrite(eng.layer_dump().data(), 4, eng.layer_dump().size(), df);
                    fclose(df);
                    eng.set_dump_layers(false);
                }
            }
            else for (size_t i = 0; i < tokens.size(); ++i) {
                const bool dl = (int)i == dump_pos;
                eng.set_dump_layers(dl);
                nxt = eng.step(tokens[i], lf ? lg.data() : nullptr);
                if (lf) fwrite(lg.data(), 4, lg.size(), lf);
                if (dl) {
                    if (!taps_out.empty()) { eng.write_taps(taps_out.c_str()); }
                    FILE* df = fopen(layers_out.c_str(), "wb");
                    fwrite(eng.layer_dump().data(), 4, eng.layer_dump().size(), df);
                    fclose(df);
                    eng.set_dump_layers(false);
                }
            }
            if (lf) fclose(lf);
            if (selftest) eng.selftest((int)tokens.size());
            if (bench_moe) eng.bench_moe((int)tokens.size());
            if (!final_out.empty()) {
                std::vector<float> r(8192), lgts(248320);
                eng.read_residual(r.data());
                eng.read_logits(lgts.data());
                FILE* ff = fopen(final_out.c_str(), "wb");
                fwrite(r.data(), 4, r.size(), ff); fwrite(lgts.data(), 4, lgts.size(), ff); fclose(ff);
            }
            auto t1 = std::chrono::steady_clock::now();
            const double tp = std::chrono::duration<double>(t1 - t0).count();
            std::vector<int> out;
            if (profile) eng.set_profile(true);
            if (spec && gen) {
                out.push_back(nxt);
                eng.spec_begin(nxt);
                int buf[8];
                while ((int)out.size() < gen) {
                    const int n = eng.spec_step(buf);
                    for (int i = 0; i < n; ++i) out.push_back(buf[i]);
                }
                out.resize(gen);
            } else for (int g = 0; g < gen; ++g) {
                out.push_back(nxt);
                nxt = eng.step(nxt);
            }
            auto t2 = std::chrono::steady_clock::now();
            const double tg = std::chrono::duration<double>(t2 - t1).count();
            if (profile) { eng.print_profile(); eng.set_profile(false); }
            if (bench_k) eng.bench_kernels();
            printf("prompt %zu tok %.3f s (%.1f tok/s)", tokens.size(), tp, tokens.size() / tp);
            if (gen) printf("  gen %d tok %.3f s (%.2f tok/s)", gen, tg, gen / tg);
            if (gen && spec) {
                double st[4];
                eng.spec_stats(st);
                printf("  draft acceptance %.3f  passes %.0f, tokens/pass %.2f, verified/pass %.2f, draft rows/pass %.2f",
                       eng.spec_accept_rate(), st[0], st[0] ? (st[3] + st[0]) / st[0] : 0.0, st[0] ? st[1] / st[0] : 0.0,
                       st[0] ? st[2] / st[0] : 0.0);
            }
            printf("\n");
            if (gen) {
                printf("ids:");
                for (int t : out) printf(" %d", t);
                printf("\n");
            }
            fflush(stdout);
        }
        if (!route_stats.empty()) eng.write_route_stats(route_stats.c_str());
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return 0;
}
