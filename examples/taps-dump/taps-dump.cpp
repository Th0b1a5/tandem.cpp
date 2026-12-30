// [auspex] dump per-layer input hidden states (eagle3 "taps") for a token sequence.
//
// usage: llama-taps-dump -m model.gguf (-p "text" | --tokens ids.bin) -o taps.bin --layers 0,8,16 [--ngl 0] [--ubatch 256]
//
// output format (little endian):
//   int32 magic = 0x54415053 ("SAPT")
//   int32 n_layers_sel, int32 n_embd, int32 n_tokens
//   int32 layer_ids[n_layers_sel]
//   int32 tokens[n_tokens]
//   float32 data[n_layers_sel][n_tokens][n_embd]

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <fstream>

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens,
                             llama_pos pos_0, bool all_logits) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        if (all_logits) {
            llama_batch_ext_set_output_logits(batch, i, true);
        }
    }
    if (!all_logits) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

int main(int argc, char ** argv) {
    std::string model_path, out_path, tok_path, prompt, logits_path;
    std::vector<int> layers;
    int ngl    = 0;
    int ubatch = 256;
    int n_top  = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc)            model_path = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc)       out_path   = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc)       prompt     = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tok_path   = argv[++i];
        else if (!strcmp(argv[i], "--ngl") && i + 1 < argc)    ngl        = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ubatch") && i + 1 < argc) ubatch     = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top") && i + 1 < argc)    n_top      = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) logits_path = argv[++i];
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) {
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                layers.push_back(atoi(s.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            return 1;
        }
    }
    if (model_path.empty() || out_path.empty() || layers.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf (-p text | --tokens ids.bin) -o taps.bin --layers 0,8,16 [--ngl N] [--ubatch N]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens;
    if (!tok_path.empty()) {
        std::ifstream f(tok_path, std::ios::binary);
        if (!f) { fprintf(stderr, "cannot open %s\n", tok_path.c_str()); return 1; }
        int32_t t;
        while (f.read((char *) &t, sizeof(t))) tokens.push_back(t);
    } else {
        const int n = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
        tokens.resize(n);
        if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), n, true, true) < 0) {
            fprintf(stderr, "tokenize failed\n"); return 1;
        }
    }
    if (tokens.empty()) { fprintf(stderr, "no tokens\n"); return 1; }

    const int32_t n_tokens = (int32_t) tokens.size();
    const int32_t n_embd   = llama_model_n_embd(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = n_tokens + 8;
    cparams.n_batch   = ubatch;
    cparams.n_ubatch  = ubatch;
    cparams.n_seq_max = 1;
    cparams.no_perf   = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create ctx\n"); return 1; }

    for (int lid : layers) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    std::vector<float> acc((size_t) layers.size() * n_tokens * n_embd, 0.0f);
    std::vector<int32_t> top_ids;
    std::vector<float>   top_vals;

    for (int32_t off = 0; off < n_tokens; ) {
        const int32_t n = std::min<int32_t>(ubatch, n_tokens - off);
        batch_set_tokens(batch, tokens.data() + off, n, off, n_top > 0);
        const auto t0 = ggml_time_ms();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            fprintf(stderr, "decode failed at %d\n", off);
            return 1;
        }
        fprintf(stderr, "chunk %d..%d in %lld ms\n", off, off + n - 1, (long long) (ggml_time_ms() - t0));
        if (n_top > 0 && !logits_path.empty()) {
            const int n_vocab = llama_vocab_n_tokens(vocab);
            for (int32_t i = 0; i < n; ++i) {
                const float * lg = llama_get_logits_ith(ctx, i);
                if (!lg) { fprintf(stderr, "no logits for row %d\n", i); return 1; }
                std::vector<int32_t> idx(n_vocab);
                for (int32_t v = 0; v < n_vocab; ++v) idx[v] = v;
                std::partial_sort(idx.begin(), idx.begin() + n_top, idx.end(),
                        [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
                for (int32_t k = 0; k < n_top; ++k) top_ids.push_back(idx[k]);
                for (int32_t k = 0; k < n_top; ++k) top_vals.push_back(lg[idx[k]]);
            }
        }
        for (size_t li = 0; li < layers.size(); ++li) {
            float * src = llama_get_embeddings_layer_inp(ctx, (uint32_t) layers[li]);
            if (!src) { fprintf(stderr, "layer %d input not available\n", layers[li]); return 1; }
            memcpy(acc.data() + ((size_t) li * n_tokens + off) * n_embd, src, (size_t) n * n_embd * sizeof(float));
        }
        off += n;
    }

    std::ofstream o(out_path, std::ios::binary);
    const int32_t magic = 0x54415053;
    const int32_t nsel  = (int32_t) layers.size();
    o.write((const char *) &magic, 4);
    o.write((const char *) &nsel, 4);
    o.write((const char *) &n_embd, 4);
    o.write((const char *) &n_tokens, 4);
    for (int lid : layers) { int32_t v = lid; o.write((const char *) &v, 4); }
    for (int32_t i = 0; i < n_tokens; ++i) { int32_t v = (int32_t) tokens[i]; o.write((const char *) &v, 4); }
    o.write((const char *) acc.data(), (std::streamsize) (acc.size() * sizeof(float)));
    o.close();

    fprintf(stderr, "wrote %s: %d layers x %d tokens x %d embd (%.1f MB)\n",
            out_path.c_str(), nsel, n_tokens, n_embd,
            (double) acc.size() * sizeof(float) / 1e6);

    if (n_top > 0 && !logits_path.empty()) {
        std::ofstream lo(logits_path, std::ios::binary);
        const int32_t lm = 0x544f5054; // "TPOT"
        lo.write((const char *) &lm, 4);
        lo.write((const char *) &n_top, 4);
        lo.write((const char *) &n_tokens, 4);
        lo.write((const char *) top_ids.data(), (std::streamsize) (top_ids.size() * 4));
        lo.write((const char *) top_vals.data(), (std::streamsize) (top_vals.size() * 4));
        lo.close();
        fprintf(stderr, "wrote %s: %d tokens x top-%d\n", logits_path.c_str(), n_tokens, n_top);
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
