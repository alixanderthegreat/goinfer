// mtp_oracle: llama.cpp's Qwen4 MTP head (qwen4exp graph_mtp) on given token ids, as JSON; pin_mtp_golden.py runs it.
// Read at llama.cpp 7d7f02875 (common/speculative.cpp's draft-mtp driver).
//
// Usage: mtp-oracle MODEL.gguf ID...
// Build, against a CPU build of the checkout (cmake -B build -DGGML_CUDA=OFF && cmake --build build), with L=$LLAMACPP_DIR:
//   g++ -O2 -std=c++17 scripts/qwen4/mtp_oracle.cpp -I$L/include -I$L/common -I$L/src -I$L/ggml/include \
//       -L$L/build/bin -Wl,-rpath,$L/build/bin -lllama-common -lllama -lggml -lggml-base -o mtp-oracle
//
// It decodes the ids on the target context (every position's logits and hc-wide residual, h_nextn), then runs the head's catch-up
// decode on an MTP context as common/speculative.cpp's draft-mtp driver does: entry k is token ids[k] at position k paired with the
// target's h at position k-1 (zeros for k = 0). Its logits at k draft the token at k+1; its h_nextn at k is what a deeper draft step
// reads in place of the target's.
//
// Output: {"n_vocab", "n_embd_out", "target_logits": [k][v], "target_h": [k][j], "mtp_logits": [k][v], "mtp_h": [k][j]}.
#include "common.h"
#include "llama.h"
#include "llama-ext.h" // src/

#include <cstdio>
#include <cstdlib>
#include <vector>

static void print_rows(const char * name, const std::vector<std::vector<float>> & rows, bool last) {
    printf("\"%s\":[", name);
    for (size_t k = 0; k < rows.size(); ++k) {
        printf("%s[", k ? "," : "");
        for (size_t j = 0; j < rows[k].size(); ++j) {
            printf("%s%.9g", j ? "," : "", rows[k][j]);
        }
        printf("]");
    }
    printf("]%s", last ? "" : ",");
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf ID...\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> ids;
    for (int i = 2; i < argc; ++i) {
        ids.push_back((llama_token) atoi(argv[i]));
    }
    const int n = (int) ids.size();

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mtp = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 2;
    }
    if (llama_model_n_layer_nextn(model) != 1) {
        fprintf(stderr, "the model has %d MTP layers, want 1\n", llama_model_n_layer_nextn(model));
        return 2;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    llama_context * tgt = llama_init_from_model(model, cp);
    llama_context_params cpd = cp;
    cpd.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cpd.n_rs_seq = 0;
    llama_context * dft = llama_init_from_model(model, cpd);
    if (!tgt || !dft) {
        fprintf(stderr, "context failed\n");
        return 2;
    }
    llama_set_embeddings_nextn(tgt, true, false);
    llama_set_embeddings_nextn(dft, true, false);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_out = llama_model_n_embd_out(model);

    std::vector<std::vector<float>> tl(n), th(n), ml(n), mh(n);
    {
        common_batch b(tgt);
        for (int k = 0; k < n; ++k) {
            b.add(ids[k], k, 0, true);
        }
        if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            fprintf(stderr, "target decode failed\n");
            return 1;
        }
        for (int k = 0; k < n; ++k) {
            const float * l = llama_get_logits_ith(tgt, k);
            const float * h = llama_get_embeddings_nextn_ith(tgt, k);
            tl[k].assign(l, l + n_vocab);
            th[k].assign(h, h + n_out);
        }
    }
    {
        std::vector<float> zero(n_out, 0.0f);
        common_batch b(dft);
        for (int k = 0; k < n; ++k) {
            const int idx = b.add(ids[k], k, 0, true);
            b.set_embd_state(idx, { k == 0 ? zero.data() : th[k - 1].data(), 1, (size_t) n_out });
        }
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            fprintf(stderr, "MTP decode failed\n");
            return 1;
        }
        for (int k = 0; k < n; ++k) {
            const float * l = llama_get_logits_ith(dft, k);
            const float * h = llama_get_embeddings_nextn_ith(dft, k);
            ml[k].assign(l, l + n_vocab);
            mh[k].assign(h, h + n_out);
        }
    }
    printf("{\"n_vocab\":%d,\"n_embd_out\":%d,", n_vocab, n_out);
    print_rows("target_logits", tl, false);
    print_rows("target_h", th, false);
    print_rows("mtp_logits", ml, false);
    print_rows("mtp_h", mh, true);
    printf("}\n");

    llama_free(dft);
    llama_free(tgt);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
