// Build against the same llama.cpp checkout as the benchmark. Feed the
// little-endian token IDs from LOOPY_GLIMMER_PPL_DUMP directly to both engines.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    if (length <= 0 || length % (1023 * 4)) return 2;
    std::vector<llama_token> ids(length / 4);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(ids.data()), length)) return 3;
    const int blocks = ids.size() / 1023;
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 999;
    auto* model = llama_model_load_from_file(argv[1], params);
    if (!model) return 4;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 5;
    auto batch = llama_batch_init(511, 0, 1);
    batch.n_tokens = 511;
    double nll = 0;
    int correct = 0, agreed = 0, n = 0;
    for (int b = 0; b < blocks; ++b) {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int t = 0; t < 511; ++t) {
            batch.token[t] = ids[b*512+t];
            batch.pos[t] = t;
            batch.n_seq_id[t] = 1;
            batch.seq_id[t][0] = 0;
            batch.logits[t] = 1;
        }
        if (llama_decode(ctx, batch) != 0) return 6;
        for (int t = 0; t < 511; ++t) {
            const auto* logits = llama_get_logits_ith(ctx, t);
            const int best = std::max_element(logits, logits + vocab) - logits;
            const auto label = ids[b*512+t+1];
            if (label < 0 || label >= vocab) return 7;
            double sum = 0;
            for (int j = 0; j < vocab; ++j) sum += std::exp(double(logits[j]) - logits[best]);
            nll += std::log(sum) + logits[best] - logits[label];
            correct += best == label;
            agreed += best == ids[blocks*512+n];
            ++n;
        }
    }
    std::printf("{\"tokens\":%d,\"ppl\":%.9f,\"top1_accuracy\":%.8f,\"top1_agreement\":%.8f}\n",
                n, std::exp(nll/n), double(correct)/n, double(agreed)/n);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
