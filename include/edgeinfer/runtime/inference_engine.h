
#pragma once

#include "edgeinfer/runtime/model_weights.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

namespace edgeinfer {

struct GenerationTimings {
    double prefill_and_first_token_ms = 0.0;
    double decode_ms = 0.0;
};

struct GenerationResult {
    std::vector<int> tokens;
    GenerationTimings timings;
};

// Qwen2.5-0.5B mixed-precision inference engine.
// Single-sequence, greedy decoding with chunked prompt prefill.
//
// Current limitations:
// - 24 decoder layers
// - Maximum context length: 128
// - Generated tokens are decoded one at a time
// - Token IDs are provided by the caller
class InferenceEngine {
public:
    static constexpr int VOCAB_SIZE = 151936;
    static constexpr int MAX_CONTEXT = 128;

    // Load Safetensors from a model directory or model.safetensors file.
    // max_prefill_tokens: maximum prompt tokens processed per chunk.
    explicit InferenceEngine(
        const std::filesystem::path& model_path,
        ModelWeightPrecision precision =
            ModelWeightPrecision::FP16,
        int max_prefill_tokens = 16
    );

    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    // Starts a new independent sequence.
    //
    // prompt_ids: at least one valid token ID
    // max_new_tokens: positive integer
    //
    // Returns generated token IDs only,
    // excluding the original prompt.
    //
    // Does not stop on EOS.
    std::vector<int> generate(
        const std::vector<int>& prompt_ids,
        int max_new_tokens
    );

    // Calls on_token for each generated token and stops when it returns false.
    void generate_stream(
        const std::vector<int>& prompt_ids,
        int max_new_tokens,
        const std::function<bool(int)>& on_token
    );

    // Prefill timing includes producing the first token.
    // Decode timing covers the remaining generated tokens.
    GenerationResult generate_with_timing(
        const std::vector<int>& prompt_ids,
        int max_new_tokens
    );

    // Explicitly clear all decoder KV caches.
    void reset();

    int cache_length() const;

    ModelWeightPrecision precision() const;

private:
    // PImpl: CUDA/cuBLAS details stay private.
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace edgeinfer
