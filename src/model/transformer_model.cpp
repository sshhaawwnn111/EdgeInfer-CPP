#include "edgeinfer/model/transformer_model.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/model/decoder_layer.h"
#include "edgeinfer/runtime/model_weights.h"

#include <algorithm>
#include <stdexcept>

namespace edgeinfer {

namespace {

int validate_model_limits(int max_tokens, int max_prefill_tokens) {
    if (max_tokens < 1 || max_tokens > 128) {
        throw std::invalid_argument(
            "Current GQA supports 1..128 tokens");
    }

    if (max_prefill_tokens < 1 ||
        max_prefill_tokens > max_tokens) {
        throw std::invalid_argument(
            "Prefill chunk size must be within the context limit");
    }

    return max_prefill_tokens;
}

std::size_t activation_buffer_bytes(int tokens, int features) {
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(features) * sizeof(float);
}

} // namespace

class TransformerModel::LayerState {
public:
    LayerState(
        cublasHandle_t handle,
        const std::filesystem::path& directory,
        int max_tokens,
        int max_prefill_tokens
    )
        : weights_(directory)
    {
        decoder_ = std::make_unique<DecoderLayer>(
            handle,
            weights_.view(),
            max_tokens,
            max_prefill_tokens
        );
    }

    void forward(const float* x, float* output) {
        decoder_->forward(x, output);
    }

    void prefill(
        const float* x,
        float* output,
        int tokens
    ) {
        decoder_->prefill(x, output, tokens);
    }

    void reset() {
        decoder_->reset();
    }

    int cache_length() const {
        return decoder_->cache_length();
    }

private:
    // Declared first: destroyed after decoder_.
    ModelWeights weights_;
    std::unique_ptr<DecoderLayer> decoder_;
};

TransformerModel::TransformerModel(
    const std::vector<std::filesystem::path>& directories,
    int max_tokens
)
    : TransformerModel(
          directories, max_tokens,
          std::min(max_tokens, 16))
{}

TransformerModel::TransformerModel(
    const std::vector<std::filesystem::path>& directories,
    int max_tokens,
    int max_prefill_tokens
)
    : max_tokens_(max_tokens),
      max_prefill_tokens_(
          validate_model_limits(max_tokens, max_prefill_tokens)),
      buffer_a_(activation_buffer_bytes(max_prefill_tokens_, H)),
      buffer_b_(activation_buffer_bytes(max_prefill_tokens_, H))
{
    if (directories.empty()) {
        throw std::invalid_argument(
            "At least one decoder layer is required");
    }

    if (directories.size() > 24) {
        throw std::invalid_argument(
            "This Qwen2.5-0.5B model has 24 layers");
    }

    layers_.reserve(directories.size());

    for (const auto& directory : directories) {
        layers_.push_back(
            std::make_unique<LayerState>(
                handle_.get(), directory,
                max_tokens, max_prefill_tokens
            )
        );
    }
}

TransformerModel::~TransformerModel() = default;

void TransformerModel::forward(
    const float* input,
    float* output
) {
    if (!input || !output || input == output) {
        throw std::invalid_argument(
            "Invalid or aliased input/output pointers");
    }

    if (cache_length() >= max_context()) {
        throw std::out_of_range("Model KV cache full");
    }

    const int expected = cache_length();

    for (const auto& layer : layers_) {
        if (layer->cache_length() != expected) {
            throw std::runtime_error(
                "Decoder KV cache lengths disagree");
        }
    }

    const float* current = input;

    for (std::size_t i = 0; i < layers_.size(); ++i) {
        float* next = (i % 2 == 0)
            ? buffer_a_.as<float>()
            : buffer_b_.as<float>();

        layers_[i]->forward(current, next);
        current = next;
    }

    CUDA_CHECK(cudaMemcpy(
        output,
        current,
        H * sizeof(float),
        cudaMemcpyDeviceToDevice
    ));
}

void TransformerModel::prefill(
    const float* input,
    float* output,
    int tokens
) {
    if (!input || !output || input == output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid or aliased prefill tensors");
    }

    const int initial_cache_length = cache_length();
    if (tokens > max_context() - initial_cache_length) {
        throw std::out_of_range(
            "Prompt exceeds remaining context");
    }

    if (!cache_lengths_equal(initial_cache_length)) {
        throw std::runtime_error(
            "Decoder KV cache lengths disagree");
    }

    for (int offset = 0; offset < tokens;) {
        const int chunk_tokens = std::min(
            max_prefill_tokens_, tokens - offset);
        const std::size_t chunk_offset =
            static_cast<std::size_t>(offset) * H;
        const float* current = input + chunk_offset;

        for (std::size_t i = 0; i < layers_.size(); ++i) {
            float* next;
            if (i + 1 == layers_.size()) {
                next = output + chunk_offset;
            } else {
                next = (i % 2 == 0)
                    ? buffer_a_.as<float>()
                    : buffer_b_.as<float>();
            }

            layers_[i]->prefill(
                current, next, chunk_tokens);
            current = next;
        }

        offset += chunk_tokens;
    }

    if (!cache_lengths_equal(initial_cache_length + tokens)) {
        throw std::runtime_error(
            "Decoder KV cache lengths disagree after prefill");
    }
}

void TransformerModel::reset() {
    for (auto& layer : layers_) {
        layer->reset();
    }
}

std::size_t TransformerModel::num_layers() const {
    return layers_.size();
}

int TransformerModel::cache_length() const {
    return layers_.front()->cache_length();
}

int TransformerModel::max_context() const {
    return max_tokens_;
}

bool TransformerModel::cache_lengths_equal(int length) const {
    for (const auto& layer : layers_) {
        if (layer->cache_length() != length)
            return false;
    }
    return true;
}

} // namespace edgeinfer
