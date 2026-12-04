#include "edgeinfer/model/transformer_model.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/model/decoder_layer.h"
#include "edgeinfer/runtime/model_weights.h"

#include <stdexcept>

namespace edgeinfer {

class TransformerModel::LayerState {
public:
    LayerState(
        cublasHandle_t handle,
        const std::filesystem::path& directory,
        int max_tokens
    )
        : weights_(directory)
    {
        decoder_ = std::make_unique<DecoderLayer>(
            handle,
            weights_.view(),
            max_tokens
        );
    }

    void forward(const float* x, float* output) {
        decoder_->forward(x, output);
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
    : buffer_a_(H * sizeof(float)),
      buffer_b_(H * sizeof(float)),
      max_tokens_(max_tokens)
{
    if (directories.empty()) {
        throw std::invalid_argument(
            "At least one decoder layer is required");
    }

    if (directories.size() > 24) {
        throw std::invalid_argument(
            "This Qwen2.5-0.5B model has 24 layers");
    }

    if (max_tokens < 1 || max_tokens > 128) {
        throw std::invalid_argument(
            "Current GQA supports 1..128 tokens");
    }

    layers_.reserve(directories.size());

    for (const auto& directory : directories) {
        layers_.push_back(
            std::make_unique<LayerState>(
                handle_.get(), directory, max_tokens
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
