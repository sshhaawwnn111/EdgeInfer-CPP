#include "edgeinfer/model/transformer_model.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/model/decoder_layer.h"
#include "edgeinfer/runtime/model_weights.h"

#include <algorithm>
#include <stdexcept>
#include <type_traits>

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

std::size_t activation_buffer_bytes(
    int tokens,
    int features,
    std::size_t element_size = sizeof(float)
) {
    return static_cast<std::size_t>(tokens) *
           static_cast<std::size_t>(features) * element_size;
}

} // namespace

class TransformerModel::LayerState {
public:
    LayerState(
        cublasHandle_t handle,
        const std::filesystem::path& directory,
        int max_tokens,
        int max_prefill_tokens,
        ModelWeightPrecision precision
    )
        : weights_(directory, precision)
    {
        if (precision == ModelWeightPrecision::FP32) {
            decoder_ = std::make_unique<DecoderLayer>(
                handle,
                weights_.view(),
                max_tokens,
                max_prefill_tokens);
        } else {
            decoder_ = std::make_unique<DecoderLayer>(
                handle,
                weights_.view_fp16(),
                max_tokens,
                max_prefill_tokens);
        }
    }

    void forward(
        const float* x,
        float* output,
        int tokens,
        bool decode
    ) {
        decoder_->forward(x, output, tokens, decode);
    }

    void forward(
        const __half* x,
        __half* output,
        int tokens,
        bool decode
    ) {
        decoder_->forward(x, output, tokens, decode);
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
          std::min(max_tokens, 16),
          ModelWeightPrecision::FP32)
{}

TransformerModel::TransformerModel(
    const std::vector<std::filesystem::path>& directories,
    int max_tokens,
    int max_prefill_tokens
)
    : TransformerModel(
          directories, max_tokens, max_prefill_tokens,
          ModelWeightPrecision::FP32)
{}

TransformerModel::TransformerModel(
    const std::vector<std::filesystem::path>& directories,
    int max_tokens,
    int max_prefill_tokens,
    ModelWeightPrecision precision
)
    : max_tokens_(max_tokens),
      max_prefill_tokens_(
          validate_model_limits(max_tokens, max_prefill_tokens)),
      precision_(precision),
      buffer_a_(activation_buffer_bytes(
          max_prefill_tokens_, H,
          precision_ == ModelWeightPrecision::FP16
              ? sizeof(__half) : sizeof(float))),
      buffer_b_(activation_buffer_bytes(
          max_prefill_tokens_, H,
          precision_ == ModelWeightPrecision::FP16
              ? sizeof(__half) : sizeof(float)))
{
    if (precision_ != ModelWeightPrecision::FP32 &&
        precision_ != ModelWeightPrecision::FP16) {
        throw std::invalid_argument(
            "Invalid TransformerModel precision");
    }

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
                max_tokens, max_prefill_tokens, precision_
            )
        );
    }
}

TransformerModel::~TransformerModel() = default;

void TransformerModel::forward(
    const float* input,
    float* output,
    int tokens,
    bool decode
) {
    run(input, output, tokens, decode);
}

void TransformerModel::forward(
    const __half* input,
    __half* output,
    int tokens,
    bool decode
) {
    run(input, output, tokens, decode);
}

template <typename T>
void TransformerModel::run(
    const T* input,
    T* output,
    int tokens,
    bool decode
) {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, __half>);

    if constexpr (std::is_same_v<T, float>) {
        if (precision_ != ModelWeightPrecision::FP32) {
            throw std::invalid_argument(
                "FP32 input used with FP16 TransformerModel");
        }
    } else {
        if (precision_ != ModelWeightPrecision::FP16) {
            throw std::invalid_argument(
                "FP16 input used with FP32 TransformerModel");
        }
    }

    if (!input || !output || input == output || tokens <= 0) {
        throw std::invalid_argument(
            "Invalid or aliased TransformerModel tensors");
    }
    if (decode && tokens != 1) {
        throw std::invalid_argument(
            "TransformerModel decode requires exactly one token");
    }

    const int initial_cache_length = cache_length();
    if (!cache_lengths_equal(initial_cache_length)) {
        throw std::runtime_error(
            "Decoder KV cache lengths disagree");
    }

    if (decode) {
        if (initial_cache_length >= max_context()) {
            throw std::out_of_range("Model KV cache full");
        }

        const T* current = input;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            T* next = (i % 2 == 0)
                ? buffer_a_.as<T>()
                : buffer_b_.as<T>();
            layers_[i]->forward(current, next, 1, true);
            current = next;
        }

        CUDA_CHECK(cudaMemcpy(
            output, current, H * sizeof(T),
            cudaMemcpyDeviceToDevice));
    } else {
        if (tokens > max_context() - initial_cache_length) {
            throw std::out_of_range(
                "Prompt exceeds remaining context");
        }

        for (int offset = 0; offset < tokens;) {
            const int chunk_tokens = std::min(
                max_prefill_tokens_, tokens - offset);
            const std::size_t chunk_offset =
                static_cast<std::size_t>(offset) * H;
            const T* current = input + chunk_offset;

            for (std::size_t i = 0; i < layers_.size(); ++i) {
                T* next;
                if (i + 1 == layers_.size()) {
                    next = output + chunk_offset;
                } else {
                    next = (i % 2 == 0)
                        ? buffer_a_.as<T>()
                        : buffer_b_.as<T>();
                }

                layers_[i]->forward(
                    current, next, chunk_tokens, false);
                current = next;
            }

            offset += chunk_tokens;
        }
    }

    if (!cache_lengths_equal(initial_cache_length + tokens)) {
        throw std::runtime_error(
            "Decoder KV cache lengths disagree after forward");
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

ModelWeightPrecision TransformerModel::precision() const {
    return precision_;
}

bool TransformerModel::cache_lengths_equal(int length) const {
    for (const auto& layer : layers_) {
        if (layer->cache_length() != length)
            return false;
    }
    return true;
}

} // namespace edgeinfer
