#include "edgeinfer/model/transformer_model.h"

#include "edgeinfer/core/cuda_check.h"
#include "edgeinfer/model/decoder_layer.h"
#include "edgeinfer/runtime/model_weights.h"
#include "edgeinfer/model/typed_ops.h"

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

} // namespace

class TransformerModel::LayerState {
public:
    LayerState(
        cublasHandle_t handle,
        const std::filesystem::path& directory,
        std::size_t layer_index,
        int max_tokens,
        int max_prefill_tokens,
        ModelWeightPrecision precision
    )
        : weights_(directory, precision, layer_index)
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

    template <typename T>
    void forward(
        const T* x,
        T* output,
        int tokens,
        bool decode,
        const int* device_position = nullptr,
        const int* device_cache_length = nullptr,
        cudaStream_t stream = nullptr
    ) {
        static_assert(
            std::is_same_v<T, float> || std::is_same_v<T, __half>);
        decoder_->forward(
            x, output, tokens, decode,
            device_position, device_cache_length, stream);
    }

    void commit_decode() {
        decoder_->commit_decode();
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
      buffer_a_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, H,
          precision_ == ModelWeightPrecision::FP16
              ? sizeof(__half) : sizeof(float))),
      buffer_b_(model_detail::activation_buffer_bytes(
          max_prefill_tokens_, H,
          precision_ == ModelWeightPrecision::FP16
              ? sizeof(__half) : sizeof(float))),
      graph_input_(model_detail::activation_buffer_bytes(
          1, H,
          precision_ == ModelWeightPrecision::FP16
              ? sizeof(__half) : sizeof(float))),
      graph_output_(model_detail::activation_buffer_bytes(
          1, H,
          precision_ == ModelWeightPrecision::FP16
              ? sizeof(__half) : sizeof(float))),
      decode_state_(2 * sizeof(int))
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

    for (std::size_t i = 0; i < directories.size(); ++i) {
        layers_.push_back(
            std::make_unique<LayerState>(
                handle_.get(), directories[i], i,
                max_tokens, max_prefill_tokens, precision_
            )
        );
    }

    CUDA_CHECK(cudaHostAlloc(
        reinterpret_cast<void**>(&decode_state_host_),
        2 * sizeof(int), cudaHostAllocPortable));
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &decode_stream_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(
        &decode_complete_, cudaEventDisableTiming));
}

TransformerModel::~TransformerModel() {
    if (decode_stream_) {
        cudaStreamSynchronize(decode_stream_);
    }
    if (decode_graph_exec_) {
        cudaGraphExecDestroy(decode_graph_exec_);
    }
    if (decode_graph_) {
        cudaGraphDestroy(decode_graph_);
    }
    if (decode_state_host_) {
        cudaFreeHost(decode_state_host_);
    }
    if (decode_complete_) {
        cudaEventDestroy(decode_complete_);
    }
    if (decode_stream_) {
        cudaStreamDestroy(decode_stream_);
    }
}

template <typename T>
void TransformerModel::forward(
    const T* input,
    T* output,
    int tokens,
    bool decode
) {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, __half>);
    run(input, output, tokens, decode);
}

template <typename T>
void TransformerModel::forward_decode_graph(
    const T* input,
    T* output
) {
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, __half>);

    constexpr ModelWeightPrecision expected_precision =
        std::is_same_v<T, float>
            ? ModelWeightPrecision::FP32
            : ModelWeightPrecision::FP16;
    if (precision_ != expected_precision) {
        throw std::invalid_argument(
            "Graph decode input precision does not match model");
    }
    if (!input || !output || input == output) {
        throw std::invalid_argument(
            "Invalid or aliased graph decode tensors");
    }

    const int position = cache_length();
    if (!cache_lengths_equal(position)) {
        throw std::runtime_error(
            "Decoder KV cache lengths disagree");
    }
    if (position >= max_context()) {
        throw std::out_of_range("Model KV cache full");
    }

    if (!decode_graph_exec_) {
        capture_decode_graph<T>();
    }

    decode_state_host_[0] = position;
    decode_state_host_[1] = position + 1;
    CUDA_CHECK(cudaMemcpyAsync(
        decode_state_.data(), decode_state_host_,
        2 * sizeof(int), cudaMemcpyHostToDevice, decode_stream_));
    CUDA_CHECK(cudaMemcpyAsync(
        graph_input_.data(), input, H * sizeof(T),
        cudaMemcpyDeviceToDevice, decode_stream_));
    CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, decode_stream_));

    for (auto& layer : layers_) {
        layer->commit_decode();
    }

    CUDA_CHECK(cudaMemcpyAsync(
        output, graph_output_.data(), H * sizeof(T),
        cudaMemcpyDeviceToDevice, decode_stream_));
    CUDA_CHECK(cudaEventRecord(decode_complete_, decode_stream_));
    CUDA_CHECK(cudaStreamWaitEvent(
        nullptr, decode_complete_, 0));
}

template <typename T>
void TransformerModel::capture_decode_graph() {
    CUDA_CHECK(cudaStreamSynchronize(nullptr));

    const int position = cache_length();
    decode_state_host_[0] = position;
    decode_state_host_[1] = position + 1;
    CUDA_CHECK(cudaMemcpy(
        decode_state_.data(), decode_state_host_,
        2 * sizeof(int), cudaMemcpyHostToDevice));

    handle_.set_stream(decode_stream_);
    bool capture_active = false;
    try {
        CUDA_CHECK(cudaStreamBeginCapture(
            decode_stream_, cudaStreamCaptureModeThreadLocal));
        capture_active = true;

        const T* current = graph_input_.as<T>();
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            T* next = (i + 1 == layers_.size())
                ? graph_output_.as<T>()
                : ((i % 2 == 0)
                    ? buffer_a_.as<T>()
                    : buffer_b_.as<T>());
            layers_[i]->forward(
                current, next,
                1, true,
                decode_state_.as<int>(),
                decode_state_.as<int>() + 1,
                decode_stream_);
            current = next;
        }

        CUDA_CHECK(cudaStreamEndCapture(
            decode_stream_, &decode_graph_));
        capture_active = false;
        CUDA_CHECK(cudaGraphInstantiate(
            &decode_graph_exec_, decode_graph_,
            nullptr, nullptr, 0));
        handle_.set_stream(nullptr);
    } catch (...) {
        if (capture_active) {
            cudaGraph_t failed_graph = nullptr;
            cudaStreamEndCapture(decode_stream_, &failed_graph);
            if (failed_graph) {
                cudaGraphDestroy(failed_graph);
            }
        }
        if (decode_graph_) {
            cudaGraphDestroy(decode_graph_);
            decode_graph_ = nullptr;
        }
        handle_.set_stream(nullptr);
        throw;
    }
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

        decode_state_host_[0] = initial_cache_length;
        decode_state_host_[1] = initial_cache_length + 1;
        CUDA_CHECK(cudaMemcpyAsync(
            decode_state_.data(), decode_state_host_,
            2 * sizeof(int), cudaMemcpyHostToDevice, nullptr));

        const T* current = input;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            T* next = (i % 2 == 0)
                ? buffer_a_.as<T>()
                : buffer_b_.as<T>();
            layers_[i]->forward(
                current, next, 1, true,
                decode_state_.as<int>(),
                decode_state_.as<int>() + 1);
            layers_[i]->commit_decode();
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
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    CUDA_CHECK(cudaStreamSynchronize(decode_stream_));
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

template void TransformerModel::forward_decode_graph<float>(
    const float* input,
    float* output);

template void TransformerModel::forward_decode_graph<__half>(
    const __half* input,
    __half* output);

template void TransformerModel::forward<float>(
    const float* input,
    float* output,
    int tokens,
    bool decode);

template void TransformerModel::forward<__half>(
    const __half* input,
    __half* output,
    int tokens,
    bool decode);

} // namespace edgeinfer
