
#include "edgeinfer/runtime/inference_engine.h"

#include "edgeinfer/io/safetensors_loader.h"
#include "edgeinfer/model/transformer_model.h"
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace edgeinfer {

namespace fs = std::filesystem;

namespace {

constexpr int H = 896;
constexpr int V = InferenceEngine::VOCAB_SIZE;
constexpr int NUM_LAYERS = 24;
constexpr int CONTEXT = InferenceEngine::MAX_CONTEXT;

std::vector<fs::path> find_layers(
    const fs::path& model_path
) {
    const fs::path safetensors_file =
        fs::is_regular_file(model_path)
            ? model_path
            : model_path / "model.safetensors";
    if (!fs::is_regular_file(safetensors_file)) {
        throw std::runtime_error(
            "Missing model.safetensors: " + safetensors_file.string());
    }
    return std::vector<fs::path>(NUM_LAYERS, safetensors_file);
}

std::size_t element_size(ModelWeightPrecision precision) {
    return precision == ModelWeightPrecision::FP16
        ? sizeof(__half) : sizeof(float);
}

CudaBuffer load_head_tensor(
    const fs::path& source,
    const std::string& safetensors_name,
    const std::vector<std::size_t>& shape,
    ModelWeightPrecision precision
) {
    const fs::path safetensors_path =
        fs::is_regular_file(source) ? source : source / "model.safetensors";
    const io::TensorDType dtype =
        precision == ModelWeightPrecision::FP16
            ? io::TensorDType::FP16
            : io::TensorDType::FP32;
    if (!fs::is_regular_file(safetensors_path)) {
        throw std::runtime_error(
            "Missing model.safetensors: " + safetensors_path.string());
    }
    io::SafetensorsLoader loader(safetensors_path);
    const auto host = loader.read_tensor(safetensors_name, shape, dtype);

    CudaBuffer device(host.size());
    device.copy_from_host(host.data(), host.size());
    return device;
}

} // namespace

class InferenceEngine::Impl {
public:
    Impl(
        const fs::path& model_path,
        int max_prefill_tokens,
        ModelWeightPrecision precision
    )
        : precision_(precision),
          model_(
              find_layers(model_path),
              CONTEXT,
              max_prefill_tokens,
              precision),
          final_norm_(
              load_head_tensor(
                  model_path, "model.norm.weight",
                  {static_cast<std::size_t>(H)}, precision_)),
          embedding_gpu_(
              load_head_tensor(
                  model_path, "model.embed_tokens.weight",
                  {static_cast<std::size_t>(V), static_cast<std::size_t>(H)},
                  precision_)),
          prompt_embeddings_(
              static_cast<std::size_t>(CONTEXT) * H *
              element_size(precision_)),
          prompt_hidden_(
              static_cast<std::size_t>(CONTEXT) * H *
              element_size(precision_)),
          decoder_output_(H * element_size(precision_)),
          normalized_(H * element_size(precision_)),
          logits_gpu_(
              static_cast<std::size_t>(V) *
              element_size(precision_)),
          logits_host_(V),
          logits_fp16_host_(
              precision_ == ModelWeightPrecision::FP16
                  ? V : 0)
    {
        if (precision_ != ModelWeightPrecision::FP32 &&
            precision_ != ModelWeightPrecision::FP16) {
            throw std::invalid_argument(
                "Invalid inference precision");
        }

        // Match the default stream currently used
        // by TransformerModel and its CUDA kernels.
        head_handle_.set_stream(nullptr);
    }

    template <typename T>
    int compute_logits(const T* hidden) {
        static_assert(
            std::is_same_v<T, float> ||
            std::is_same_v<T, __half>);

        if (!hidden) {
            throw std::invalid_argument(
                "Null hidden state");
        }

        if constexpr (std::is_same_v<T, __half>) {
            rmsnorm_fp16(
                hidden,
                final_norm_.as<__half>(),
                normalized_.as<__half>(),
                1, H, 1e-6f);

            linear_fp16(
                head_handle_.get(),
                normalized_.as<__half>(),
                embedding_gpu_.as<__half>(),
                logits_gpu_.as<__half>(),
                1, H, V);
        } else {
            rmsnorm_fp32(
                hidden,
                final_norm_.as<float>(),
                normalized_.as<float>(),
                1, H, 1e-6f);

            linear_fp32(
                head_handle_.get(),
                normalized_.as<float>(),
                embedding_gpu_.as<float>(),
                logits_gpu_.as<float>(),
                1, H, V);
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        if constexpr (std::is_same_v<T, __half>) {
            logits_gpu_.copy_to_host(
                logits_fp16_host_.data(),
                static_cast<std::size_t>(V) * sizeof(__half));

            for (std::size_t i = 0;
                 i < logits_fp16_host_.size(); ++i) {
                const float value =
                    __half2float(logits_fp16_host_[i]);
                if (!std::isfinite(value)) {
                    throw std::runtime_error(
                        "Non-finite FP16 logits");
                }
                logits_host_[i] = value;
            }
        } else {
            logits_gpu_.copy_to_host(
                logits_host_.data(),
                static_cast<std::size_t>(V) * sizeof(float));

            for (float value : logits_host_) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error(
                        "Non-finite logits");
                }
            }
        }

        return static_cast<int>(
            std::max_element(
                logits_host_.begin(),
                logits_host_.end()
            ) - logits_host_.begin());
    }

    template <typename T>
    int consume(int token_id) {
        if (token_id < 0 || token_id >= V) {
            throw std::out_of_range("Invalid token ID");
        }

        if (model_.cache_length() >= CONTEXT) {
            throw std::out_of_range(
                "Maximum context length reached");
        }

        const T* embedding =
            embedding_gpu_.as<T>() +
            static_cast<std::size_t>(token_id) * H;
        model_.forward_decode_graph(
            embedding, decoder_output_.as<T>());
        return compute_logits(decoder_output_.as<T>());
    }

    std::vector<int> generate(
        const std::vector<int>& prompt,
        int max_new_tokens,
        GenerationTimings* timings = nullptr
    ) {
        if (prompt.empty()) {
            throw std::invalid_argument(
                "Prompt cannot be empty");
        }

        if (max_new_tokens <= 0) {
            throw std::invalid_argument(
                "max_new_tokens must be positive");
        }

        // In order to generate N tokens, the model
        // consumes prompt_size + N - 1 tokens.
        //
        // Use a stricter upper bound so prompt + output
        // also fits in the configured context.
        if (prompt.size() > CONTEXT ||
            static_cast<std::size_t>(max_new_tokens) >
                CONTEXT - prompt.size()) {
            throw std::invalid_argument(
                "Prompt + generation exceeds context");
        }

        for (int id : prompt) {
            if (id < 0 || id >= V) {
                throw std::out_of_range(
                    "Prompt contains invalid token ID");
            }
        }

        // Every generate() call starts a fresh sequence.
        model_.reset();

        try {
            if (precision_ == ModelWeightPrecision::FP16) {
                return generate_typed<__half>(
                    prompt, max_new_tokens, timings);
            }
            return generate_typed<float>(
                prompt, max_new_tokens, timings);
        } catch (...) {
            // The model may have partially advanced
            // its layer caches if a CUDA call failed.
            // Restore the single-sequence state.
            try {
                model_.reset();
            } catch (...) {
                // Preserve the original exception.
            }
            throw;
        }
    }

    void generate_stream(
        const std::vector<int>& prompt,
        int max_new_tokens,
        const std::function<bool(int)>& on_token
    ) {
        if (prompt.empty()) {
            throw std::invalid_argument("Prompt cannot be empty");
        }
        if (max_new_tokens <= 0) {
            throw std::invalid_argument(
                "max_new_tokens must be positive");
        }
        if (prompt.size() > CONTEXT ||
            static_cast<std::size_t>(max_new_tokens) >
                CONTEXT - prompt.size()) {
            throw std::invalid_argument(
                "Prompt + generation exceeds context");
        }
        for (int id : prompt) {
            if (id < 0 || id >= V) {
                throw std::out_of_range(
                    "Prompt contains invalid token ID");
            }
        }

        model_.reset();
        try {
            if (precision_ == ModelWeightPrecision::FP16) {
                generate_stream_typed<__half>(
                    prompt, max_new_tokens, on_token);
            } else {
                generate_stream_typed<float>(
                    prompt, max_new_tokens, on_token);
            }
        } catch (...) {
            try {
                model_.reset();
            } catch (...) {
                // Preserve the original callback or inference exception.
            }
            throw;
        }
    }

    template <typename T>
    std::vector<int> generate_typed(
        const std::vector<int>& prompt,
        int max_new_tokens,
        GenerationTimings* timings
    ) {
        static_assert(
            std::is_same_v<T, float> ||
            std::is_same_v<T, __half>);

        std::vector<int> result;
        result.reserve(
            static_cast<std::size_t>(max_new_tokens));

        int next_id = -1;

        std::chrono::steady_clock::time_point prefill_start;
        if (timings) {
            prefill_start = std::chrono::steady_clock::now();
        }

        const int prompt_tokens =
            static_cast<int>(prompt.size());
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            const T* embedding =
                embedding_gpu_.as<T>() +
                static_cast<std::size_t>(prompt[i]) * H;
            T* destination =
                prompt_embeddings_.as<T>() + i * H;
            CUDA_CHECK(cudaMemcpy(
                destination, embedding,
                H * sizeof(T),
                cudaMemcpyDeviceToDevice));
        }

        model_.forward(
            prompt_embeddings_.as<T>(),
            prompt_hidden_.as<T>(),
            prompt_tokens,
            false);
        const T* final_prompt_hidden =
            prompt_hidden_.as<T>() +
            static_cast<std::size_t>(prompt_tokens - 1) * H;
        next_id = compute_logits(final_prompt_hidden);

        result.push_back(next_id);

        std::chrono::steady_clock::time_point decode_start;
        if (timings) {
            timings->prefill_and_first_token_ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    prefill_start).count();
            if (max_new_tokens > 1) {
                decode_start = std::chrono::steady_clock::now();
            }
        }

        // Feed back the actual generated tokens.
        for (int step = 1; step < max_new_tokens; ++step) {
            next_id = consume<T>(result.back());
            result.push_back(next_id);
        }

        if (timings) {
            timings->decode_ms = max_new_tokens > 1
                ? std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() -
                    decode_start).count()
                : 0.0;
        }

        return result;
    }

    template <typename T>
    void generate_stream_typed(
        const std::vector<int>& prompt,
        int max_new_tokens,
        const std::function<bool(int)>& on_token
    ) {
        static_assert(
            std::is_same_v<T, float> ||
            std::is_same_v<T, __half>);

        const int prompt_tokens =
            static_cast<int>(prompt.size());
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            const T* embedding =
                embedding_gpu_.as<T>() +
                static_cast<std::size_t>(prompt[i]) * H;
            T* destination =
                prompt_embeddings_.as<T>() + i * H;
            CUDA_CHECK(cudaMemcpy(
                destination, embedding,
                H * sizeof(T),
                cudaMemcpyDeviceToDevice));
        }

        model_.forward(
            prompt_embeddings_.as<T>(),
            prompt_hidden_.as<T>(),
            prompt_tokens,
            false);
        const T* final_prompt_hidden =
            prompt_hidden_.as<T>() +
            static_cast<std::size_t>(prompt_tokens - 1) * H;
        int next_id = compute_logits(final_prompt_hidden);

        if (on_token && !on_token(next_id)) {
            return;
        }

        for (int step = 1; step < max_new_tokens; ++step) {
            next_id = consume<T>(next_id);
            if (on_token && !on_token(next_id)) {
                return;
            }
        }
    }

    void reset() {
        model_.reset();
    }

    int cache_length() const {
        return model_.cache_length();
    }

    ModelWeightPrecision precision() const {
        return precision_;
    }

private:
    // Declare the model before dependent storage so
    // its destructor runs after other members.
    ModelWeightPrecision precision_;
    TransformerModel model_;

    CublasHandle head_handle_;

    CudaBuffer final_norm_;

    // GPU table is used for embedding lookup and the tied LM Head.
    CudaBuffer embedding_gpu_;

    CudaBuffer prompt_embeddings_;
    CudaBuffer prompt_hidden_;

    CudaBuffer decoder_output_;
    CudaBuffer normalized_;
    CudaBuffer logits_gpu_;

    std::vector<float> logits_host_;
    std::vector<__half> logits_fp16_host_;
};

InferenceEngine::InferenceEngine(
    const fs::path& model_path,
    ModelWeightPrecision precision,
    int max_prefill_tokens
)
    : impl_(std::make_unique<Impl>(
          model_path, max_prefill_tokens, precision))
{
}

InferenceEngine::~InferenceEngine() = default;

std::vector<int> InferenceEngine::generate(
    const std::vector<int>& prompt_ids,
    int max_new_tokens
) {
    return impl_->generate(
        prompt_ids, max_new_tokens);
}

GenerationResult InferenceEngine::generate_with_timing(
    const std::vector<int>& prompt_ids,
    int max_new_tokens
) {
    GenerationTimings timings;
    auto tokens = impl_->generate(
        prompt_ids, max_new_tokens, &timings);
    return {std::move(tokens), timings};
}

void InferenceEngine::generate_stream(
    const std::vector<int>& prompt_ids,
    int max_new_tokens,
    const std::function<bool(int)>& on_token
) {
    impl_->generate_stream(prompt_ids, max_new_tokens, on_token);
}

void InferenceEngine::reset() {
    impl_->reset();
}

int InferenceEngine::cache_length() const {
    return impl_->cache_length();
}

ModelWeightPrecision InferenceEngine::precision() const {
    return impl_->precision();
}

} // namespace edgeinfer
