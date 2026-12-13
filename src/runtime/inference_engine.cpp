
#include "edgeinfer/runtime/inference_engine.h"

#include "edgeinfer/io/tensor_loader.h"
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
    const fs::path& root
) {
    std::vector<fs::path> paths;
    paths.reserve(NUM_LAYERS);

    for (int i = 0; i < NUM_LAYERS; ++i) {
        const std::string name =
            "layer" + std::to_string(i);

        const fs::path with_suffix =
            root / (name + "_data");

        const fs::path without_suffix =
            root / name;

        if (fs::is_directory(with_suffix)) {
            paths.push_back(with_suffix);
        } else if (fs::is_directory(without_suffix)) {
            paths.push_back(without_suffix);
        } else {
            throw std::runtime_error(
                "Missing decoder directory: " + name);
        }
    }

    return paths;
}

CudaBuffer upload(const std::vector<float>& values) {
    CudaBuffer device(
        values.size() * sizeof(float));

    device.copy_from_host(
        values.data(),
        device.size_bytes());

    return device;
}

CudaBuffer upload_fp16(const std::vector<float>& values) {
    std::vector<__half> half_values(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        half_values[i] = __float2half_rn(values[i]);
        if (!std::isfinite(__half2float(half_values[i]))) {
            throw std::runtime_error(
                "FP16 conversion overflow in inference weights");
        }
    }

    CudaBuffer device(half_values.size() * sizeof(__half));
    device.copy_from_host(
        half_values.data(), device.size_bytes());
    return device;
}

std::size_t element_size(ModelWeightPrecision precision) {
    return precision == ModelWeightPrecision::FP16
        ? sizeof(__half) : sizeof(float);
}

} // namespace

class InferenceEngine::Impl {
public:
    Impl(
        const fs::path& layers_root,
        const fs::path& head_dir,
        int max_prefill_tokens,
        ModelWeightPrecision precision
    )
        : precision_(precision),
          model_(
              find_layers(layers_root),
              CONTEXT,
              max_prefill_tokens,
              precision),
          final_norm_(
              precision_ == ModelWeightPrecision::FP16
                  ? upload_fp16(
                        io::TensorLoader::read_fp32(
                            head_dir / "final_norm.bin", H))
                  : upload(
                        io::TensorLoader::read_fp32(
                            head_dir / "final_norm.bin", H))),
          embedding_gpu_(
              precision_ == ModelWeightPrecision::FP16
                  ? upload_fp16(
                        io::TensorLoader::read_fp32(
                            head_dir / "embedding.bin",
                            static_cast<std::size_t>(V) * H))
                  : upload(
                        io::TensorLoader::read_fp32(
                            head_dir / "embedding.bin",
                            static_cast<std::size_t>(V) * H))),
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
    const fs::path& layers_root,
    const fs::path& model_head_dir,
    int max_prefill_tokens,
    ModelWeightPrecision precision
)
    : impl_(std::make_unique<Impl>(
          layers_root, model_head_dir,
          max_prefill_tokens, precision))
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
