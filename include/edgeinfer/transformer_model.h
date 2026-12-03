
#pragma once

#include "edgeinfer/decoder_layer.h"
#include "edgeinfer/runtime/model_weights.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace edgeinfer {

namespace fs = std::filesystem;

class TransformerModel {
public:
    static constexpr int H = 896;
    static constexpr int K = 128;
    static constexpr int M = 4864;

    // One directory per decoder layer, in execution order.
    // Example: { "data/qwen2.5-0.5b/layer0",
    //            "data/qwen2.5-0.5b/layer1" }
    explicit TransformerModel(
        const std::vector<fs::path>& directories,
        int max_tokens = 16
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

        if (max_tokens < 1 || max_tokens > 16) {
            throw std::invalid_argument(
                "Current GQA supports 1..16 tokens");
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

    TransformerModel(const TransformerModel&) = delete;
    TransformerModel& operator=(const TransformerModel&) = delete;

    // Device FP32 pointers, each with at least H elements.
    // input and output must not alias.
    // Sequential single-token execution, default CUDA stream.
    void forward(const float* input, float* output) {
        if (!input || !output || input == output) {
            throw std::invalid_argument(
                "Invalid or aliased input/output pointers");
        }

        if (cache_length() >= max_context()) {
            throw std::out_of_range("Model KV cache full");
        }

        // All layer cache lengths must agree.
        const int expected = cache_length();

        for (const auto& layer : layers_) {
            if (layer->cache_length() != expected) {
                throw std::runtime_error(
                    "Decoder KV cache lengths disagree");
            }
        }

        const float* current = input;
        
        // Forward through each layer, alternating buffers to store intermediate results.
        for (size_t i = 0; i < layers_.size(); ++i) {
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

    void reset() {
        for (auto& layer : layers_) {
            layer->reset();
        }
    }

    size_t num_layers() const {
        return layers_.size();
    }

    int cache_length() const {
        return layers_.front()->cache_length();
    }

    int max_context() const {
        return max_tokens_;
    }

    bool cache_lengths_equal(int length) const {
        for (const auto& layer : layers_) {
            if (layer->cache_length() != length)
                return false;
        }
        return true;
    }

private:

    class LayerState {
    public:
        LayerState(
            cublasHandle_t handle,
            const fs::path& directory,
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

    // CublasHandle must outlive all DecoderLayers.
    CublasHandle handle_;

    std::vector<std::unique_ptr<LayerState>> layers_;

    CudaBuffer buffer_a_;
    CudaBuffer buffer_b_;

    // Current implementation's GQA context limit.
    int max_tokens_ = 16;
};

} // namespace edgeinfer
