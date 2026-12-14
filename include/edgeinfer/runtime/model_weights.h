
#pragma once

#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/model/decoder_layer.h"

#include <array>
#include <cstddef>
#include <filesystem>

namespace edgeinfer {

enum class ModelWeightPrecision {
    FP32,
    FP16
};

// Owns one decoder layer's GPU weights. QKV and Gate-Up weights are fused
// during loading and exposed only through fused pointers.
//
// DecoderWeights / DecoderWeightsFP16 are non-owning fused views.
// Keep ModelWeights alive while DecoderLayer uses it.
class ModelWeights {
public:
    static constexpr std::size_t TENSOR_COUNT = 12;

    explicit ModelWeights(
        const std::filesystem::path& safetensors_file,
        ModelWeightPrecision precision = ModelWeightPrecision::FP32,
        std::size_t layer_index = 0
    );

    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;

    // Return device pointers in DecoderWeights order.
    DecoderWeights view() const;

    DecoderWeightsFP16 view_fp16() const;

    ModelWeightPrecision precision() const;

    std::size_t total_bytes() const;

private:
    std::array<CudaBuffer, TENSOR_COUNT> tensors_;
    ModelWeightPrecision precision_;
    std::size_t total_bytes_ = 0;
};

} // namespace edgeinfer
