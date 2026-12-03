
#pragma once

#include "edgeinfer/core/cuda_buffer.h"
#include "edgeinfer/model/decoder_layer.h"

#include <array>
#include <cstddef>
#include <filesystem>

namespace edgeinfer {

// Owns all 12 FP32 GPU tensors for one decoder layer.
//
// DecoderWeights is a non-owning view.
// Keep ModelWeights alive while DecoderLayer uses it.
class ModelWeights {
public:
    static constexpr std::size_t TENSOR_COUNT = 12;

    explicit ModelWeights(
        const std::filesystem::path& layer_directory
    );

    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;

    // Return device pointers in DecoderWeights order.
    DecoderWeights view() const;

    std::size_t total_bytes() const;

private:
    std::array<CudaBuffer, TENSOR_COUNT> tensors_;
    std::size_t total_bytes_ = 0;
};

} // namespace edgeinfer
