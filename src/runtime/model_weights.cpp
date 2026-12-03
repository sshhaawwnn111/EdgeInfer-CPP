
#include "edgeinfer/runtime/model_weights.h"
#include "edgeinfer/io/tensor_loader.h"

#include <array>
#include <stdexcept>
#include <string>

namespace edgeinfer {

namespace fs = std::filesystem;

namespace {

constexpr std::size_t H = 896;
constexpr std::size_t K = 128;
constexpr std::size_t M = 4864;

struct WeightSpec {
    const char* name;
    std::size_t elements;
};

constexpr std::array<WeightSpec, 12> SPECS{{
    {"input_norm", H},
    {"post_norm", H},
    {"wq", H * H},
    {"wk", K * H},
    {"wv", K * H},
    {"wo", H * H},
    {"bq", H},
    {"bk", K},
    {"bv", K},
    {"w_gate", M * H},
    {"w_up", M * H},
    {"w_down", H * M}
}};

} // namespace

ModelWeights::ModelWeights(
    const fs::path& layer_directory
) {
    if (!fs::is_directory(layer_directory)) {
        throw std::runtime_error(
            "Missing layer directory: " +
            layer_directory.string()
        );
    }

    for (std::size_t i = 0; i < SPECS.size(); ++i) {
        const auto& spec = SPECS[i];

        auto host = io::TensorLoader::read_fp32(
            layer_directory /
                (std::string(spec.name) + ".bin"),
            spec.elements
        );

        const std::size_t bytes =
            host.size() * sizeof(float);

        // CudaBuffer has move assignment.
        tensors_[i] = CudaBuffer(bytes);

        tensors_[i].copy_from_host(
            host.data(), bytes
        );

        total_bytes_ += bytes;
    }
}

DecoderWeights ModelWeights::view() const {
    auto ptr = [this](std::size_t i) -> const float* {
        return tensors_[i].as<float>();
    };

    return DecoderWeights{
        ptr(0), ptr(1),
        ptr(2), ptr(3), ptr(4), ptr(5),
        ptr(6), ptr(7), ptr(8),
        ptr(9), ptr(10), ptr(11)
    };
}

std::size_t ModelWeights::total_bytes() const {
    return total_bytes_;
}

} // namespace edgeinfer
