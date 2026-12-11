
#include "edgeinfer/runtime/model_weights.h"
#include "edgeinfer/io/tensor_loader.h"

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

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
    const fs::path& layer_directory,
    ModelWeightPrecision precision
)
    : precision_(precision)
{
    if (precision_ != ModelWeightPrecision::FP32 &&
        precision_ != ModelWeightPrecision::FP16) {
        throw std::invalid_argument(
            "Invalid model weight precision");
    }

    if (!fs::is_directory(layer_directory)) {
        throw std::runtime_error(
            "Missing layer directory: " +
            layer_directory.string()
        );
    }

    const auto load_group = [this, &layer_directory](
        std::size_t first, std::size_t count
    ) {
        std::size_t elements = 0;
        for (std::size_t i = first; i < first + count; ++i) {
            elements += SPECS[i].elements;
        }

        if (precision_ == ModelWeightPrecision::FP32) {
            std::vector<float> host;
            host.reserve(elements);
            for (std::size_t i = first; i < first + count; ++i) {
                auto tensor = io::TensorLoader::read_fp32(
                    layer_directory /
                        (std::string(SPECS[i].name) + ".bin"),
                    SPECS[i].elements);
                host.insert(
                    host.end(), tensor.begin(), tensor.end());
            }

            const std::size_t bytes = host.size() * sizeof(float);
            tensors_[first] = CudaBuffer(bytes);
            tensors_[first].copy_from_host(host.data(), bytes);
            total_bytes_ += bytes;
            return;
        }

        std::vector<__half> host_fp16;
        host_fp16.reserve(elements);
        for (std::size_t i = first; i < first + count; ++i) {
            auto tensor = io::TensorLoader::read_fp32(
                layer_directory /
                    (std::string(SPECS[i].name) + ".bin"),
                SPECS[i].elements);
            for (float value : tensor) {
                const __half converted = __float2half_rn(value);
                if (!std::isfinite(__half2float(converted))) {
                    throw std::runtime_error(
                        "FP16 conversion overflow in tensor: " +
                        std::string(SPECS[i].name));
                }
                host_fp16.push_back(converted);
            }
        }

        const std::size_t bytes =
            host_fp16.size() * sizeof(__half);
        tensors_[first] = CudaBuffer(bytes);
        tensors_[first].copy_from_host(host_fp16.data(), bytes);
        total_bytes_ += bytes;
    };

    for (std::size_t i = 0; i < SPECS.size();) {
        const std::size_t group_size =
            i == 2 || i == 6 ? 3 : (i == 9 ? 2 : 1);
        load_group(i, group_size);
        i += group_size;
    }
}

DecoderWeights ModelWeights::view() const {
    if (precision_ != ModelWeightPrecision::FP32) {
        throw std::logic_error(
            "FP32 view requested from FP16 ModelWeights");
    }

    auto ptr = [this](std::size_t i) -> const float* {
        return tensors_[i].as<float>();
    };

    return DecoderWeights{
        ptr(0), ptr(1), ptr(2), ptr(6),
        ptr(5), ptr(9), ptr(11)
    };
}

DecoderWeightsFP16 ModelWeights::view_fp16() const {
    if (precision_ != ModelWeightPrecision::FP16) {
        throw std::logic_error(
            "FP16 view requested from FP32 ModelWeights");
    }

    auto ptr = [this](std::size_t i) -> const __half* {
        return tensors_[i].as<__half>();
    };

    return DecoderWeightsFP16{
        ptr(0), ptr(1), ptr(2), ptr(6),
        ptr(5), ptr(9), ptr(11)
    };
}

ModelWeightPrecision ModelWeights::precision() const {
    return precision_;
}

std::size_t ModelWeights::total_bytes() const {
    return total_bytes_;
}

} // namespace edgeinfer
