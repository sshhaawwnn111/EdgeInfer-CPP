
#include "edgeinfer/runtime/model_weights.h"
#include "edgeinfer/io/safetensors_loader.h"

#include <array>
#include <cstring>
#include <limits>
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
    const char* source_name;
    std::size_t elements;
    std::size_t dim0;
    std::size_t dim1;
};

constexpr std::array<WeightSpec, 12> SPECS{{
    {"input_layernorm.weight", H, H, 0},
    {"post_attention_layernorm.weight", H, H, 0},
    {"self_attn.q_proj.weight", H * H, H, H},
    {"self_attn.k_proj.weight", K * H, K, H},
    {"self_attn.v_proj.weight", K * H, K, H},
    {"self_attn.o_proj.weight", H * H, H, H},
    {"self_attn.q_proj.bias", H, H, 0},
    {"self_attn.k_proj.bias", K, K, 0},
    {"self_attn.v_proj.bias", K, K, 0},
    {"mlp.gate_proj.weight", M * H, M, H},
    {"mlp.up_proj.weight", M * H, M, H},
    {"mlp.down_proj.weight", H * M, H, M}
}};

std::vector<std::uint8_t> read_layer_tensor(
    const io::SafetensorsLoader& safetensors,
    std::size_t layer_index,
    const WeightSpec& spec,
    ModelWeightPrecision precision
) {
    const std::string tensor_name =
        "model.layers." + std::to_string(layer_index) + "." +
        spec.source_name;
    std::vector<std::size_t> shape{spec.dim0};
    if (spec.dim1 != 0) {
        shape.push_back(spec.dim1);
    }
    return safetensors.read_tensor(
        tensor_name, shape,
        precision == ModelWeightPrecision::FP16
            ? io::TensorDType::FP16
            : io::TensorDType::FP32);
}

} // namespace

ModelWeights::ModelWeights(
    const fs::path& safetensors_file,
    ModelWeightPrecision precision,
    std::size_t layer_index
)
    : precision_(precision)
{
    if (precision_ != ModelWeightPrecision::FP32 &&
        precision_ != ModelWeightPrecision::FP16) {
        throw std::invalid_argument(
            "Invalid model weight precision");
    }

    if (!fs::is_regular_file(safetensors_file)) {
        throw std::runtime_error(
            "Missing safetensors file: " + safetensors_file.string()
        );
    }
    const io::SafetensorsLoader safetensors(safetensors_file);

    const std::size_t target_element_bytes =
        precision_ == ModelWeightPrecision::FP16
            ? sizeof(__half) : sizeof(float);
    const auto load_group = [this, &safetensors, layer_index,
                             target_element_bytes](
        std::size_t first, std::size_t count
    ) {
        std::size_t elements = 0;
        for (std::size_t i = first; i < first + count; ++i) {
            elements += SPECS[i].elements;
        }

        if (elements >
            std::numeric_limits<std::size_t>::max() /
                target_element_bytes) {
            throw std::overflow_error("Fused model tensor size overflows");
        }
        std::vector<std::uint8_t> host(
            elements * target_element_bytes);
        std::size_t byte_offset = 0;
        for (std::size_t i = first; i < first + count; ++i) {
            const auto tensor = read_layer_tensor(
                safetensors, layer_index, SPECS[i], precision_);
            if (tensor.size() > host.size() - byte_offset) {
                throw std::runtime_error(
                    "Tensor byte count exceeds fused weight buffer");
            }
            std::memcpy(
                host.data() + byte_offset, tensor.data(), tensor.size());
            byte_offset += tensor.size();
        }
        if (byte_offset != host.size()) {
            throw std::runtime_error(
                "Fused tensor byte count does not match expected size");
        }
        tensors_[first] = CudaBuffer(host.size());
        tensors_[first].copy_from_host(host.data(), host.size());
        total_bytes_ += host.size();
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
