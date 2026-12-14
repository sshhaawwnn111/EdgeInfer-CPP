#include "edgeinfer/io/safetensors_loader.h"
#include "third_party/json.hpp"
#include <cuda_fp16.h>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace edgeinfer::io {

SafetensorsLoader::SafetensorsLoader(const std::filesystem::path& path) : path_(path) {
    std::ifstream file(path_, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open: " + path_.string());

    // 1. 讀前 8 bytes 取得 JSON Header 長度
    std::uint64_t header_size = 0;
    file.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));

    // 2. 讀出 JSON 字串並交給 nlohmann::json 解析
    std::string header_str(header_size, '\0');
    file.read(header_str.data(), header_size);
    data_start_ = 8 + header_size;

    auto j = nlohmann::json::parse(header_str);
    for (auto& [name, meta] : j.items()) {
        if (name == "__metadata__") continue;
        std::string dt = meta["dtype"];
        StorageDType sdt = (dt == "BF16") ? StorageDType::BF16 :
                           (dt == "F16")  ? StorageDType::FP16 : StorageDType::FP32;
        tensors_[name] = {
            sdt,
            meta["shape"].get<std::vector<std::size_t>>(),
            meta["data_offsets"][0].get<std::uint64_t>(),
            meta["data_offsets"][1].get<std::uint64_t>()
        };
    }
}

std::vector<std::uint8_t> SafetensorsLoader::read_tensor(
    const std::string& name, const std::vector<std::size_t>& expected_shape, TensorDType dtype) const {
    const auto& info = tensors_.at(name);
    if (info.shape != expected_shape) throw std::runtime_error("Shape mismatch: " + name);

    std::size_t elements = 1;
    for (auto d : info.shape) elements *= d;
    std::size_t src_bytes = info.end - info.begin;

    std::vector<std::uint8_t> src(src_bytes);
    std::ifstream file(path_, std::ios::binary);
    file.seekg(data_start_ + info.begin);
    file.read(reinterpret_cast<char*>(src.data()), src_bytes);

    // 若儲存格式與目標格式相同（如 F16->FP16 或 F32->FP32），直接零轉換回傳
    if ((dtype == TensorDType::FP32 && info.dtype == StorageDType::FP32) ||
        (dtype == TensorDType::FP16 && info.dtype == StorageDType::FP16)) {
        return src;
    }

    // 否則進行型別轉換（支援官方 HF 預設的 BF16 -> FP16 / FP32）
    std::size_t dst_elem_size = (dtype == TensorDType::FP16) ? sizeof(__half) : sizeof(float);
    std::vector<std::uint8_t> dst(elements * dst_elem_size);

    for (std::size_t i = 0; i < elements; ++i) {
        float val = 0.0f;
        if (info.dtype == StorageDType::BF16) {
            std::uint16_t bits;
            std::memcpy(&bits, src.data() + i * 2, 2);
            std::uint32_t fbits = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&val, &fbits, 4);
        } else if (info.dtype == StorageDType::FP16) {
            __half h;
            std::memcpy(&h, src.data() + i * 2, 2);
            val = __half2float(h);
        } else {
            std::memcpy(&val, src.data() + i * 4, 4);
        }

        if (dtype == TensorDType::FP16) {
            __half h = __float2half_rn(val);
            std::memcpy(dst.data() + i * 2, &h, 2);
        } else {
            std::memcpy(dst.data() + i * 4, &val, 4);
        }
    }
    return dst;
}

} // namespace edgeinfer::io