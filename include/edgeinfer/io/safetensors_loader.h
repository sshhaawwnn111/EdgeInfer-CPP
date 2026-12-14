#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace edgeinfer::io {

enum class TensorDType {
    FP32,
    FP16
};

class SafetensorsLoader {
public:
    enum class StorageDType {
        BF16,
        FP16,
        FP32
    };

    struct TensorInfo {
        StorageDType dtype;
        std::vector<std::size_t> shape;
        std::uint64_t begin;
        std::uint64_t end;
    };

    explicit SafetensorsLoader(const std::filesystem::path& path);

    std::vector<std::uint8_t> read_tensor(
        const std::string& name,
        const std::vector<std::size_t>& expected_shape,
        TensorDType dtype
    ) const;

private:
    std::filesystem::path path_;
    std::uint64_t data_start_ = 0;
    std::uint64_t file_size_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace edgeinfer::io
