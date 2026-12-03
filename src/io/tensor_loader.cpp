
#include "edgeinfer/io/tensor_loader.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace edgeinfer::io {

namespace fs = std::filesystem;

std::vector<float> TensorLoader::read_fp32(
    const fs::path& path,
    std::size_t expected_elements
) {
    static_assert(sizeof(float) == 4,
                  "Requires 32-bit float");

    // Exported format is little-endian FP32.
    const std::uint32_t marker = 1;
    if (*reinterpret_cast<const std::uint8_t*>(
            &marker) != 1) {
        throw std::runtime_error(
            "TensorLoader requires little-endian CPU");
    }

    if (expected_elements == 0) {
        throw std::invalid_argument(
            "Expected tensor size must be positive");
    }

    if (expected_elements >
        static_cast<std::size_t>(
            std::numeric_limits<std::streamsize>::max()
        ) / sizeof(float)) {
        throw std::overflow_error(
            "Tensor byte count is too large");
    }

    if (!fs::is_regular_file(path)) {
        throw std::runtime_error(
            "Tensor file not found: " + path.string());
    }

    const std::size_t expected_bytes =
        expected_elements * sizeof(float);

    const std::uintmax_t actual_bytes =
        fs::file_size(path);

    if (actual_bytes != expected_bytes) {
        throw std::runtime_error(
            "Tensor file size mismatch: " +
            path.string() +
            " expected=" +
            std::to_string(expected_bytes) +
            " actual=" +
            std::to_string(actual_bytes));
    }

    std::vector<float> result(expected_elements);

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(
            "Cannot open tensor: " + path.string());
    }

    const auto byte_count =
        static_cast<std::streamsize>(expected_bytes);

    file.read(
        reinterpret_cast<char*>(result.data()),
        byte_count);

    if (!file || file.gcount() != byte_count) {
        throw std::runtime_error(
            "Cannot read tensor: " + path.string());
    }

    for (std::size_t i = 0; i < result.size(); ++i) {
        if (!std::isfinite(result[i])) {
            throw std::runtime_error(
                "Non-finite tensor value: " +
                path.string() +
                " at index " + std::to_string(i));
        }
    }

    return result;
}

std::vector<int> TensorLoader::read_token_ids(
    const fs::path& path,
    int vocab_size
) {
    if (vocab_size <= 0) {
        throw std::invalid_argument(
            "Invalid vocabulary size");
    }

    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error(
            "Cannot open token IDs: " + path.string());
    }

    std::vector<int> ids;
    std::string token;

    while (file >> token) {
        std::size_t consumed = 0;
        long long value = 0;

        try {
            value = std::stoll(
                token, &consumed, 10);
        } catch (const std::exception&) {
            throw std::runtime_error(
                "Invalid token ID in " + path.string());
        }

        if (consumed != token.size() ||
            value < 0 || value >= vocab_size) {
            throw std::runtime_error(
                "Token ID out of range or malformed: " +
                token);
        }

        ids.push_back(static_cast<int>(value));
    }

    if (file.bad()) {
        throw std::runtime_error(
            "Error reading token IDs: " +
            path.string());
    }

    if (ids.empty()) {
        throw std::runtime_error(
            "Token ID file is empty: " +
            path.string());
    }

    return ids;
}

} // namespace edgeinfer::io
