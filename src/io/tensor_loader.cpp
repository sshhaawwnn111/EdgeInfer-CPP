
#include "edgeinfer/io/tensor_loader.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace edgeinfer::io {

namespace fs = std::filesystem;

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
