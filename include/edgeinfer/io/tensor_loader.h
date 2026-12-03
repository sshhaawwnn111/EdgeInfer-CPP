
#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

namespace edgeinfer::io {

class TensorLoader {
public:
    // Read a raw little-endian FP32 binary tensor.
    //
    // expected_elements:
    //   Number of FP32 elements required.
    //
    // Validates:
    //   - Regular file
    //   - Exact file size
    //   - Successful binary read
    //   - All elements are finite
    //
    // Returns CPU-owned contiguous data.
    static std::vector<float> read_fp32(
        const std::filesystem::path& path,
        std::size_t expected_elements
    );

    // Read whitespace-separated decimal token IDs.
    //
    // Rejects malformed, empty, negative
    // and out-of-vocabulary values.
    static std::vector<int> read_token_ids(
        const std::filesystem::path& path,
        int vocab_size
    );
};

} // namespace edgeinfer::io
