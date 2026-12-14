
#pragma once

#include <filesystem>
#include <vector>

namespace edgeinfer::io {

class TensorLoader {
public:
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
