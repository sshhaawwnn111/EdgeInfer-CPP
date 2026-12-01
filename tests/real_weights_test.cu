
#include "edgeinfer/cuda_buffer.h"
#include "edgeinfer/cuda_check.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct TensorSpec {
    const char* name;
    size_t elements;
};

constexpr size_t H = 896;
constexpr size_t K = 128;
constexpr size_t M = 4864;

// Shapes from Qwen2.5-0.5B Layer 0.
constexpr std::array<TensorSpec, 12> WEIGHTS{{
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

static_assert(sizeof(float) == 4,
              "Expected 32-bit float");

std::vector<float> read_fp32(
    const fs::path& path,
    size_t expected_elements
) {
    if (!fs::is_regular_file(path)) {
        throw std::runtime_error(
            "Missing file: " + path.string());
    }

    const size_t expected_bytes =
        expected_elements * sizeof(float);

    const uintmax_t actual_bytes =
        fs::file_size(path);

    if (actual_bytes != expected_bytes) {
        throw std::runtime_error(
            "File size mismatch: " + path.string() +
            " expected=" +
            std::to_string(expected_bytes) +
            " actual=" +
            std::to_string(actual_bytes));
    }

    std::vector<float> data(expected_elements);

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error(
            "Cannot open: " + path.string());
    }

    file.read(
        reinterpret_cast<char*>(data.data()),
        static_cast<std::streamsize>(expected_bytes));

    if (!file ||
        file.gcount() !=
        static_cast<std::streamsize>(expected_bytes)) {
        throw std::runtime_error(
            "Read failed: " + path.string());
    }

    return data;
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr
                << "Usage: real_weights_test "
                << "<layer0_data_directory>\n";
            return 1;
        }

        // Export format is little-endian float32.
        const uint32_t marker = 1;
        if (*reinterpret_cast<const uint8_t*>(&marker)
            != 1) {
            throw std::runtime_error(
                "This loader requires little-endian CPU");
        }

        fs::path directory(argv[1]);
        size_t total_bytes = 0;
        bool all_pass = true;

        std::vector<CudaBuffer> gpu_weights;
        gpu_weights.reserve(WEIGHTS.size());

        std::cout << "EdgeInfer-CPP Real Weights Test\n\n";

        for (const auto& spec : WEIGHTS) {
            fs::path path =
                directory / (std::string(spec.name) + ".bin");

            std::vector<float> host =
                read_fp32(path, spec.elements);

            const size_t bytes =
                host.size() * sizeof(float);

            CudaBuffer device(bytes);
            device.copy_from_host(host.data(), bytes);

            std::vector<float> roundtrip(
                spec.elements);

            device.copy_to_host(
                roundtrip.data(), bytes);

            // Exact comparison is appropriate here:
            // we are copying bytes, not computing FP32 math.
            bool passed = std::memcmp(
                host.data(),
                roundtrip.data(),
                bytes) == 0;

            all_pass = all_pass && passed;

            std::cout << spec.name
                      << " elements=" << spec.elements
                      << " bytes=" << bytes
                      << " " << (passed ? "PASS" : "FAIL")
                      << "\n";

            total_bytes += bytes;

            // Retain ownership of device memory.
            gpu_weights.push_back(std::move(device));
        }

        // Verify 5 exported input embeddings.
        for (int pos = 0; pos < 5; ++pos) {
            fs::path path =
                directory /
                ("input_" + std::to_string(pos) + ".bin");

            std::vector<float> host =
                read_fp32(path, H);

            CudaBuffer device(H * sizeof(float));
            device.copy_from_host(
                host.data(), H * sizeof(float));

            std::vector<float> roundtrip(H);
            device.copy_to_host(
                roundtrip.data(), H * sizeof(float));

            bool passed = std::memcmp(
                host.data(),
                roundtrip.data(),
                H * sizeof(float)) == 0;

            all_pass = all_pass && passed;

            std::cout << "input_" << pos
                      << " elements=" << H
                      << " " << (passed ? "PASS" : "FAIL")
                      << "\n";
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        std::cout
            << "\nWeight bytes: " << total_bytes
            << "\nWeight MiB: "
            << total_bytes / (1024.0 * 1024.0)
            << "\n";

        std::cout
            << "\nFinal result: "
            << (all_pass ? "ALL PASS" : "FAIL")
            << "\n";

        return all_pass ? 0 : 1;
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
