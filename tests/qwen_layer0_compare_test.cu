
#include "edgeinfer/model/decoder_layer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

constexpr size_t H = 896;
constexpr size_t K = 128;
constexpr size_t M = 4864;

struct Spec {
    const char* name;
    size_t elements;
};

const std::array<Spec, 12> specs{{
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

std::vector<float> read_bin(
    const fs::path& path,
    size_t elements
) {
    size_t bytes = elements * sizeof(float);

    if (!fs::is_regular_file(path) ||
        fs::file_size(path) != bytes) {
        throw std::runtime_error(
            "Missing or invalid file: " + path.string());
    }

    std::vector<float> result(elements);

    std::ifstream in(path, std::ios::binary);
    if (!in.read(
            reinterpret_cast<char*>(result.data()),
            static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(
            "Read failed: " + path.string());
    }

    return result;
}

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 3) {
            std::cerr
                << "Usage: qwen_layer0_compare_test "
                << "<layer0_dir>\n";
            return 1;
        }

        fs::path data_dir(argv[1]);
        fs::path reference_dir =
            data_dir / (argc == 3 ? argv[2] : "reference");

        edgeinfer::CublasHandle handle;

        // Keep every GPU weight alive for the
        // entire lifetime of DecoderLayer.
        std::vector<CudaBuffer> gpu_weights;
        gpu_weights.reserve(specs.size());

        for (const auto& spec : specs) {
            auto host = read_bin(
                data_dir /
                    (std::string(spec.name) + ".bin"),
                spec.elements
            );

            CudaBuffer device(
                spec.elements * sizeof(float));

            device.copy_from_host(
                host.data(), device.size_bytes());

            gpu_weights.push_back(std::move(device));
        }

        auto ptr = [&](size_t i) -> const float* {
            return gpu_weights.at(i).as<float>();
        };

        auto fuse = [&](size_t first, size_t count) {
            size_t elements = 0;
            for (size_t i = first; i < first + count; ++i) {
                elements += specs[i].elements;
            }
            CudaBuffer fused(elements * sizeof(float));
            size_t offset = 0;
            for (size_t i = first; i < first + count; ++i) {
                const size_t bytes =
                    specs[i].elements * sizeof(float);
                CUDA_CHECK(cudaMemcpy(
                    fused.as<float>() + offset,
                    gpu_weights[i].as<float>(),
                    bytes,
                    cudaMemcpyDeviceToDevice));
                offset += specs[i].elements;
            }
            return fused;
        };

        CudaBuffer fused_qkv = fuse(2, 3);
        CudaBuffer fused_bias = fuse(6, 3);
        CudaBuffer fused_gate_up = fuse(9, 2);

        edgeinfer::DecoderWeights weights{
            ptr(0), ptr(1),
            fused_qkv.as<float>(), fused_bias.as<float>(),
            ptr(5), fused_gate_up.as<float>(), ptr(11)
        };

        edgeinfer::DecoderLayer layer(
            handle.get(), weights, 16);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dy(H * sizeof(float));

        bool all_pass = true;

        std::cout << "Qwen2.5 Layer 0 Validation\n\n";

        for (int pos = 0; pos < 5; ++pos) {
            auto input = read_bin(
                data_dir /
                    ("input_" + std::to_string(pos) + ".bin"),
                H
            );

            auto expected = read_bin(
                reference_dir /
                    ("output_" + std::to_string(pos) + ".bin"),
                H
            );

            dx.copy_from_host(
                input.data(), H * sizeof(float));

            layer.forward(
                dx.as<float>(), dy.as<float>(), 1, true);

            std::vector<float> actual(H);

            dy.copy_to_host(
                actual.data(), H * sizeof(float));

            double max_abs = 0.0;
            double squared_sum = 0.0;
            int failures = 0;
            int nonfinite = 0;
            size_t worst_index = 0;

            for (size_t i = 0; i < H; ++i) {
                if (!std::isfinite(expected[i]) ||
                    !std::isfinite(actual[i])) {
                    ++nonfinite;
                    ++failures;
                    continue;
                }

                double error = std::abs(
                    double(expected[i]) - actual[i]);

                if (error > max_abs) {
                    max_abs = error;
                    worst_index = i;
                }

                squared_sum += error * error;

                // Initial numerical acceptance threshold.
                double tolerance =
                    1e-3 + 1e-3 *
                    std::abs(double(expected[i]));

                if (error > tolerance)
                    ++failures;
            }

            double rmse = std::sqrt(
                squared_sum / H
            );

            bool passed =
                failures == 0 &&
                nonfinite == 0 &&
                layer.cache_length() == pos + 1;

            all_pass = all_pass && passed;

            std::cout << std::scientific
                      << std::setprecision(6)
                      << "Position " << pos
                      << " max_abs=" << max_abs
                      << " rmse=" << rmse
                      << " worst_index=" << worst_index
                      << " failures=" << failures
                      << " nonfinite=" << nonfinite
                      << " " << (passed ? "PASS" : "FAIL")
                      << "\n";
        }

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
