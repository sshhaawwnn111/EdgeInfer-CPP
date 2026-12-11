
#include "edgeinfer/model/decoder_layer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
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

constexpr std::array<Spec, 12> SPECS{{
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

std::vector<float> read_fp32(
    const fs::path& path,
    size_t elements
) {
    const size_t bytes = elements * sizeof(float);

    if (!fs::is_regular_file(path)) {
        throw std::runtime_error(
            "Missing file: " + path.string());
    }

    if (fs::file_size(path) != bytes) {
        throw std::runtime_error(
            "Invalid file size: " + path.string());
    }

    std::vector<float> result(elements);
    std::ifstream in(path, std::ios::binary);

    if (!in.read(
            reinterpret_cast<char*>(result.data()),
            static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(
            "Cannot read: " + path.string());
    }

    return result;
}

// Owns the GPU weights and DecoderLayer of one layer.
class LayerState {
public:
    LayerState(
        cublasHandle_t handle,
        const fs::path& directory
    ) {
        weights_.reserve(SPECS.size());

        for (const auto& spec : SPECS) {
            std::vector<float> host = read_fp32(
                directory /
                    (std::string(spec.name) + ".bin"),
                spec.elements
            );

            CudaBuffer device(
                spec.elements * sizeof(float));

            device.copy_from_host(
                host.data(), device.size_bytes());

            weights_.push_back(std::move(device));
        }

        auto ptr = [&](size_t i) -> const float* {
            return weights_.at(i).as<float>();
        };

        auto fuse = [&](size_t first, size_t count) {
            std::size_t elements = 0;
            for (std::size_t i = first; i < first + count; ++i) {
                elements += SPECS[i].elements;
            }
            CudaBuffer fused(elements * sizeof(float));
            std::size_t offset = 0;
            for (std::size_t i = first; i < first + count; ++i) {
                const std::size_t bytes =
                    SPECS[i].elements * sizeof(float);
                CUDA_CHECK(cudaMemcpy(
                    fused.as<float>() + offset,
                    weights_[i].as<float>(),
                    bytes,
                    cudaMemcpyDeviceToDevice));
                offset += SPECS[i].elements;
            }
            return fused;
        };
        fused_qkv_ = fuse(2, 3);
        fused_bias_ = fuse(6, 3);
        fused_gate_up_ = fuse(9, 2);

        // Keep both the source buffers and fused storage alive for the layer.
        edgeinfer::DecoderWeights w{
            ptr(0), ptr(1),
            fused_qkv_.as<float>(), fused_bias_.as<float>(),
            ptr(5), fused_gate_up_.as<float>(), ptr(11)
        };

        decoder_ = std::make_unique<edgeinfer::DecoderLayer>(
            handle, w, 16);
    }

    void forward(const float* x, float* output) {
        decoder_->forward(x, output, 1, true);
    }

    void reset() {
        decoder_->reset();
    }

    int cache_length() const {
        return decoder_->cache_length();
    }

private:
    // Keep buffers alive while decoder_ exists.
    std::vector<CudaBuffer> weights_;
    CudaBuffer fused_qkv_;
    CudaBuffer fused_bias_;
    CudaBuffer fused_gate_up_;
    std::unique_ptr<edgeinfer::DecoderLayer> decoder_;
};

// Owns the cuBLAS handle, two independent layers,
// and persistent intermediate activation buffers.
class TwoLayerModel {
public:
    TwoLayerModel(
        const fs::path& layer0_dir,
        const fs::path& layer1_dir
    )
        : buffer_a_(H * sizeof(float)),
          buffer_b_(H * sizeof(float))
    {
        layers_.push_back(
            std::make_unique<LayerState>(
                handle_.get(), layer0_dir));

        layers_.push_back(
            std::make_unique<LayerState>(
                handle_.get(), layer1_dir));
    }

    void forward(
        const float* input,
        float* output
    ) {
        // Both input and output are device pointers.
        // No in-place assumption.
        layers_[0]->forward(
            input, buffer_a_.as<float>());

        layers_[1]->forward(
            buffer_a_.as<float>(),
            buffer_b_.as<float>());

        CUDA_CHECK(cudaMemcpy(
            output,
            buffer_b_.as<float>(),
            H * sizeof(float),
            cudaMemcpyDeviceToDevice
        ));
    }

    void reset() {
        for (auto& layer : layers_) {
            layer->reset();
        }
    }

    bool cache_lengths_equal(int expected) const {
        for (const auto& layer : layers_) {
            if (layer->cache_length() != expected)
                return false;
        }
        return true;
    }

private:
    edgeinfer::CublasHandle handle_;

    // Two layers, each with its own weight storage/cache.
    std::vector<std::unique_ptr<LayerState>> layers_;

    CudaBuffer buffer_a_;
    CudaBuffer buffer_b_;
};

struct Metrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    size_t worst_index = 0;
    int failures = 0;
    int nonfinite = 0;
};

Metrics compare(
    const std::vector<float>& expected,
    const std::vector<float>& actual
) {
    if (expected.size() != actual.size()) {
        throw std::runtime_error("Output shape mismatch");
    }

    Metrics result;
    double squared_sum = 0.0;

    for (size_t i = 0; i < expected.size(); ++i) {
        double a = expected[i];
        double b = actual[i];

        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++result.nonfinite;
            ++result.failures;
            continue;
        }

        double error = std::abs(a - b);

        if (error > result.max_abs) {
            result.max_abs = error;
            result.worst_index = i;
        }

        squared_sum += error * error;

        // Same initial tolerance as Day 16.
        double tolerance =
            1e-3 + 1e-3 * std::abs(a);

        if (error > tolerance) {
            ++result.failures;
        }
    }

    result.rmse = std::sqrt(
        squared_sum / expected.size());

    return result;
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr
                << "Usage: two_layer_test "
                << "<layer0_dir> "
                << "<layer1_dir> "
                << "<official_reference>\n";
            return 1;
        }

        fs::path layer0_dir(argv[1]);
        fs::path layer1_dir(argv[2]);
        fs::path reference_dir(argv[3]);

        TwoLayerModel model(
            layer0_dir, layer1_dir);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dy(H * sizeof(float));

        bool all_pass = true;

        std::cout
            << "Qwen2.5 Two-Layer Validation\n\n";

        for (int pos = 0; pos < 5; ++pos) {
            std::vector<float> input = read_fp32(
                layer0_dir /
                    ("input_" + std::to_string(pos) + ".bin"),
                H
            );

            std::vector<float> expected = read_fp32(
                reference_dir /
                    ("output_" + std::to_string(pos) + ".bin"),
                H
            );

            dx.copy_from_host(
                input.data(), H * sizeof(float));

            model.forward(
                dx.as<float>(), dy.as<float>());

            std::vector<float> actual(H);

            dy.copy_to_host(
                actual.data(), H * sizeof(float));

            Metrics metrics = compare(expected, actual);

            bool passed =
                metrics.failures == 0 &&
                metrics.nonfinite == 0 &&
                model.cache_lengths_equal(pos + 1);

            all_pass &= passed;

            std::cout << std::scientific
                      << std::setprecision(6)
                      << "Position " << pos
                      << " max_abs=" << metrics.max_abs
                      << " rmse=" << metrics.rmse
                      << " worst_index=" << metrics.worst_index
                      << " failures=" << metrics.failures
                      << " nonfinite=" << metrics.nonfinite
                      << " " << (passed ? "PASS" : "FAIL")
                      << "\n";
        }

        // Verify independent cache reset.
        model.reset();

        bool reset_pass = model.cache_lengths_equal(0);
        all_pass &= reset_pass;

        std::cout << "Cache reset: "
                  << (reset_pass ? "PASS" : "FAIL")
                  << "\n";

        // Re-run position 0 to ensure cache reuse.
        std::vector<float> first_input = read_fp32(
            layer0_dir / "input_0.bin", H);

        std::vector<float> first_expected = read_fp32(
            reference_dir / "output_0.bin", H);

        dx.copy_from_host(
            first_input.data(), H * sizeof(float));

        model.forward(
            dx.as<float>(), dy.as<float>());

        std::vector<float> first_actual(H);
        dy.copy_to_host(
            first_actual.data(), H * sizeof(float));

        Metrics replay = compare(
            first_expected, first_actual);

        bool replay_pass =
            replay.failures == 0 &&
            replay.nonfinite == 0 &&
            model.cache_lengths_equal(1);

        all_pass &= replay_pass;

        std::cout << "Reset and reuse: "
                  << (replay_pass ? "PASS" : "FAIL")
                  << "\n";

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

