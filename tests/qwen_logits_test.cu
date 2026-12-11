
#include "edgeinfer/model/transformer_model.h"
#include "edgeinfer/kernels/transformer_ops.h"
#include "edgeinfer/kernels/linear.h"
#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

constexpr int H = 896;
constexpr int V = 151936;
constexpr int T = 5;

std::vector<float> read_fp32(
    const fs::path& file,
    size_t elements
) {
    const size_t bytes = elements * sizeof(float);

    if (!fs::is_regular_file(file) ||
        fs::file_size(file) != bytes) {
        throw std::runtime_error(
            "Invalid tensor: " + file.string()
        );
    }

    std::vector<float> result(elements);
    std::ifstream in(file, std::ios::binary);

    if (!in.read(
        reinterpret_cast<char*>(result.data()),
        static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(
            "Read failed: " + file.string()
        );
    }

    for (float value : result) {
        if (!std::isfinite(value)) {
            throw std::runtime_error(
                "Non-finite tensor: " + file.string()
            );
        }
    }

    return result;
}

CudaBuffer upload(
    const std::vector<float>& values
) {
    CudaBuffer buffer(values.size() * sizeof(float));
    buffer.copy_from_host(
        values.data(), buffer.size_bytes()
    );
    return buffer;
}

struct Metrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    double max_relative = 0.0;
    size_t worst_index = 0;
    int failures = 0;
    int strict_failures = 0;
    int nonfinite = 0;
};

Metrics compare(
    const std::vector<float>& reference,
    const std::vector<float>& actual
) {
    if (reference.size() != actual.size()) {
        throw std::runtime_error("Shape mismatch");
    }

    Metrics m;
    double square_sum = 0.0;

    for (size_t i = 0; i < actual.size(); ++i) {
        double a = reference[i];
        double b = actual[i];

        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++m.nonfinite;
            ++m.failures;
            ++m.strict_failures;
            continue;
        }

        double error = std::abs(a - b);

        if (error > m.max_abs) {
            m.max_abs = error;
            m.worst_index = i;
        }

        square_sum += error * error;

        double relative =
            error / std::max(std::abs(a), 1e-6);

        m.max_relative = std::max(
            m.max_relative, relative
        );

        // Initial acceptance threshold for full logits.
        double tolerance =
            1e-2 + 1e-3 * std::abs(a);

        if (error > tolerance) {
            ++m.failures;
        }

        // More stringent diagnostic threshold.
        double strict_tolerance =
            1e-3 + 1e-4 * std::abs(a);

        if (error > strict_tolerance) {
            ++m.strict_failures;
        }
    }

    m.rmse = std::sqrt(
        square_sum / reference.size()
    );
    return m;
}

size_t argmax(const std::vector<float>& values) {
    return static_cast<size_t>(
        std::max_element(
            values.begin(), values.end()
        ) - values.begin()
    );
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr
                << "Usage: qwen_logits_test "
                << "<layers_root> "
                << "<head_dir> "
                << "<reference_dir>\n";
            return 1;
        }

        fs::path layers_root(argv[1]);
        fs::path head_dir(argv[2]);
        fs::path reference_dir(argv[3]);

        std::vector<fs::path> directories;

        for (int i = 0; i < 24; ++i) {
            // Support both prior directory conventions:
            // layer0_data/ and layer0/
            fs::path a = layers_root /
                ("layer" + std::to_string(i) + "_data");

            fs::path b = layers_root /
                ("layer" + std::to_string(i));

            if (fs::is_directory(a))
                directories.push_back(a);
            else if (fs::is_directory(b))
                directories.push_back(b);
            else
                throw std::runtime_error(
                    "Missing layer " + std::to_string(i)
                );
        }

        // Check all reference files before GPU loading.
        std::vector<std::vector<float>> inputs;
        std::vector<std::vector<float>> references;

        for (int pos = 0; pos < T; ++pos) {
            inputs.push_back(read_fp32(
                directories[0] /
                    ("input_" + std::to_string(pos) + ".bin"),
                H
            ));

            references.push_back(read_fp32(
                reference_dir /
                    ("logits_" + std::to_string(pos) + ".bin"),
                V
            ));
        }

        auto norm_host = read_fp32(
            head_dir / "final_norm.bin", H
        );

        auto embedding_host = read_fp32(
            head_dir / "embedding.bin",
            static_cast<size_t>(V) * H
        );

        edgeinfer::TransformerModel model(
            directories, 16
        );

        edgeinfer::CublasHandle head_handle;

        CudaBuffer dnorm = upload(norm_host);
        CudaBuffer dembedding = upload(embedding_host);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer ddecoder(H * sizeof(float));
        CudaBuffer dnormalized(H * sizeof(float));
        CudaBuffer dlogits(
            static_cast<size_t>(V) * sizeof(float)
        );

        bool all_pass = true;

        std::cout
            << "Qwen2.5 Full Logits Validation\n"
            << "Layers: 24\n"
            << "Vocabulary: " << V << "\n\n";

        for (int pos = 0; pos < T; ++pos) {
            dx.copy_from_host(
                inputs[pos].data(),
                H * sizeof(float)
            );

            // 1. Complete 24-layer Decoder Stack.
            model.forward(
                dx.as<float>(),
                ddecoder.as<float>(),
                1,
                true
            );

            // 2. Final Qwen RMSNorm.
            edgeinfer::rmsnorm_fp32(
                ddecoder.as<float>(),
                dnorm.as<float>(),
                dnormalized.as<float>(),
                1, H, 1e-6f
            );

            // 3. Tied embedding = LM Head.
            // Weight shape [V, H], output shape [V].
            edgeinfer::linear_fp32(
                head_handle.get(),
                dnormalized.as<float>(),
                dembedding.as<float>(),
                dlogits.as<float>(),
                1, H, V
            );

            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> actual(V);
            dlogits.copy_to_host(
                actual.data(),
                static_cast<size_t>(V) * sizeof(float)
            );

            Metrics m = compare(
                references[pos], actual
            );

            size_t hf_token = argmax(references[pos]);
            size_t gpu_token = argmax(actual);

            bool passed =
                m.failures == 0 &&
                m.nonfinite == 0 &&
                hf_token == gpu_token &&
                model.cache_lengths_equal(pos + 1);

            all_pass &= passed;

            std::cout << std::scientific
                      << std::setprecision(6)
                      << "Position " << pos
                      << " max_abs=" << m.max_abs
                      << " rmse=" << m.rmse
                      << " max_relative=" << m.max_relative
                      << " failures=" << m.failures
                      << " strict_failures=" << m.strict_failures
                      << " nonfinite=" << m.nonfinite
                      << " HF_argmax=" << hf_token
                      << " GPU_argmax=" << gpu_token
                      << (passed ? " PASS" : " FAIL")
                      << "\n";
        }

        model.reset();

        bool reset_ok = model.cache_lengths_equal(0);
        all_pass &= reset_ok;

        std::cout << "Cache reset: "
                  << (reset_ok ? "PASS" : "FAIL")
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
