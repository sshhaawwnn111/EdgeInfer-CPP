
#include "edgeinfer/model/transformer_model.h"
#include "edgeinfer/core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
constexpr int TOKENS = 5;
constexpr double MIB = 1024.0 * 1024.0;

// Raw little-endian FP32 tensor, shape [896].
std::vector<float> read_tensor(const fs::path& path) {
    constexpr size_t bytes = H * sizeof(float);

    if (!fs::is_regular_file(path)) {
        throw std::runtime_error(
            "Missing tensor: " + path.string());
    }

    if (fs::file_size(path) != bytes) {
        throw std::runtime_error(
            "Invalid tensor size: " + path.string());
    }

    std::vector<float> result(H);

    std::ifstream file(path, std::ios::binary);

    if (!file.read(
            reinterpret_cast<char*>(result.data()),
            static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error(
            "Read failed: " + path.string());
    }

    for (float v : result) {
        if (!std::isfinite(v)) {
            throw std::runtime_error(
                "Non-finite input/reference: " +
                path.string());
        }
    }

    return result;
}

struct Metrics {
    double max_abs = 0.0;
    double rmse = 0.0;
    double max_relative = 0.0;

    size_t worst_index = 0;
    int failures = 0;
    int nonfinite = 0;
    int strict_failures = 0;
};

Metrics compare(
    const std::vector<float>& expected,
    const std::vector<float>& actual
) {
    if (expected.size() != actual.size()) {
        throw std::runtime_error("Shape mismatch");
    }

    Metrics m;
    double square_sum = 0.0;

    for (size_t i = 0; i < expected.size(); ++i) {
        const double ref = expected[i];
        const double gpu = actual[i];

        if (!std::isfinite(ref) || !std::isfinite(gpu)) {
            ++m.nonfinite;
            ++m.failures;
            ++m.strict_failures;
            continue;
        }

        const double error = std::abs(ref - gpu);

        if (error > m.max_abs) {
            m.max_abs = error;
            m.worst_index = i;
        }

        square_sum += error * error;

        const double relative =
            error / std::max(std::abs(ref), 1e-6);

        m.max_relative = std::max(
            m.max_relative, relative);

        // Existing acceptance threshold.
        const double tolerance =
            1e-3 + 1e-3 * std::abs(ref);

        if (error > tolerance) {
            ++m.failures;
        }

        // Additional diagnostic, not pass/fail.
        const double strict_tolerance =
            1e-4 + 1e-4 * std::abs(ref);

        if (error > strict_tolerance) {
            ++m.strict_failures;
        }
    }

    m.rmse = std::sqrt(
        square_sum / expected.size());

    return m;
}

void show_metrics(
    const std::string& label,
    const Metrics& m,
    bool passed
) {
    std::cout
        << std::scientific
        << std::setprecision(6)
        << label
        << " max_abs=" << m.max_abs
        << " rmse=" << m.rmse
        << " max_relative=" << m.max_relative
        << " worst_index=" << m.worst_index
        << " failures=" << m.failures
        << " strict_failures=" << m.strict_failures
        << " nonfinite=" << m.nonfinite
        << (passed ? " PASS" : " FAIL")
        << "\n";
}

struct MemoryInfo {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
};

MemoryInfo gpu_memory() {
    MemoryInfo info;

    CUDA_CHECK(cudaMemGetInfo(
        &info.free_bytes,
        &info.total_bytes));

    return info;
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr
                << "Usage: qwen_multilayer_test "
                << "<num_layers> <project_directory>\n";
            return 1;
        }

        const int num_layers = std::stoi(argv[1]);

        if (num_layers < 1 || num_layers > 24) {
            throw std::invalid_argument(
                "num_layers must be between 1 and 24");
        }

        const fs::path root(argv[2]);
        const fs::path data_dir =
            root / "data" / "qwen2.5-0.5b";

        std::vector<fs::path> directories;

        for (int i = 0; i < num_layers; ++i) {
            fs::path directory =
                data_dir / ("layer" + std::to_string(i));

            if (!fs::is_directory(directory)) {
                throw std::runtime_error(
                    "Missing layer directory: " +
                    directory.string());
            }

            directories.push_back(directory);
        }

        const fs::path input_dir =
            data_dir / "layer0";

        const fs::path reference_dir =
            directories.back() / "reference_official";

        // Check all input/reference files before
        // allocating the model on the GPU.
        std::vector<std::vector<float>> inputs;
        std::vector<std::vector<float>> references;

        for (int pos = 0; pos < TOKENS; ++pos) {
            inputs.push_back(read_tensor(
                input_dir /
                ("input_" + std::to_string(pos) + ".bin")
            ));

            references.push_back(read_tensor(
                reference_dir /
                ("output_" + std::to_string(pos) + ".bin")
            ));
        }

        // Initialize CUDA before measuring baseline.
        CUDA_CHECK(cudaFree(nullptr));

        const MemoryInfo before = gpu_memory();

        std::cout
            << "Qwen2.5 Multi-Layer Validation\n"
            << "Layers: " << num_layers << "\n"
            << "Tokens: " << TOKENS << "\n"
            << "Reference: " << reference_dir << "\n\n";

        // Scope keeps all model weights allocated
        // until the test finishes.
        {
            edgeinfer::TransformerModel model(
                directories, 16);

            CudaBuffer dx(H * sizeof(float));
            CudaBuffer dy(H * sizeof(float));

            const MemoryInfo after_load = gpu_memory();

            const double allocation_mib =
                (static_cast<double>(before.free_bytes) -
                 static_cast<double>(after_load.free_bytes))
                / MIB;

            std::cout << std::fixed
                      << std::setprecision(2)
                      << "GPU free before model: "
                      << before.free_bytes / MIB
                      << " MiB\n"
                      << "GPU free after model: "
                      << after_load.free_bytes / MIB
                      << " MiB\n"
                      << "Free-memory decrease: "
                      << allocation_mib << " MiB\n\n";

            bool all_pass = true;
            double global_max_abs = 0.0;
            int total_failures = 0;
            int total_strict_failures = 0;

            for (int pos = 0; pos < TOKENS; ++pos) {
                dx.copy_from_host(
                    inputs[pos].data(),
                    H * sizeof(float));

                model.forward(
                    dx.as<float>(),
                    dy.as<float>(),
                    1,
                    true);

                std::vector<float> actual(H);

                dy.copy_to_host(
                    actual.data(),
                    H * sizeof(float));

                Metrics m = compare(
                    references[pos], actual);

                const bool passed =
                    m.failures == 0 &&
                    m.nonfinite == 0 &&
                    model.cache_lengths_equal(pos + 1);

                all_pass &= passed;

                global_max_abs = std::max(
                    global_max_abs, m.max_abs);

                total_failures += m.failures;
                total_strict_failures +=
                    m.strict_failures;

                show_metrics(
                    "Position " + std::to_string(pos),
                    m,
                    passed);
            }

            // Validate all per-layer cache lengths
            // after reset.
            model.reset();

            bool reset_ok =
                model.cache_lengths_equal(0);

            all_pass &= reset_ok;

            std::cout
                << "\nCache reset: "
                << (reset_ok ? "PASS" : "FAIL")
                << "\n";

            // Replay the first position after reset.
            dx.copy_from_host(
                inputs[0].data(),
                H * sizeof(float));

            model.forward(
                dx.as<float>(),
                dy.as<float>(),
                1,
                true);

            std::vector<float> replay_output(H);

            dy.copy_to_host(
                replay_output.data(),
                H * sizeof(float));

            Metrics replay = compare(
                references[0], replay_output);

            bool replay_ok =
                replay.failures == 0 &&
                replay.nonfinite == 0 &&
                model.cache_lengths_equal(1);

            all_pass &= replay_ok;

            show_metrics(
                "Reset replay",
                replay,
                replay_ok);

            const MemoryInfo after_forward = gpu_memory();

            std::cout
                << "\nGPU free after forward: "
                << std::fixed << std::setprecision(2)
                << after_forward.free_bytes / MIB
                << " MiB\n";

            std::cout << std::scientific
                      << std::setprecision(6)
                      << "Global max_abs: "
                      << global_max_abs << "\n"
                      << "Total failures: "
                      << total_failures << "\n"
                      << "Total strict_failures: "
                      << total_strict_failures << "\n";

            std::cout << "\nFinal result: "
                      << (all_pass ? "ALL PASS" : "FAIL")
                      << "\n";

            if (!all_pass) return 1;
        }

        return 0;

    } catch (const std::exception& e) {
        std::cerr
            << "Error: " << e.what() << "\n";
        return 1;
    }
}
