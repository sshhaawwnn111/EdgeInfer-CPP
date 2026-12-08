
#include "edgeinfer/model/transformer_model.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

constexpr int H = 896;

std::vector<float> read_tensor(
    const fs::path& path
) {
    constexpr size_t bytes = H * sizeof(float);

    if (!fs::is_regular_file(path) ||
        fs::file_size(path) != bytes) {
        throw std::runtime_error(
            "Invalid tensor: " + path.string());
    }

    std::vector<float> result(H);
    std::ifstream file(path, std::ios::binary);

    if (!file.read(
            reinterpret_cast<char*>(result.data()), bytes)) {
        throw std::runtime_error(
            "Read failed: " + path.string());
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
};

Metrics compare(
    const std::vector<float>& expected,
    const std::vector<float>& actual
) {
    if (expected.size() != actual.size())
        throw std::runtime_error("Shape mismatch");

    Metrics m;
    double squared_error = 0.0;

    for (size_t i = 0; i < expected.size(); ++i) {
        const double a = expected[i];
        const double b = actual[i];

        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++m.nonfinite;
            ++m.failures;
            continue;
        }

        const double error = std::abs(a - b);

        if (error > m.max_abs) {
            m.max_abs = error;
            m.worst_index = i;
        }

        squared_error += error * error;

        // Diagnostic only. Near-zero expected values
        // can make relative error large.
        const double relative =
            error / std::max(std::abs(a), 1e-6);

        m.max_relative = std::max(
            m.max_relative, relative);

        const double tolerance =
            1e-3 + 1e-3 * std::abs(a);

        if (error > tolerance)
            ++m.failures;
    }

    m.rmse = std::sqrt(
        squared_error / expected.size());

    return m;
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr
                << "Usage: transformer_model_test "
                << "<layer0_dir> "
                << "<layer1_dir> "
                << "<reference_dir>\n";
            return 1;
        }

        const fs::path dir0(argv[1]);
        const fs::path dir1(argv[2]);
        const fs::path reference(argv[3]);

        // Two layers and a small prefill chunk exercise
        // automatic chunking across a multi-token prompt.
        edgeinfer::TransformerModel model(
            {dir0, dir1}, 16, 2);

        CudaBuffer dx(H * sizeof(float));
        CudaBuffer dy(H * sizeof(float));

        bool all_pass = model.num_layers() == 2;

        std::cout
            << "TransformerModel Regression\n"
            << "Layers: " << model.num_layers()
            << "\n\n";

        for (int pos = 0; pos < 5; ++pos) {
            const auto input = read_tensor(
                dir0 /
                    ("input_" + std::to_string(pos) + ".bin"));

            const auto expected = read_tensor(
                reference /
                    ("output_" + std::to_string(pos) + ".bin"));

            dx.copy_from_host(
                input.data(), H * sizeof(float));

            model.forward(
                dx.as<float>(), dy.as<float>());

            std::vector<float> actual(H);
            dy.copy_to_host(
                actual.data(), H * sizeof(float));

            const Metrics m = compare(expected, actual);

            const bool passed =
                m.failures == 0 &&
                m.nonfinite == 0 &&
                model.cache_lengths_equal(pos + 1);

            all_pass &= passed;

            std::cout
                << std::scientific
                << std::setprecision(6)
                << "Position " << pos
                << " max_abs=" << m.max_abs
                << " rmse=" << m.rmse
                << " max_relative=" << m.max_relative
                << " worst_index=" << m.worst_index
                << " failures=" << m.failures
                << " nonfinite=" << m.nonfinite
                << (passed ? " PASS" : " FAIL")
                << "\n";
        }

        // Reset all layer caches.
        model.reset();

        const bool reset_ok = model.cache_lengths_equal(0);
        all_pass &= reset_ok;

        std::cout << "Cache reset: "
                  << (reset_ok ? "PASS" : "FAIL")
                  << "\n";

        // Compare the first token after resetting.
        const auto first_input = read_tensor(
            dir0 / "input_0.bin");

        const auto first_expected = read_tensor(
            reference / "output_0.bin");

        dx.copy_from_host(
            first_input.data(), H * sizeof(float));

        model.forward(dx.as<float>(), dy.as<float>());

        std::vector<float> first_actual(H);
        dy.copy_to_host(
            first_actual.data(), H * sizeof(float));

        const Metrics replay = compare(
            first_expected, first_actual);

        const bool reuse_ok =
            replay.failures == 0 &&
            replay.nonfinite == 0 &&
            model.cache_lengths_equal(1);

        all_pass &= reuse_ok;

        std::cout << "Reset and reuse: "
                  << (reuse_ok ? "PASS" : "FAIL")
                  << "\n";

        model.reset();

        constexpr int prefill_tokens = 5;
        std::vector<float> batch_input(
            prefill_tokens * H);
        std::vector<float> batch_output(
            prefill_tokens * H);

        for (int pos = 0; pos < prefill_tokens; ++pos) {
            const auto token_input = read_tensor(
                dir0 /
                    ("input_" + std::to_string(pos) + ".bin"));
            std::copy(
                token_input.begin(),
                token_input.end(),
                batch_input.begin() + pos * H);
        }

        CudaBuffer dbatch_input(
            batch_input.size() * sizeof(float));
        CudaBuffer dbatch_output(
            batch_output.size() * sizeof(float));
        dbatch_input.copy_from_host(
            batch_input.data(), dbatch_input.size_bytes());

        model.prefill(
            dbatch_input.as<float>(),
            dbatch_output.as<float>(),
            prefill_tokens);

        dbatch_output.copy_to_host(
            batch_output.data(), dbatch_output.size_bytes());

        bool prefill_ok =
            model.cache_lengths_equal(prefill_tokens);
        for (int pos = 0; pos < prefill_tokens; ++pos) {
            const auto expected = read_tensor(
                reference /
                    ("output_" + std::to_string(pos) + ".bin"));
            std::vector<float> actual(H);
            std::copy_n(
                batch_output.begin() + pos * H,
                H,
                actual.begin());

            const Metrics m = compare(expected, actual);
            const bool token_ok =
                m.failures == 0 && m.nonfinite == 0;
            prefill_ok &= token_ok;

            std::cout
                << "Chunked prefill position " << pos
                << " max_abs=" << m.max_abs
                << " failures=" << m.failures
                << " nonfinite=" << m.nonfinite
                << (token_ok ? " PASS" : " FAIL")
                << "\n";
        }

        all_pass &= prefill_ok;
        std::cout << "Automatic chunked prefill: "
                  << (prefill_ok ? "PASS" : "FAIL") << "\n";

        std::cout << "\nFinal result: "
                  << (all_pass ? "ALL PASS" : "FAIL")
                  << "\n";

        return all_pass ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
