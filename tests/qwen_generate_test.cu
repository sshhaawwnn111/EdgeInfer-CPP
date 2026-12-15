
#include "edgeinfer/runtime/inference_engine.h"
#include "edgeinfer/io/tensor_loader.h"

#include <exception>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr
                << "Usage: qwen_generate_test "
                << "<model_dir> <reference_dir>\n";
            return 1;
        }

        const fs::path model_dir(argv[1]);
        const fs::path reference_dir(argv[2]);

        using edgeinfer::io::TensorLoader;

        const auto prompt =
            TensorLoader::read_token_ids(
                reference_dir / "prompt_ids.txt",
                edgeinfer::InferenceEngine::VOCAB_SIZE);

        const auto expected =
            TensorLoader::read_token_ids(
                reference_dir / "expected_ids.txt",
                edgeinfer::InferenceEngine::VOCAB_SIZE);

        edgeinfer::InferenceEngine engine(
            model_dir, edgeinfer::ModelWeightPrecision::FP32, 2);

        int streamed_tokens = 0;
        engine.generate_stream(
            prompt,
            static_cast<int>(expected.size()),
            [&streamed_tokens](int) {
                ++streamed_tokens;
                return false;
            });
        const bool stream_stopped_early =
            streamed_tokens == 1 &&
            engine.cache_length() == static_cast<int>(prompt.size());
        if (!stream_stopped_early) {
            std::cerr << "Streaming callback did not stop after one token\n";
            return 1;
        }

        const auto actual = engine.generate(
            prompt,
            static_cast<int>(expected.size()));

        bool passed = (actual == expected);

        std::cout << "EdgeInfer-CPP Generation Regression\n"
                  << "Prompt tokens: " << prompt.size()
                  << "\n\n";

        for (std::size_t i = 0; i < actual.size(); ++i) {
            const bool matched =
                i < expected.size() &&
                actual[i] == expected[i];

            std::cout
                << "Step " << i
                << " HF=" << expected.at(i)
                << " GPU=" << actual[i]
                << (matched ? " PASS" : " FAIL")
                << "\n";
        }

        const int expected_cache =
            static_cast<int>(
                prompt.size() + expected.size() - 1);

        passed = passed &&
                 engine.cache_length() == expected_cache;

        std::cout << "\nGenerated IDs:";
        for (int id : actual) {
            std::cout << " " << id;
        }
        std::cout << "\n";

        engine.reset();

        const bool reset_ok =
            engine.cache_length() == 0;

        passed = passed && reset_ok;

        std::cout
            << "Cache reset: "
            << (reset_ok ? "PASS" : "FAIL")
            << "\n";

        edgeinfer::InferenceEngine fp16_engine(
            model_dir, edgeinfer::ModelWeightPrecision::FP16, 2);
        const auto fp16_actual = fp16_engine.generate(
            prompt,
            static_cast<int>(expected.size()));
        bool fp16_passed =
            fp16_engine.precision() ==
                edgeinfer::ModelWeightPrecision::FP16 &&
            fp16_actual == expected;

        const int fp16_expected_cache =
            static_cast<int>(
                prompt.size() + expected.size() - 1);
        fp16_passed = fp16_passed &&
            fp16_engine.cache_length() == fp16_expected_cache;

        std::cout << "\nFP16 generation:\n";
        for (std::size_t i = 0; i < fp16_actual.size(); ++i) {
            const bool matched =
                i < expected.size() &&
                fp16_actual[i] == expected[i];
            std::cout
                << "Step " << i
                << " HF=" << expected.at(i)
                << " GPU=" << fp16_actual[i]
                << (matched ? " PASS" : " FAIL")
                << "\n";
        }

        fp16_engine.reset();
        const bool fp16_reset_ok =
            fp16_engine.cache_length() == 0;
        fp16_passed = fp16_passed && fp16_reset_ok;
        passed = passed && fp16_passed;

        std::cout << "FP16 cache reset: "
                  << (fp16_reset_ok ? "PASS" : "FAIL")
                  << "\n";
        std::cout << "FP16 generation result: "
                  << (fp16_passed ? "PASS" : "FAIL")
                  << "\n";

        std::cout
            << "\nFinal result: "
            << (passed ? "ALL PASS" : "FAIL")
            << "\n";

        return passed ? 0 : 1;
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
