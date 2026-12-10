
#include "edgeinfer/runtime/inference_engine.h"
#include "edgeinfer/io/tensor_loader.h"

#include <exception>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr
                << "Usage: qwen_generate_test "
                << "<layers_root> <head_dir> "
                << "<reference_dir>\n";
            return 1;
        }

        const fs::path layers_root(argv[1]);
        const fs::path head_dir(argv[2]);
        const fs::path reference_dir(argv[3]);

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
            layers_root, head_dir, 2);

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
            layers_root,
            head_dir,
            2,
            edgeinfer::ModelWeightPrecision::FP16);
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
