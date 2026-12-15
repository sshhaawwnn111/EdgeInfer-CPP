#include "edgeinfer/runtime/inference_engine.h"

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace py = pybind11;
namespace edgeinfer {

PYBIND11_MODULE(edgeinfer, module) {
    module.doc() = "Python bindings for the EdgeInfer CUDA inference engine";

    py::enum_<ModelWeightPrecision>(module, "Precision")
        .value("FP32", ModelWeightPrecision::FP32)
        .value("FP16", ModelWeightPrecision::FP16);

    py::class_<GenerationTimings>(module, "GenerationTimings")
        .def_readonly(
            "prefill_and_first_token_ms",
            &GenerationTimings::prefill_and_first_token_ms)
        .def_readonly("decode_ms", &GenerationTimings::decode_ms);

    py::class_<GenerationResult>(module, "GenerationResult")
        .def_readonly("tokens", &GenerationResult::tokens)
        .def_readonly("timings", &GenerationResult::timings);

    py::class_<InferenceEngine>(module, "InferenceEngine")
        .def(
            py::init([](
                const std::string& model_path,
                ModelWeightPrecision precision,
                int max_prefill_tokens) {
                std::unique_ptr<InferenceEngine> engine;
                {
                    py::gil_scoped_release release;
                    engine = std::make_unique<InferenceEngine>(
                        model_path,
                        precision,
                        max_prefill_tokens);
                }
                return engine;
            }),
            py::arg("model_path"),
            py::arg("precision") = ModelWeightPrecision::FP16,
            py::arg("max_prefill_tokens") = 16)
        .def(
            "generate",
            [](
                InferenceEngine& engine,
                const std::vector<int>& prompt_ids,
                int max_new_tokens) {
                std::vector<int> generated;
                {
                    py::gil_scoped_release release;
                    generated = engine.generate(
                        prompt_ids, max_new_tokens);
                }
                return generated;
            },
            py::arg("prompt_ids"),
            py::arg("max_new_tokens"),
            "Generate token IDs from a list of prompt token IDs.")
        .def(
            "generate_with_timing",
            [](
                InferenceEngine& engine,
                const std::vector<int>& prompt_ids,
                int max_new_tokens) {
                GenerationResult result;
                {
                    py::gil_scoped_release release;
                    result = engine.generate_with_timing(
                        prompt_ids, max_new_tokens);
                }
                return result;
            },
            py::arg("prompt_ids"),
            py::arg("max_new_tokens"))
        .def(
            "generate_stream",
            [](
                InferenceEngine& engine,
                const std::vector<int>& prompt_ids,
                int max_new_tokens,
                const std::function<bool(int)>& on_token) {
                py::gil_scoped_release release;
                engine.generate_stream(
                    prompt_ids,
                    max_new_tokens,
                    [&](int token_id) {
                        py::gil_scoped_acquire acquire;
                        return on_token(token_id);
                    });
            },
            py::arg("prompt_ids"),
            py::arg("max_new_tokens"),
            py::arg("on_token"))
        .def("reset", &InferenceEngine::reset)
        .def_property_readonly(
            "cache_length", &InferenceEngine::cache_length);
}

} // namespace edgeinfer
