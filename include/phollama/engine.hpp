#pragma once

#include "phollama/json.hpp"
#include "phollama/tokenizer.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

enum class InferenceMode {
    RecGen,  // Section 2.3.3: Retains ONLY top-level KV^{(L)} after full multi-resolution prefill
    HierGen, // Section 2.3.2: Retains all encoder KV^{(1..L)} and re-encodes generated chunks bottom-up
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    uint32_t top_k = 40;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint32_t max_tokens = 256;
    uint64_t seed = 12345;
    std::vector<std::string> stop_sequences;
    InferenceMode mode = InferenceMode::RecGen;
    std::string grammar;
    std::string grammar_root = "root";
    std::vector<std::string> grammar_trigger_patterns;
};

struct GenerationStats {
    InferenceMode mode = InferenceMode::RecGen;
    size_t prompt_tokens = 0;
    size_t cached_prompt_tokens = 0;
    size_t completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    size_t global_kv_bytes = 0;
    size_t local_kv_bytes = 0;
    size_t vanilla_equivalent_kv_bytes = 0;
    double kv_reduction_ratio = 1.0;
    bool is_photon = true;
    std::string backend = "photon";
    std::string architecture = "photon";

    double tokens_per_sec() const {
        return (decode_ms > 0.0) ? (static_cast<double>(completion_tokens) * 1000.0 / decode_ms) : 0.0;
    }
};

struct GenerationResult {
    std::string text;
    std::vector<uint32_t> token_ids;
    std::string finish_reason = "stop";
    GenerationStats stats;
};

enum class ModelFormat {
    Unknown,
    Phuf,
    Gguf,
};

struct EngineLoadOptions {
    uint32_t context_size = 0;       // 0 = auto (PHUF: config max_context_tokens; GGUF: min(n_ctx_train, 8192))
    int32_t n_gpu_layers = -1;       // -1 = offload all layers, 0 = CPU only
    uint32_t n_threads = 0;          // 0 = auto
    uint32_t n_batch = 512;
    bool flash_attn = true;
    bool enable_prefix_cache = true;
    bool use_mmap = true;
    bool verbose = false;
    uint32_t n_parallel = 4;         // Concurrent continuous-batching slots for LlamaEngine
    std::string model_alias;
};

struct ModelMetadata {
    std::string model_name;
    std::string architecture;
    std::string format;
    std::string quantization;
    std::string path;
    uint32_t vocab_size = 0;
    uint32_t max_context_tokens = 0;
    uint64_t parameter_count = 0;
    uint64_t weight_bytes = 0;
    bool is_photon = false;
    bool supports_prefix_cache = false;
    JsonObject extra_details;
};

class InferenceEngine {
public:
    virtual ~InferenceEngine() = default;

    virtual const ModelMetadata& metadata() const = 0;

    virtual std::vector<uint32_t> tokenize(std::string_view text, bool add_bos = false) const = 0;
    virtual std::string detokenize(const std::vector<uint32_t>& ids, bool skip_special = true) const = 0;

    virtual std::string format_chat(const std::vector<ChatMessage>& messages,
                                    const JsonArray& tools = {},
                                    bool add_generation_prompt = true) const = 0;

    virtual ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const = 0;
    virtual std::vector<std::string> default_stop_sequences() const = 0;

    virtual GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const = 0;

    virtual std::string inspect_report() const = 0;
};

ModelFormat detect_model_format(const std::string& path);
ModelMetadata probe_model_metadata(const std::string& path, const std::string& alias = "");
std::unique_ptr<InferenceEngine> load_engine(const std::string& path, const EngineLoadOptions& opts = {});
std::vector<std::string> supported_backends();
bool has_llamacpp_backend();

std::string format_bytes_human(size_t bytes);

} // namespace phollama
