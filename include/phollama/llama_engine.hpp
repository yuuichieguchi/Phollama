#pragma once

#include "phollama/engine.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(PHOLLAMA_HAS_LLAMACPP)
struct llama_model;
struct llama_context;
struct llama_vocab;
#endif

namespace phollama {

class LlamaEngine final : public InferenceEngine {
public:
    explicit LlamaEngine(const std::string& model_path, const EngineLoadOptions& opts = {});
    ~LlamaEngine() override;

    LlamaEngine(const LlamaEngine&) = delete;
    LlamaEngine& operator=(const LlamaEngine&) = delete;

    const ModelMetadata& metadata() const override { return metadata_; }

    std::vector<uint32_t> tokenize(std::string_view text, bool add_bos = false) const override;
    std::string detokenize(const std::vector<uint32_t>& ids, bool skip_special = true) const override;

    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const JsonArray& tools = {},
                            bool add_generation_prompt = true) const override;

    ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override;
    std::vector<std::string> default_stop_sequences() const override;

    GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const override;

    std::string inspect_report() const override;

    // Clears the cached prefix KV state (useful for diagnostics/testing)
    void clear_prefix_cache() const;

private:
    EngineLoadOptions opts_;
    ModelMetadata metadata_;

#if defined(PHOLLAMA_HAS_LLAMACPP)
    llama_model* model_ = nullptr;
    mutable llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    std::string chat_template_;
    uint32_t n_ctx_ = 0;
    uint32_t n_batch_ = 512;
    int32_t n_layer_ = 0;
    int32_t n_embd_ = 0;
    int32_t n_head_ = 0;
    int32_t n_head_kv_ = 0;
    uint32_t n_ctx_train_ = 0;
    int32_t effective_gpu_layers_ = 0;

    mutable std::mutex mutex_;
    mutable std::vector<uint32_t> cached_tokens_;
#endif
};

} // namespace phollama
