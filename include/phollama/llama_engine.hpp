#pragma once

#include "phollama/engine.hpp"

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(PHOLLAMA_HAS_LLAMACPP)
struct llama_model;
struct llama_context;
struct llama_vocab;
struct llama_sampler;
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

    // Clears cached prefix KV states across all slots
    void clear_prefix_cache() const;

private:
    EngineLoadOptions opts_;
    ModelMetadata metadata_;

#if defined(PHOLLAMA_HAS_LLAMACPP)
    struct ActiveRequest;

    struct Slot {
        int32_t seq_id = 0;
        std::vector<uint32_t> cached_tokens;
        std::shared_ptr<ActiveRequest> req;
        size_t prompt_cursor = 0;
        size_t n_pos = 0;
        bool prefill_done = false;
        bool has_next_token = false;
        int32_t next_token = 0;
        llama_sampler* sampler = nullptr;
        size_t max_stop_len = 0;
        std::string pending;
        std::string emitted_text;
        uint32_t generated_count = 0;
        int32_t last_emitted_tok = 0;
        bool stop_triggered = false;
        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_after_prefill;
    };

    llama_model* model_ = nullptr;
    mutable llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    std::string chat_template_;
    uint32_t n_slots_ = 1;
    uint32_t n_ctx_total_ = 0;
    uint32_t n_ctx_per_slot_ = 0;
    uint32_t n_batch_ = 512;
    int32_t n_layer_ = 0;
    int32_t n_embd_ = 0;
    int32_t n_head_ = 0;
    int32_t n_head_kv_ = 0;
    uint32_t n_ctx_train_ = 0;
    int32_t effective_gpu_layers_ = 0;

    mutable std::mutex sched_mutex_;
    mutable std::condition_variable sched_cv_;
    mutable std::condition_variable cache_cv_;
    mutable std::deque<std::shared_ptr<ActiveRequest>> pending_queue_;
    mutable std::vector<Slot> slots_;
    mutable bool stop_scheduler_ = false;
    mutable bool clear_cache_requested_ = false;
    std::thread scheduler_thread_;

    void scheduler_loop() const;
#endif
};

} // namespace phollama
