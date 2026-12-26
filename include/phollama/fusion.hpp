#pragma once

#include "phollama/engine.hpp"
#include "phollama/json.hpp"
#include "phollama/registry.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

enum class FusionMode {
    None,
    WeightMerge,   // Pattern 1: Load-time on-the-fly weight interpolation (linear / slerp)
    LogitEnsemble, // Pattern 3a: Weighted sum of per-model logits/logprobs
    ProxyTuning,   // Pattern 3b: L_base + alpha * (L_expert - L_anti_expert)
    MoA,           // Pattern 6a: Mixture-of-Agents (proposers -> aggregator)
    ThinkRelay,    // Pattern 6b: Reasoner <think> -> Writer answer
};

struct FusionConfig {
    FusionMode mode = FusionMode::None;
    std::string alias;
    std::vector<std::string> models;

    // Pattern 1: Weight merge
    std::string merge_method = "linear"; // "linear" or "slerp"
    float slerp_t = 0.5f;
    bool slerp_t_explicit = false;
    std::string dense_quant;
    std::string moe_quant;

    // Pattern 3: Logit Ensemble / Proxy Tuning
    std::vector<float> weights;
    float proxy_alpha = 1.0f;
    bool normalize_logprobs = true;

    // Pattern 6: MoA / Think Relay
    std::string aggregator_model;
    uint32_t moa_proposer_max_tokens = 0; // 0 = auto min(max_tokens, 768)
};

FusionMode parse_fusion_mode(std::string_view raw);
std::string fusion_mode_name(FusionMode mode);
FusionConfig parse_fusion_config_json(const JsonValue& obj);
JsonObject fusion_config_to_json(const FusionConfig& cfg);

// Pure math kernels (shared by Weight Merge, Logit Fusion, and unit tests)
void linear_merge_rows_f32(const float* const* sources,
                           const float* weights,
                           size_t n_sources,
                           size_t n_elements,
                           float* out);

void slerp_rows_f32(const float* a,
                    const float* b,
                    float t,
                    size_t n_rows,
                    size_t n_cols,
                    float* out);

void fuse_logits_step(const std::vector<const float*>& model_logits,
                      const std::vector<size_t>& model_vocabs,
                      const std::vector<float>& weights,
                      bool normalize_logprobs,
                      std::vector<float>& out_logits);

// Pattern 3: Token-level Logit Ensembling & Proxy Tuning
class LogitFusionEngine final : public InferenceEngine {
public:
    LogitFusionEngine(FusionConfig cfg,
                      std::vector<std::shared_ptr<InferenceEngine>> engines);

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

    bool is_eog_token(uint32_t token_id) const override;
    std::string inspect_report() const override;
    EngineTelemetry telemetry_snapshot() const override;
    void clear_prefix_cache() const override;
    void cancel_active_requests() const override;
    void request_abort_async_safe() noexcept override;
    void request_shutdown() override;

private:
    FusionConfig cfg_;
    std::vector<std::shared_ptr<InferenceEngine>> engines_;
    std::vector<float> effective_weights_;
    std::vector<bool> engine_opens_think_;
    bool has_mixed_think_engines_ = false;
    ModelMetadata metadata_;
    size_t eff_vocab_ = 0;
    size_t out_vocab_ = 0;
    std::atomic<bool> abort_requested_{false};

    mutable std::mutex telem_mtx_;
    mutable bool active_ = false;
    mutable SlotPhase phase_ = SlotPhase::Idle;
    mutable size_t cur_prompt_tokens_ = 0;
    mutable size_t cur_gen_tokens_ = 0;
    mutable size_t cur_decode_tokens_ = 0;
    mutable std::chrono::steady_clock::time_point t_req_start_{};
    mutable std::chrono::steady_clock::time_point t_decode_start_{};
    mutable uint64_t total_requests_ = 0;
    mutable uint64_t total_prompt_tokens_ = 0;
    mutable uint64_t total_completion_tokens_ = 0;
    mutable double last_prefill_tps_ = 0.0;
    mutable double last_prefill_ms_ = 0.0;
    mutable double last_decode_tps_ = 0.0;
};

// Pattern 6: Cross-Architecture Multi-Stage Orchestration (Think Relay & Mixture-of-Agents)
class OrchestratedFusionEngine final : public InferenceEngine {
public:
    using EngineAcquireFn = std::function<std::shared_ptr<InferenceEngine>(const std::string& model_id)>;

    OrchestratedFusionEngine(FusionConfig cfg,
                             EngineAcquireFn acquire_fn,
                             const ModelMetadata& primary_meta_hint = {});

    const ModelMetadata& metadata() const override { return metadata_; }
    std::vector<uint32_t> tokenize(std::string_view text, bool add_bos = false) const override;
    std::string detokenize(const std::vector<uint32_t>& ids, bool skip_special = true) const override;
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const JsonArray& tools = {},
                            bool add_generation_prompt = true) const override;
    ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override;
    std::vector<std::string> default_stop_sequences() const override;

    bool uses_chat_orchestration() const override { return true; }

    GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const override;

    GenerationResult generate_chat(
        const std::vector<ChatMessage>& messages,
        const JsonArray& tools,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const override;

    std::string inspect_report() const override;
    EngineTelemetry telemetry_snapshot() const override;

private:
    GenerationResult run_think_relay(
        const std::vector<ChatMessage>& messages,
        const JsonArray& tools,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token) const;

    GenerationResult run_moa(
        const std::vector<ChatMessage>& messages,
        const JsonArray& tools,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token) const;

    FusionConfig cfg_;
    EngineAcquireFn acquire_fn_;
    ModelMetadata metadata_;
    mutable std::mutex telem_mtx_;
    mutable std::weak_ptr<InferenceEngine> active_sub_engine_;
    mutable bool active_running_ = false;
    mutable int32_t last_gpu_layers_ = 0;
    mutable bool has_seen_gpu_layers_ = false;
    mutable double last_decode_tps_ = 0.0;
    mutable double last_prefill_tps_ = 0.0;
    mutable double last_prefill_ms_ = 0.0;
    mutable double cur_turn_completed_prefill_ms_ = 0.0;
    mutable uint64_t cur_turn_stage_base_requests_ = 0;
};

std::shared_ptr<InferenceEngine> create_registry_fusion_engine(
    ModelRegistry& registry,
    const FusionConfig& cfg,
    const EngineLoadOptions& base_load_opts = {});

std::shared_ptr<InferenceEngine> create_standalone_fusion_engine(
    const FusionConfig& cfg,
    const EngineLoadOptions& base_load_opts = {});

} // namespace phollama
