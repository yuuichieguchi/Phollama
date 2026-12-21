#pragma once

#include "phollama/grammar.hpp"
#include "phollama/json.hpp"
#include "phollama/telemetry.hpp"
#include "phollama/tokenizer.hpp"

#include <atomic>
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

    // Thinking Budget & Answer Room controls
    int32_t reasoning_budget_tokens = -1; // -1 = unrestricted, 0 = disabled/immediate close, >0 = max thinking tokens
    bool enable_answer_room = false;      // When true, reserves answer_room_tokens (or 25% of max_tokens) for post-think output
    uint32_t answer_room_tokens = 0;      // Explicit answer room token reserve (0 = auto max(4, max_tokens / 4) when enabled)
    std::string reasoning_budget_message; // Optional wrap-up note injected right before </think>
    bool prompt_opens_think = false;      // True if the formatted prompt ends inside an unclosed <think> block

    // Per-request Speculative Decoding overrides
    bool enable_speculative = true;       // Set false to bypass speculative decoding for this request
    int32_t spec_n_draft = -1;            // -1 = use engine default, 0 = disabled, >0 = max drafted tokens per step
    bool spec_ngram_override = false;     // If true, enables N-gram Prompt Lookup for this request even if off globally

    // Optional per-request cancellation signal (set true when HTTP client disconnects).
    std::shared_ptr<std::atomic<bool>> cancel_flag;

    // F2: entity-grounded constrained decoding of edit-tool arguments (suffix automaton over the
    // real file content + workspace path trie). Active only when `tools_root` is non-empty.
    bool enable_entity_grounding = true;
    std::string tools_root;
    std::string forced_tool_name;
    std::vector<std::string> grounded_edit_tools; // extra tool names that behave like edit_file
};

struct GenerationStats {
    InferenceMode mode = InferenceMode::RecGen;
    size_t prompt_tokens = 0;
    size_t cached_prompt_tokens = 0;
    size_t completion_tokens = 0;
    size_t decode_tokens = 0;
    bool has_decode_tokens = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    size_t global_kv_bytes = 0;
    size_t local_kv_bytes = 0;
    size_t vanilla_equivalent_kv_bytes = 0;
    double kv_reduction_ratio = 1.0;
    bool is_photon = true;
    std::string backend = "photon";
    std::string architecture = "photon";

    // Radix KV, Quantized KV, Speculative Decoding & Thinking Budget telemetry
    bool radix_cache_hit = false;
    bool disk_kv_cache_hit = false;
    std::string kv_cache_type_k = "f16";
    std::string kv_cache_type_v = "f16";
    size_t drafted_tokens = 0;
    size_t accepted_draft_tokens = 0;
    size_t draft_steps = 0;
    size_t thinking_tokens = 0;
    bool thinking_budget_forced_close = false;
    bool hit_context_limit = false;

    // F8: non-prefix modular KV composition (CacheBlend style)
    bool modular_kv_cache_hit = false;
    size_t modular_kv_chunks_matched = 0;
    size_t modular_kv_reused_tokens = 0;
    size_t modular_kv_recomputed_tokens = 0;

    size_t effective_decode_tokens() const {
        return has_decode_tokens ? decode_tokens : completion_tokens;
    }

    double tokens_per_sec() const {
        const size_t n_dec = effective_decode_tokens();
        return (decode_ms > 0.0 && n_dec > 0) ? (static_cast<double>(n_dec) * 1000.0 / decode_ms) : 0.0;
    }

    double draft_acceptance_rate() const {
        return (drafted_tokens > 0)
                   ? (static_cast<double>(accepted_draft_tokens) / static_cast<double>(drafted_tokens))
                   : 0.0;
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
    SafeTensors,
    OllamaManifest,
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

    // Cross-Slot Radix Prefix KV Cache & KV Cache Quantization
    std::string cache_type_k = "f16"; // f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, f8_e4m3
    std::string cache_type_v = "f16";
    uint32_t radix_cache_sequences = 16; // Virtual Radix snapshot sequence slots in unified KV pool (0 = active/idle slots only)

    // Speculative Decoding (Built-In MTP Self-Speculative, Draft GGUF Model & Zero-Weight N-gram Lookup)
    bool enable_mtp = true;           // Auto-use built-in MTP head (e.g. qwen4exp) when present
    std::string draft_model_path;     // Companion draft GGUF model path (empty = none)
    int32_t draft_gpu_layers = -1;    // GPU layers for draft model (-1 = follow main model)
    bool spec_ngram = true;           // Enable zero-weight O(1) suffix-hash N-gram + MTP hybrid speculative decoding
    uint32_t spec_draft_max = 12;     // Maximum tokens drafted per verification step (matches 16-row hardware MMA)
    uint32_t spec_ngram_min = 2;      // Minimum n-gram suffix length for Prompt Lookup
    uint32_t spec_ngram_max = 4;      // Maximum n-gram suffix length for Prompt Lookup

    // Strata-Style Heterogeneous MoE Offloading & Memory Tiering
    bool cpu_moe = false;             // Keep all MoE routed expert FFN tensors on CPU / System RAM
    int32_t n_cpu_moe = 0;            // Keep first N layers' MoE routed experts on CPU (0 = off)
    size_t moe_cache_mib = 0;         // Adaptive GPU VRAM hot-expert cache size in MiB (0 = off)
    bool moe_cache_aware = false;     // Enable cache-aware MoE dynamic routing (Mode 4)
    float moe_cache_cpu_share = 0.5f; // Fraction [0..1] of MoE cache misses computed in-place on CPU in parallel
    std::string moe_quant = "none";   // In-memory MoE expert quantization (none, auto, mixed, q4_0, iq3_xxs, q2_k, q3_k, iq2_s, iq2_xs, iq2_xxs, q2_0)
    std::string dense_quant = "none"; // In-memory dense projection quantization (none, q4_0, q4_k, q8_0)
    bool hyper_fast = false;              // Auto-pair official companion DFlash2/draft + q4_0 dense + q8_0 KV
    bool spec_draft_max_explicit = false; // True when user explicitly passed --spec-draft-max
    std::vector<std::string> tensor_buft_overrides; // Custom <regex>=<buft> tensor placement overrides
    std::string load_mode = "auto";   // auto, mmap, mlock, mmap+mlock, dio, none
    std::string lazy_mode = "auto";   // auto, on, off (on-demand SSD row reads for large lookup tensors)
    bool use_gguf_cache = true;       // Materialize SafeTensors to a content-addressed GGUF cache for mmap/lazy loading
    std::string gguf_cache_dir;       // Custom directory for SafeTensors->GGUF mmap cache (empty = auto)
    bool persist_kv_cache = true;     // Persist KV prefix states on disk across process restarts
    std::string kv_cache_dir;         // Custom directory for persistent .kvcache files (empty = ~/.cache/phollama/kv)
    size_t kv_cache_max_mib = 4096;   // Disk KV cache LRU capacity in MiB (0 = disable disk writes)
    bool enable_modular_kv = true;    // F8: non-prefix modular KV chunk store + CacheBlend composition
    float kv_blend_recompute_ratio = 0.125f; // F8: fraction of each reused chunk recomputed (CacheBlend 10-15%)
    bool warmup = false;              // Run 1-token warmup pass on load

    // Multimodal vision projector (llama.cpp libmtmd)
    std::string mmproj_path;          // Explicit mmproj-*.gguf path (empty = auto-discover if vision_mode on/gpu/cpu)
    std::string vision_mode = "auto"; // auto, on, off, gpu, cpu
    int32_t image_min_tokens = 0;     // 0 = model metadata default
    int32_t image_max_tokens = 0;     // 0 = model metadata default

    // Multi-GPU layer/row splitting & role hints
    std::string split_mode = "layer"; // none, layer, row
    int32_t main_gpu = 0;
    std::vector<int32_t> gpu_indices; // Optional subset of GPU device indices (--gpus 0,1)
    std::string layer_split_spec;     // auto | <cut> | <c1,c2,...> (--layer-split)
    std::vector<float> tensor_split;  // Explicit per-GPU fractions (--tensor-split)
    bool enable_peer_device = false;  // Enable P2P/NVLink peer device hint (--peer-device)
    uint32_t pipeline_windows = 1;    // Pipeline overlap windows for multi-GPU (--pipeline-windows)
    int32_t prefill_gpu = -1;         // Optional GPU role hint for prefill (-1 = unset)
    int32_t decode_gpu = -1;          // Optional GPU role hint for decode (-1 = unset)

    // Tier preset & provider variant selector
    std::string tier;                 // "", compact, balanced, ultra
    std::string provider = "auto";    // auto, unsloth, official, bartowski, mlx

    // Active long-context KV / session spill storage
    std::string kv_spill_dir;         // Directory for active evicted session KV snapshots (empty = disabled)
    size_t kv_spill_max_mib = 4096;   // Max disk bytes for KV spill store in MiB

    // Co-activation expert prefetching & adaptive MoE/prefill controls
    bool moe_adapt_mid = false;              // Adaptive swap tuning at mid VRAM cache occupancy (15-65%)
    float moe_arena_pin_gib = 0.0f;          // Optional pinned RAM arena cap in GiB (0 = default)
    bool moe_coactivation_prefetch = true;   // Track & persist MoE expert co-activation profiles (.phca)
    std::string moe_coactivation_path;       // Optional explicit .phca profile path
    uint32_t prefill_skip_tail_layers = 0;   // Opt-in hint to skip unused tail layers on long prefills

    // On-the-fly load-time weight merging (Pattern 1)
    std::vector<std::string> weight_merge_sources; // If size() >= 2, merge these models on the fly at load time
    std::vector<float> weight_merge_weights;       // Per-source weights for linear merge (empty = uniform 1/N)
    std::string weight_merge_method = "linear";    // "linear" or "slerp"
    float weight_merge_slerp_t = 0.5f;             // SLERP interpolation factor t in [0, 1]
    bool weight_merge_slerp_t_explicit = false;
};

struct ModelSamplingDefaults {
    bool has_temperature = false;
    float temperature = 0.7f;
    bool has_top_p = false;
    float top_p = 0.9f;
    bool has_top_k = false;
    uint32_t top_k = 40;
    bool has_min_p = false;
    float min_p = 0.0f;
    bool has_repeat_penalty = false;
    float repeat_penalty = 1.0f;
    bool has_presence_penalty = false;
    float presence_penalty = 0.0f;
    bool has_frequency_penalty = false;
    float frequency_penalty = 0.0f;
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
    bool uses_xml_tool_calls = false;
    bool uses_tool_response_tag = false;
    ToolCallFormat tool_call_format = ToolCallFormat::Json;
    ModelSamplingDefaults default_sampling;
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

    virtual bool eval_next_logits(const std::vector<uint32_t>& context_tokens,
                                  std::vector<float>& logits_out,
                                  double* step_ms_out = nullptr,
                                  size_t* cached_tokens_out = nullptr,
                                  const std::atomic<bool>* cancel_flag = nullptr) const {
        (void)context_tokens; (void)logits_out; (void)step_ms_out; (void)cached_tokens_out; (void)cancel_flag;
        return false;
    }

    virtual bool is_eog_token(uint32_t token_id) const {
        (void)token_id;
        return false;
    }

    virtual bool supports_vision() const { return false; }

    virtual GenerationResult generate_multimodal(
        const std::string& prompt_text,
        const std::vector<MediaAttachment>& media,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const;

    virtual bool uses_chat_orchestration() const { return false; }

    virtual GenerationResult generate_chat(
        const std::vector<ChatMessage>& messages,
        const JsonArray& tools,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const;

    virtual std::string inspect_report() const = 0;

    virtual EngineTelemetry telemetry_snapshot() const;
    virtual void clear_prefix_cache() const {}
    virtual void cancel_active_requests() const {}

    // Async-signal-safe hint to abort in-flight compute as soon as possible.
    virtual void request_abort_async_safe() noexcept {}

    // Signals any in-flight generation to abort promptly and stop accepting new work.
    virtual void request_shutdown() {}
};

ModelFormat detect_model_format(const std::string& path);
ModelMetadata probe_model_metadata(const std::string& path, const std::string& alias = "");
std::unique_ptr<InferenceEngine> load_engine(const std::string& path, const EngineLoadOptions& opts = {});
std::vector<std::string> supported_backends();
std::vector<std::string> supported_capabilities();
bool has_llamacpp_backend();

// Parse `--layer-split` spec ("auto", "24", or "11,24,36") into normalized per-GPU fractions.
bool parse_layer_split_spec(const std::string& spec,
                            int32_t n_layers,
                            size_t n_gpus,
                            std::vector<float>& out_fractions,
                            std::string& err_out);

// Apply a named tier preset ("compact", "balanced", "ultra") to EngineLoadOptions
// without overwriting fields explicitly supplied by the user.
bool apply_tier_preset(const std::string& tier,
                       EngineLoadOptions& opts,
                       bool moe_quant_explicit,
                       bool dense_quant_explicit,
                       bool cache_k_explicit,
                       bool cache_v_explicit,
                       bool moe_cache_aware_explicit,
                       std::string& err_out);

// True for aggressive 2-bit / 1-bit MoE quantization modes that are prone to
// repetition loops when sampling penalties and min_p are left completely disabled.
bool is_low_bit_moe_quant(std::string_view moe_quant);

// Apply safe anti-loop sampling defaults for low-bit MoE quantizations without
// overriding explicit non-neutral model defaults.
void apply_low_bit_moe_sampling_guard(ModelSamplingDefaults& d, std::string_view moe_quant);

std::string format_bytes_human(size_t bytes);

} // namespace phollama
