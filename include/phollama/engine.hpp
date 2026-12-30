#pragma once

#include "phollama/grammar.hpp"
#include "phollama/json.hpp"
#include "phollama/telemetry.hpp"
#include "phollama/tokenizer.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace phollama {

enum class InferenceMode {
    RecGen,  // Section 2.3.3: Retains ONLY top-level KV^{(L)} after full multi-resolution prefill
    HierGen, // Section 2.3.2: Retains all encoder KV^{(1..L)} and re-encodes generated chunks bottom-up
};

// F4: live <think> interjection (KV hot-splice) control state shared between HTTP control
// endpoints and the active generation loop.
struct InterjectionItem {
    std::string text;
    bool raw = false;
    bool close_think = false;
    bool allow_outside_think = false;
};

inline constexpr std::string_view kLiveInterjectPrefix =
    "[LIVE USER MESSAGE UPDATE - The user sent a new message while you were thinking. "
    "STOP finalizing any draft reply you already planned: you MUST re-evaluate and directly "
    "incorporate or answer this latest user message in your final response (it overrides earlier "
    "details if it changes the question, and adds required new context if it supplements it): ";
inline constexpr std::string_view kLiveInterjectSuffix = "]";

inline std::string format_live_interjection(std::string_view text) {
    std::string out;
    out.reserve(kLiveInterjectPrefix.size() + text.size() + kLiveInterjectSuffix.size() + 2);
    out.push_back('\n');
    out.append(kLiveInterjectPrefix);
    out.append(text);
    out.append(kLiveInterjectSuffix);
    out.push_back('\n');
    return out;
}

struct LiveRequestControl {
    std::atomic<bool> active{true};
    std::atomic<bool> in_think{false};
    std::atomic<bool> think_closed{false};
    std::atomic<uint32_t> queued_count{0};
    std::atomic<uint32_t> applied_count{0};
    std::atomic<size_t> spliced_tokens{0};
    std::mutex mtx;
    std::deque<InterjectionItem> queue;

    void enqueue(InterjectionItem item) {
        std::lock_guard<std::mutex> lk(mtx);
        queue.push_back(std::move(item));
        queued_count.fetch_add(1u, std::memory_order_release);
    }

    size_t drain(std::vector<InterjectionItem>& out) {
        std::lock_guard<std::mutex> lk(mtx);
        if (queue.empty()) return 0;
        const size_t n = queue.size();
        out.reserve(out.size() + n);
        while (!queue.empty()) {
            out.push_back(std::move(queue.front()));
            queue.pop_front();
        }
        return n;
    }

    bool has_pending() {
        std::lock_guard<std::mutex> lk(mtx);
        return !queue.empty();
    }
};

// F6: compiler / LSP in-turn KV checkpoint and rewind controller.
struct InTurnRewindCommand {
    size_t target_kv_pos = 0;
    size_t target_gen_idx = 0;
    std::string diagnostic_hint;
    int32_t banned_first_token = -1;
};

struct InTurnTokenRecord {
    size_t gen_idx = 0;
    size_t kv_pos = 0;
    uint32_t token_id = 0;
    size_t end_raw_bytes = 0;
};

struct InTurnRewindController {
    std::atomic<bool> has_pending_rewind{false};
    std::atomic<uint32_t> rewind_count{0};
    uint32_t max_rewinds = 3;

    std::mutex mtx;
    std::vector<InTurnTokenRecord> records;
    InTurnRewindCommand pending_cmd;
    bool cmd_ready = false;

    void record_step(size_t gen_idx, size_t kv_pos, uint32_t token_id, size_t end_raw_bytes = 0) {
        std::lock_guard<std::mutex> lk(mtx);
        while (!records.empty() && records.back().gen_idx >= gen_idx) {
            records.pop_back();
        }
        records.push_back({gen_idx, kv_pos, token_id, end_raw_bytes});
    }

    void truncate_to(size_t gen_count) {
        std::lock_guard<std::mutex> lk(mtx);
        while (!records.empty() && records.back().gen_idx >= gen_count) {
            records.pop_back();
        }
    }

    bool lookup_kv_pos(size_t gen_idx, size_t& out_kv_pos, int32_t* out_token_at = nullptr) const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mtx));
        for (size_t i = records.size(); i-- > 0;) {
            if (records[i].gen_idx == gen_idx) {
                out_kv_pos = records[i].kv_pos;
                if (out_token_at) *out_token_at = static_cast<int32_t>(records[i].token_id);
                return true;
            }
        }
        return false;
    }

    bool lookup_by_raw_byte(size_t raw_byte_offset,
                            size_t& out_gen_idx,
                            size_t& out_kv_pos,
                            int32_t& out_first_tok,
                            size_t& out_aligned_raw_bytes) const {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(mtx));
        if (records.empty()) return false;
        if (raw_byte_offset == 0 || records.front().end_raw_bytes > raw_byte_offset) {
            out_gen_idx = records.front().gen_idx;
            out_kv_pos = records.front().kv_pos;
            out_first_tok = static_cast<int32_t>(records.front().token_id);
            out_aligned_raw_bytes = 0;
            return true;
        }
        for (size_t i = records.size(); i-- > 0;) {
            if (records[i].end_raw_bytes <= raw_byte_offset) {
                out_gen_idx = records[i].gen_idx + 1;
                out_kv_pos = records[i].kv_pos + 1;
                out_aligned_raw_bytes = records[i].end_raw_bytes;
                out_first_tok = (i + 1 < records.size())
                                    ? static_cast<int32_t>(records[i + 1].token_id)
                                    : -1;
                return true;
            }
        }
        return false;
    }

    bool request_rewind(InTurnRewindCommand cmd) {
        std::lock_guard<std::mutex> lk(mtx);
        if (rewind_count.load(std::memory_order_acquire) >= max_rewinds) {
            return false;
        }
        pending_cmd = std::move(cmd);
        cmd_ready = true;
        has_pending_rewind.store(true, std::memory_order_release);
        return true;
    }

    bool poll_rewind(InTurnRewindCommand& out) {
        if (!has_pending_rewind.load(std::memory_order_acquire)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (!cmd_ready) {
            has_pending_rewind.store(false, std::memory_order_release);
            return false;
        }
        out = std::move(pending_cmd);
        cmd_ready = false;
        has_pending_rewind.store(false, std::memory_order_release);
        rewind_count.fetch_add(1u, std::memory_order_release);
        while (!records.empty() && records.back().gen_idx >= out.target_gen_idx) {
            records.pop_back();
        }
        return true;
    }
};

// F7: Git-style KV branch metadata and squash-merge outcome.
struct KvBranchSnapshotInfo {
    std::string branch_id;
    std::string parent_branch;
    std::string model_id;
    size_t fork_cursor = 0;
    size_t token_count = 0;
    size_t physical_kv_cells = 0;
    bool resident_in_vram = false;
    int32_t seq_id = -1;
};

struct KvSquashMergeResult {
    bool ok = false;
    std::string error;
    size_t target_cursor_before = 0;
    size_t target_cursor_after = 0;
    size_t spliced_summary_tokens = 0;
    size_t discarded_intermediate_tokens = 0;
    size_t recomputed_parent_tokens = 0;
    bool source_deleted = false;
};

// F5: idle KVzip autonomous compression telemetry.
struct IdleKvCompressResult {
    size_t sequences_compressed = 0;
    size_t cells_before = 0;
    size_t cells_after = 0;
    size_t bytes_saved = 0;
    bool preempted = false;
};

struct SamplingParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
    uint32_t top_k = 40;
    bool omit_top_p = false;
    bool omit_top_k = false;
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
    bool enable_answer_room = true;       // Default true: reserves answer_room_tokens (or auto 25% of max_tokens) for post-think output
    uint32_t answer_room_tokens = 0;      // Explicit answer room token reserve (0 = auto when enabled)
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

    // F4: live <think> interjection controller (KV hot-splice).
    std::shared_ptr<LiveRequestControl> live_control;

    // F6: compiler / LSP in-turn KV checkpoint and rewind controller.
    std::shared_ptr<InTurnRewindController> rewind_control;

    // F7: optional Git-style KV branch binding for this generation.
    std::string kv_branch_id;

    // F9: training-free continuous concept space reasoning (Soft Thinking).
    bool enable_soft_thinking = false;
    uint32_t soft_thinking_max_topk = 8;
    float soft_thinking_top_p = 0.95f;
    float soft_thinking_min_p = 0.02f;
    float soft_thinking_temperature = 0.6f;
    float soft_thinking_entropy_threshold = 0.06f;
    uint32_t soft_thinking_cold_stop_patience = 10;
    bool soft_thinking_cold_stop_close = true;
};

inline size_t compute_desired_answer_room_tokens(bool enable_answer_room,
                                                 uint32_t answer_room_tokens,
                                                 int32_t reasoning_budget_tokens,
                                                 size_t eff_max_tokens,
                                                 uint32_t requested_max_tokens,
                                                 size_t wrapup_tokens_len) {
    if (answer_room_tokens > 0) {
        size_t desired = answer_room_tokens;
        if (eff_max_tokens < requested_max_tokens && eff_max_tokens >= 16) {
            desired = std::min<size_t>(desired, eff_max_tokens / 2u);
        }
        return desired;
    }
    if (!enable_answer_room || eff_max_tokens < 16 || reasoning_budget_tokens == 0) {
        return 0;
    }
    const size_t auto_room =
        (eff_max_tokens >= 256)
            ? std::min<size_t>(std::max<size_t>(224u, eff_max_tokens / 4u), eff_max_tokens / 2u)
            : std::max<size_t>(4u, eff_max_tokens / 4u);
    if (reasoning_budget_tokens > 0) {
        const size_t need_for_budget =
            static_cast<size_t>(reasoning_budget_tokens) + wrapup_tokens_len + 4u;
        if (need_for_budget <= eff_max_tokens) {
            return 0;
        }
    }
    return auto_room;
}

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

    // F4: live <think> interjection telemetry
    size_t interjections_applied = 0;
    size_t interjected_tokens = 0;

    // F5: KVzip compression hit telemetry
    bool kvzip_compressed_hit = false;
    size_t kvzip_physical_cells = 0;

    // F6: compiler / LSP in-turn rewind telemetry
    size_t code_rewinds = 0;
    size_t code_rewind_tokens_discarded = 0;
    size_t code_checks_run = 0;
    bool code_verified = false;

    // F7: Git-style KV branch hit telemetry
    bool kv_branch_hit = false;
    std::string kv_branch_id;

    // F9: Soft Thinking continuous concept space telemetry
    size_t soft_thinking_steps = 0;
    double soft_thinking_mean_entropy = 0.0;
    bool soft_thinking_converged = false;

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
    bool n_parallel_explicit = false; // True when n_parallel was explicitly requested via CLI or Engine Config
    std::string model_alias;

    // Cross-Slot Radix Prefix KV Cache & KV Cache Quantization
    std::string cache_type_k = "f16"; // f32, f16, bf16, q8_0, q5_1, q5_0, q4_1, q4_0, iq4_nl, f8_e4m3
    std::string cache_type_v = "f16";
    uint32_t radix_cache_sequences = 16; // Virtual Radix snapshot sequence slots in unified KV pool (0 = active/idle slots only)

    // Speculative Decoding (Built-In MTP Self-Speculative, Draft GGUF Model & Zero-Weight N-gram Lookup)
    bool enable_mtp = true;           // Auto-use built-in MTP head (e.g. qwen4exp) when present
    bool mtp_auto_disabled_for_ram = false; // True only when smart-load auto-disabled in-graph MTP for <=24 GiB RAM
    bool moe_cache_aware_auto_suppressed = false; // True only when smart-load auto-suppressed --moe-cache-aware due to pre-clamp L1 >= 45%
    uint64_t auto_moe_weight_bytes = 0;           // Total MoE routed weight bytes observed by smart-load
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
    std::string imatrix_path;         // External imatrix (.gguf/.dat/.phsp.json), "auto", "none", or URL
    bool imatrix_auto_fetch = false;  // Allow auto-fetching remote imatrix when PHOLLAMA_IMATRIX_BASE_URL/profile URL is set
    float moe_target_bpw = 0.0f;      // Target average bits-per-weight for sensitivity-based --moe-quant mixed (0 = auto)
    std::string sensitivity_profile;  // Optional built-in profile id or .phsp.json path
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
    bool enable_kvzip_daemon = true;  // F5: idle KVzip autonomous compression and workspace prewarm
    float kvzip_retain_ratio = 0.28f; // F5: fraction of context cells retained by KVzip (0.25-0.33 = 3-4x smaller)
    size_t kvzip_min_tokens = 256;    // F5: minimum sequence length before KVzip compression triggers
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

    // Live KV streaming, dynamic KV growth, and Hadamard-rotated Q4 KV
    bool kv_streaming = false;        // Stream inactive KV layers from pinned host RAM via 2-slot VRAM staging
    int32_t kv_resident_layers = -1;  // Number of KV layers kept resident in VRAM (-1 = 0 when streaming enabled)
    bool kv_grow = false;             // Start with compact KV capacity and grow dynamically up to --ctx-size
    uint32_t kv_grow_init = 0;        // Optional initial per-slot KV capacity for --kv-grow (0 = auto)
    int32_t kv_hadamard = -1;         // -1 = auto (llama.cpp default), 0 = force off, 1 = force on

    // Tiered Virtual KV (NVMe-VKV: QSA pooled-key paging + reversible KVzip 2-level box index)
    std::string kv_virtual_mode = "auto";      // "auto" | "on" | "off" (auto stays inert when KV fits in UMA)
    std::string kv_virtual_dir;                // Directory for .kvblk/.kvidx/.kvman (empty = ~/.cache/phollama/vkv)
    size_t kv_virtual_max_mib = 16384;         // Max NVMe disk budget in MiB
    uint32_t kv_virtual_hot_tokens = 512;      // Resident GPU hot-ring tokens per sequence
    std::string kv_virtual_quant = "hq4_0";    // "hq4_0" | "q8_0" | "asym"
    float kv_virtual_jaccard = 0.85f;          // Adaptive refresh Jaccard overlap threshold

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
    bool supports_vision = false;
    bool uses_xml_tool_calls = false;
    bool uses_tool_response_tag = false;
    bool chat_template_has_think = true;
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

    // F5: idle KVzip autonomous compression & proactive workspace token prewarming hooks.
    virtual IdleKvCompressResult compress_idle_kv(float retain_ratio,
                                                  size_t min_tokens,
                                                  const std::shared_ptr<std::atomic<bool>>& cancel_flag) const;
    virtual size_t prewarm_workspace_tokens(const std::vector<uint32_t>& file_tokens,
                                            const std::shared_ptr<std::atomic<bool>>& cancel_flag) const;

    // F7: Git-style KV context branch / fork / rewind / squash-merge operations.
    virtual bool kv_branch_create(const std::string& branch_id,
                                  const std::vector<uint32_t>& tokens,
                                  std::string* err_out = nullptr) const;
    virtual bool kv_branch_fork(const std::string& parent_id,
                                const std::string& child_id,
                                int64_t at_token,
                                KvBranchSnapshotInfo* out_info = nullptr,
                                std::string* err_out = nullptr) const;
    virtual bool kv_branch_rewind(const std::string& branch_id,
                                  size_t to_token,
                                  size_t* out_new_tokens = nullptr,
                                  std::string* err_out = nullptr) const;
    virtual KvSquashMergeResult kv_branch_squash_merge(const std::string& source_id,
                                                       const std::string& target_id,
                                                       const std::vector<uint32_t>& summary_tokens,
                                                       bool delete_source,
                                                       bool prefill_now) const;
    virtual bool kv_branch_delete(const std::string& branch_id) const;
    virtual bool kv_branch_get(const std::string& branch_id,
                               KvBranchSnapshotInfo& out_info,
                               std::vector<uint32_t>* out_tokens = nullptr) const;
    virtual std::vector<KvBranchSnapshotInfo> kv_branch_list() const;

protected:
    struct FallbackBranchRecord {
        KvBranchSnapshotInfo info;
        std::vector<uint32_t> tokens;
    };
    mutable std::mutex fallback_branch_mtx_;
    mutable std::unordered_map<std::string, FallbackBranchRecord> fallback_branches_;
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

// Disaggregated prefill/decode GPU role assignment plan.
struct GpuRolePlan {
    bool disaggregated = false;
    int32_t prefill_gpu = -1;
    int32_t decode_gpu = -1;
    int32_t effective_main_gpu = 0;
    std::string note;
};

GpuRolePlan resolve_gpu_role_assignment(int32_t prefill_gpu,
                                        int32_t decode_gpu,
                                        int32_t main_gpu,
                                        const std::vector<int32_t>& gpu_indices,
                                        int32_t total_gpus);

// Pure invariant helpers for MoE/prefill tuning flags (shared by engine and verification tests).
int32_t effective_prefill_skip_tail_layers(int32_t requested, int32_t n_layers);
size_t compute_pinned_arena_budget_bytes(float requested_gib, size_t total_ram_bytes, size_t avail_ram_bytes);
float compute_adapt_mid_share(float base_share, double occupancy, double hit_rate_ema);

// Pure invariant helpers for Live KV streaming and dynamic KV growth.
struct KvStreamingPlan {
    bool enabled = false;
    int32_t resident_layers = 0;
    int32_t streamed_layers = 0;
    uint64_t vram_kv_bytes = 0;
    uint64_t host_kv_bytes = 0;
    uint64_t stage_kv_bytes = 0;
};

KvStreamingPlan compute_kv_streaming_plan(bool streaming,
                                          int32_t req_resident_layers,
                                          int32_t n_kv_layers,
                                          uint64_t total_kv_bytes);

uint32_t compute_kv_grow_initial_ctx(uint32_t max_total_ctx,
                                     uint32_t target_batch,
                                     uint32_t req_init_total_ctx);

uint32_t compute_kv_grow_next_ctx(uint32_t cur_ctx,
                                  uint32_t needed_ctx,
                                  uint32_t max_ctx);

// True for aggressive 2-bit / 1-bit MoE quantization modes that are prone to
// repetition loops when sampling penalties and min_p are left completely disabled.
bool is_low_bit_moe_quant(std::string_view moe_quant);

// Apply safe anti-loop sampling defaults for low-bit MoE quantizations without
// overriding explicit non-neutral model defaults.
void apply_low_bit_moe_sampling_guard(ModelSamplingDefaults& d, std::string_view moe_quant);

std::string format_bytes_human(size_t bytes);

} // namespace phollama
