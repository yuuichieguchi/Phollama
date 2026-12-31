#pragma once

#include "phollama/engine.hpp"
#include "phollama/kv_disk_cache.hpp"
#include "phollama/nvme_kv_store.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(PHOLLAMA_HAS_LLAMACPP)
struct llama_model;
struct llama_context;
struct llama_vocab;
struct llama_sampler;
struct llama_batch_ext;
struct ggml_tensor;
struct ggml_backend_device;
typedef struct ggml_backend_device* ggml_backend_dev_t;
#endif
#if defined(PHOLLAMA_HAS_MTMD)
struct mtmd_context;
#endif

namespace phollama {
class MoeCoactivationTracker;
class KvSpillStore;
class NvmeKvStore;
class VkvWorkingSetTracker;

struct TokenProb {
    int32_t id = 0;
    float p = 0.0f;
};

struct ImatrixCollectResult {
    size_t n_tensors = 0;
    size_t n_moe_tensors = 0;
    int32_t chunks_processed = 0;
    double ppl = 0.0;
};

struct PerplexityEvalResult {
    double ppl = 0.0;
    double mean_nll = 0.0;
    double mean_kld = -1.0;
    double top1_match_pct = -1.0;
    size_t evaluated_tokens = 0;
    int32_t chunks_processed = 0;
    double elapsed_sec = 0.0;
};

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

    bool eval_next_logits(const std::vector<uint32_t>& context_tokens,
                          std::vector<float>& logits_out,
                          double* step_ms_out = nullptr,
                          size_t* cached_tokens_out = nullptr,
                          const std::atomic<bool>* cancel_flag = nullptr) const override;

    bool is_eog_token(uint32_t token_id) const override;
    bool supports_vision() const override;
    GenerationResult generate_multimodal(
        const std::string& prompt_text,
        const std::vector<MediaAttachment>& media,
        const SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token = nullptr) const override;

#if defined(PHOLLAMA_HAS_LLAMACPP)
    const llama_vocab* raw_vocab() const { return vocab_; }
#endif

    std::string inspect_report() const override;
    JsonObject kv_runtime_stats_json() const;
    EngineTelemetry telemetry_snapshot() const override;

    ImatrixCollectResult collect_imatrix_to_gguf(
        const std::string& text,
        const std::string& out_path,
        const std::string& dataset_label,
        int32_t chunk_size = 512,
        int32_t max_chunks = 0) const;

    PerplexityEvalResult evaluate_perplexity(
        const std::string& text,
        int32_t chunk_size = 512,
        int32_t max_chunks = 0,
        const std::string& save_logits_path = "",
        const std::string& ref_logits_path = "") const;

    void request_abort_async_safe() noexcept override;
    void request_shutdown() override;

    // Clears cached prefix KV states across all active/idle slots and virtual Radix cache nodes
    void clear_prefix_cache() const override;
    void cancel_active_requests() const override;

    // Returns number of resident virtual Radix KV cache snapshots
    size_t radix_cache_entry_count() const;

    // F5: idle KVzip autonomous compression & proactive workspace token prewarming
    IdleKvCompressResult compress_idle_kv(
        float retain_ratio,
        size_t min_tokens,
        const std::shared_ptr<std::atomic<bool>>& cancel_flag) const override;
    size_t prewarm_workspace_tokens(
        const std::vector<uint32_t>& file_tokens,
        const std::shared_ptr<std::atomic<bool>>& cancel_flag) const override;

    // F7: Git-style KV context branch / fork / rewind / squash-merge
    bool kv_branch_create(const std::string& branch_id,
                          const std::vector<uint32_t>& tokens,
                          std::string* err_out = nullptr) const override;
    bool kv_branch_fork(const std::string& parent_id,
                        const std::string& child_id,
                        int64_t at_token,
                        KvBranchSnapshotInfo* out_info = nullptr,
                        std::string* err_out = nullptr) const override;
    bool kv_branch_rewind(const std::string& branch_id,
                          size_t to_token,
                          size_t* out_new_tokens = nullptr,
                          std::string* err_out = nullptr) const override;
    KvSquashMergeResult kv_branch_squash_merge(const std::string& source_id,
                                               const std::string& target_id,
                                               const std::vector<uint32_t>& summary_tokens,
                                               bool delete_source,
                                               bool prefill_now) const override;
    bool kv_branch_delete(const std::string& branch_id) const override;
    bool kv_branch_get(const std::string& branch_id,
                       KvBranchSnapshotInfo& out_info,
                       std::vector<uint32_t>* out_tokens = nullptr) const override;
    std::vector<KvBranchSnapshotInfo> kv_branch_list() const override;

private:
    EngineLoadOptions opts_;
    ModelMetadata metadata_;

#if defined(PHOLLAMA_HAS_LLAMACPP)
    struct ActiveRequest;

    struct DraftProposal {
        int32_t token = 0;
        bool is_point_mass = true;
        float q_selected = 1.0f;
        std::vector<TokenProb> q_probs; // Populated for stochastic speculative sampling (sorted ascending by id)
        int32_t tree_parent = -1;       // -1 = linear chain; >= 0 = parent index in submitted_tokens [0..15]
        int32_t tree_depth = 1;         // depth relative to root anchor (0)
        int32_t sibling_round = 0;      // sequential without-replacement sampling round among siblings at parent
        float pred_raw_gain = 0.0f;     // uncalibrated expected accepted-token gain for kappa calibration
        uint8_t sel_rank = 0;           // greedy selection rank in StochTree (1..3 = bucket-4 head, 4..7 = bucket-8 tail)
    };

    struct MultimodalSegment {
        bool is_media = false;
        bool use_non_causal = false;
        size_t cell_start = 0;         // start index in req->prompt (cell/token space)
        size_t cell_count = 0;         // number of cells (text tokens or media embedding rows)
        int32_t pos_start = 0;         // RoPE temporal position at segment start
        int32_t pos_count = 0;         // RoPE temporal positions consumed (P <= N for M-RoPE, P == N for text)
        std::vector<float> embd;       // media only: cell_count * n_embd_inp_ floats
        std::vector<std::array<int32_t, 4>> pos4; // media only: exact 4D M-RoPE or 1D positions per row
    };

    struct RadixEntry {
        int32_t seq_id = -1;
        std::vector<uint32_t> tokens;
        std::vector<int32_t> cell_next_pos; // empty for pure-text entries
        uint64_t last_used_tick = 0;
        size_t physical_cells = 0;       // 0 means uncompressed (tokens.size())
        bool is_kvzip_compressed = false;
        bool has_vkv_cold = false;
        uint32_t vkv_cold_seq_id = 0;
        uint32_t vkv_demoted_blocks = 0;
    };

    struct BranchRecord {
        KvBranchSnapshotInfo info;
        std::vector<uint32_t> tokens;
        std::vector<uint8_t> ctx_blob;   // optional spilled snapshot when branch seq_ids are exhausted
        uint64_t last_used_tick = 0;
    };

    struct SchedulerTask;

    struct HybridRadixEntry {
        uint64_t entry_id = 0;
        std::vector<uint32_t> tokens;
        std::vector<int32_t> cell_next_pos; // empty for pure-text entries
        std::vector<uint8_t> ctx_blob;
        std::vector<float> mtp_pending_h;
        std::vector<uint8_t> mtp_blob;
        std::vector<uint8_t> dflash_blob;
        size_t dflash_kv_min_pos = 0;
        bool has_dflash_state = false;
        VkvSnapshotHandle vkv_snapshot;
        uint64_t last_used_tick = 0;
    };

    struct Slot {
        int32_t seq_id = 0;
        std::vector<uint32_t> cached_tokens;
        std::vector<int32_t> cached_cell_next_pos; // empty for pure-text slots
        std::vector<uint32_t> draft_cached_tokens;
        std::shared_ptr<ActiveRequest> req;
        size_t prompt_cursor = 0;
        size_t n_pos = 0;
        bool prefill_done = false;
        bool has_next_token = false;
        int32_t next_token = 0;
        llama_sampler* sampler = nullptr;
        llama_sampler* filter_sampler = nullptr; // Pre-selector filter chain for exact stochastic speculative verification
        std::mt19937_64 spec_rng{12345};
        size_t max_stop_len = 0;
        std::string pending;
        std::string emitted_text;
        std::string raw_generated;
        uint32_t generated_count = 0;
        uint32_t decoded_count = 0;
        int32_t last_emitted_tok = 0;
        bool stop_triggered = false;
        uint32_t adaptive_draft_cap = 0;
        bool dspark_synced = true;
        size_t dspark_kv_min_pos = 0;
        bool pending_modular_compose = false; // F8: try CacheBlend composition before normal prefill

        // Built-in MTP draft state & fused catchup+step0 cache
        std::vector<float> mtp_pending_h;
        size_t mtp_pos = 0;
        bool mtp_kv_synced = true;
        bool mtp_step0_cached = false;
        bool mtp_prop0_ready = false;
        int32_t mtp_prop0_input_tok = -1;
        size_t mtp_prop0_pos = 0;
        int32_t mtp_prop0_tok = 0;
        float mtp_prop0_conf = 0.0f;
        bool mtp_prop0_is_point_mass = true;
        float mtp_prop0_q_selected = 1.0f;
        std::vector<TokenProb> mtp_prop0_q_probs;
        std::vector<float> mtp_prop0_next_h;

        // O(1) incremental rolling-hash suffix table & adaptive precision gate for N-gram speculation
        static constexpr size_t kNgramBuckets = 1024;
        struct NgramBucket {
            uint32_t pos[4] = {0, 0, 0, 0};
            uint8_t count = 0;
            uint8_t head = 0;
        };
        std::vector<NgramBucket> ngram_buckets;
        size_t ngram_indexed_len = 0;
        uint64_t ngram_prefix_sig = 0;
        uint32_t ngram_consec_rejects = 0;
        uint32_t ngram_hit_streak = 0;
        bool last_draft_was_pure_ngram = false;

        // Thinking budget state
        bool in_think = false;
        bool saw_think_open = false;
        bool think_closed = false;
        bool budget_wrapup_injected = false;
        bool suppress_think_open = false;
        bool penalties_reset_after_think = false;
        bool prev_was_harmony_ctrl = false;
        size_t think_open_end_offset = 0;
        size_t thinking_tokens = 0;
        std::deque<int32_t> forced_tokens;
        std::deque<uint8_t> forced_is_silent;       // F6: silent diagnostic hint tokens (not emitted to user/sampler)
        std::deque<uint8_t> forced_is_interjection; // F4: live user interjection tokens
        bool next_token_is_silent = false;
        size_t extra_token_allowance = 0;           // F4/F6: spliced tokens excluded from max_tokens
        int32_t one_shot_banned_token = -1;         // F6: masked after rewind hint completes
        std::vector<uint32_t> wrapup_tokens_pretokenized;

        // F5: active KVzip prefix tracking
        bool using_kvzip_prefix = false;
        size_t kvzip_prefix_physical_cells = 0;
        size_t kvzip_prefix_logical_len = 0;
        bool pending_vkv_cold_recall = false;
        uint32_t vkv_cold_seq_id = 0;

        // F7: active KV branch binding
        std::string bound_branch_id;
        bool kv_branch_hit = false;

        // F9: Soft Thinking continuous concept space state
        bool has_next_soft_embd = false;
        std::vector<float> next_soft_embd;
        uint32_t soft_low_entropy_streak = 0;
        bool soft_saw_branching = false;
        bool soft_thinking_converged = false;
        size_t soft_diverged_pos = SIZE_MAX;
        double soft_entropy_accum = 0.0;
        size_t soft_steps = 0;

        std::chrono::steady_clock::time_point t_start;
        std::chrono::steady_clock::time_point t_after_prefill;

        // Throughput-aware adaptive speculative controller & deferred batched MTP catchup
        double spec_ema_ms_per_tok = 0.0;
        double spec_ema_step_ms = 0.0;
        double spec_ema_toks = 0.0;
        double nospec_ema_ms_per_tok = 0.0;
        double spec_acc_ema = 0.75;
        uint32_t spec_steps_in_window = 0;
        uint32_t spec_baseline_probes_left = 0;
        uint32_t spec_pause_remaining = 0;
        uint32_t spec_pause_length = 24;
        std::array<double, 16> dflash_depth_acc_ema = {
            0.72, 0.68, 0.65, 0.62, 0.60, 0.58, 0.56, 0.54,
            0.52, 0.50, 0.48, 0.46, 0.44, 0.42, 0.40, 0.38
        };
        double dflash_draft_ms_ema = 0.0;
        double dflash_t0_ms_ema = 0.0;
        double dflash_c_rel_ema = 0.0;
        double dflash_tree_pred_ema = 0.0;
        double dflash_tree_acc_ema = 0.0;
        double dflash_tree_head_pred_ema = 0.0;
        double dflash_tree_head_acc_ema = 0.0;
        double dflash_tree_tail_pred_ema = 0.0;
        double dflash_tree_tail_acc_ema = 0.0;
        uint32_t dflash_tree_steps = 0;
        uint32_t dflash_b4_last_step = 0;
        uint32_t dflash_b8_last_step = 0;
        double dflash_tau = 0.0;
        uint32_t dflash_opt_depth = 0;
        uint32_t dflash_last_all_accepted = 0;
        double dflash_obs_low_m = 0.0;
        double dflash_obs_low_ms = 0.0;
        double dflash_obs_high_m = 0.0;
        double dflash_obs_high_ms = 0.0;
        double dflash_last_propose_ms = 0.0;
        uint32_t dflash_cal_steps = 0;
        size_t mtp_deferred_start_pos = 0;
        std::vector<uint32_t> mtp_deferred_toks;
        std::vector<float> mtp_deferred_h;

        uint64_t prof_steps = 0;
        uint64_t prof_tokens_submitted = 0;
        uint64_t prof_tokens_committed = 0;
        uint64_t prof_drafted = 0;
        uint64_t prof_accepted = 0;
        double prof_propose_ms = 0.0;
        double prof_target_submit_ms = 0.0;
        double prof_target_gpu_wait_ms = 0.0;
        double prof_verify_cpu_ms = 0.0;
        double prof_mtp_catchup_ms = 0.0;
        bool prof_in_verify_step = false;
        std::chrono::steady_clock::time_point prof_verify_t0{};
    };

    llama_model* model_ = nullptr;
    mutable llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;

    // Optional built-in MTP draft context sharing model_ weights
    mutable llama_context* mtp_ctx_ = nullptr;
    uint32_t mtp_n_embd_ = 0;
    uint32_t mtp_n_ctx_per_slot_ = 0;
    uint32_t n_rs_seq_ = 0;

    // Optional companion draft GGUF/SafeTensors or native DSpark model for speculative decoding
    llama_model* draft_model_ = nullptr;
    mutable llama_context* draft_ctx_ = nullptr;
    const llama_vocab* draft_vocab_ = nullptr;
    uint32_t draft_n_batch_ = 256;
    uint32_t draft_n_ctx_per_slot_ = 0;
    int32_t draft_dflash_variant_ = -1; // LLAMA_DFLASH_VARIANT_NONE
    bool draft_is_dflash_family_ = false;
    bool draft_is_dspark_ = false;
    bool draft_is_dflash2_ = false;
    bool ple_stream_active_ = false;
    bool dflash_causal_attn_ = false;
    int32_t dflash2_selector_top_k_ = 0;
    bool dspark_sample_from_anchor_ = true;
    bool dspark_use_dev_features_ = false;
    uint32_t dspark_block_size_ = 5;
    uint32_t dspark_swa_win_ = 0;
    int32_t dspark_mask_token_ = 128799;
    uint32_t dspark_n_embd_dec_ = 0;
    uint32_t dspark_n_embd_tgt_ = 0;
    float dspark_p_min_ = 0.30f;
    bool dspark_p_min_explicit_ = false;
    std::vector<int32_t> dspark_target_layer_ids_;
    mutable std::vector<float> dspark_features_scratch_;

    // Persistent storage for tensor_buft_overrides regex patterns (must outlive model load)
    std::vector<std::string> owned_override_patterns_;
    std::vector<ggml_backend_dev_t> gpu_devices_storage_;
    std::vector<ggml_backend_dev_t> prefill_devices_storage_;
    std::vector<float> tensor_split_storage_;
    mutable std::string resolved_mmproj_path_;
    mutable std::string ephemeral_mmproj_path_;
    std::string vision_source_ = "none"; // "external_mmproj", "embedded_safetensors", "none"
    std::string vision_projector_type_;
    bool vision_use_gpu_ = true;
    bool vision_available_ = false;
    std::string lazy_mmproj_path_;
    std::string lazy_vision_model_path_;
    int32_t active_gpu_count_ = 0;
    llama_model* prefill_model_ = nullptr;
    mutable llama_context* prefill_ctx_ = nullptr;
    bool prefill_decode_disaggregated_ = false;
    int32_t effective_prefill_gpu_ = -1;
    int32_t effective_decode_gpu_ = -1;
    mutable uint64_t prefill_disagg_transfers_ = 0;
    mutable uint64_t prefill_disagg_tokens_ = 0;
    bool moe_pinned_host_active_ = false;
    bool is_weight_merge_model_ = false;
    size_t moe_coactivation_seeded_ = 0;

#if defined(PHOLLAMA_HAS_MTMD)
    mtmd_context* ensure_mtmd_ctx() const;
    mutable mtmd_context* mtmd_ctx_ = nullptr;
#endif
    mutable std::mutex mtmd_mutex_;
    mutable std::unique_ptr<KvSpillStore> kv_spill_store_;
    mutable std::unique_ptr<MoeCoactivationTracker> coactivation_tracker_;
    mutable std::shared_ptr<NvmeKvStore> nvme_kv_store_;
    mutable std::unique_ptr<VkvSessionManager> vkv_session_;
    mutable uint64_t kv_spill_writes_ = 0;
    mutable uint64_t kv_spill_reads_ = 0;
    bool kv_virtual_active_ = false;
    bool kv_virtual_is_qsa_ = false;
    mutable size_t vkv_gpu_bytes_actual_ = 0;
    mutable uint64_t vkv_recall_events_ = 0;
    mutable uint64_t vkv_recall_blocks_ = 0;
    mutable uint64_t vkv_recall_us_ = 0;

    std::string chat_template_;
    uint32_t n_slots_ = 1;
    mutable uint32_t n_ctx_total_ = 0;
    uint32_t n_ctx_per_slot_ = 0;
    uint32_t n_ctx_max_total_ = 0;
    uint32_t n_ctx_max_per_slot_ = 0;
    bool kv_grow_enabled_ = false;
    mutable uint32_t kv_grow_events_ = 0;
    bool kv_streaming_active_ = false;
    int32_t kv_resident_layers_actual_ = 0;
    int32_t kv_streamed_layers_actual_ = 0;
    uint32_t kv_rot_k_ = 0;
    uint32_t kv_rot_v_ = 0;
    uint32_t n_batch_ = 512;
    int32_t n_layer_ = 0;
    int32_t n_embd_ = 0;
    int32_t n_embd_inp_ = 0;
    float soft_embd_scale_ = 1.0f;
    int32_t n_head_ = 0;
    int32_t n_head_kv_ = 0;
    uint32_t n_ctx_train_ = 0;
    uint32_t effective_threads_ = 0;
    int32_t effective_gpu_layers_ = 0;
    int32_t effective_type_k_ = 1; // GGML_TYPE_F16
    int32_t effective_type_v_ = 1; // GGML_TYPE_F16
    std::string effective_cache_type_k_str_ = "f16";
    std::string effective_cache_type_v_str_ = "f16";
    bool supports_partial_seq_rm_ = true;
    bool supports_spec_rollback_ = true;
    bool l1_self_spec_enabled_ = false;
    uint32_t l1_self_spec_draft_max_ = 12u;
    bool moe_offload_active_ = false;
    size_t effective_moe_cache_bytes_ = 0;
    std::string load_mode_str_ = "auto";
    std::string lazy_mode_str_ = "auto";
    std::string mmap_cache_path_;
    bool mmap_cache_hit_ = false;

    mutable std::mutex sched_mutex_;
    mutable std::condition_variable sched_cv_;
    mutable std::condition_variable cache_cv_;
    mutable std::deque<std::shared_ptr<ActiveRequest>> pending_queue_;
    mutable std::vector<Slot> slots_;
    mutable std::vector<int32_t> free_radix_seq_ids_;
    mutable std::vector<int32_t> branch_free_seq_ids_;
    mutable std::unordered_map<std::string, BranchRecord> kv_branches_;
    mutable std::deque<std::shared_ptr<SchedulerTask>> sched_tasks_;
    mutable std::vector<RadixEntry> radix_entries_;
    mutable std::vector<HybridRadixEntry> hybrid_radix_entries_;
    mutable uint64_t next_hybrid_radix_entry_id_ = 1u;
    mutable uint64_t radix_tick_ = 0;
    mutable bool stop_scheduler_ = false;
    mutable bool clear_cache_requested_ = false;
    mutable std::atomic<bool> abort_requested_{false};
    mutable std::mutex telemetry_mutex_;
    mutable EngineTelemetry live_telemetry_;
    mutable std::vector<std::chrono::steady_clock::time_point> slot_t_start_;
    mutable std::vector<std::chrono::steady_clock::time_point> slot_t_after_prefill_;
    mutable std::atomic<size_t> radix_entry_count_atomic_{0};
    mutable std::atomic<size_t> pending_count_atomic_{0};
    size_t radix_capacity_ = 0;
    size_t hybrid_radix_capacity_ = 0;
    size_t hybrid_radix_max_bytes_ = 96ULL * 1024ULL * 1024ULL;
    mutable size_t kv_pool_bytes_ = 0;
    struct AbortContext {
        const std::atomic<bool>* global_abort = nullptr;
        std::atomic<const std::atomic<bool>*> req_cancel{nullptr};
    };
    mutable AbortContext abort_ctx_;
    static bool abort_callback_trampoline(void* user_data);

    struct PrefillEvalProgressContext {
        const LlamaEngine* engine = nullptr;
        std::atomic<bool> active{false};
        std::atomic<int32_t> slot_idx{-1};
        std::atomic<size_t> base_tokens{0};
        std::atomic<size_t> chunk_tokens{0};
        std::atomic<int32_t> n_layers{0};
        bool capture_q = false;
        std::vector<uint32_t> capture_q_wanted_layers;
        std::unordered_map<uint32_t, std::vector<float>> captured_q_by_layer;
    };
    mutable PrefillEvalProgressContext prefill_eval_ctx_;
    static bool prefill_eval_callback_trampoline(::ggml_tensor* t, bool ask, void* user_data);
    std::thread scheduler_thread_;

    struct KvSaveJob {
        std::vector<uint32_t> tokens;
        std::vector<uint8_t> payload;
        bool is_hybrid_recurrent = false;
        bool is_modular_chunk = false; // F8: payload is a sliced chunk blob, tokens are the chunk tokens
        uint32_t orig_start_pos = 0;
        uint16_t hkvd_offset = 0;
        uint16_t hkvd_len = 0;
    };
    mutable std::unique_ptr<KvDiskCache> kv_disk_cache_;
    mutable std::mutex disk_kv_snap_mutex_;
    mutable uint64_t cached_disk_kv_gen_ = 0;
    mutable size_t cached_disk_kv_entries_ = 0;
    mutable size_t cached_disk_kv_bytes_ = 0;
    mutable std::vector<DiskKvEntrySummary> cached_disk_kv_list_;
    mutable std::mutex kv_writer_mutex_;
    mutable std::condition_variable kv_writer_cv_;
    mutable std::deque<KvSaveJob> kv_writer_queue_;
    mutable bool stop_kv_writer_ = false;
    std::thread kv_writer_thread_;
    std::vector<int32_t> turn_end_token_ids_;
    int32_t newline_token_id_ = -1;
    int32_t think_token_id_ = -1;
    int32_t close_think_token_id_ = -1;
    uint64_t model_fingerprint_ = 0;

    void kv_writer_loop() const;
    void enqueue_modular_chunk_save(std::vector<uint32_t> tokens,
                                    uint32_t orig_start_pos,
                                    uint16_t hkvd_offset,
                                    uint16_t hkvd_len,
                                    std::vector<uint8_t> chunk_blob) const;

    // F8: non-prefix modular KV composition (CacheBlend style). Internal sequence ids live in the
    // unified KV pool right after the slot sequences; -1 when the feature is unavailable.
    int32_t mod_scratch_seq_id_ = -1;
    int32_t mod_stage_seq_id_ = -1;
    std::vector<uint32_t> structural_break_tids_;
    mutable std::unique_ptr<ModularKvStore> modular_kv_store_;
    void enqueue_kv_disk_save(std::vector<uint32_t> tokens,
                              std::vector<uint8_t> payload,
                              bool is_hybrid_recurrent) const;
    size_t find_prefill_checkpoint_pos(const std::vector<uint32_t>& prompt) const;

    bool try_grow_kv_context(uint32_t needed_total_ctx) const;
    void refresh_kv_runtime_stats_locked() const;
    void scheduler_loop() const;
    static void build_ple_tail_window(const Slot& sl,
                                      std::vector<int32_t>& ple_window,
                                      size_t reserve_extra);
    static int32_t sample_sparse_residual(const std::vector<TokenProb>& target_p,
                                          const DraftProposal& draft,
                                          std::vector<TokenProb>& residual_scratch,
                                          std::mt19937_64& rng);
    void prefetch_ple_for_slot_next_token(const Slot& sl) const;
    bool dspark_inject_rows(Slot& sl,
                            llama_batch_ext* d_batch,
                            const int32_t* target_bidxs,
                            size_t start_pos,
                            size_t count) const;
    std::vector<DraftProposal> propose_dspark_tokens(Slot& sl,
                                                     llama_batch_ext* draft_batch,
                                                     uint32_t max_draft) const;
    std::vector<DraftProposal> propose_dflash_tokens(Slot& sl,
                                                     llama_batch_ext* draft_batch,
                                                     uint32_t max_draft) const;
    bool mtp_catchup_tokens(Slot& sl,
                            llama_batch_ext* mtp_batch,
                            const uint32_t* toks,
                            size_t n_toks,
                            size_t start_pos,
                            const float* h_rows,
                            bool fuse_next_step0 = false,
                            int32_t next_tok_for_step0 = 0) const;
    bool mtp_catchup_embds(Slot& sl,
                           llama_batch_ext* mtp_batch,
                           const float* embd_rows,
                           const std::array<int32_t, 4>* pos4,
                           size_t n_rows,
                           const float* h_rows,
                           int32_t end_pos) const;
    std::vector<DraftProposal> propose_mtp_tokens(Slot& sl,
                                                  llama_batch_ext* mtp_batch,
                                                  uint32_t max_draft) const;
    std::vector<DraftProposal> propose_l1_self_spec_tokens(Slot& sl,
                                                             llama_batch_ext* l1_batch,
                                                             uint32_t max_draft) const;
    std::vector<DraftProposal> propose_draft_tokens(Slot& sl,
                                                    llama_batch_ext* draft_batch,
                                                    llama_batch_ext* mtp_batch,
                                                    uint32_t max_draft,
                                                    llama_batch_ext* l1_batch = nullptr) const;
#endif
};

inline bool is_redundant_post_think_hybrid_prefix(const std::vector<uint32_t>& existing_tokens,
                                                  const std::vector<uint32_t>& candidate_tokens,
                                                  int32_t think_token_id) {
    if (think_token_id < 0 || existing_tokens.size() < 8) return false;
    if (candidate_tokens.size() <= existing_tokens.size()) return false;
    if (candidate_tokens.size() - existing_tokens.size() > 6) return false;
    if (candidate_tokens[existing_tokens.size()] != static_cast<uint32_t>(think_token_id)) return false;
    return std::equal(existing_tokens.begin(), existing_tokens.end(), candidate_tokens.begin());
}

inline size_t select_hybrid_radix_victim_index(const std::vector<uint64_t>& entry_ids,
                                               const std::vector<uint64_t>& last_used_ticks,
                                               const std::vector<uint64_t>& protected_entry_ids) {
    if (entry_ids.empty() || entry_ids.size() != last_used_ticks.size()) return 0;
    bool have_unprotected = false;
    size_t best_unprotected = 0;
    size_t best_any = 0;
    for (size_t i = 0; i < entry_ids.size(); ++i) {
        if (last_used_ticks[i] < last_used_ticks[best_any]) {
            best_any = i;
        }
        const bool is_prot =
            std::find(protected_entry_ids.begin(), protected_entry_ids.end(), entry_ids[i]) !=
            protected_entry_ids.end();
        if (!is_prot) {
            if (!have_unprotected || last_used_ticks[i] < last_used_ticks[best_unprotected]) {
                best_unprotected = i;
                have_unprotected = true;
            }
        }
    }
    return have_unprotected ? best_unprotected : best_any;
}

} // namespace phollama
