#pragma once

#include "phollama/engine.hpp"

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "llama.h"
#endif

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace phollama {

struct OllamaManifestInfo {
    bool is_gguf = false;
    std::string gguf_blob_path;
    std::string store_root;
    std::string model_id;
    std::string config_blob_path;
    std::string template_blob_path;
    std::string params_blob_path;
    std::string system_blob_path;
    std::string file_type;
    uint64_t total_weight_bytes = 0;
    std::map<std::string, std::string> json_blobs; // logical name -> blob path
    std::vector<std::pair<std::string, std::string>> tensor_blobs; // tensor/shard name -> blob path
};

struct DiscoveredOllamaModel {
    std::string id;
    std::string manifest_path;
};

bool is_huggingface_safetensors_dir(const std::string& path);
bool is_ollama_models_root(const std::string& dir_path);
bool parse_ollama_manifest(const std::string& manifest_path,
                           OllamaManifestInfo& out,
                           std::string* err = nullptr);
std::vector<DiscoveredOllamaModel> discover_ollama_models(const std::string& store_root);

ModelMetadata probe_safetensors_metadata(const std::string& path, const std::string& alias = "");
ModelMetadata probe_ollama_manifest_metadata(const std::string& manifest_path, const std::string& alias = "");
void apply_sampling_defaults_from_json(const JsonValue& obj, ModelSamplingDefaults& out);

class VirtualGgufStreamState;

struct VirtualGgufHandle {
    FILE* fp = nullptr;
    std::shared_ptr<VirtualGgufStreamState> state;
    std::string chat_template_override;
    std::string resolved_arch;
    std::string resolved_name;
    uint64_t total_weight_bytes = 0;

    VirtualGgufHandle() = default;
    ~VirtualGgufHandle();
    VirtualGgufHandle(VirtualGgufHandle&& other) noexcept;
    VirtualGgufHandle& operator=(VirtualGgufHandle&& other) noexcept;
    VirtualGgufHandle(const VirtualGgufHandle&) = delete;
    VirtualGgufHandle& operator=(const VirtualGgufHandle&) = delete;

    bool valid() const { return fp != nullptr; }
    FILE* file() const { return fp; }
    void rewind();
    void close();
};

VirtualGgufHandle open_safetensors_as_virtual_gguf(const std::string& path_or_manifest,
                                                   bool verbose = false);

struct CachedGgufInfo {
    std::string gguf_path;
    std::string resolved_arch;
    std::string resolved_name;
    std::string chat_template_override;
    uint64_t total_weight_bytes = 0;
    bool cache_hit = false;
};

CachedGgufInfo materialize_safetensors_gguf_cache(
    const std::string& path_or_manifest,
    const std::string& cache_dir_override = "",
    bool verbose = false);

bool normalize_moe_quant_mode(std::string_view raw, std::string& normalized_out);
bool normalize_dense_quant_mode(std::string_view raw, std::string& normalized_out);
bool is_precision_sensitive_dense_tensor(std::string_view gname, bool is_embd);

std::string format_moe_quant_progress(const std::string& mode,
                                      size_t done_tensors,
                                      size_t total_tensors,
                                      uint64_t src_bytes_done,
                                      uint64_t src_bytes_total,
                                      uint64_t dst_bytes_done,
                                      uint64_t dst_bytes_total,
                                      double elapsed_sec,
                                      size_t max_cols = 0);

std::string select_auto_moe_quant_mode(uint64_t moe_elements,
                                       uint64_t dense_bytes,
                                       uint64_t avail_ram_bytes,
                                       uint64_t total_ram_bytes);

struct ExplicitEngineOptions {
    bool context_size = false;
    bool n_batch = false;
    bool n_parallel = false;
    bool cache_type_k = false;
    bool cache_type_v = false;
    bool moe_quant = false;
    bool dense_quant = false;
    bool hyper_fast = false;
    bool draft_model_path = false;
    bool spec_draft_max = false;
    bool enable_mtp = false;
    bool lazy_mode = false;
    bool cpu_moe = false;
    bool n_cpu_moe = false;
    bool moe_cache_mib = false;
    bool moe_cache_aware = false;
    bool moe_cache_bias = false;
    bool moe_cache_cpu_share = false;
    bool tensor_buft_overrides = false;
    bool kv_virtual_mode = false;
    bool kv_virtual_quant = false;
    bool kv_virtual_hot_tokens = false;
    bool kv_virtual_max_mib = false;
    bool kv_virtual_dir = false;
};

struct SmartLoadTuneResult {
    bool applied = false;
    std::string summary;
};

uint64_t compute_macos_available_ram_bytes(uint64_t total_ram_bytes,
                                           uint64_t page_size,
                                           uint64_t free_count,
                                           uint64_t inactive_count,
                                           uint64_t speculative_count,
                                           uint64_t purgeable_count,
                                           uint64_t internal_page_count,
                                           uint64_t wire_count,
                                           uint64_t compressor_page_count);

struct UmaMoeSafetyClampInput {
    size_t active_moe_bytes = 0;
    uint64_t avail_ram_bytes = 0;
    uint64_t total_ram_bytes = 0;
    uint64_t max_gpu_used_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t gpu_reserve_bytes = 0;
    uint64_t cap_gpu_total_bytes = 0;
};

size_t compute_uma_moe_cache_safe_cap_bytes(const UmaMoeSafetyClampInput& in);

void query_system_ram_bytes(uint64_t& avail_ram_out, uint64_t& total_ram_out);

bool parse_proc_meminfo_bytes(std::string_view meminfo_text,
                              uint64_t& avail_ram_out,
                              uint64_t& total_ram_out);

struct DiscreteGpuMemoryInfo {
    bool has_discrete_gpu = false;
    uint32_t device_count = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t free_vram_bytes = 0;
    std::string primary_device_name;
    std::string primary_backend_name;
};

DiscreteGpuMemoryInfo query_discrete_gpu_memory(const EngineLoadOptions* opts = nullptr);

using LoadProgressSinkFn = std::function<void(std::string_view stage, double progress)>;

class ScopedLoadProgressSink {
public:
    explicit ScopedLoadProgressSink(LoadProgressSinkFn sink);
    ~ScopedLoadProgressSink();
    ScopedLoadProgressSink(const ScopedLoadProgressSink&) = delete;
    ScopedLoadProgressSink& operator=(const ScopedLoadProgressSink&) = delete;
private:
    LoadProgressSinkFn prev_;
};

void report_load_progress(std::string_view stage, double progress);

struct SmartLoadModelHints {
    bool has_moe_info = false;
    bool is_moe = false;
    bool is_compact_quant = false;
    uint64_t ple_weight_bytes = 0;
    uint64_t avail_ram_bytes = 0;
    uint64_t moe_weight_bytes = 0;
    uint64_t kv_q8_bytes_per_token = 0;
    uint64_t discrete_gpu_vram_total_bytes = 0;
    uint64_t discrete_gpu_vram_free_bytes = 0;
    double backing_read_mbps = 0.0;
};

double probe_model_uncached_read_mbps(const std::string& model_path);

SmartLoadTuneResult apply_smart_load_defaults(EngineLoadOptions& lopts,
                                              const ExplicitEngineOptions& explicit_opts,
                                              ModelFormat fmt,
                                              bool is_safetensors_origin,
                                              uint64_t weight_bytes,
                                              uint64_t total_ram_bytes,
                                              std::string_view arch = "");

SmartLoadTuneResult apply_smart_load_defaults(EngineLoadOptions& lopts,
                                              const ExplicitEngineOptions& explicit_opts,
                                              ModelFormat fmt,
                                              bool is_safetensors_origin,
                                              uint64_t weight_bytes,
                                              uint64_t total_ram_bytes,
                                              std::string_view arch,
                                              const SmartLoadModelHints& hints);

struct UmaKvLayerSpec {
    uint32_t n_head_kv = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    uint32_t swa_window = 0; // 0 = full attention (non-SWA)
    bool has_indexer = false;
};

struct UmaKvComputeReserveInput {
    std::vector<UmaKvLayerSpec> layers;
    uint32_t n_ctx_total = 4096;
    uint32_t n_batch = 512;
    uint32_t n_parallel = 1;
    uint32_t type_k = 1; // GGML_TYPE_F16 = 1, Q8_0 = 8, Q4_0 = 2, etc.
    uint32_t type_v = 1;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_head = 0;
    uint32_t head_dim_k = 0;
    uint32_t vocab_size = 0;
    uint32_t indexer_head_dim = 0;
};

struct UmaKvComputeReserveResult {
    uint64_t kv_cache_bytes = 0;
    uint64_t compute_buffer_bytes = 0;
};

UmaKvComputeReserveResult estimate_uma_kv_and_compute_bytes(const UmaKvComputeReserveInput& in);

struct UmaDenseBudgetInput {
    uint64_t gpu_working_set_bytes = 0;
    uint64_t avail_ram_bytes = 0;        // real OS available RAM (0 = unknown); bounds partial offload to prevent swap/residency thrash
    uint64_t input_layer_bytes = 0;      // dev_input (token_embd, stays on CPU)
    uint64_t output_layer_gpu_bytes = 0; // dev_output (output + output_norm; offloaded when n_gpu_layers >= 1)
    std::vector<uint64_t> layer_bytes;   // exact per-block bytes for blk.0 .. blk.(n_layers-1)
    uint64_t kv_cache_bytes = 0;
    uint64_t compute_buffer_bytes = 0;
    uint64_t external_reserve_bytes = 0; // extra GPU/UMA bytes reserved for companion draft model
};

struct UmaDenseBudgetResult {
    bool capped = false;
    int32_t gpu_layers = 999;            // llama.cpp n_gpu_layers (includes dev_output slot)
    int32_t gpu_block_count = 0;         // transformer blocks placed on GPU (0..layer_bytes.size())
    uint32_t total_block_count = 0;
    uint64_t total_text_weight_bytes = 0;
    uint64_t gpu_offloadable_bytes = 0;  // output_layer_gpu_bytes + sum(layer_bytes)
    uint64_t gpu_weight_bytes = 0;       // exact weight bytes assigned to GPU
    uint64_t gpu_budget_bytes = 0;       // gpu_working_set_bytes - kv - compute
    uint64_t kv_cache_bytes = 0;
    uint64_t compute_buffer_bytes = 0;
};

UmaDenseBudgetResult compute_uma_dense_gpu_layers(const UmaDenseBudgetInput& in);

struct UmaDenseBudgetRequest {
    bool enabled = false;
    uint64_t gpu_working_set_bytes = 0;
    uint64_t avail_ram_bytes = 0;
    uint32_t context_size = 0;
    uint32_t n_parallel = 1;
    uint32_t n_batch = 512;
    uint32_t type_k = 1;
    uint32_t type_v = 1;
    uint64_t external_reserve_bytes = 0; // extra GPU/UMA bytes reserved for companion draft model
    bool cpu_moe = false;
    int32_t n_cpu_moe = 0;
    bool load_mtp = true;
};

bool is_muse_glimmer_30b_target(const std::string& path_or_manifest);
bool is_qwen4_35b_a3b_target(const std::string& path_or_manifest);
std::string resolve_hyper_fast_companion_draft(const std::string& target_model_path,
                                               bool allow_pull = true,
                                               bool verbose = false);

#if defined(PHOLLAMA_HAS_LLAMACPP)
UmaDenseBudgetResult compute_uma_dense_gpu_layers_for_gguf_file(
    const std::string& gguf_path,
    const UmaDenseBudgetRequest& req);

struct SafeTensorsImatrixOptions {
    std::string imatrix_path;
    bool auto_fetch = false;
    float moe_target_bpw = 0.0f;
    std::string sensitivity_profile;
};

struct NativeSafeTensorsLoadResult {
    llama_model* model = nullptr;
    uint64_t total_weight_bytes = 0;
    uint64_t trunk_n_elements = 0;
    uint64_t trunk_n_bytes = 0;
    std::string resolved_arch;
    std::string resolved_name;
    std::string chat_template_override;
    ModelSamplingDefaults default_sampling;
    std::string resolved_moe_quant = "none";
    std::string resolved_dense_quant = "none";
    std::string resolved_imatrix_source = "none";
    std::string resolved_sensitivity_profile;
    double resolved_moe_effective_bpw = 0.0;
    size_t imatrix_matched_tensors = 0;
    int32_t resolved_gpu_layers = -1;
};

NativeSafeTensorsLoadResult load_safetensors_model_native(
    const std::string& path_or_manifest,
    const llama_model_params& mparams,
    bool verbose = false,
    const std::string& moe_quant = "none",
    const std::string& dense_quant = "none",
    const UmaDenseBudgetRequest* uma_budget = nullptr,
    const SafeTensorsImatrixOptions* imat_opts = nullptr);

bool safetensors_has_dspark_draft(const std::string& path_or_manifest);

bool safetensors_is_dflash_draft(const std::string& path_or_manifest);

NativeSafeTensorsLoadResult load_safetensors_dspark_model_native(
    const std::string& path_or_manifest,
    const llama_model_params& mparams,
    bool verbose = false,
    const std::string& dense_quant = "none");

NativeSafeTensorsLoadResult load_safetensors_draft_model_native(
    const std::string& draft_path_or_manifest,
    const std::string& target_path_or_manifest,
    const llama_model* target_model,
    const llama_model_params& mparams,
    bool verbose = false,
    const std::string& moe_quant = "none",
    const std::string& dense_quant = "none",
    const SafeTensorsImatrixOptions* imat_opts = nullptr);

NativeSafeTensorsLoadResult load_merged_model_native(
    const std::vector<std::string>& source_paths,
    const std::vector<float>& weights,
    const std::string& merge_method,
    float slerp_t,
    bool slerp_t_explicit,
    const llama_model_params& mparams,
    bool verbose = false,
    const std::string& moe_quant = "none",
    const std::string& dense_quant = "none",
    const UmaDenseBudgetRequest* uma_budget = nullptr,
    const SafeTensorsImatrixOptions* imat_opts = nullptr);
#endif

// Low-level MLX SafeTensors quantization & repack helpers (exposed for unit tests)
void repack_mlx_nvfp4_to_ggml(const uint8_t* packed_u8,
                              const uint8_t* scales_u8,
                              uint8_t* out_blocks,
                              size_t n_rows,
                              size_t n_cols);

void repack_mlx_affine4_to_q4_1(const uint8_t* packed_u32,
                                const uint8_t* scales_raw,
                                const uint8_t* biases_raw,
                                uint8_t* out_q4_1,
                                size_t n_rows,
                                size_t n_cols,
                                size_t group_size,
                                bool is_bf16);

void dequant_mlx_nvfp4_row(const uint8_t* packed_u8,
                           const uint8_t* scales_u8,
                           float global_scale,
                           float* out_f32,
                           size_t n_cols);

void dequant_mlx_mxfp8_row(const uint8_t* packed_u8,
                           const uint8_t* scales_u8,
                           float* out_f32,
                           size_t n_cols);

// Concatenate rows [r, 0..cols_a) from A (BF16) and [r, 0..cols_b) from B (BF16) along dim 0.
void concat_cols_bf16(const uint8_t* a_bf16,
                      size_t cols_a,
                      const uint8_t* b_bf16,
                      size_t cols_b,
                      uint8_t* out_bf16,
                      size_t n_rows);

// Quantize BF16 rows [n_rows, n_cols] directly into GGML Q4_0 blocks (18 bytes / 32 elements).
void quantize_bf16_rows_to_q4_0(const uint8_t* src_bf16,
                                 uint8_t* dst_q4_0,
                                 size_t n_rows,
                                 size_t n_cols);

// Fast analytical GGML Q2_K (84 bytes / 256 elements) and Q3_K (110 bytes / 256 elements) quantizers.
void quantize_rows_q2_K_fast(const float* src,
                             uint8_t* dst,
                             size_t n_rows,
                             size_t n_cols);

void quantize_rows_q3_K_fast(const float* src,
                             uint8_t* dst,
                             size_t n_rows,
                             size_t n_cols);

// DeepSeek-V4.1 helpers (exposed for unit tests & native loader)
std::vector<uint64_t> compute_dsv41_engram_primes(size_t n_layers,
                                                  size_t max_ngram_size,
                                                  size_t n_heads,
                                                  uint64_t engram_vocab_size);

std::vector<uint64_t> compute_dsv41_engram_multipliers(const std::vector<uint32_t>& layer_ids,
                                                       size_t max_ngram_size,
                                                       uint64_t compressed_vocab_size);

std::vector<int32_t> compute_dsv41_engram_token_map(const std::vector<std::string>& raw_tokens,
                                                    const std::vector<uint8_t>& is_added_token,
                                                    bool is_byte_level,
                                                    uint32_t* out_compressed_vocab_size = nullptr);

void repack_dsv4_mxfp4_to_ggml(const uint8_t* packed_u8,
                               const uint8_t* scales_u8,
                               uint8_t* out_blocks,
                               size_t n_rows,
                               size_t n_cols);

void dequant_fp8_block32_e8m0(const uint8_t* fp8_u8,
                              const uint8_t* scales_u8,
                              float* out_f32,
                              size_t n_rows,
                              size_t n_cols,
                              size_t block_r = 32,
                              size_t block_c = 32);

} // namespace phollama
