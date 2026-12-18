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
    bool lazy_mode = false;
    bool cpu_moe = false;
    bool n_cpu_moe = false;
    bool moe_cache_mib = false;
    bool moe_cache_aware = false;
    bool moe_cache_cpu_share = false;
    bool tensor_buft_overrides = false;
};

struct SmartLoadTuneResult {
    bool applied = false;
    std::string summary;
};

void query_system_ram_bytes(uint64_t& avail_ram_out, uint64_t& total_ram_out);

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

SmartLoadTuneResult apply_smart_load_defaults(EngineLoadOptions& lopts,
                                              const ExplicitEngineOptions& explicit_opts,
                                              ModelFormat fmt,
                                              bool is_safetensors_origin,
                                              uint64_t weight_bytes,
                                              uint64_t total_ram_bytes,
                                              std::string_view arch = "");

#if defined(PHOLLAMA_HAS_LLAMACPP)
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
};

NativeSafeTensorsLoadResult load_safetensors_model_native(
    const std::string& path_or_manifest,
    const llama_model_params& mparams,
    bool verbose = false,
    const std::string& moe_quant = "none",
    const std::string& dense_quant = "none");

bool safetensors_has_dspark_draft(const std::string& path_or_manifest);

NativeSafeTensorsLoadResult load_safetensors_dspark_model_native(
    const std::string& path_or_manifest,
    const llama_model_params& mparams,
    bool verbose = false,
    const std::string& dense_quant = "none");
#endif

// Low-level MLX SafeTensors quantization & repack helpers (exposed for unit tests)
void repack_mlx_nvfp4_to_ggml(const uint8_t* packed_u8,
                              const uint8_t* scales_u8,
                              uint8_t* out_blocks,
                              size_t n_rows,
                              size_t n_cols);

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
