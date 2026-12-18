#pragma once

#include "phollama/json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

class GgufKvSink {
public:
    virtual ~GgufKvSink() = default;
    virtual void add_kv_string(std::string_view k, std::string_view v) = 0;
    virtual void add_kv_u32(std::string_view k, uint32_t v) = 0;
    virtual void add_kv_i32(std::string_view k, int32_t v) = 0;
    virtual void add_kv_f32(std::string_view k, float v) = 0;
    virtual void add_kv_bool(std::string_view k, bool v) = 0;
    virtual void add_kv_array_str(std::string_view k, const std::vector<std::string>& vals) = 0;
    virtual void add_kv_array_f32(std::string_view k, const std::vector<float>& vals) = 0;
    virtual void add_kv_array_i32(std::string_view k, const std::vector<int32_t>& vals) = 0;
    virtual void add_kv_array_u32(std::string_view k, const std::vector<uint32_t>& vals) = 0;
    virtual void add_kv_array_u64(std::string_view k, const std::vector<uint64_t>& vals) = 0;
    virtual void add_kv_array_bool(std::string_view k, const std::vector<uint8_t>& vals) = 0;
};

enum class ConvertTokenClass {
    Default,
    UserDefined,
    Control,
};

enum class NormPlusOnePolicy {
    Never,
    Always,
    AutoProbeLayer0,
};

struct ConvertLayerTailMapping {
    const char* gguf_suffix = nullptr;
    bool is_norm = false;
    bool is_gate = false;
};

struct ConvertMetadataInput {
    std::string arch;
    const JsonValue* config = nullptr;
    const JsonValue* text_config = nullptr;
    const JsonValue* rope_params = nullptr;
    uint32_t n_layers = 0;
    uint32_t n_mtp_layers = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t n_ff = 0;
    uint32_t head_dim = 128;
    double rope_theta = 10000.0;
    double partial_rot = 1.0;
    uint32_t lin_k_heads = 0;
    uint32_t lin_v_heads = 0;
    uint32_t lin_v_hdim = 128;
    uint32_t ple_shard0_unpacked_cols = 0;
    const std::vector<uint64_t>* ple_layer_multipliers = nullptr;
    const std::vector<uint64_t>* ple_head_offsets = nullptr;
    const std::vector<uint64_t>* ple_head_vocab_sizes = nullptr;
};

struct ConvertMetadataOutputs {
    uint32_t indexer_n_head = 0;
    uint32_t indexer_head_dim = 0;
    std::vector<uint32_t> engram_layers;
};

class ModelConvertProfile {
public:
    virtual ~ModelConvertProfile() = default;

    virtual std::string_view name() const = 0;

    virtual ConvertTokenClass classify_visible_token(std::string_view tok) const;
    virtual ConvertTokenClass classify_control_token(std::string_view tok) const;
    virtual std::string tokenizer_model_name(std::string_view mod_type) const;
    virtual std::string tokenizer_pre_name(bool ignore_merges) const;
    virtual void write_extra_tokenizer_kv(GgufKvSink& gw,
                                          const JsonValue& tokenizer_config,
                                          bool has_tokenizer_config) const;

    virtual uint32_t default_kv_heads(uint32_t n_heads) const { return n_heads; }
    virtual uint32_t fallback_ff_length(const JsonValue& cfg, const JsonValue& tcfg) const;
    virtual uint32_t detect_mtp_layers(const JsonValue& cfg,
                                       const JsonValue& tcfg,
                                       bool include_mtp,
                                       bool has_mtp_layer0_tensors) const;

    virtual void write_attention_and_rope_kv(GgufKvSink& gw, const ConvertMetadataInput& in) const;
    virtual void write_arch_extra_kv(GgufKvSink& gw,
                                     const ConvertMetadataInput& in,
                                     ConvertMetadataOutputs& out) const;
    virtual void write_post_tokenizer_kv(GgufKvSink& gw,
                                         const ConvertMetadataInput& in,
                                         const ConvertMetadataOutputs& extra,
                                         const std::vector<int32_t>& token_map) const;

    virtual NormPlusOnePolicy norm_plus_one_policy() const { return NormPlusOnePolicy::Never; }
    virtual bool uses_post_attention_norm_name() const { return false; }
    virtual bool uses_gemma_ffw_norm_plus_one() const { return false; }
    virtual std::vector<float> build_synthetic_rope_freqs(const ConvertMetadataInput& in) const;
    virtual bool supports_ple_sharded_table() const { return false; }
    virtual bool non_native_ple_always_bf16() const { return false; }

    virtual std::string_view extra_embed_tensor_name() const { return ""; }
    virtual std::string_view extra_lm_head_tensor_name() const { return ""; }
    virtual bool supports_mtp_global_tensors() const { return false; }
    virtual bool uses_dsv41_layer_layout() const { return false; }
    virtual bool lookup_custom_layer_tail(std::string_view tail, ConvertLayerTailMapping& out) const;

    virtual bool supports_dspark_draft() const { return false; }
    virtual std::string_view auto_moe_quant_override() const { return ""; }
};

std::string resolve_convert_arch_name(const JsonValue& cfg, const JsonValue& tcfg);
const ModelConvertProfile& get_model_convert_profile(std::string_view arch);

} // namespace phollama
