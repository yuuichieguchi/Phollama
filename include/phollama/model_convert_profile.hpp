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

enum class ConvertTailTransform {
    None,
    NormPlusOne,
    NegExp,
    SigmoidF32,
    TwoSigmoidF32,
    DiagRetentionMixF32,
    InterleavedHeadReorder,
    InterleavedHeadReorderIfRecurrent,
};

struct ConvertLayerTailMapping {
    const char* gguf_suffix = nullptr;
    bool is_norm = false;
    bool is_gate = false;
    ConvertTailTransform transform = ConvertTailTransform::None;
};

struct ConvertStackedExpertProj {
    const char* gguf_suffix = nullptr;
    bool is_down_proj = false;
};

struct ConvertLayerLayout {
    bool active = false;
    uint32_t n_trunk_blocks = 0;
    std::vector<int> raw_to_block_id;
    std::vector<uint8_t> block_is_recurrent;
    uint32_t reorder_n_heads = 0;
    uint32_t reorder_group_size = 0;
    float mix_max_forget = 0.1f;
};

struct ConvertProbeExtras {
    uint32_t n_blocks = 0;
    uint32_t n_experts = 0;
    std::string quantization;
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
    virtual bool unpermute_rope_for_tail(std::string_view tail,
                                         uint32_t n_heads,
                                         uint32_t n_kv_heads,
                                         uint32_t& heads_out) const {
        (void)tail;
        (void)n_heads;
        (void)n_kv_heads;
        (void)heads_out;
        return false;
    }
    virtual bool synthesize_qk_norm_weights(const JsonValue& cfg,
                                          const JsonValue& tcfg,
                                          float& q_scale_out,
                                          float& k_scale_out) const {
        (void)cfg;
        (void)tcfg;
        (void)q_scale_out;
        (void)k_scale_out;
        return false;
    }
    virtual std::string_view extra_eot_token_text() const { return ""; }

    virtual bool supports_dspark_draft() const { return false; }
    virtual std::string_view auto_moe_quant_override() const { return ""; }

    virtual bool is_precision_sensitive_dense_tensor(std::string_view gname) const {
        (void)gname;
        return false;
    }
    virtual bool requires_external_moe_cache() const { return false; }
    virtual std::string_view fallback_chat_template() const { return ""; }
    virtual std::string_view mtp_layer_prefix() const { return "mtp.layers."; }
    virtual ConvertLayerLayout build_layer_layout(const JsonValue& cfg,
                                                    const JsonValue& tcfg,
                                                    uint32_t n_mtp_layers) const {
        (void)cfg;
        (void)tcfg;
        (void)n_mtp_layers;
        return {};
    }
    virtual std::vector<ConvertStackedExpertProj> stacked_expert_projs() const { return {}; }
    virtual bool parse_stacked_expert_tail(std::string_view tail,
                                           uint32_t& expert_id_out,
                                           size_t& proj_idx_out) const {
        (void)tail;
        (void)expert_id_out;
        (void)proj_idx_out;
        return false;
    }
    virtual bool lookup_conv1d_qkv_triplet(std::string_view tail,
                                           std::string_view& k_tail_out,
                                           std::string_view& v_tail_out,
                                           std::string_view& gguf_suffix_out) const {
        (void)tail;
        (void)k_tail_out;
        (void)v_tail_out;
        (void)gguf_suffix_out;
        return false;
    }
    virtual bool is_ignored_layer_tail(std::string_view tail) const {
        (void)tail;
        return false;
    }
    virtual void refine_probe_metadata(const JsonValue& cfg,
                                       const JsonValue& tcfg,
                                       ConvertProbeExtras& out) const {
        (void)cfg;
        (void)tcfg;
        (void)out;
    }
    virtual bool lookup_custom_global_tensor(std::string_view name,
                                             bool is_mtp,
                                             ConvertLayerTailMapping& out) const {
        (void)name;
        (void)is_mtp;
        (void)out;
        return false;
    }
};

std::string resolve_convert_arch_name(const JsonValue& cfg, const JsonValue& tcfg);
const ModelConvertProfile& get_model_convert_profile(std::string_view arch);

} // namespace phollama
