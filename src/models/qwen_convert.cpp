#include "convert_profile_internal.hpp"

#include <algorithm>

namespace phollama {

namespace {

void write_qwen_hybrid_ssm_kv(GgufKvSink& gw, const ConvertMetadataInput& in) {
    std::vector<int32_t> mrope = {11, 11, 10, 0};
    if (in.rope_params && in.rope_params->is_object() &&
        in.rope_params->at_or_null("mrope_section").is_array()) {
        const auto& ms = in.rope_params->at_or_null("mrope_section").as_array();
        for (size_t i = 0; i < std::min<size_t>(4, ms.size()); ++i) {
            mrope[i] = static_cast<int32_t>(ms[i].as_int(0));
        }
    }
    gw.add_kv_array_i32(in.arch + ".rope.dimension_sections", mrope);

    uint32_t conv_k = static_cast<uint32_t>(
        convert_hparam_int(in.config, in.text_config, {"linear_conv_kernel_dim"}, 4));
    uint32_t k_hdim = static_cast<uint32_t>(
        convert_hparam_int(in.config, in.text_config, {"linear_key_head_dim"}, 128));
    gw.add_kv_u32(in.arch + ".ssm.conv_kernel", conv_k);
    gw.add_kv_u32(in.arch + ".ssm.state_size", k_hdim);
    gw.add_kv_u32(in.arch + ".ssm.group_count", in.lin_k_heads);
    gw.add_kv_u32(in.arch + ".ssm.time_step_rank", in.lin_v_heads);
    gw.add_kv_u32(in.arch + ".ssm.inner_size", in.lin_v_heads * in.lin_v_hdim);
    gw.add_kv_u32(in.arch + ".full_attention_interval",
                  static_cast<uint32_t>(
                      convert_hparam_int(in.config, in.text_config, {"full_attention_interval"}, 4)));

    const JsonValue& lt = in.text_config ? in.text_config->at_or_null("layer_types") : JsonValue();
    if (lt.is_array() && lt.as_array().size() == in.n_layers) {
        std::vector<uint8_t> recr;
        recr.reserve(in.n_layers + in.n_mtp_layers);
        for (const auto& t : lt.as_array()) recr.push_back(t.as_string() == "linear_attention" ? 1 : 0);
        for (uint32_t m = 0; m < in.n_mtp_layers; ++m) recr.push_back(0); // MTP block is full attention
        gw.add_kv_array_bool(in.arch + ".attention.recurrent_layers", recr);
    }
}

void write_qwen_moe_kv(GgufKvSink& gw, const ConvertMetadataInput& in) {
    uint32_t n_exp = static_cast<uint32_t>(
        convert_hparam_int(in.config, in.text_config, {"num_experts", "num_local_experts"}, 0));
    uint32_t n_exp_used = static_cast<uint32_t>(
        convert_hparam_int(in.config, in.text_config, {"num_experts_per_tok"}, 0));
    uint32_t exp_ff = static_cast<uint32_t>(
        convert_hparam_int(in.config, in.text_config, {"moe_intermediate_size"}, 0));
    uint32_t shexp_ff = static_cast<uint32_t>(
        convert_hparam_int(in.config, in.text_config, {"shared_expert_intermediate_size"}, 0));
    if (n_exp > 0) gw.add_kv_u32(in.arch + ".expert_count", n_exp);
    if (n_exp_used > 0) gw.add_kv_u32(in.arch + ".expert_used_count", n_exp_used);
    if (exp_ff > 0) gw.add_kv_u32(in.arch + ".expert_feed_forward_length", exp_ff);
    if (shexp_ff > 0) gw.add_kv_u32(in.arch + ".expert_shared_feed_forward_length", shexp_ff);
}

class Qwen4ExpConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "qwen4exp"; }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        return ignore_merges ? "qwen4" : "qwen35";
    }

    uint32_t detect_mtp_layers(const JsonValue& cfg,
                               const JsonValue& tcfg,
                               bool include_mtp,
                               bool has_mtp_layer0_tensors) const override {
        if (!include_mtp || !has_mtp_layer0_tensors) return 0;
        int64_t cfg_mtp = convert_hparam_int(&cfg, &tcfg, {"mtp_num_hidden_layers"}, 0);
        if (cfg_mtp == 0) {
            const JsonValue& mtp_obj = cfg.at_or_null("mtp");
            if (mtp_obj.is_object()) {
                cfg_mtp = mtp_obj.at_or_null("num_hidden_layers").as_int(0);
            }
        }
        return (cfg_mtp > 0) ? static_cast<uint32_t>(cfg_mtp) : 0u;
    }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs& out) const override {
        write_qwen_hybrid_ssm_kv(gw, in);
        write_qwen_moe_kv(gw, in);

        auto h_int = [&](std::initializer_list<const char*> keys, int64_t def) {
            return convert_hparam_int(in.config, in.text_config, keys, def);
        };

        uint32_t hc_cnt = static_cast<uint32_t>(h_int({"hc_count"}, 4));
        uint32_t hc_lr = static_cast<uint32_t>(h_int({"hc_lowrank"}, 256));
        out.indexer_n_head = static_cast<uint32_t>(h_int({"indexer_n_heads"}, 4));
        out.indexer_head_dim = static_cast<uint32_t>(h_int({"indexer_head_dim"}, 128));
        uint32_t idx_budget = static_cast<uint32_t>(h_int({"indexer_budget"}, 2048));
        uint32_t idx_ratio = static_cast<uint32_t>(h_int({"indexer_compress_ratio"}, 4));

        gw.add_kv_u32(in.arch + ".hyper_connection.count", hc_cnt);
        gw.add_kv_u32(in.arch + ".hyper_connection.low_rank", hc_lr);
        gw.add_kv_u32(in.arch + ".attention.indexer.head_count", out.indexer_n_head);
        gw.add_kv_u32(in.arch + ".attention.indexer.key_length", out.indexer_head_dim);
        gw.add_kv_u32(in.arch + ".attention.indexer.top_k", idx_budget);

        std::vector<uint32_t> cratios(in.n_layers + in.n_mtp_layers, 0);
        const JsonValue& lt = in.text_config ? in.text_config->at_or_null("layer_types") : JsonValue();
        if (lt.is_array() && lt.as_array().size() == in.n_layers) {
            for (uint32_t i = 0; i < in.n_layers; ++i) {
                cratios[i] = (lt.as_array()[i].as_string() == "linear_attention") ? 0 : idx_ratio;
            }
        }
        for (uint32_t m = 0; m < in.n_mtp_layers; ++m) {
            cratios[in.n_layers + m] = idx_ratio;
        }
        gw.add_kv_array_u32(in.arch + ".attention.compress_ratios", cratios);

        const JsonValue& ple_ids_val =
            in.text_config ? in.text_config->at_or_null("ple_layer_ids") : JsonValue();
        if (ple_ids_val.is_array() && !ple_ids_val.as_array().empty()) {
            std::vector<uint32_t> ple_layers;
            for (const auto& pid : ple_ids_val.as_array()) {
                ple_layers.push_back(static_cast<uint32_t>(std::max<int64_t>(0, pid.as_int(1) - 1)));
            }
            gw.add_kv_array_u32(in.arch + ".ple.layers", ple_layers);
            gw.add_kv_u32(in.arch + ".ple.ngram_size", static_cast<uint32_t>(h_int({"ngram_size"}, 3)));
            gw.add_kv_u32(in.arch + ".ple.heads_per_ngram", static_cast<uint32_t>(h_int({"heads_per_ngram"}, 8)));
            gw.add_kv_u32(in.arch + ".ple.conv_kernel", static_cast<uint32_t>(h_int({"ple_conv_kernel_size"}, 4)));

            int64_t eos = h_int({"eos_token_id"}, 248044);
            gw.add_kv_u32(in.arch + ".ple.eos_token_id", static_cast<uint32_t>(eos));
            int64_t img = h_int({"image_token_id"}, 0);
            if (img > 0) gw.add_kv_u32(in.arch + ".ple.image_token_id", static_cast<uint32_t>(img));

            uint32_t ple_dim = static_cast<uint32_t>(h_int({"ple_embed_dim"}, 128));
            if (in.ple_shard0_unpacked_cols > 0) {
                ple_dim = in.ple_shard0_unpacked_cols;
            }
            gw.add_kv_u32(in.arch + ".embedding_length_per_layer_input", ple_dim);

            if (in.ple_layer_multipliers && !in.ple_layer_multipliers->empty()) {
                gw.add_kv_array_u64(in.arch + ".ple.layer_multipliers", *in.ple_layer_multipliers);
            }
            if (in.ple_head_offsets && !in.ple_head_offsets->empty()) {
                gw.add_kv_array_u64(in.arch + ".ple.head_offsets", *in.ple_head_offsets);
            }
            if (in.ple_head_vocab_sizes && !in.ple_head_vocab_sizes->empty()) {
                gw.add_kv_array_u64(in.arch + ".ple.head_vocab_sizes", *in.ple_head_vocab_sizes);
            }
        }
    }

    NormPlusOnePolicy norm_plus_one_policy() const override { return NormPlusOnePolicy::Always; }
    bool supports_ple_sharded_table() const override { return true; }
    bool supports_mtp_global_tensors() const override { return true; }
};

class Qwen35ConvertProfile final : public ModelConvertProfile {
public:
    explicit Qwen35ConvertProfile(bool is_moe) : is_moe_(is_moe) {}

    std::string_view name() const override {
        return is_moe_ ? "qwen35moe" : "qwen35";
    }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        (void)ignore_merges;
        return "qwen35";
    }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs& out) const override {
        (void)out;
        write_qwen_hybrid_ssm_kv(gw, in);
        if (is_moe_) {
            write_qwen_moe_kv(gw, in);
        }
    }

    NormPlusOnePolicy norm_plus_one_policy() const override { return NormPlusOnePolicy::AutoProbeLayer0; }
    bool uses_post_attention_norm_name() const override { return true; }

private:
    bool is_moe_ = false;
};

class Qwen3MoeConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "qwen3moe"; }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        (void)ignore_merges;
        return "qwen2";
    }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs& out) const override {
        (void)out;
        write_qwen_moe_kv(gw, in);
    }
};

class QwenLegacyConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "qwen2"; }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        (void)ignore_merges;
        return "qwen2";
    }
};

} // namespace

const ModelConvertProfile& get_qwen4exp_convert_profile() {
    static const Qwen4ExpConvertProfile kProfile;
    return kProfile;
}

const ModelConvertProfile& get_qwen35_convert_profile(bool is_moe) {
    static const Qwen35ConvertProfile kDense(false);
    static const Qwen35ConvertProfile kMoe(true);
    return is_moe ? kMoe : kDense;
}

const ModelConvertProfile& get_qwen3moe_convert_profile() {
    static const Qwen3MoeConvertProfile kProfile;
    return kProfile;
}

const ModelConvertProfile& get_qwen_legacy_convert_profile() {
    static const QwenLegacyConvertProfile kProfile;
    return kProfile;
}

} // namespace phollama
