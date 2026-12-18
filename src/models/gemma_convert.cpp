#include "convert_profile_internal.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace phollama {

namespace {

class Gemma4ConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "gemma4"; }

    ConvertTokenClass classify_visible_token(std::string_view tok) const override {
        static const std::set<std::string_view> kVisibleTokens = {
            "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
            "<|tool_response>", "<tool_response|>", "<|\"|>"
        };
        return kVisibleTokens.count(tok) ? ConvertTokenClass::UserDefined : ConvertTokenClass::Default;
    }

    std::string tokenizer_model_name(std::string_view mod_type) const override {
        (void)mod_type;
        return "gemma4";
    }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        (void)ignore_merges;
        return "gemma4";
    }

    void write_extra_tokenizer_kv(GgufKvSink& gw,
                                  const JsonValue& tokenizer_config,
                                  bool has_tokenizer_config) const override {
        (void)tokenizer_config;
        (void)has_tokenizer_config;
        gw.add_kv_bool("tokenizer.ggml.add_space_prefix", false);
        gw.add_kv_bool("tokenizer.ggml.add_bos_token", true);
    }

    void write_attention_and_rope_kv(GgufKvSink& gw, const ConvertMetadataInput& in) const override {
        auto h_int = [&](std::initializer_list<const char*> keys, int64_t def) {
            return convert_hparam_int(in.config, in.text_config, keys, def);
        };
        auto h_dbl = [&](std::initializer_list<const char*> keys, double def) {
            return convert_hparam_double(in.config, in.text_config, keys, def);
        };
        auto h_bool = [&](std::initializer_list<const char*> keys, bool def) {
            return convert_hparam_bool(in.config, in.text_config, keys, def);
        };

        uint32_t global_hdim = static_cast<uint32_t>(h_int({"global_head_dim"}, in.head_dim));
        uint32_t kv_global = static_cast<uint32_t>(h_int({"num_global_key_value_heads"}, in.n_kv_heads));
        uint32_t shared_kv = static_cast<uint32_t>(h_int({"num_kv_shared_layers"}, 0));
        uint32_t swa = static_cast<uint32_t>(h_int({"sliding_window"}, 1024));
        uint32_t pl_embd = static_cast<uint32_t>(h_int({"hidden_size_per_layer_input"}, 0));
        float softcap = static_cast<float>(h_dbl({"final_logit_softcapping"}, 30.0));
        bool double_wide = h_bool({"use_double_wide_mlp"}, false);

        std::vector<uint8_t> swa_pattern;
        std::vector<uint32_t> kv_heads_arr;
        const JsonValue& lt = in.text_config ? in.text_config->at_or_null("layer_types") : JsonValue();
        if (lt.is_array() && !lt.as_array().empty()) {
            for (const auto& t : lt.as_array()) {
                bool is_swa = (t.as_string() == "sliding_attention");
                swa_pattern.push_back(is_swa ? 1 : 0);
                kv_heads_arr.push_back(is_swa ? in.n_kv_heads : kv_global);
            }
        } else {
            for (uint32_t i = 0; i < in.n_layers; ++i) {
                swa_pattern.push_back(1);
                kv_heads_arr.push_back(in.n_kv_heads);
            }
        }

        if (double_wide && shared_kv > 0 && in.n_layers > shared_kv) {
            std::vector<uint32_t> nff_arr(in.n_layers, in.n_ff);
            for (uint32_t i = in.n_layers - shared_kv; i < in.n_layers; ++i) nff_arr[i] = in.n_ff * 2;
            gw.add_kv_array_u32(in.arch + ".feed_forward_length", nff_arr);
        } else {
            gw.add_kv_u32(in.arch + ".feed_forward_length", in.n_ff);
        }

        gw.add_kv_array_u32(in.arch + ".attention.head_count_kv", kv_heads_arr);
        gw.add_kv_u32(in.arch + ".attention.key_length", global_hdim);
        gw.add_kv_u32(in.arch + ".attention.value_length", global_hdim);
        gw.add_kv_u32(in.arch + ".attention.key_length_swa", in.head_dim);
        gw.add_kv_u32(in.arch + ".attention.value_length_swa", in.head_dim);
        gw.add_kv_u32(in.arch + ".attention.sliding_window", swa);
        gw.add_kv_array_bool(in.arch + ".attention.sliding_window_pattern", swa_pattern);
        gw.add_kv_u32(in.arch + ".attention.shared_kv_layers", shared_kv);
        gw.add_kv_u32(in.arch + ".embedding_length_per_layer_input", pl_embd);
        gw.add_kv_f32(in.arch + ".final_logit_softcapping", softcap);

        double full_theta = 1000000.0;
        double swa_theta = 10000.0;
        double full_partial = 0.25;
        double swa_partial = 1.0;
        if (in.rope_params && in.rope_params->is_object()) {
            const JsonValue& fa = in.rope_params->at_or_null("full_attention");
            const JsonValue& sa = in.rope_params->at_or_null("sliding_attention");
            if (fa.is_object()) {
                full_theta = fa.at_or_null("rope_theta").as_double(full_theta);
                full_partial = fa.at_or_null("partial_rotary_factor").as_double(full_partial);
            }
            if (sa.is_object()) {
                swa_theta = sa.at_or_null("rope_theta").as_double(swa_theta);
                swa_partial = sa.at_or_null("partial_rotary_factor").as_double(swa_partial);
            }
        }
        gw.add_kv_f32(in.arch + ".rope.freq_base", static_cast<float>(full_theta));
        gw.add_kv_f32(in.arch + ".rope.freq_base_swa", static_cast<float>(swa_theta));
        gw.add_kv_u32(in.arch + ".rope.dimension_count", global_hdim);
        gw.add_kv_u32(in.arch + ".rope.dimension_count_swa",
                      static_cast<uint32_t>(std::round(static_cast<double>(in.head_dim) * swa_partial)));
        (void)full_partial;
    }

    bool uses_post_attention_norm_name() const override { return true; }

    std::vector<float> build_synthetic_rope_freqs(const ConvertMetadataInput& in) const override {
        uint32_t global_hdim = static_cast<uint32_t>(
            convert_hparam_int(in.config, in.text_config, {"global_head_dim"}, in.head_dim));
        double full_partial = 0.25;
        if (in.rope_params && in.rope_params->is_object() &&
            in.rope_params->at_or_null("full_attention").is_object()) {
            full_partial = in.rope_params->at_or_null("full_attention")
                               .at_or_null("partial_rotary_factor")
                               .as_double(0.25);
        }
        size_t n_rot = static_cast<size_t>(std::round(static_cast<double>(global_hdim) * full_partial / 2.0));
        size_t half = global_hdim / 2;
        std::vector<float> freqs(half, 1e30f);
        for (size_t i = 0; i < std::min(n_rot, half); ++i) {
            freqs[i] = 1.0f;
        }
        return freqs;
    }
};

class Gemma23ConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "gemma3"; }
    NormPlusOnePolicy norm_plus_one_policy() const override { return NormPlusOnePolicy::Always; }
    bool uses_post_attention_norm_name() const override { return true; }
    bool uses_gemma_ffw_norm_plus_one() const override { return true; }
};

} // namespace

const ModelConvertProfile& get_gemma4_convert_profile() {
    static const Gemma4ConvertProfile kProfile;
    return kProfile;
}

const ModelConvertProfile& get_gemma23_convert_profile() {
    static const Gemma23ConvertProfile kProfile;
    return kProfile;
}

} // namespace phollama
