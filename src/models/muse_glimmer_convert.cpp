#include "convert_profile_internal.hpp"

#include <cmath>

namespace phollama {

namespace {

class MuseGlimmerConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "muse-glimmer"; }

    std::string tokenizer_model_name(std::string_view mod_type) const override {
        (void)mod_type;
        return "gpt2";
    }

    std::string_view extra_eot_token_text() const override { return "<|eot|>"; }

    void write_attention_and_rope_kv(GgufKvSink& gw, const ConvertMetadataInput& in) const override {
        auto h_int = [&](std::initializer_list<const char*> keys, int64_t def) {
            return convert_hparam_int(in.config, in.text_config, keys, def);
        };
        auto h_dbl = [&](std::initializer_list<const char*> keys, double def) {
            return convert_hparam_double(in.config, in.text_config, keys, def);
        };

        gw.add_kv_u32(in.arch + ".feed_forward_length", in.n_ff);
        gw.add_kv_u32(in.arch + ".attention.head_count_kv", in.n_kv_heads);
        gw.add_kv_u32(in.arch + ".attention.key_length", in.head_dim);
        gw.add_kv_u32(in.arch + ".attention.value_length", in.head_dim);
        gw.add_kv_f32(in.arch + ".rope.freq_base", static_cast<float>(in.rope_theta));
        gw.add_kv_u32(in.arch + ".rope.dimension_count",
                      static_cast<uint32_t>(std::round(static_cast<double>(in.head_dim) * in.partial_rot)));

        const uint32_t swa = static_cast<uint32_t>(h_int({"sliding_window"}, 2048));
        gw.add_kv_u32(in.arch + ".attention.sliding_window", swa);

        std::vector<uint8_t> swa_pattern;
        const JsonValue& lt = (in.text_config && in.text_config->contains("layer_types"))
            ? in.text_config->at_or_null("layer_types")
            : (in.config ? in.config->at_or_null("layer_types") : JsonValue());
        if (lt.is_array() && !lt.as_array().empty()) {
            swa_pattern.reserve(lt.as_array().size());
            for (const auto& t : lt.as_array()) {
                swa_pattern.push_back(t.as_string() == "sliding_attention" ? 1 : 0);
            }
            gw.add_kv_array_bool(in.arch + ".attention.sliding_window_pattern", swa_pattern);
        }

        const float softcap = static_cast<float>(h_dbl({"final_logit_softcapping"}, 0.0));
        if (softcap > 0.0f) {
            gw.add_kv_f32(in.arch + ".final_logit_softcapping", softcap);
        }

        const float logit_scale = static_cast<float>(h_dbl({"output_multiplier"}, 1.0));
        gw.add_kv_f32(in.arch + ".logit_scale", logit_scale);
    }

    // All four per-layer norms use weight + 1; the final output norm uses 0 shift.
    NormPlusOnePolicy norm_plus_one_policy() const override { return NormPlusOnePolicy::Never; }

    bool lookup_custom_layer_tail(std::string_view tail, ConvertLayerTailMapping& out) const override {
        if (tail == "input_layernorm.weight") {
            out = {"attn_norm.weight", true, false, ConvertTailTransform::NormPlusOne};
            return true;
        }
        if (tail == "post_attention_layernorm.weight") {
            out = {"post_attention_norm.weight", true, false, ConvertTailTransform::NormPlusOne};
            return true;
        }
        if (tail == "pre_feedforward_layernorm.weight") {
            out = {"ffn_norm.weight", true, false, ConvertTailTransform::NormPlusOne};
            return true;
        }
        if (tail == "post_feedforward_layernorm.weight") {
            out = {"post_ffw_norm.weight", true, false, ConvertTailTransform::NormPlusOne};
            return true;
        }
        if (tail == "self_attn.gate_proj.weight") {
            out = {"attn_gate.weight", false, false, ConvertTailTransform::None};
            return true;
        }
        return false;
    }

    bool unpermute_rope_for_tail(std::string_view tail,
                                 uint32_t n_heads,
                                 uint32_t n_kv_heads,
                                 uint32_t& heads_out) const override {
        if (tail == "self_attn.q_proj.weight") {
            heads_out = n_heads;
            return n_heads > 0;
        }
        if (tail == "self_attn.k_proj.weight") {
            heads_out = n_kv_heads;
            return n_kv_heads > 0;
        }
        return false;
    }

    bool synthesize_qk_norm_weights(const JsonValue& cfg,
                                    const JsonValue& tcfg,
                                    float& q_scale_out,
                                    float& k_scale_out) const override {
        q_scale_out = static_cast<float>(convert_hparam_double(&cfg, &tcfg, {"qk_scale_factor"}, 1.0));
        k_scale_out = 1.0f;
        return true;
    }
};

} // namespace

const ModelConvertProfile& get_muse_glimmer_convert_profile() {
    static const MuseGlimmerConvertProfile kProfile;
    return kProfile;
}

} // namespace phollama
