#include "convert_profile_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace phollama {

std::string convert_ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

int64_t convert_hparam_int(const JsonValue* cfg,
                           const JsonValue* tcfg,
                           std::initializer_list<const char*> keys,
                           int64_t def) {
    for (const char* k : keys) {
        if (tcfg && tcfg->contains(k) && tcfg->at_or_null(k).is_number()) {
            return tcfg->at_or_null(k).as_int(def);
        }
        if (cfg && cfg->contains(k) && cfg->at_or_null(k).is_number()) {
            return cfg->at_or_null(k).as_int(def);
        }
    }
    return def;
}

double convert_hparam_double(const JsonValue* cfg,
                             const JsonValue* tcfg,
                             std::initializer_list<const char*> keys,
                             double def) {
    for (const char* k : keys) {
        if (tcfg && tcfg->contains(k) && tcfg->at_or_null(k).is_number()) {
            return tcfg->at_or_null(k).as_double(def);
        }
        if (cfg && cfg->contains(k) && cfg->at_or_null(k).is_number()) {
            return cfg->at_or_null(k).as_double(def);
        }
    }
    return def;
}

bool convert_hparam_bool(const JsonValue* cfg,
                         const JsonValue* tcfg,
                         std::initializer_list<const char*> keys,
                         bool def) {
    for (const char* k : keys) {
        if (tcfg && tcfg->contains(k) && tcfg->at_or_null(k).is_bool()) {
            return tcfg->at_or_null(k).as_bool(def);
        }
        if (cfg && cfg->contains(k) && cfg->at_or_null(k).is_bool()) {
            return cfg->at_or_null(k).as_bool(def);
        }
    }
    return def;
}

std::vector<uint32_t> convert_hparam_u32_array(const JsonValue* cfg,
                                               const JsonValue* tcfg,
                                               const char* key) {
    std::vector<uint32_t> out;
    const JsonValue* arr_v = nullptr;
    if (tcfg && tcfg->at_or_null(key).is_array()) {
        arr_v = &tcfg->at_or_null(key);
    } else if (cfg && cfg->at_or_null(key).is_array()) {
        arr_v = &cfg->at_or_null(key);
    }
    if (arr_v) {
        for (const auto& e : arr_v->as_array()) {
            out.push_back(static_cast<uint32_t>(std::max<int64_t>(0, e.as_int(0))));
        }
    }
    return out;
}

ConvertTokenClass ModelConvertProfile::classify_visible_token(std::string_view tok) const {
    (void)tok;
    return ConvertTokenClass::Default;
}

ConvertTokenClass ModelConvertProfile::classify_control_token(std::string_view tok) const {
    (void)tok;
    return ConvertTokenClass::Default;
}

std::string ModelConvertProfile::tokenizer_model_name(std::string_view mod_type) const {
    return (mod_type == "unigram") ? "t5" : "gpt2";
}

std::string ModelConvertProfile::tokenizer_pre_name(bool ignore_merges) const {
    (void)ignore_merges;
    return "default";
}

void ModelConvertProfile::write_extra_tokenizer_kv(GgufKvSink& gw,
                                                   const JsonValue& tokenizer_config,
                                                   bool has_tokenizer_config) const {
    if (has_tokenizer_config && tokenizer_config.contains("add_bos_token")) {
        gw.add_kv_bool("tokenizer.ggml.add_bos_token",
                       tokenizer_config.at_or_null("add_bos_token").as_bool(false));
    }
    if (has_tokenizer_config && tokenizer_config.contains("add_eos_token")) {
        gw.add_kv_bool("tokenizer.ggml.add_eos_token",
                       tokenizer_config.at_or_null("add_eos_token").as_bool(false));
    }
}

uint32_t ModelConvertProfile::fallback_ff_length(const JsonValue& cfg, const JsonValue& tcfg) const {
    (void)cfg;
    (void)tcfg;
    return 0;
}

uint32_t ModelConvertProfile::detect_mtp_layers(const JsonValue& cfg,
                                                  const JsonValue& tcfg,
                                                  bool include_mtp,
                                                  bool has_mtp_layer0_tensors) const {
    (void)cfg;
    (void)tcfg;
    (void)include_mtp;
    (void)has_mtp_layer0_tensors;
    return 0;
}

void ModelConvertProfile::write_attention_and_rope_kv(GgufKvSink& gw, const ConvertMetadataInput& in) const {
    gw.add_kv_u32(in.arch + ".feed_forward_length", in.n_ff);
    gw.add_kv_u32(in.arch + ".attention.head_count_kv", in.n_kv_heads);
    gw.add_kv_u32(in.arch + ".attention.key_length", in.head_dim);
    gw.add_kv_u32(in.arch + ".attention.value_length", in.head_dim);
    gw.add_kv_f32(in.arch + ".rope.freq_base", static_cast<float>(in.rope_theta));
    gw.add_kv_u32(in.arch + ".rope.dimension_count",
                  static_cast<uint32_t>(std::round(static_cast<double>(in.head_dim) * in.partial_rot)));
}

void ModelConvertProfile::write_arch_extra_kv(GgufKvSink& gw,
                                              const ConvertMetadataInput& in,
                                              ConvertMetadataOutputs& out) const {
    (void)gw;
    (void)in;
    (void)out;
}

void ModelConvertProfile::write_post_tokenizer_kv(GgufKvSink& gw,
                                                  const ConvertMetadataInput& in,
                                                  const ConvertMetadataOutputs& extra,
                                                  const std::vector<int32_t>& token_map) const {
    (void)gw;
    (void)in;
    (void)extra;
    (void)token_map;
}

std::vector<float> ModelConvertProfile::build_synthetic_rope_freqs(const ConvertMetadataInput& in) const {
    (void)in;
    return {};
}

bool ModelConvertProfile::lookup_custom_layer_tail(std::string_view tail, ConvertLayerTailMapping& out) const {
    (void)tail;
    (void)out;
    return false;
}

namespace {

class DefaultConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "default"; }
};

class LlamaConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "llama"; }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        (void)ignore_merges;
        return "llama-bpe";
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
};

} // namespace

std::string resolve_convert_arch_name(const JsonValue& cfg, const JsonValue& tcfg) {
    std::vector<std::string> archs;
    const JsonValue& a = cfg.at_or_null("architectures");
    if (a.is_array()) {
        for (const auto& it : a.as_array()) archs.push_back(it.as_string());
    }
    std::string mt = convert_ascii_lower(tcfg.at_or_null("model_type").as_string());
    if (mt.empty()) mt = convert_ascii_lower(cfg.at_or_null("model_type").as_string());

    if (cfg.at_or_null("gdp").is_object() &&
        !cfg.at_or_null("hybrid_layer_pattern").as_string().empty()) {
        return "nemochonk";
    }
    for (const auto& ar : archs) {
        if (ar.find("DeepseekV41") != std::string::npos) return "deepseek41";
        if (ar.find("NemotronH") != std::string::npos) {
            const int64_t n_exp = convert_hparam_int(&cfg, &tcfg, {"n_routed_experts", "num_experts", "num_local_experts"}, 0);
            return (n_exp > 0) ? "nemotron_h_moe" : "nemotron_h";
        }
        if (ar.find("Qwen4") != std::string::npos) return "qwen4exp";
        if (ar.find("Qwen3Next") != std::string::npos || ar.find("Qwen3_8") != std::string::npos) return "qwen3next";
        if (ar.find("Qwen3_6") != std::string::npos || ar.find("Ornith") != std::string::npos) return "qwen35moe";
        if (ar.find("Qwen3_5Moe") != std::string::npos) return "qwen35moe";
        if (ar.find("Qwen3_5") != std::string::npos) return "qwen35";
        if (ar.find("HunYuan") != std::string::npos || ar.find("Hy4") != std::string::npos) return "hunyuan-moe";
        if (ar.find("Inkling2") != std::string::npos) return "inkling2";
        if (ar.find("BailingMoeV3") != std::string::npos || ar.find("BailingMoe3") != std::string::npos) return "bailingmoe3";
        if (ar.find("BailingMoe") != std::string::npos) return "bailingmoe2";
        if (ar.find("MuseGlimmer") != std::string::npos) return "muse-glimmer";
        if (ar.find("Gemma4") != std::string::npos) return "gemma4";
        if (ar.find("Gemma3") != std::string::npos) return "gemma3";
        if (ar.find("Gemma2") != std::string::npos) return "gemma2";
        if (ar.find("Qwen3Moe") != std::string::npos) return "qwen3moe";
        if (ar.find("Qwen3") != std::string::npos) return "qwen3";
        if (ar.find("Qwen2") != std::string::npos) return "qwen2";
        if (ar.find("Phi3") != std::string::npos) return "phi3";
        if (ar.find("Mistral") != std::string::npos || ar.find("Llama") != std::string::npos) return "llama";
    }
    if (mt == "deepseek_v41" || mt == "deepseekv41" || mt == "deepseek41") return "deepseek41";
    if (mt == "nemotron_h_moe") return "nemotron_h_moe";
    if (mt == "nemotron_h") {
        const int64_t n_exp = convert_hparam_int(&cfg, &tcfg, {"n_routed_experts", "num_experts", "num_local_experts"}, 0);
        return (n_exp > 0) ? "nemotron_h_moe" : "nemotron_h";
    }
    if (mt == "qwen4_moe" || mt == "qwen4_moe_text" || mt == "qwen4" || mt == "qwen4exp") return "qwen4exp";
    if (mt == "qwen3_next" || mt == "qwen3next" || mt == "qwen3_8" || mt == "qwen38_flash_next") return "qwen3next";
    if (mt == "qwen3_6_moe" || mt == "qwen3_6" || mt == "ornith" || mt == "ornith_1_5") return "qwen35moe";
    if (mt == "qwen3_5_moe" || mt == "qwen3_5_moe_text") return "qwen35moe";
    if (mt == "qwen3_5" || mt == "qwen3_5_text") return "qwen35";
    if (mt == "hunyuan_moe" || mt == "hunyuan-moe" || mt == "hy4" || mt == "hy4_flash") return "hunyuan-moe";
    if (mt == "inkling2" || mt == "inkling_2" || mt == "inkling2_mini") return "inkling2";
    if (mt == "bailing_moe_v3" || mt == "bailingmoe3" || mt == "ling_3_2") return "bailingmoe3";
    if (mt == "bailing_moe" || mt == "bailing_moe_v2" || mt == "bailingmoe2") return "bailingmoe2";
    if (mt == "muse_glimmer" || mt == "muse_glimmer_text" || mt == "muse-glimmer") return "muse-glimmer";
    if (mt == "gemma4" || mt == "gemma4_unified" || mt == "gemma4_unified_text" || mt == "gemma4_text") return "gemma4";
    if (mt == "gemma3" || mt == "gemma3_text") return "gemma3";
    if (mt == "gemma2") return "gemma2";
    if (mt == "qwen3_moe") return "qwen3moe";
    if (mt == "qwen3") return "qwen3";
    if (mt == "qwen2") return "qwen2";
    if (mt == "phi3") return "phi3";
    if (mt == "llama" || mt == "mistral") return "llama";
    return mt.empty() ? "llama" : mt;
}

const ModelConvertProfile& get_model_convert_profile(std::string_view arch) {
    static const DefaultConvertProfile kDefaultProfile;
    static const LlamaConvertProfile kLlamaProfile;
    if (arch == "deepseek41") return get_deepseek41_convert_profile();
    if (arch == "qwen4exp") return get_qwen4exp_convert_profile();
    if (arch == "qwen3next") return get_qwen3next_convert_profile();
    if (arch == "qwen35") return get_qwen35_convert_profile(false);
    if (arch == "qwen35moe") return get_qwen35_convert_profile(true);
    if (arch == "hunyuan-moe") return get_hunyuan_moe_convert_profile();
    if (arch == "inkling2") return get_inkling2_convert_profile();
    if (arch == "bailingmoe2") return get_bailingmoe_convert_profile(false);
    if (arch == "bailingmoe3") return get_bailingmoe_convert_profile(true);
    if (arch == "qwen3moe") return get_qwen3moe_convert_profile();
    if (arch == "qwen2" || arch == "qwen3") return get_qwen_legacy_convert_profile();
    if (arch == "muse-glimmer") return get_muse_glimmer_convert_profile();
    if (arch == "gemma4") return get_gemma4_convert_profile();
    if (arch == "gemma2" || arch == "gemma3") return get_gemma23_convert_profile();
    if (arch == "nemochonk") return get_nemochonk_convert_profile();
    if (arch == "nemotron_h") return get_nemotron_h_convert_profile(false);
    if (arch == "nemotron_h_moe") return get_nemotron_h_convert_profile(true);
    if (arch == "llama") return kLlamaProfile;
    return kDefaultProfile;
}

} // namespace phollama
