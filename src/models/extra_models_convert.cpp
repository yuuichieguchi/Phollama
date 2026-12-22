#include "convert_profile_internal.hpp"

#include <algorithm>

namespace phollama {

namespace {

void write_common_moe_kv(GgufKvSink& gw, const ConvertMetadataInput& in) {
    auto h_int = [&](std::initializer_list<const char*> keys, int64_t def) {
        return convert_hparam_int(in.config, in.text_config, keys, def);
    };
    uint32_t n_exp = static_cast<uint32_t>(h_int({"num_experts", "num_local_experts"}, 0));
    uint32_t n_exp_used = static_cast<uint32_t>(h_int({"num_experts_per_tok"}, 0));
    uint32_t exp_ff = static_cast<uint32_t>(h_int({"moe_intermediate_size"}, 0));
    uint32_t shexp_ff = static_cast<uint32_t>(h_int({"shared_expert_intermediate_size"}, 0));
    if (n_exp > 0) gw.add_kv_u32(in.arch + ".expert_count", n_exp);
    if (n_exp_used > 0) gw.add_kv_u32(in.arch + ".expert_used_count", n_exp_used);
    if (exp_ff > 0) gw.add_kv_u32(in.arch + ".expert_feed_forward_length", exp_ff);
    if (shexp_ff > 0) gw.add_kv_u32(in.arch + ".expert_shared_feed_forward_length", shexp_ff);
}

class Qwen3NextConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "qwen3next"; }
    std::string tokenizer_pre_name(bool) const override { return "qwen35"; }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs&) const override {
        write_common_moe_kv(gw, in);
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
                      static_cast<uint32_t>(convert_hparam_int(
                          in.config, in.text_config, {"full_attention_interval"}, 4)));
    }
};

class HunyuanMoeConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "hunyuan-moe"; }
    std::string tokenizer_pre_name(bool) const override { return "default"; }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs&) const override {
        write_common_moe_kv(gw, in);
        uint32_t n_shared = static_cast<uint32_t>(
            convert_hparam_int(in.config, in.text_config, {"num_shared_experts"}, 0));
        if (n_shared > 0) {
            gw.add_kv_u32(in.arch + ".expert_shared_count", n_shared);
        }
    }
};

class Inkling2ConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "inkling2"; }
    std::string tokenizer_pre_name(bool) const override { return "default"; }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs&) const override {
        write_common_moe_kv(gw, in);
    }
};

class BailingMoeConvertProfile final : public ModelConvertProfile {
public:
    explicit BailingMoeConvertProfile(bool v3) : v3_(v3) {}
    std::string_view name() const override { return v3_ ? "bailingmoe3" : "bailingmoe2"; }
    std::string tokenizer_pre_name(bool) const override { return "default"; }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs&) const override {
        write_common_moe_kv(gw, in);
        uint32_t n_shared = static_cast<uint32_t>(
            convert_hparam_int(in.config, in.text_config, {"num_shared_experts"}, 1));
        gw.add_kv_u32(in.arch + ".expert_shared_count", n_shared);
    }

private:
    bool v3_;
};

} // namespace

const ModelConvertProfile& get_qwen3next_convert_profile() {
    static const Qwen3NextConvertProfile p;
    return p;
}

const ModelConvertProfile& get_hunyuan_moe_convert_profile() {
    static const HunyuanMoeConvertProfile p;
    return p;
}

const ModelConvertProfile& get_inkling2_convert_profile() {
    static const Inkling2ConvertProfile p;
    return p;
}

const ModelConvertProfile& get_bailingmoe_convert_profile(bool v3) {
    static const BailingMoeConvertProfile p2(false);
    static const BailingMoeConvertProfile p3(true);
    return v3 ? p3 : p2;
}

} // namespace phollama
