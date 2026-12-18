#include "convert_profile_internal.hpp"
#include "phollama/safetensors_gguf.hpp"

#include <algorithm>

namespace phollama {

namespace {

class DeepSeek41ConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "deepseek41"; }

    ConvertTokenClass classify_control_token(std::string_view tok) const override {
        if (tok.size() >= 6 && tok.starts_with("<｜") && tok.ends_with("｜>")) {
            return ConvertTokenClass::Control;
        }
        return ConvertTokenClass::Default;
    }

    std::string tokenizer_pre_name(bool ignore_merges) const override {
        (void)ignore_merges;
        return "deepseek-v3";
    }

    uint32_t default_kv_heads(uint32_t n_heads) const override {
        (void)n_heads;
        return 1;
    }

    uint32_t fallback_ff_length(const JsonValue& cfg, const JsonValue& tcfg) const override {
        return static_cast<uint32_t>(convert_hparam_int(&cfg, &tcfg, {"moe_intermediate_size"}, 0));
    }

    void write_attention_and_rope_kv(GgufKvSink& gw, const ConvertMetadataInput& in) const override {
        gw.add_kv_u32(in.arch + ".feed_forward_length", in.n_ff);
        gw.add_kv_u32(in.arch + ".attention.head_count_kv", in.n_kv_heads);
        gw.add_kv_u32(in.arch + ".attention.key_length", in.head_dim);
        gw.add_kv_u32(in.arch + ".attention.value_length", in.head_dim);
        gw.add_kv_f32(in.arch + ".rope.freq_base", static_cast<float>(in.rope_theta));

        uint32_t qk_rope = static_cast<uint32_t>(
            convert_hparam_int(in.config, in.text_config, {"qk_rope_head_dim"}, 64));
        gw.add_kv_u32(in.arch + ".rope.dimension_count", qk_rope);

        const JsonValue& rs = (in.rope_params && in.rope_params->is_object())
            ? *in.rope_params
            : ((in.text_config && in.text_config->at_or_null("rope_scaling").is_object())
                   ? in.text_config->at_or_null("rope_scaling")
                   : (in.config ? in.config->at_or_null("rope_scaling") : JsonValue()));
        if (rs.is_object()) {
            const JsonValue& rs_eff = rs.at_or_null("full_attention").is_object()
                ? rs.at_or_null("full_attention") : rs;
            std::string rtype = convert_ascii_lower(rs_eff.at_or_null("rope_type").as_string_or(
                rs_eff.at_or_null("type").as_string()));
            if (rtype == "yarn") {
                gw.add_kv_string(in.arch + ".rope.scaling.type", "yarn");
                if (rs_eff.contains("factor")) {
                    gw.add_kv_f32(in.arch + ".rope.scaling.factor",
                                  static_cast<float>(rs_eff.at_or_null("factor").as_double(1.0)));
                }
                int64_t orig_ctx = rs_eff.at_or_null("original_max_position_embeddings").as_int(0);
                if (orig_ctx > 0) {
                    gw.add_kv_u32(in.arch + ".rope.scaling.original_context_length",
                                  static_cast<uint32_t>(orig_ctx));
                }
                if (rs_eff.contains("beta_fast")) {
                    gw.add_kv_f32(in.arch + ".rope.scaling.yarn_beta_fast",
                                  static_cast<float>(rs_eff.at_or_null("beta_fast").as_double(32.0)));
                }
                if (rs_eff.contains("beta_slow")) {
                    gw.add_kv_f32(in.arch + ".rope.scaling.yarn_beta_slow",
                                  static_cast<float>(rs_eff.at_or_null("beta_slow").as_double(1.0)));
                }
                if (rs_eff.contains("mscale_all_dim")) {
                    gw.add_kv_f32(in.arch + ".rope.scaling.yarn_log_multiplier",
                                  0.1f * static_cast<float>(rs_eff.at_or_null("mscale_all_dim").as_double(1.0)));
                }
            }
        }
    }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs& out) const override {
        auto h_int = [&](std::initializer_list<const char*> keys, int64_t def) {
            return convert_hparam_int(in.config, in.text_config, keys, def);
        };
        auto h_dbl = [&](std::initializer_list<const char*> keys, double def) {
            return convert_hparam_double(in.config, in.text_config, keys, def);
        };
        auto h_bool = [&](std::initializer_list<const char*> keys, bool def) {
            return convert_hparam_bool(in.config, in.text_config, keys, def);
        };
        auto h_u32_arr = [&](const char* key) {
            return convert_hparam_u32_array(in.config, in.text_config, key);
        };

        gw.add_kv_u32(in.arch + ".attention.q_lora_rank", static_cast<uint32_t>(h_int({"q_lora_rank"}, 1280)));
        gw.add_kv_u32(in.arch + ".attention.sliding_window", static_cast<uint32_t>(h_int({"sliding_window"}, 4096)));

        uint32_t n_exp = static_cast<uint32_t>(h_int({"n_routed_experts", "num_experts"}, 384));
        uint32_t n_exp_used = static_cast<uint32_t>(h_int({"num_experts_per_tok"}, 6));
        uint32_t exp_ff = static_cast<uint32_t>(h_int({"moe_intermediate_size"}, 2304));
        uint32_t n_shexp = static_cast<uint32_t>(h_int({"n_shared_experts"}, 1));
        float routed_scale = static_cast<float>(h_dbl({"routed_scaling_factor"}, 1.0));
        bool norm_topk = h_bool({"norm_topk_prob"}, true);
        float swiglu_lim = static_cast<float>(h_dbl({"swiglu_limit"}, 0.0));

        gw.add_kv_u32(in.arch + ".expert_count", n_exp);
        gw.add_kv_u32(in.arch + ".expert_used_count", n_exp_used);
        gw.add_kv_u32(in.arch + ".expert_feed_forward_length", exp_ff);
        gw.add_kv_u32(in.arch + ".expert_shared_count", n_shexp);
        gw.add_kv_f32(in.arch + ".expert_weights_scale", routed_scale);
        gw.add_kv_bool(in.arch + ".expert_weights_norm", norm_topk);
        gw.add_kv_u32(in.arch + ".expert_gating_func", 4u); // LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS
        gw.add_kv_array_f32(in.arch + ".swiglu_clamp_exp", std::vector<float>(in.n_layers, swiglu_lim));
        gw.add_kv_array_f32(in.arch + ".swiglu_clamp_shexp", std::vector<float>(in.n_layers, swiglu_lim));

        gw.add_kv_u32(in.arch + ".attention.indexer.head_count",
                      static_cast<uint32_t>(h_int({"index_n_heads"}, 64)));
        gw.add_kv_u32(in.arch + ".attention.indexer.key_length",
                      static_cast<uint32_t>(h_int({"index_head_dim"}, 128)));
        gw.add_kv_u32(in.arch + ".attention.indexer.top_k",
                      static_cast<uint32_t>(h_int({"index_topk"}, 2048)));

        gw.add_kv_u32(in.arch + ".attention.output_group_count",
                      static_cast<uint32_t>(h_int({"o_groups"}, 1)));
        gw.add_kv_u32(in.arch + ".attention.output_lora_rank",
                      static_cast<uint32_t>(h_int({"o_lora_rank"}, 1280)));
        gw.add_kv_f32(in.arch + ".attention.compress_rope_freq_base",
                      static_cast<float>(h_dbl({"compress_rope_theta"}, 10000.0)));

        std::vector<uint32_t> comp_ratios = h_u32_arr("compress_ratios");
        if (comp_ratios.empty()) comp_ratios.assign(in.n_layers, 0);
        gw.add_kv_array_u32(in.arch + ".attention.compress_ratios", comp_ratios);

        gw.add_kv_array_u32(in.arch + ".attention.kv_source_layers", h_u32_arr("kv_source_layer_ids"));
        gw.add_kv_array_u32(in.arch + ".attention.indexer.source_layers", h_u32_arr("index_source_layer_ids"));

        int64_t cand_src = h_int({"candidate_source_layer_id"}, -1);
        if (cand_src >= 0) {
            gw.add_kv_i32(in.arch + ".attention.indexer.candidate_source_layer", static_cast<int32_t>(cand_src));
            gw.add_kv_u32(in.arch + ".attention.indexer.candidate_top_k_blocks",
                          static_cast<uint32_t>(h_int({"candidate_topk_blocks"}, 1)));
            gw.add_kv_u32(in.arch + ".attention.indexer.candidate_block_size",
                          static_cast<uint32_t>(h_int({"candidate_block_size"}, 64)));
        }

        gw.add_kv_u32(in.arch + ".hyper_connection.count", static_cast<uint32_t>(h_int({"hc_mult"}, 4)));
        gw.add_kv_u32(in.arch + ".hyper_connection.sinkhorn_iterations",
                      static_cast<uint32_t>(h_int({"hc_sinkhorn_iters"}, 20)));
        gw.add_kv_f32(in.arch + ".hyper_connection.epsilon", static_cast<float>(h_dbl({"hc_eps"}, 1e-6)));
        gw.add_kv_u32(in.arch + ".hash_layer_count", static_cast<uint32_t>(h_int({"num_hash_layers"}, 0)));

        out.engram_layers = h_u32_arr("engram_layer_ids");
    }

    void write_post_tokenizer_kv(GgufKvSink& gw,
                                 const ConvertMetadataInput& in,
                                 const ConvertMetadataOutputs& extra,
                                 const std::vector<int32_t>& token_map) const override {
        if (extra.engram_layers.empty()) return;
        auto h_int = [&](std::initializer_list<const char*> keys, int64_t def) {
            return convert_hparam_int(in.config, in.text_config, keys, def);
        };

        size_t max_ngram = static_cast<size_t>(std::max<int64_t>(2, h_int({"engram_max_ngram_size"}, 3)));
        size_t n_eheads = static_cast<size_t>(std::max<int64_t>(1, h_int({"engram_n_heads"}, 8)));
        uint64_t ev_size = static_cast<uint64_t>(std::max<int64_t>(2, h_int({"engram_vocab_size"}, 128000)));
        uint32_t e_dim = static_cast<uint32_t>(h_int({"engram_head_dim"}, 128));
        uint32_t epad_id = static_cast<uint32_t>(std::max<int64_t>(0, h_int({"engram_pad_token_id"}, 0)));

        std::vector<uint64_t> primes = compute_dsv41_engram_primes(
            extra.engram_layers.size(), max_ngram, n_eheads, ev_size);
        std::vector<uint64_t> offsets(primes.size(), 0);
        uint64_t acc = 0;
        for (size_t i = 0; i < primes.size(); ++i) {
            offsets[i] = acc;
            acc += primes[i];
        }

        uint64_t cvocab = static_cast<uint64_t>(h_int({"engram_compressed_vocab_size"}, 0));
        if (cvocab == 0 && !token_map.empty()) {
            int32_t mx = 0;
            for (int32_t v : token_map) mx = std::max(mx, v);
            cvocab = static_cast<uint64_t>(mx) + 1ULL;
        }
        std::vector<uint64_t> mults = compute_dsv41_engram_multipliers(
            extra.engram_layers, max_ngram, std::max<uint64_t>(1, cvocab));

        gw.add_kv_array_u32(in.arch + ".ple.layers", extra.engram_layers);
        gw.add_kv_u32(in.arch + ".ple.ngram_size", static_cast<uint32_t>(max_ngram));
        gw.add_kv_u32(in.arch + ".ple.heads_per_ngram", static_cast<uint32_t>(n_eheads));
        gw.add_kv_u32(in.arch + ".embedding_length_per_layer_input", e_dim);
        gw.add_kv_array_u64(in.arch + ".ple.layer_multipliers", mults);
        gw.add_kv_array_u64(in.arch + ".ple.head_offsets", offsets);
        gw.add_kv_array_u64(in.arch + ".ple.head_vocab_sizes", primes);
        gw.add_kv_u32(in.arch + ".engram.pad_token_id", epad_id);
        gw.add_kv_array_i32(in.arch + ".engram.token_map", token_map);
    }

    bool supports_ple_sharded_table() const override { return true; }
    bool non_native_ple_always_bf16() const override { return true; }

    std::string_view extra_embed_tensor_name() const override { return "embed.weight"; }
    std::string_view extra_lm_head_tensor_name() const override { return "head.weight"; }
    bool uses_dsv41_layer_layout() const override { return true; }

    bool lookup_custom_layer_tail(std::string_view tail, ConvertLayerTailMapping& out) const override {
        struct Dsv41TailSpec {
            const char* st_tail;
            const char* gguf_suffix;
            bool is_norm;
            bool is_gate;
        };
        static constexpr Dsv41TailSpec kSpecs[] = {
            {"hc_attn_fn", "hc_attn_fn.weight", false, false},
            {"hc_attn_base", "hc_attn_base.weight", true, false},
            {"hc_attn_scale", "hc_attn_scale.weight", true, false},
            {"hc_ffn_fn", "hc_ffn_fn.weight", false, false},
            {"hc_ffn_base", "hc_ffn_base.weight", true, false},
            {"hc_ffn_scale", "hc_ffn_scale.weight", true, false},
            {"attn_norm.weight", "attn_norm.weight", true, false},
            {"ffn_norm.weight", "ffn_norm.weight", true, false},
            {"attn.attn_sink", "attn_sinks.weight", true, false},
            {"attn.wq_a.weight", "attn_q_a.weight", false, false},
            {"attn.q_norm.weight", "attn_q_a_norm.weight", true, false},
            {"attn.wq_b.weight", "attn_q_b.weight", false, false},
            {"attn.wkv.weight", "attn_kv.weight", false, false},
            {"attn.kv_norm.weight", "attn_kv_a_norm.weight", true, false},
            {"attn.wo_a.weight", "attn_output_a.weight", false, false},
            {"attn.wo_b.weight", "attn_output_b.weight", false, false},
            {"attn.compressor.wkv.weight", "attn_compressor_kv.weight", false, false},
            {"attn.compressor.wgate.weight", "attn_compressor_gate.weight", false, false},
            {"attn.compressor.norm.weight", "attn_compressor_norm.weight", true, false},
            {"attn.indexer.wk.weight", "indexer.attn_k.weight", false, false},
            {"attn.indexer.k_norm.weight", "indexer.k_norm.weight", true, false},
            {"attn.indexer.wq_b.weight", "indexer.attn_q_b.weight", false, false},
            {"attn.indexer.weights_proj.weight", "indexer.proj.weight", false, false},
            {"engram.wkv.weight", "engram_kv.weight", false, false},
            {"ffn.gate.weight", "ffn_gate_inp.weight", false, true},
            {"ffn.gate.bias", "exp_probs_b.bias", true, false},
            {"ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight", false, false},
            {"ffn.shared_experts.w2.weight", "ffn_down_shexp.weight", false, false},
            {"ffn.shared_experts.w3.weight", "ffn_up_shexp.weight", false, false},
        };
        for (const auto& sp : kSpecs) {
            if (tail == sp.st_tail) {
                out.gguf_suffix = sp.gguf_suffix;
                out.is_norm = sp.is_norm;
                out.is_gate = sp.is_gate;
                return true;
            }
        }
        return false;
    }

    bool supports_dspark_draft() const override { return true; }
    std::string_view auto_moe_quant_override() const override { return "none"; }
};

} // namespace

const ModelConvertProfile& get_deepseek41_convert_profile() {
    static const DeepSeek41ConvertProfile kProfile;
    return kProfile;
}

} // namespace phollama
