#include "convert_profile_internal.hpp"
#include "phollama/safetensors_gguf.hpp"

#include <stdexcept>

namespace phollama {

namespace {

struct NemoChonkLayout {
    std::vector<std::string> blocks;
    std::vector<int> raw_to_block_id;
    uint32_t n_trunk_blocks = 0;
};

NemoChonkLayout parse_nemochonk_layout(std::string_view pattern, uint32_t n_mtp_layers) {
    NemoChonkLayout out;
    size_t i = 0;
    while (i < pattern.size()) {
        const char c = pattern[i];
        if (c != 'M' && c != '*') {
            throw std::runtime_error(std::string("Invalid NemoChonk hybrid_layer_pattern: ") + std::string(pattern));
        }
        std::string blk(1, c);
        ++i;
        if (i < pattern.size() && (pattern[i] == '-' || pattern[i] == 'E')) {
            blk.push_back(pattern[i]);
            ++i;
        }
        const int bid = static_cast<int>(out.blocks.size());
        for (size_t k = 0; k < blk.size(); ++k) {
            out.raw_to_block_id.push_back(bid);
        }
        out.blocks.push_back(std::move(blk));
    }
    out.n_trunk_blocks = static_cast<uint32_t>(out.blocks.size());
    for (uint32_t m = 0; m < n_mtp_layers; ++m) {
        out.blocks.emplace_back("*E");
    }
    return out;
}

constexpr const char* kNemoChonkFallbackChatTemplate =
    "{%- macro content(message, state) -%}\n"
    "    {%- set state.sep = '\\n\\n' if state.text else '' -%}\n"
    "    {%- if message.content is string and message.content -%}\n"
    "        {{- state.sep + message.content -}}\n"
    "        {%- set state.text = true -%}\n"
    "    {%- elif message.content -%}\n"
    "        {%- for part in message.content -%}\n"
    "            {%- if part.type == 'text' -%}\n"
    "                {%- if part.text -%}\n"
    "                    {{- state.sep + part.text -}}\n"
    "                    {%- set state.sep = '' -%}\n"
    "                    {%- set state.text = true -%}\n"
    "                {%- endif -%}\n"
    "            {%- elif part.type in ['image', 'image_url'] and message.role in ['user', 'tool'] -%}\n"
    "                {{- '[IMG]' -}}\n"
    "                {%- set state.sep = '' -%}\n"
    "                {%- set state.text = false -%}\n"
    "            {%- elif part.type == 'thinking' and message.role == 'assistant' -%}\n"
    "                {{- '[THINK]' + part.thinking -}}\n"
    "                {%- set state.sep = '' -%}\n"
    "                {%- set state.text = false -%}\n"
    "                {%- if part.closed is not defined or part.closed -%}\n"
    "                    {{- '[/THINK]' -}}\n"
    "                {%- endif -%}\n"
    "            {%- else -%}\n"
    "                {{- raise_exception('Unsupported content for ' + message.role) -}}\n"
    "            {%- endif -%}\n"
    "        {%- endfor -%}\n"
    "    {%- endif -%}\n"
    "{%- endmacro -%}\n"
    "\n"
    "{{- bos_token -}}\n"
    "{%- set ns = namespace(first_user=true, calls=[], results=[], text=false) -%}\n"
    "{%- for message in messages -%}\n"
    "    {%- set first = loop.first or messages[loop.index0 - 1].role != message.role -%}\n"
    "    {%- set last = loop.last or messages[loop.index].role != message.role -%}\n"
    "    {%- if first or message.role == 'system' -%}\n"
    "        {%- set ns.text = false -%}\n"
    "    {%- endif -%}\n"
    "    {%- if message.role == 'system' -%}\n"
    "        {{- '[SYSTEM_PROMPT]' + content(message, ns) + '[/SYSTEM_PROMPT]' -}}\n"
    "    {%- elif message.role == 'user' -%}\n"
    "        {%- if ns.first_user -%}\n"
    "            {%- set ns.first_user = false -%}\n"
    "            {%- if tools -%}\n"
    "                {{- '[AVAILABLE_TOOLS][' -}}\n"
    "                {%- for tool in tools -%}\n"
    "                    {%- set fn = tool.function -%}\n"
    "                    {%- set spec = {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}} -%}\n"
    "                    {{- {'type': 'function', 'function': spec} | tojson -}}\n"
    "                    {%- if not loop.last %}{{ ', ' }}{% endif -%}\n"
    "                {%- endfor -%}\n"
    "                {{- '][/AVAILABLE_TOOLS]' -}}\n"
    "            {%- endif -%}\n"
    "            {%- set effort = reasoning_effort | default('high', true) -%}\n"
    "            {%- if effort not in ['low', 'high', 'max'] -%}\n"
    "                {{- raise_exception('reasoning_effort must be low, high or max') -}}\n"
    "            {%- endif -%}\n"
    "            {%- set settings = {'reasoning_effort': effort} -%}\n"
    "            {%- if json_schema is defined and json_schema is not none -%}\n"
    "                {%- set settings = {'json_schema': json_schema, 'reasoning_effort': effort} -%}\n"
    "            {%- endif -%}\n"
    "            {{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}\n"
    "        {%- endif -%}\n"
    "        {%- if first %}{{ '[INST]' }}{% endif -%}\n"
    "        {{- content(message, ns) -}}\n"
    "        {%- if last %}{{ '[/INST]' }}{% endif -%}\n"
    "    {%- elif message.role == 'assistant' -%}\n"
    "        {%- if message.reasoning_content -%}\n"
    "            {{- '[THINK]' + message.reasoning_content + '[/THINK]' -}}\n"
    "            {%- set ns.text = false -%}\n"
    "        {%- endif -%}\n"
    "        {{- content(message, ns) -}}\n"
    "        {%- if first %}{% set ns.calls = [] %}{% endif -%}\n"
    "        {%- set ns.calls = ns.calls + (message.tool_calls or []) -%}\n"
    "        {%- if last -%}\n"
    "            {%- for call in ns.calls -%}\n"
    "                {%- set args = call.function.arguments or {} -%}\n"
    "                {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' -}}\n"
    "                {{- args if args is string else args | tojson -}}\n"
    "            {%- endfor -%}\n"
    "            {%- if not message.prefix %}{{ eos_token }}{% endif -%}\n"
    "        {%- endif -%}\n"
    "    {%- elif message.role == 'tool' -%}\n"
    "        {%- set ns.results = ns.results + [message] -%}\n"
    "        {%- if last -%}\n"
    "            {%- set ids = ns.calls | map(attribute='id') | list -%}\n"
    "            {%- for id in ids if id -%}\n"
    "                {%- for result in ns.results if result.tool_call_id == id -%}\n"
    "                    {{- '[TOOL_RESULTS]' + content(result, namespace(text=false)) + '[/TOOL_RESULTS]' -}}\n"
    "                {%- endfor -%}\n"
    "            {%- endfor -%}\n"
    "            {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ids -%}\n"
    "                {{- '[TOOL_RESULTS]' + content(result, namespace(text=false)) + '[/TOOL_RESULTS]' -}}\n"
    "            {%- endfor -%}\n"
    "            {%- set ns.results = [] -%}\n"
    "            {%- set ns.calls = [] -%}\n"
    "        {%- endif -%}\n"
    "    {%- else -%}\n"
    "        {{- raise_exception('Unsupported role: ' + message.role) -}}\n"
    "    {%- endif -%}\n"
    "{%- endfor -%}\n";

class NemoChonkConvertProfile final : public ModelConvertProfile {
public:
    std::string_view name() const override { return "nemochonk"; }

    uint32_t default_kv_heads(uint32_t n_heads) const override {
        (void)n_heads;
        return 1;
    }

    NormPlusOnePolicy norm_plus_one_policy() const override {
        return NormPlusOnePolicy::Never;
    }

    std::string_view auto_moe_quant_override() const override {
        return "none";
    }

    std::string_view extra_embed_tensor_name() const override {
        return "tok_embeddings.weight";
    }

    std::string_view extra_lm_head_tensor_name() const override {
        return "output.weight";
    }

    bool requires_external_moe_cache() const override {
        return true;
    }

    std::string_view fallback_chat_template() const override {
        return kNemoChonkFallbackChatTemplate;
    }

    std::string_view mtp_layer_prefix() const override {
        return "mtp_layers.";
    }

    ConvertLayerLayout build_layer_layout(const JsonValue& cfg,
                                            const JsonValue& tcfg,
                                            uint32_t n_mtp_layers) const override {
        (void)tcfg;
        const std::string pattern = cfg.at_or_null("hybrid_layer_pattern").as_string();
        const NemoChonkLayout parsed = parse_nemochonk_layout(pattern, n_mtp_layers);
        ConvertLayerLayout out;
        out.active = true;
        out.n_trunk_blocks = parsed.n_trunk_blocks;
        out.raw_to_block_id = parsed.raw_to_block_id;
        out.block_is_recurrent.reserve(parsed.blocks.size());
        for (const auto& blk : parsed.blocks) {
            out.block_is_recurrent.push_back(blk.find('M') != std::string::npos ? 1 : 0);
        }
        const JsonValue& gdp = cfg.at_or_null("gdp");
        out.reorder_n_heads = static_cast<uint32_t>(gdp.at_or_null("n_qk_heads").as_int(24));
        out.reorder_group_size = static_cast<uint32_t>(gdp.at_or_null("num_householder").as_int(3));
        out.mix_max_forget = static_cast<float>(
            cfg.at_or_null("residual").at_or_null("wide_residual")
                .at_or_null("retention").at_or_null("max_forget").as_double(0.1));
        return out;
    }

    std::vector<ConvertStackedExpertProj> stacked_expert_projs() const override {
        return {
            {"ffn_up_exps.weight", false},
            {"ffn_down_exps.weight", true},
        };
    }

    bool parse_stacked_expert_tail(std::string_view tail,
                                   uint32_t& expert_id_out,
                                   size_t& proj_idx_out) const override {
        constexpr std::string_view kPrefix = "experts.";
        constexpr std::string_view kSuffix = ".weight";
        if (tail.size() <= kPrefix.size() + kSuffix.size() ||
            tail.compare(0, kPrefix.size(), kPrefix) != 0 ||
            tail.compare(tail.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) {
            return false;
        }
        const size_t pos_dot = tail.find('.', kPrefix.size());
        if (pos_dot == std::string::npos || pos_dot == kPrefix.size()) {
            return false;
        }
        const std::string_view rem = tail.substr(pos_dot + 1);
        size_t proj = 0;
        if (rem == "w1.weight") {
            proj = 0;
        } else if (rem == "w2.weight") {
            proj = 1;
        } else {
            return false;
        }
        uint32_t eid = 0;
        for (size_t i = kPrefix.size(); i < pos_dot; ++i) {
            const char ch = tail[i];
            if (ch < '0' || ch > '9') return false;
            eid = eid * 10u + static_cast<uint32_t>(ch - '0');
        }
        expert_id_out = eid;
        proj_idx_out = proj;
        return true;
    }

    bool lookup_conv1d_qkv_triplet(std::string_view tail,
                                   std::string_view& k_tail_out,
                                   std::string_view& v_tail_out,
                                   std::string_view& gguf_suffix_out) const override {
        if (tail == "attention.q_conv1d.weight") {
            k_tail_out = "attention.k_conv1d.weight";
            v_tail_out = "attention.v_conv1d.weight";
            gguf_suffix_out = "ssm_conv1d.weight";
            return true;
        }
        return false;
    }

    bool is_ignored_layer_tail(std::string_view tail) const override {
        return tail == "attention.k_conv1d.weight" ||
               tail == "attention.v_conv1d.weight";
    }

    bool is_precision_sensitive_dense_tensor(std::string_view gname) const override {
        return gname.find("ssm_") != std::string_view::npos ||
               gname.find("indexer.") != std::string_view::npos ||
               gname.find("ffn_latent_") != std::string_view::npos ||
               gname.find("ffn_gate_inp") != std::string_view::npos;
    }

    void refine_probe_metadata(const JsonValue& cfg,
                               const JsonValue& tcfg,
                               ConvertProbeExtras& out) const override {
        (void)tcfg;
        const std::string pat = cfg.at_or_null("hybrid_layer_pattern").as_string();
        if (!pat.empty()) {
            const uint32_t compacted = parse_nemochonk_layout(pat, 0).n_trunk_blocks;
            if (compacted > 0) {
                out.n_blocks = compacted;
            }
        }
        if (out.n_experts == 0 && cfg.at_or_null("moe").is_object()) {
            out.n_experts = static_cast<uint32_t>(
                std::max<int64_t>(0, cfg.at_or_null("moe").at_or_null("num_experts").as_int(0)));
        }
        if (cfg.at_or_null("converted").at_or_null("PackMxfp4RoutedExperts").as_bool(false)) {
            out.quantization = "mxfp4";
        }
    }

    bool lookup_custom_global_tensor(std::string_view name,
                                     bool is_mtp,
                                     ConvertLayerTailMapping& out) const override {
        if (!is_mtp) {
            if (name == "wide_residual_readout.read_logit") {
                out = {"hc_head_read.weight", true, false, ConvertTailTransform::SigmoidF32};
                return true;
            }
            return false;
        }
        struct MtpGlobalSpec {
            const char* st_name;
            const char* gguf_suffix;
            bool is_norm;
        };
        static constexpr MtpGlobalSpec kMtpSpecs[] = {
            {"mtp_linear.weight", "eh_proj.weight", false},
            {"mtp_norm_e.weight", "enorm.weight", true},
            {"mtp_norm_h.weight", "hnorm.weight", true},
            {"mtp_norm.weight", "shared_head_norm.weight", true},
        };
        for (const auto& sp : kMtpSpecs) {
            if (name == sp.st_name) {
                out = {sp.gguf_suffix, sp.is_norm, false, ConvertTailTransform::None};
                return true;
            }
        }
        return false;
    }

    bool lookup_custom_layer_tail(std::string_view tail, ConvertLayerTailMapping& out) const override {
        struct NemoChonkTailSpec {
            const char* st_tail;
            const char* gguf_suffix;
            bool is_norm;
            bool is_gate;
            ConvertTailTransform transform;
        };
        static constexpr NemoChonkTailSpec kSpecs[] = {
            {"attention_connection.reader.read_logit", "hc_attn_read.weight", true, false, ConvertTailTransform::SigmoidF32},
            {"attention_connection.writer.write_logit", "hc_attn_write.weight", true, false, ConvertTailTransform::TwoSigmoidF32},
            {"attention_connection.writer.discount.retention_logit", "hc_attn_mix.weight", true, false, ConvertTailTransform::DiagRetentionMixF32},
            {"ffn_connection.reader.read_logit", "hc_ffn_read.weight", true, false, ConvertTailTransform::SigmoidF32},
            {"ffn_connection.writer.write_logit", "hc_ffn_write.weight", true, false, ConvertTailTransform::TwoSigmoidF32},
            {"ffn_connection.writer.discount.retention_logit", "hc_ffn_mix.weight", true, false, ConvertTailTransform::DiagRetentionMixF32},
            {"shortcut_moe_reader.read_logit", "hc_moe_read.weight", true, false, ConvertTailTransform::SigmoidF32},
            {"shortcut_moe_pre_norm.weight", "ffn_pre_exp_norm.weight", true, false, ConvertTailTransform::None},
            {"attention_norm.weight", "attn_norm.weight", true, false, ConvertTailTransform::None},
            {"ffn_norm.weight", "ffn_norm.weight", true, false, ConvertTailTransform::None},
            {"routed_expert_norm.weight", "ffn_routed_norm.weight", true, false, ConvertTailTransform::None},
            {"attention.o_norm.weight", "ssm_norm.weight", true, false, ConvertTailTransform::None},
            {"attention.indexer.q_input_norm.weight", "indexer.q_norm.weight", true, false, ConvertTailTransform::None},
            {"attention.indexer.q_input_norm.bias", "indexer.q_norm.bias", true, false, ConvertTailTransform::None},
            {"attention.indexer.k_norm.weight", "indexer.k_norm.weight", true, false, ConvertTailTransform::None},
            {"attention.indexer.k_norm.bias", "indexer.k_norm.bias", true, false, ConvertTailTransform::None},
            {"attention.indexer.weights_proj.weight", "indexer.proj.weight", false, false, ConvertTailTransform::None},
            {"attention.indexer.wk.weight", "indexer.attn_k.weight", false, false, ConvertTailTransform::None},
            {"attention.indexer.wq_b.weight", "indexer.attn_q_b.weight", false, false, ConvertTailTransform::None},
            {"attention.wq.weight", "attn_q.weight", false, false, ConvertTailTransform::None},
            {"attention.wk.weight", "attn_k.weight", false, false, ConvertTailTransform::InterleavedHeadReorderIfRecurrent},
            {"attention.wv.weight", "attn_v.weight", false, false, ConvertTailTransform::InterleavedHeadReorderIfRecurrent},
            {"attention.wo.weight", "attn_output.weight", false, false, ConvertTailTransform::None},
            {"attention.wo_gate.weight", "attn_gate.weight", false, false, ConvertTailTransform::None},
            {"attention.w_decay.weight", "ssm_alpha.weight", false, false, ConvertTailTransform::None},
            {"attention.w_beta.weight", "ssm_beta.weight", false, false, ConvertTailTransform::InterleavedHeadReorder},
            {"attention.decay.A_log", "ssm_a.weight", true, false, ConvertTailTransform::NegExp},
            {"attention.decay.dt_bias", "ssm_dt.bias", true, false, ConvertTailTransform::None},
            {"ffn.ffn.w1.weight", "ffn_up.weight", false, false, ConvertTailTransform::None},
            {"ffn.ffn.w2.weight", "ffn_down.weight", false, false, ConvertTailTransform::None},
            {"gate.weight", "ffn_gate_inp.weight", false, true, ConvertTailTransform::None},
            {"router_biases", "exp_probs_b.bias", true, false, ConvertTailTransform::None},
            {"routed_expert_down_proj.weight", "ffn_latent_down.weight", false, false, ConvertTailTransform::None},
            {"routed_expert_up_proj.weight", "ffn_latent_up.weight", false, false, ConvertTailTransform::None},
            {"shared_experts.w1.weight", "ffn_up_shexp.weight", false, false, ConvertTailTransform::None},
            {"shared_experts.w2.weight", "ffn_down_shexp.weight", false, false, ConvertTailTransform::None},
        };
        for (const auto& sp : kSpecs) {
            if (tail == sp.st_tail) {
                out = {sp.gguf_suffix, sp.is_norm, sp.is_gate, sp.transform};
                return true;
            }
        }
        return false;
    }

    uint32_t detect_mtp_layers(const JsonValue& cfg,
                               const JsonValue& tcfg,
                               bool include_mtp,
                               bool has_mtp_layer0_tensors) const override {
        (void)tcfg;
        if (!include_mtp || !has_mtp_layer0_tensors) return 0;
        const JsonValue& mtp = cfg.at_or_null("mtp");
        if (!mtp.is_object()) return 0;
        if (mtp.at_or_null("n_layers").as_int(0) != 1 ||
            !mtp.at_or_null("is_moe").as_bool(false) ||
            mtp.at_or_null("norm_strategy").as_string() != "megatron") {
            return 0;
        }
        const JsonValue& dsa = cfg.at_or_null("dsa");
        const JsonValue& mdsa = mtp.at_or_null("dsa");
        if (!dsa.is_object() || !mdsa.is_object()) return 0;
        if (mdsa.at_or_null("n_heads").as_int(-1) != dsa.at_or_null("n_heads").as_int(-2) ||
            mdsa.at_or_null("head_dim").as_int(-1) != dsa.at_or_null("head_dim").as_int(-2) ||
            mdsa.at_or_null("topk").as_int(-1) != dsa.at_or_null("topk").as_int(-2) ||
            mdsa.at_or_null("norm_eps").as_double(-1.0) != dsa.at_or_null("norm_eps").as_double(-2.0)) {
            return 0;
        }
        return 1;
    }

    void write_attention_and_rope_kv(GgufKvSink& gw, const ConvertMetadataInput& in) const override {
        const JsonValue* cfg = in.config;
        const std::string pattern = cfg ? cfg->at_or_null("hybrid_layer_pattern").as_string() : "";
        const NemoChonkLayout layout = parse_nemochonk_layout(pattern, in.n_mtp_layers);
        const uint32_t total_blocks = static_cast<uint32_t>(layout.blocks.size());

        std::vector<uint32_t> n_kv_arr;
        std::vector<uint32_t> ff_arr;
        n_kv_arr.reserve(total_blocks);
        ff_arr.reserve(total_blocks);
        for (const auto& blk : layout.blocks) {
            const bool is_recr = (blk.find('M') != std::string::npos);
            const bool has_dense = (blk.find('-') != std::string::npos);
            n_kv_arr.push_back(is_recr ? 0u : in.n_kv_heads);
            ff_arr.push_back(has_dense ? in.n_ff : 0u);
        }

        gw.add_kv_array_u32(in.arch + ".attention.head_count_kv", n_kv_arr);
        gw.add_kv_array_u32(in.arch + ".feed_forward_length", ff_arr);
        gw.add_kv_u32(in.arch + ".attention.key_length", in.head_dim);
        gw.add_kv_u32(in.arch + ".attention.value_length", in.head_dim);
    }

    void write_arch_extra_kv(GgufKvSink& gw,
                             const ConvertMetadataInput& in,
                             ConvertMetadataOutputs& out) const override {
        const JsonValue* cfg = in.config;
        if (!cfg || !cfg->is_object()) {
            throw std::runtime_error("NemoChonk config is missing");
        }
        const JsonValue& moe = cfg->at_or_null("moe");
        const JsonValue& gdp = cfg->at_or_null("gdp");
        const JsonValue& dsa = cfg->at_or_null("dsa");
        const JsonValue& wide = cfg->at_or_null("residual").at_or_null("wide_residual");

        const std::string pattern = cfg->at_or_null("hybrid_layer_pattern").as_string();
        const NemoChonkLayout layout = parse_nemochonk_layout(pattern, in.n_mtp_layers);
        const uint32_t exp_ff = static_cast<uint32_t>(moe.at_or_null("expert_hidden_dim").as_int(0));
        std::vector<uint32_t> ff_exp_arr;
        ff_exp_arr.reserve(layout.blocks.size());
        for (const auto& blk : layout.blocks) {
            ff_exp_arr.push_back((blk.find('E') != std::string::npos) ? exp_ff : 0u);
        }

        const std::string strategy = moe.at_or_null("renorm_strategy").as_string();
        if (strategy != "SIGMOID" && strategy != "NORMALIZED_SIGMOID") {
            throw std::runtime_error("Unsupported NemoChonk routing strategy: " + strategy);
        }

        gw.add_kv_u32(in.arch + ".expert_count", static_cast<uint32_t>(moe.at_or_null("num_experts").as_int(0)));
        gw.add_kv_u32(in.arch + ".expert_used_count", static_cast<uint32_t>(moe.at_or_null("num_experts_per_tok").as_int(0)));
        gw.add_kv_u32(in.arch + ".expert_shared_count", static_cast<uint32_t>(moe.at_or_null("num_shared_experts").as_int(0)));
        gw.add_kv_array_u32(in.arch + ".expert_feed_forward_length", ff_exp_arr);
        gw.add_kv_f32(in.arch + ".expert_weights_scale", static_cast<float>(moe.at_or_null("routed_scale").as_double(1.0)));
        gw.add_kv_bool(in.arch + ".expert_weights_norm", strategy == "NORMALIZED_SIGMOID");
        gw.add_kv_u32(in.arch + ".expert_gating_func", 2u); // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
        gw.add_kv_string(in.arch + ".router_bias_space", moe.at_or_null("router_bias_space").as_string_or("score"));
        gw.add_kv_u32(in.arch + ".moe_latent_size", static_cast<uint32_t>(moe.at_or_null("expert_latent_dim").as_int(0)));

        const uint32_t idx_heads = static_cast<uint32_t>(dsa.at_or_null("n_heads").as_int(0));
        const uint32_t idx_dim = static_cast<uint32_t>(dsa.at_or_null("head_dim").as_int(0));
        const uint32_t idx_topk = static_cast<uint32_t>(dsa.at_or_null("topk").as_int(0));
        const float dsa_norm_eps = static_cast<float>(dsa.at_or_null("norm_eps").as_double(1e-6));
        gw.add_kv_u32(in.arch + ".attention.indexer.head_count", idx_heads);
        gw.add_kv_u32(in.arch + ".attention.indexer.key_length", idx_dim);
        gw.add_kv_u32(in.arch + ".attention.indexer.top_k", idx_topk);
        gw.add_kv_f32(in.arch + ".attention.layer_norm_epsilon", dsa_norm_eps);
        out.indexer_n_head = idx_heads;
        out.indexer_head_dim = idx_dim;

        const uint32_t n_qk_heads = static_cast<uint32_t>(gdp.at_or_null("n_qk_heads").as_int(0));
        const uint32_t qk_hdim = static_cast<uint32_t>(gdp.at_or_null("qk_head_dim").as_int(0));
        const uint32_t n_v_heads = static_cast<uint32_t>(gdp.at_or_null("n_v_heads").as_int(0));
        const uint32_t v_hdim = static_cast<uint32_t>(gdp.at_or_null("v_head_dim").as_int(0));
        gw.add_kv_u32(in.arch + ".ssm.conv_kernel", static_cast<uint32_t>(gdp.at_or_null("conv_kernel_size").as_int(4)));
        gw.add_kv_u32(in.arch + ".ssm.group_count", n_qk_heads);
        gw.add_kv_u32(in.arch + ".ssm.state_size", qk_hdim);
        gw.add_kv_u32(in.arch + ".ssm.time_step_rank", n_v_heads);
        gw.add_kv_u32(in.arch + ".ssm.inner_size", n_v_heads * v_hdim);
        const JsonValue& decay_lb = gdp.at_or_null("decay").at_or_null("lower_bound");
        if (decay_lb.is_number()) {
            gw.add_kv_f32(in.arch + ".ssm.decay_min", static_cast<float>(decay_lb.as_double(0.0)));
        }

        gw.add_kv_u32(in.arch + ".hyper_connection.count", static_cast<uint32_t>(wide.at_or_null("num_residuals").as_int(3)));
    }
};

} // namespace

const ModelConvertProfile& get_nemochonk_convert_profile() {
    static const NemoChonkConvertProfile kProfile;
    return kProfile;
}

} // namespace phollama
