#include "chat_profile_internal.hpp"

#include <sstream>

namespace phollama {

ChatTemplateMarkers inspect_chat_template_markers(std::string_view chat_template) {
    ChatTemplateMarkers m;
    m.has_dsml_v41 = (chat_template.find("｜DSML｜ calls") != std::string_view::npos);
    m.has_dsml_v4 =
        (chat_template.find("｜DSML｜tool_calls") != std::string_view::npos ||
         chat_template.find("｜DSML｜function_calls") != std::string_view::npos);
    m.has_xml_markers =
        (chat_template.find("<function=") != std::string_view::npos &&
         chat_template.find("<parameter=") != std::string_view::npos);
    m.has_json_name_marker =
        (chat_template.find("{\"name\"") != std::string_view::npos ||
         chat_template.find("'name'") != std::string_view::npos);
    m.has_tool_response_tag =
        (chat_template.find("<tool_response>") != std::string_view::npos);
    return m;
}

ModelChatCapabilities ModelChatProfile::detect_tool_capabilities(std::string_view chat_template) const {
    const ChatTemplateMarkers markers = inspect_chat_template_markers(chat_template);
    ModelChatCapabilities caps;
    if (markers.has_dsml_v41) {
        caps.tool_call_format = ToolCallFormat::DeepSeekDsmlV41;
    } else if (markers.has_dsml_v4) {
        caps.tool_call_format = ToolCallFormat::DeepSeekDsmlV4;
    } else if (markers.has_xml_markers) {
        caps.tool_call_format = ToolCallFormat::QwenXml;
    } else {
        caps.tool_call_format = ToolCallFormat::Json;
    }
    caps.uses_xml_tool_calls = (caps.tool_call_format == ToolCallFormat::QwenXml);
    caps.uses_tool_response_tag = markers.has_tool_response_tag;
    return caps;
}

void ModelChatProfile::postprocess_prompt(std::string& prompt_out,
                                            std::string_view chat_template,
                                            bool add_generation_prompt) const {
    if (!add_generation_prompt) return;
    constexpr std::string_view kChatMlAss = "<|im_start|>assistant\n";
    if (prompt_out.size() < kChatMlAss.size() ||
        prompt_out.compare(prompt_out.size() - kChatMlAss.size(), kChatMlAss.size(), kChatMlAss) != 0) {
        return;
    }
    const bool tmpl_opens_think =
        chat_template.find("<|im_start|>assistant\n<think>") != std::string_view::npos ||
        chat_template.find("<|im_start|>assistant\\n<think>") != std::string_view::npos;
    if (always_opens_chatml_think() || tmpl_opens_think) {
        prompt_out += "<think>\n";
    }
}

std::string ModelChatProfile::format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                                   std::string_view chat_template,
                                                   bool add_generation_prompt,
                                                   bool vocab_adds_bos) const {
    (void)vocab_adds_bos;
    std::string out;
    for (const auto& om : owned) {
        out += "<|im_start|>" + om.role + "\n" + om.content + "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    postprocess_prompt(out, chat_template, add_generation_prompt);
    return out;
}

namespace {

class DefaultModelChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "default"; }
};

std::string build_json_tool_preamble(const JsonArray& tools) {
    std::ostringstream oss;
    oss << "You may call tools using <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.\n"
           "Available tools:\n"
        << JsonValue(tools).dump();
    return oss.str();
}

std::string format_json_assistant_tool_calls(const JsonArray& tool_calls) {
    std::string out;
    for (const auto& tc : tool_calls) {
        if (!out.empty()) out += '\n';
        const JsonValue& fn = tc.at_or_null("function");
        const std::string& fname = fn.at_or_null("name").as_string();
        const std::string& args_str = fn.at_or_null("arguments").as_string();
        JsonObject call_obj;
        call_obj["name"] = fname;
        try {
            call_obj["arguments"] = JsonValue::parse(args_str);
        } catch (...) {
            call_obj["arguments"] = args_str;
        }
        out += "<tool_call>" + JsonValue(std::move(call_obj)).dump() + "</tool_call>";
    }
    return out;
}

} // namespace

const ModelChatProfile& get_model_chat_profile(std::string_view arch) {
    static const DefaultModelChatProfile kDefaultProfile;
    if (arch == "deepseek41") return get_deepseek41_chat_profile();
    if (arch == "deepseek4") return get_deepseek4_chat_profile();
    if (arch == "qwen4exp") return get_qwen4exp_chat_profile();
    if (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next") return get_qwen35_chat_profile();
    if (arch == "gemma4") return get_gemma4_chat_profile();
    if (arch == "nemochonk") return get_nemochonk_chat_profile();
    if (arch == "muse-glimmer") return get_muse_glimmer_chat_profile();
    if (arch == "hunyuan-moe" || arch == "inkling2" || arch == "bailingmoe2" || arch == "bailingmoe3") {
        return kDefaultProfile;
    }
    return kDefaultProfile;
}

bool chat_template_supports_thinking_prompt(std::string_view chat_template) {
    if (chat_template.empty()) return true;
    const size_t gen_pos = chat_template.rfind("add_generation_prompt");
    const std::string_view gen_tail =
        (gen_pos != std::string_view::npos) ? chat_template.substr(gen_pos) : chat_template;
    return chat_template.find("enable_thinking") != std::string_view::npos ||
           chat_template.find("reasoning_effort") != std::string_view::npos ||
           gen_tail.find("<think>") != std::string_view::npos ||
           gen_tail.find("[THINK]") != std::string_view::npos ||
           gen_tail.find("<|channel>thought") != std::string_view::npos;
}

void apply_thinking_budget_to_formatted_prompt(std::string& prompt_str,
                                               SamplingParams& sp,
                                               bool chat_template_has_think,
                                               bool single_token_think_tags) {
    const size_t last_open = prompt_str.rfind("<think>");
    const size_t last_close = prompt_str.rfind("</think>");
    const bool ends_in_open_think =
        (last_open != std::string::npos) &&
        (last_close == std::string::npos || last_open > last_close);

    const bool has_strict_nonlazy_grammar = !sp.grammar.empty() && sp.grammar_trigger_patterns.empty();
    if (!ends_in_open_think) {
        constexpr std::string_view kChatMlAss = "<|im_start|>assistant\n";
        const bool ends_with_chatml_ass =
            prompt_str.size() >= kChatMlAss.size() &&
            prompt_str.compare(prompt_str.size() - kChatMlAss.size(), kChatMlAss.size(), kChatMlAss) == 0;
        if ((sp.reasoning_budget_tokens == 0 || has_strict_nonlazy_grammar) &&
            ends_with_chatml_ass &&
            chat_template_has_think &&
            single_token_think_tags) {
            prompt_str += "<think>\n\n</think>\n\n";
        }
        sp.prompt_opens_think = false;
        return;
    }

    constexpr std::string_view kQwen4EffortHigh = "<|im_start|>system\nReasoning effort is set to high.";
    const size_t qwen4_hdr_pos = (prompt_str.rfind(kQwen4EffortHigh, 0) == 0) ? 0 : std::string::npos;

    if (sp.reasoning_budget_tokens == 0 || has_strict_nonlazy_grammar) {
        if (qwen4_hdr_pos != std::string::npos) {
            constexpr std::string_view kQwen4EffortOff = "<|im_start|>system\nReasoning effort is set to off.";
            prompt_str.replace(qwen4_hdr_pos, kQwen4EffortHigh.size(), kQwen4EffortOff);
            prompt_str += "</think>";
        } else {
            constexpr std::string_view kDsEffortHdr =
                "<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            const size_t hdr_pos = prompt_str.find(kDsEffortHdr);
            if (hdr_pos != std::string::npos) {
                prompt_str.erase(hdr_pos + 12, kDsEffortHdr.size() - 12);
                constexpr std::string_view kEmptySysBeforeUser = "<｜System｜><｜User｜>";
                const size_t empty_sys = prompt_str.find(kEmptySysBeforeUser);
                if (empty_sys != std::string::npos) {
                    prompt_str.erase(empty_sys, 12);
                }
            }
            constexpr std::string_view kDsAssThink = "<｜Assistant｜><think>";
            if (prompt_str.size() >= kDsAssThink.size() &&
                prompt_str.compare(prompt_str.size() - kDsAssThink.size(), kDsAssThink.size(), kDsAssThink) == 0) {
                prompt_str.replace(prompt_str.size() - 7, 7, "</think>");
            } else {
                prompt_str += "</think>\n\n";
            }
        }
        sp.prompt_opens_think = false;
        return;
    }

    if (qwen4_hdr_pos != std::string::npos &&
        sp.reasoning_budget_tokens > 0 &&
        sp.reasoning_budget_tokens <= 512) {
        constexpr std::string_view kQwen4EffortLow = "<|im_start|>system\nReasoning effort is set to low.";
        prompt_str.replace(qwen4_hdr_pos, kQwen4EffortHigh.size(), kQwen4EffortLow);
    }
    sp.prompt_opens_think = true;
}

bool is_harmony_chat_template(std::string_view chat_template) {
    return chat_template.find("<|channel|>analysis<|message|>") != std::string_view::npos &&
           chat_template.find("<|channel|>final<|message|>") != std::string_view::npos;
}

std::string format_harmony_chat(const std::vector<OwnedChatMessage>& owned,
                                std::string_view chat_template,
                                bool add_generation_prompt) {
    const std::string_view identity =
        (chat_template.find("You are LLM-jp-4") != std::string_view::npos)
            ? "You are LLM-jp-4, a large language model trained by LLM-jp."
            : "You are a helpful assistant.";
    std::string out;
    out += "<|start|>system<|message|>";
    out += identity;
    out += "\nKnowledge cutoff: 2025-12\n\nReasoning: medium\n\n"
           "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";
    for (const auto& om : owned) {
        if (om.role == "system" || om.role == "developer") {
            if (!om.content.empty()) {
                out += "<|start|>developer<|message|># Instructions\n\n" + om.content + "<|end|>";
            }
        } else if (om.role == "user") {
            out += "<|start|>user<|message|>" + om.content + "<|end|>";
        } else if (om.role == "assistant") {
            out += "<|start|>assistant<|channel|>final<|message|>" + om.content + "<|end|>";
        } else {
            out += "<|start|>" + om.role + "<|message|>" + om.content + "<|end|>";
        }
    }
    if (add_generation_prompt) {
        out += "<|start|>assistant";
    }
    return out;
}

std::string build_tool_preamble_for_format(const JsonArray& tools, ToolCallFormat format) {
    if (tools.empty()) return {};
    switch (format) {
        case ToolCallFormat::DeepSeekDsmlV41:
            return build_dsml_tool_preamble(tools, true);
        case ToolCallFormat::DeepSeekDsmlV4:
            return build_dsml_tool_preamble(tools, false);
        case ToolCallFormat::QwenXml:
            return build_qwen_xml_tool_preamble(tools);
        case ToolCallFormat::MistralV15:
            return build_mistral_v15_available_tools(tools);
        case ToolCallFormat::Json:
        default:
            return build_json_tool_preamble(tools);
    }
}

std::string format_assistant_tool_calls_for_format(const JsonArray& tool_calls, ToolCallFormat format) {
    if (tool_calls.empty()) return {};
    switch (format) {
        case ToolCallFormat::DeepSeekDsmlV41:
            return format_dsml_assistant_tool_calls(tool_calls, true);
        case ToolCallFormat::DeepSeekDsmlV4:
            return format_dsml_assistant_tool_calls(tool_calls, false);
        case ToolCallFormat::QwenXml:
            return format_qwen_xml_assistant_tool_calls(tool_calls);
        case ToolCallFormat::MistralV15:
            return format_mistral_v15_assistant_tool_calls(tool_calls);
        case ToolCallFormat::Json:
        default:
            return format_json_assistant_tool_calls(tool_calls);
    }
}

std::vector<OwnedChatMessage> prepare_chat_messages_for_profile(
    const ModelChatProfile& profile,
    const ModelChatCapabilities& caps,
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools) {

    std::vector<OwnedChatMessage> owned;
    owned.reserve(messages.size() + 1);

    const bool is_dsml =
        (caps.tool_call_format == ToolCallFormat::DeepSeekDsmlV41 ||
         caps.tool_call_format == ToolCallFormat::DeepSeekDsmlV4);

    const std::string tool_preamble = build_tool_preamble_for_format(tools, caps.tool_call_format);
    const bool is_mistral_v15 = (caps.tool_call_format == ToolCallFormat::MistralV15);

    bool merged_tools = false;
    for (const auto& m : messages) {
        std::string c = m.content;
        if (!m.tool_calls.empty()) {
            if (!c.empty() && c.back() != '\n') c += '\n';
            c += format_assistant_tool_calls_for_format(m.tool_calls, caps.tool_call_format);
        }
        if (m.role == "tool" && caps.uses_tool_response_tag && profile.wraps_tool_response_as_user()) {
            std::string wrapped = "<tool_response>\n" + c + "\n</tool_response>";
            if (!owned.empty() && owned.back().role == "user" &&
                owned.back().content.rfind("<tool_response>", 0) == 0) {
                owned.back().content += "\n" + wrapped;
            } else {
                owned.push_back({"user", std::move(wrapped)});
            }
            continue;
        }
        if (!is_mistral_v15 && !merged_tools && !tool_preamble.empty() && m.role == "system") {
            if (is_dsml) {
                c = c.empty() ? tool_preamble : (c + "\n\n" + tool_preamble);
            } else {
                c = tool_preamble + (c.empty() ? "" : ("\n\n" + c));
            }
            merged_tools = true;
        }
        owned.push_back({m.role, std::move(c)});
    }
    if (!merged_tools && !tool_preamble.empty()) {
        if (is_mistral_v15) {
            owned.insert(owned.begin(), {"__mistral_available_tools__", tool_preamble});
        } else {
            const std::string_view pfx = profile.default_system_prefix_for_tools();
            std::string sys_init = pfx.empty() ? tool_preamble : (std::string(pfx) + tool_preamble);
            owned.insert(owned.begin(), {"system", std::move(sys_init)});
        }
    }

    return owned;
}

} // namespace phollama
