#include "chat_profile_internal.hpp"

#include <cstring>
#include <sstream>

namespace phollama {

namespace {

ModelChatCapabilities detect_qwen_chat_capabilities(std::string_view chat_template,
                                                    bool allow_tool_response_tag) {
    const ChatTemplateMarkers markers = inspect_chat_template_markers(chat_template);
    ModelChatCapabilities caps;
    if (markers.has_dsml_v41) {
        caps.tool_call_format = ToolCallFormat::DeepSeekDsmlV41;
    } else if (markers.has_dsml_v4) {
        caps.tool_call_format = ToolCallFormat::DeepSeekDsmlV4;
    } else if (markers.has_xml_markers || !markers.has_json_name_marker) {
        caps.tool_call_format = ToolCallFormat::QwenXml;
    } else {
        caps.tool_call_format = ToolCallFormat::Json;
    }
    caps.uses_xml_tool_calls = (caps.tool_call_format == ToolCallFormat::QwenXml);
    caps.uses_tool_response_tag =
        allow_tool_response_tag && (markers.has_tool_response_tag || chat_template.empty());
    return caps;
}

std::string_view trim_qwen4_ws(std::string_view sv) {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string_view rtrim_qwen4_ws(std::string_view sv) {
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

class Qwen4ExpChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "qwen4exp"; }

    ModelChatCapabilities detect_tool_capabilities(std::string_view chat_template) const override {
        return detect_qwen_chat_capabilities(chat_template, /*allow_tool_response_tag=*/false);
    }

    bool bypass_llama_chat_template() const override { return true; }
    std::string_view post_think_close_suffix() const override { return ""; }

    std::string format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                     std::string_view chat_template,
                                     bool add_generation_prompt,
                                     bool vocab_adds_bos) const override {
        (void)chat_template;
        (void)vocab_adds_bos;

        constexpr std::string_view kEffortPrefix = "Reasoning effort is set to ";
        constexpr std::string_view kToolsPrefix = "# Tools\n\n";
        constexpr std::string_view kToolsEndMarker = "</function>\n</tool_call>";
        constexpr std::string_view kQwen35ExtraGuidance =
            "Only call a function when external data or an action is genuinely needed. "
            "If you call a function, emit the <tool_call> block first without writing a complete final answer beforehand, "
            "then give your final answer once you receive the tool result.\n\n";

        const bool already_has_effort =
            !owned.empty() &&
            (owned[0].role == "system" || owned[0].role == "developer") &&
            owned[0].content.rfind(kEffortPrefix, 0) == 0;

        size_t tool_sys_idx = owned.size();
        std::string tool_block;
        std::string rem_sys;
        if (!already_has_effort) {
            for (size_t i = 0; i < owned.size(); ++i) {
                if (owned[i].role != "system" && owned[i].role != "developer") continue;
                const std::string& sc = owned[i].content;
                if (sc.rfind(kToolsPrefix, 0) == 0) {
                    const size_t end_marker_pos = sc.find(kToolsEndMarker);
                    if (end_marker_pos != std::string::npos) {
                        const size_t end_pos = end_marker_pos + kToolsEndMarker.size();
                        tool_block = sc.substr(0, end_pos);
                        const size_t gpos = tool_block.find(kQwen35ExtraGuidance);
                        if (gpos != std::string::npos) {
                            tool_block.replace(gpos, kQwen35ExtraGuidance.size(), "\n");
                        }
                        rem_sys = sc.substr(end_pos);
                        if (rem_sys.size() >= 2 && rem_sys[0] == '\n' && rem_sys[1] == '\n') {
                            rem_sys.erase(0, 2);
                        }
                        tool_sys_idx = i;
                    }
                }
                break;
            }
        }

        std::string out;
        if (!already_has_effort) {
            if (tool_block.empty()) {
                out += "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
            } else {
                out += "<|im_start|>system\nReasoning effort is set to high.\n\n";
                out += tool_block;
                out += "<|im_end|>\n";
            }
        }

        for (size_t idx = 0; idx < owned.size(); ++idx) {
            const auto& om = owned[idx];
            if (idx == tool_sys_idx) {
                if (!rem_sys.empty()) {
                    out += "<|im_start|>system\n";
                    out += rem_sys;
                    out += "<|im_end|>\n";
                }
                continue;
            }
            if (om.role == "system" || om.role == "developer") {
                out += "<|im_start|>system\n";
                out += om.content;
                out += "<|im_end|>\n";
            } else if (om.role == "user") {
                out += "<|im_start|>user\n";
                out += om.content;
                out += "<|im_end|>\n";
            } else if (om.role == "assistant") {
                std::string_view sv = om.content;
                std::string_view reasoning;
                std::string_view rest = sv;
                if (sv.rfind("<think>", 0) == 0) {
                    const size_t close_pos = sv.find("</think>", 7);
                    if (close_pos != std::string_view::npos) {
                        reasoning = trim_qwen4_ws(sv.substr(7, close_pos - 7));
                        rest = sv.substr(close_pos + 8);
                    }
                }
                const std::string_view rest_rtrimmed = rtrim_qwen4_ws(rest);
                std::string_view body = trim_qwen4_ws(rest_rtrimmed);
                std::string tc_part;
                constexpr std::string_view kTcClose = "</tool_call>";
                if (rest_rtrimmed.size() >= kTcClose.size() &&
                    rest_rtrimmed.substr(rest_rtrimmed.size() - kTcClose.size()) == kTcClose) {
                    const size_t tc_pos = rest_rtrimmed.find("<tool_call>");
                    if (tc_pos != std::string_view::npos) {
                        body = trim_qwen4_ws(rest_rtrimmed.substr(0, tc_pos));
                        tc_part = std::string(rest_rtrimmed.substr(tc_pos));
                        constexpr std::string_view kSep = "</tool_call>\n<tool_call>";
                        constexpr std::string_view kCompact = "</tool_call><tool_call>";
                        size_t p = 0;
                        while ((p = tc_part.find(kSep, p)) != std::string::npos) {
                            tc_part.replace(p, kSep.size(), kCompact);
                            p += kCompact.size();
                        }
                    }
                }
                out += "<|im_start|>assistant\n<think>";
                out += reasoning;
                out += "</think>";
                out += body;
                out += tc_part;
                out += "<|im_end|>\n";
            } else if (om.role == "tool") {
                out += "<|im_start|>tool\n";
                out += om.content;
                out += "\n<|im_end|>\n";
            } else {
                out += "<|im_start|>";
                out += om.role;
                out += "\n";
                out += om.content;
                out += "<|im_end|>\n";
            }
        }

        if (add_generation_prompt) {
            out += "<|im_start|>assistant\n<think>";
        }
        return out;
    }
};

class Qwen35ChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "qwen35"; }

    ModelChatCapabilities detect_tool_capabilities(std::string_view chat_template) const override {
        return detect_qwen_chat_capabilities(chat_template, /*allow_tool_response_tag=*/true);
    }

    bool always_opens_chatml_think() const override { return true; }
};

} // namespace

std::string build_qwen_xml_tool_preamble(const JsonArray& tools) {
    std::ostringstream oss;
    oss << "# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n"
           "Only call a function when external data or an action is genuinely needed. "
           "If you call a function, emit the <tool_call> block first without writing a complete final answer beforehand, "
           "then give your final answer once you receive the tool result.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n";
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        if (t.contains("function")) {
            if (t.at_or_null("type").as_string() == "function") {
                oss << t.dump() << "\n";
            } else {
                JsonObject wrap;
                wrap["type"] = "function";
                wrap["function"] = t.at_or_null("function");
                oss << JsonValue(std::move(wrap)).dump() << "\n";
            }
        } else {
            JsonObject wrap;
            wrap["type"] = "function";
            wrap["function"] = t;
            oss << JsonValue(std::move(wrap)).dump() << "\n";
        }
    }
    oss << "</tools>\n\n"
           "If you choose to call a function, use exactly this format:\n"
           "<tool_call>\n"
           "<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n"
           "</tool_call>";
    return oss.str();
}

std::string format_qwen_xml_assistant_tool_calls(const JsonArray& tool_calls) {
    std::string out;
    for (const auto& tc : tool_calls) {
        if (!out.empty()) out += '\n';
        const JsonValue& fn = tc.at_or_null("function");
        const std::string& fname = fn.at_or_null("name").as_string();
        const std::string& args_str = fn.at_or_null("arguments").as_string();
        out += "<tool_call>\n<function=" + fname + ">\n";
        try {
            JsonValue parsed_args = JsonValue::parse(args_str);
            if (parsed_args.is_object()) {
                for (const auto& [k, v] : parsed_args.as_object()) {
                    out += "<parameter=" + k + ">\n";
                    out += v.is_string() ? v.as_string() : v.dump();
                    out += "\n</parameter>\n";
                }
            }
        } catch (...) {
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

const ModelChatProfile& get_qwen4exp_chat_profile() {
    static const Qwen4ExpChatProfile kProfile;
    return kProfile;
}

const ModelChatProfile& get_qwen35_chat_profile() {
    static const Qwen35ChatProfile kProfile;
    return kProfile;
}

} // namespace phollama
