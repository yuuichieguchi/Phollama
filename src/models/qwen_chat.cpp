#include "chat_profile_internal.hpp"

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

class Qwen4ExpChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "qwen4exp"; }

    ModelChatCapabilities detect_tool_capabilities(std::string_view chat_template) const override {
        return detect_qwen_chat_capabilities(chat_template, /*allow_tool_response_tag=*/false);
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
