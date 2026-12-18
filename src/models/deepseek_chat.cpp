#include "chat_profile_internal.hpp"

#include <sstream>

namespace phollama {

namespace {

std::string dump_dsml_json_canonical(const JsonValue& v) {
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out += ", ";
            out += dump_dsml_json_canonical(arr[i]);
        }
        out += "]";
        return out;
    }
    if (!v.is_object()) {
        return v.dump();
    }
    const auto& obj = v.as_object();
    static constexpr std::string_view kPreferredKeys[] = {
        "name", "type", "properties", "items", "enum", "description", "parameters", "required"
    };
    std::vector<std::string_view> ordered_keys;
    ordered_keys.reserve(obj.size());
    for (std::string_view pk : kPreferredKeys) {
        if (obj.find(std::string(pk)) != obj.end()) {
            ordered_keys.push_back(pk);
        }
    }
    for (const auto& [k, _] : obj) {
        bool already = false;
        for (std::string_view ok : ordered_keys) {
            if (ok == k) {
                already = true;
                break;
            }
        }
        if (!already) ordered_keys.push_back(k);
    }
    std::string out = "{";
    for (size_t i = 0; i < ordered_keys.size(); ++i) {
        if (i > 0) out += ", ";
        const std::string key_str(ordered_keys[i]);
        out += JsonValue(key_str).dump();
        out += ": ";
        out += dump_dsml_json_canonical(obj.at(key_str));
    }
    out += "}";
    return out;
}

class DeepSeekChatProfile final : public ModelChatProfile {
public:
    explicit DeepSeekChatProfile(bool is_v41) : is_v41_(is_v41) {}

    std::string_view name() const override {
        return is_v41_ ? "deepseek41" : "deepseek4";
    }

    ModelChatCapabilities detect_tool_capabilities(std::string_view chat_template) const override {
        const ChatTemplateMarkers markers = inspect_chat_template_markers(chat_template);
        ModelChatCapabilities caps;
        if (is_v41_ || markers.has_dsml_v41) {
            caps.tool_call_format = ToolCallFormat::DeepSeekDsmlV41;
        } else {
            caps.tool_call_format = ToolCallFormat::DeepSeekDsmlV4;
        }
        caps.uses_xml_tool_calls = false;
        caps.uses_tool_response_tag = false;
        return caps;
    }

    bool wraps_tool_response_as_user() const override { return false; }

    std::string_view default_system_prefix_for_tools() const override {
        return is_v41_ ? "You are a helpful assistant.\n\n" : "";
    }

    bool disables_builtin_mtp() const override { return is_v41_; }
    bool supports_native_dspark_draft() const override { return is_v41_; }

    std::string format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                     std::string_view chat_template,
                                     bool add_generation_prompt,
                                     bool vocab_adds_bos) const override {
        (void)chat_template;
        std::string out;
        std::string sys_prompt;
        size_t first_non_sys = 0;
        while (first_non_sys < owned.size() && owned[first_non_sys].role == "system") {
            if (!sys_prompt.empty()) sys_prompt += "\n\n";
            sys_prompt += owned[first_non_sys].content;
            ++first_non_sys;
        }
        if (!vocab_adds_bos) {
            out += "<｜begin▁of▁sentence｜>";
        }
        if (is_v41_ && add_generation_prompt &&
            sys_prompt.find("Reasoning Effort:") == std::string::npos) {
            const std::string effort_hdr =
                "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            sys_prompt = sys_prompt.empty() ? effort_hdr : (effort_hdr + sys_prompt);
        }
        if (!sys_prompt.empty()) {
            if (is_v41_) {
                out += "<｜System｜>" + sys_prompt;
            } else {
                out += sys_prompt;
            }
        }
        bool in_user = false;
        for (size_t idx = first_non_sys; idx < owned.size(); ++idx) {
            const auto& om = owned[idx];
            if (om.role == "system") {
                in_user = false;
                if (is_v41_) {
                    out += "<｜System｜>" + om.content;
                } else if (!om.content.empty()) {
                    out += "<｜User｜>" + om.content;
                    in_user = true;
                }
            } else if (om.role == "user" || om.role == "developer" || om.role == "tool") {
                if (in_user) {
                    out += "\n\n";
                } else {
                    out += "<｜User｜>";
                    in_user = true;
                }
                if (om.role == "tool") {
                    out += "<tool_result>" + om.content + "</tool_result>";
                } else {
                    out += om.content;
                }
            } else if (om.role == "assistant") {
                in_user = false;
                if (om.content.rfind("<think>", 0) == 0) {
                    std::string ac = om.content;
                    const std::string dup_nl = "</think>\n\n\n<｜DSML｜";
                    size_t dpos = ac.find(dup_nl);
                    if (dpos != std::string::npos) {
                        ac.replace(dpos, dup_nl.size(), "</think>\n\n<｜DSML｜");
                    }
                    out += "<｜Assistant｜>" + ac + "<｜end▁of▁sentence｜>";
                } else {
                    out += "<｜Assistant｜></think>" + om.content + "<｜end▁of▁sentence｜>";
                }
            }
        }
        if (add_generation_prompt) {
            out += "<｜Assistant｜><think>";
        }
        return out;
    }

private:
    bool is_v41_ = false;
};

} // namespace

std::string build_dsml_tool_preamble(const JsonArray& tools, bool is_v41) {
    const std::string dsml_tok = "｜DSML｜";
    const std::string dsml_block = is_v41 ? " calls" : "tool_calls";
    const std::string dsml_invoke = is_v41 ? " invoke" : "invoke";
    const std::string dsml_param = is_v41 ? " parameter" : "parameter";

    std::ostringstream oss;
    oss << "## Tools\n\n"
        << "You have access to a set of tools to help answer the user's question. "
        << "You can invoke tools by writing a \"<" << dsml_tok << dsml_block
        << ">\" block like the following:\n\n"
        << "<" << dsml_tok << dsml_block << ">\n"
        << "<" << dsml_tok << dsml_invoke << " name=\"$TOOL_NAME\">\n"
        << "<" << dsml_tok << dsml_param
        << " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</"
        << dsml_tok << dsml_param << ">\n"
        << "...\n"
        << "</" << dsml_tok << dsml_invoke << ">\n"
        << "<" << dsml_tok << dsml_invoke << " name=\"$TOOL_NAME2\">\n"
        << "...\n"
        << "</" << dsml_tok << dsml_invoke << ">\n"
        << "</" << dsml_tok << dsml_block << ">\n\n"
        << "String parameters should be specified as is and set `string=\"true\"`. "
        << "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
        << "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
        << "Otherwise, output directly after </think> with tool calls or final response.\n\n"
        << "### Available Tool Schemas\n\n";
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const JsonValue& fn = t.contains("function") ? t.at_or_null("function") : t;
        if (fn.is_object()) {
            oss << dump_dsml_json_canonical(fn) << "\n";
        }
    }
    oss << "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
    return oss.str();
}

std::string format_dsml_assistant_tool_calls(const JsonArray& tool_calls, bool is_v41) {
    const std::string dsml_tok = "｜DSML｜";
    const std::string dsml_block = is_v41 ? " calls" : "tool_calls";
    const std::string dsml_invoke = is_v41 ? " invoke" : "invoke";
    const std::string dsml_param = is_v41 ? " parameter" : "parameter";

    std::string tc_xml;
    for (size_t i = 0; i < tool_calls.size(); ++i) {
        const auto& tc = tool_calls[i];
        const JsonValue& fn = tc.at_or_null("function");
        const std::string& fname = fn.at_or_null("name").as_string();
        const std::string& args_str = fn.at_or_null("arguments").as_string();
        if (i > 0) tc_xml += "\n";
        tc_xml += "<" + dsml_tok + dsml_invoke + " name=\"" + fname + "\">\n";
        JsonValue parsed_args(JsonObject{});
        if (!args_str.empty()) {
            try {
                parsed_args = JsonValue::parse(args_str);
                if (parsed_args.is_string()) {
                    parsed_args = JsonValue::parse(parsed_args.as_string());
                }
            } catch (...) {
                parsed_args = JsonValue(JsonObject{});
            }
        }
        if (!parsed_args.is_object()) {
            JsonObject fallback;
            fallback["arguments"] = args_str;
            parsed_args = JsonValue(std::move(fallback));
        }
        for (const auto& [k, v] : parsed_args.as_object()) {
            const bool v_is_str = v.is_string();
            tc_xml += "<" + dsml_tok + dsml_param + " name=\"" + k +
                      "\" string=\"" + (v_is_str ? "true" : "false") + "\">" +
                      (v_is_str ? v.as_string() : v.dump()) +
                      "</" + dsml_tok + dsml_param + ">\n";
        }
        tc_xml += "</" + dsml_tok + dsml_invoke + ">";
    }
    return "\n\n<" + dsml_tok + dsml_block + ">\n" + tc_xml + "\n</" + dsml_tok + dsml_block + ">";
}

const ModelChatProfile& get_deepseek41_chat_profile() {
    static const DeepSeekChatProfile kProfile(true);
    return kProfile;
}

const ModelChatProfile& get_deepseek4_chat_profile() {
    static const DeepSeekChatProfile kProfile(false);
    return kProfile;
}

} // namespace phollama
