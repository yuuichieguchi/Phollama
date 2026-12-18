#include "chat_profile_internal.hpp"

#include <sstream>

namespace phollama {

namespace {

class NemoChonkChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "nemochonk"; }

    ModelChatCapabilities detect_tool_capabilities(std::string_view chat_template) const override {
        (void)chat_template;
        ModelChatCapabilities caps;
        caps.tool_call_format = ToolCallFormat::MistralV15;
        caps.uses_xml_tool_calls = false;
        caps.uses_tool_response_tag = false;
        return caps;
    }

    bool wraps_tool_response_as_user() const override { return false; }
    bool bypass_llama_chat_template() const override { return true; }
    std::string_view close_think_tag() const override { return "[/THINK]"; }

    std::string format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                     std::string_view chat_template,
                                     bool add_generation_prompt,
                                     bool vocab_adds_bos) const override {
        (void)chat_template;
        std::string out;
        if (!vocab_adds_bos) {
            out += "<s>";
        }

        std::string avail_tools;
        std::vector<const OwnedChatMessage*> msgs;
        msgs.reserve(owned.size());
        for (const auto& om : owned) {
            if (om.role == "__mistral_available_tools__") {
                avail_tools = om.content;
            } else {
                msgs.push_back(&om);
            }
        }

        bool first_user = true;
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto& om = *msgs[i];
            const bool first = (i == 0) || (msgs[i - 1]->role != om.role);
            const bool last = (i + 1 == msgs.size()) || (msgs[i + 1]->role != om.role);

            if (om.role == "system") {
                out += "[SYSTEM_PROMPT]" + om.content + "[/SYSTEM_PROMPT]";
            } else if (om.role == "user" || om.role == "developer") {
                if (first_user) {
                    first_user = false;
                    if (!avail_tools.empty()) {
                        out += avail_tools;
                    }
                    out += "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
                }
                if (first) {
                    out += "[INST]";
                } else if (!om.content.empty()) {
                    out += "\n\n";
                }
                out += om.content;
                if (last) {
                    out += "[/INST]";
                }
            } else if (om.role == "assistant") {
                out += om.content;
                if (last) {
                    out += "</s>";
                }
            } else if (om.role == "tool") {
                out += "[TOOL_RESULTS]" + om.content + "[/TOOL_RESULTS]";
            }
        }
        (void)add_generation_prompt;
        return out;
    }
};

} // namespace

std::string build_mistral_v15_available_tools(const JsonArray& tools) {
    if (tools.empty()) return {};
    std::ostringstream oss;
    oss << "[AVAILABLE_TOOLS][";
    bool first = true;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const JsonValue& fn = t.at_or_null("function");
        if (!fn.is_object()) continue;
        JsonObject spec;
        spec["name"] = fn.at_or_null("name").as_string();
        spec["description"] = fn.at_or_null("description").as_string();
        spec["parameters"] = fn.at_or_null("parameters").is_object()
            ? fn.at_or_null("parameters")
            : JsonValue(JsonObject{});
        JsonObject wrap;
        wrap["type"] = "function";
        wrap["function"] = JsonValue(std::move(spec));
        if (!first) oss << ", ";
        oss << JsonValue(std::move(wrap)).dump();
        first = false;
    }
    oss << "][/AVAILABLE_TOOLS]";
    return first ? std::string() : oss.str();
}

std::string format_mistral_v15_assistant_tool_calls(const JsonArray& tool_calls) {
    std::string out;
    for (const auto& tc : tool_calls) {
        const JsonValue& fn = tc.at_or_null("function");
        const std::string& fname = fn.at_or_null("name").as_string();
        const std::string& args_str = fn.at_or_null("arguments").as_string();
        out += "[TOOL_CALLS]" + fname + "[ARGS]";
        out += args_str.empty() ? "{}" : args_str;
    }
    return out;
}

const ModelChatProfile& get_nemochonk_chat_profile() {
    static const NemoChonkChatProfile kProfile;
    return kProfile;
}

} // namespace phollama
