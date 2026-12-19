#pragma once

#include "phollama/model_chat_profile.hpp"

#include <string>
#include <string_view>

namespace phollama {

struct ChatTemplateMarkers {
    bool has_dsml_v41 = false;
    bool has_dsml_v4 = false;
    bool has_xml_markers = false;
    bool has_json_name_marker = false;
    bool has_tool_response_tag = false;
};

ChatTemplateMarkers inspect_chat_template_markers(std::string_view chat_template);

const ModelChatProfile& get_deepseek41_chat_profile();
const ModelChatProfile& get_deepseek4_chat_profile();
const ModelChatProfile& get_qwen4exp_chat_profile();
const ModelChatProfile& get_qwen35_chat_profile();
const ModelChatProfile& get_gemma4_chat_profile();
const ModelChatProfile& get_nemochonk_chat_profile();
const ModelChatProfile& get_muse_glimmer_chat_profile();

std::string build_dsml_tool_preamble(const JsonArray& tools, bool is_v41);
std::string format_dsml_assistant_tool_calls(const JsonArray& tool_calls, bool is_v41);

std::string build_qwen_xml_tool_preamble(const JsonArray& tools);
std::string format_qwen_xml_assistant_tool_calls(const JsonArray& tool_calls);

std::string build_mistral_v15_available_tools(const JsonArray& tools);
std::string format_mistral_v15_assistant_tool_calls(const JsonArray& tool_calls);

} // namespace phollama
