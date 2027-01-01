#pragma once

#include "phollama/engine.hpp"
#include "phollama/json.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace phollama {

struct ModelChatCapabilities {
    ToolCallFormat tool_call_format = ToolCallFormat::Json;
    bool uses_xml_tool_calls = false;
    bool uses_tool_response_tag = false;
};

struct OwnedChatMessage {
    std::string role;
    std::string content;
};

class ModelChatProfile {
public:
    virtual ~ModelChatProfile() = default;

    virtual std::string_view name() const = 0;

    virtual ModelChatCapabilities detect_tool_capabilities(std::string_view chat_template) const;

    virtual bool wraps_tool_response_as_user() const { return true; }
    virtual std::string_view default_system_prefix_for_tools() const { return ""; }
    virtual bool always_opens_chatml_think() const { return false; }
    virtual bool disables_builtin_mtp() const { return false; }
    virtual bool supports_native_dspark_draft() const { return false; }
    virtual bool bypass_llama_chat_template() const { return false; }
    virtual std::string_view close_think_tag() const { return "</think>"; }
    virtual std::string_view post_think_close_suffix() const { return "\n\n"; }

    virtual std::string format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                             std::string_view chat_template,
                                             bool add_generation_prompt,
                                             bool vocab_adds_bos) const;

    virtual void postprocess_prompt(std::string& prompt_out,
                                    std::string_view chat_template,
                                    bool add_generation_prompt) const;
};

const ModelChatProfile& get_model_chat_profile(std::string_view arch);

bool chat_template_supports_thinking_prompt(std::string_view chat_template);
void apply_thinking_budget_to_formatted_prompt(std::string& prompt_str,
                                               SamplingParams& sp,
                                               bool chat_template_has_think = true,
                                               bool single_token_think_tags = false);
bool is_harmony_chat_template(std::string_view chat_template);
std::string format_harmony_chat(const std::vector<OwnedChatMessage>& owned,
                                std::string_view chat_template,
                                bool add_generation_prompt);

std::string build_tool_preamble_for_format(const JsonArray& tools, ToolCallFormat format);
std::string format_assistant_tool_calls_for_format(const JsonArray& tool_calls, ToolCallFormat format);

std::vector<OwnedChatMessage> prepare_chat_messages_for_profile(
    const ModelChatProfile& profile,
    const ModelChatCapabilities& caps,
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools);

} // namespace phollama
