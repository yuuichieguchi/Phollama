#include "chat_profile_internal.hpp"

namespace phollama {

namespace {

class Gemma4ChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "gemma4"; }

    bool wraps_tool_response_as_user() const override { return false; }

    std::string_view close_think_tag() const override { return "<channel|>"; }

    std::string format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                     std::string_view chat_template,
                                     bool add_generation_prompt,
                                     bool vocab_adds_bos) const override {
        (void)chat_template;
        (void)vocab_adds_bos;
        std::string out;
        for (const auto& om : owned) {
            std::string r = om.role;
            if (r == "assistant") r = "model";
            else if (r == "tool") r = "user";
            out += "<|turn>" + r + "\n" + om.content + "<turn|>\n";
        }
        if (add_generation_prompt) {
            out += "<|turn>model\n";
        }
        return out;
    }
};

} // namespace

const ModelChatProfile& get_gemma4_chat_profile() {
    static const Gemma4ChatProfile kProfile;
    return kProfile;
}

} // namespace phollama
