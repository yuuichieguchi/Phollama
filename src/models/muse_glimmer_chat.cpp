#include "chat_profile_internal.hpp"

namespace phollama {

namespace {

class MuseGlimmerChatProfile final : public ModelChatProfile {
public:
    std::string_view name() const override { return "muse-glimmer"; }

    bool wraps_tool_response_as_user() const override { return false; }

    std::string_view close_think_tag() const override { return "<|eom|>"; }
    std::string_view post_think_close_suffix() const override { return "<|start|>assistant to=user<|message|>"; }

    std::string format_fallback_chat(const std::vector<OwnedChatMessage>& owned,
                                     std::string_view chat_template,
                                     bool add_generation_prompt,
                                     bool vocab_adds_bos) const override {
        (void)chat_template;
        std::string out;
        if (!vocab_adds_bos) {
            out += "<|begin_of_text|>";
        }
        for (const auto& om : owned) {
            std::string r = om.role;
            if (r == "assistant") {
                out += "<|start|>assistant to=user<|message|>" + om.content + "<|eot|>";
            } else {
                out += "<|start|>" + r + "<|message|>" + om.content + "<|eot|>";
            }
        }
        if (add_generation_prompt) {
            out += "<|start|>assistant";
        }
        return out;
    }
};

} // namespace

const ModelChatProfile& get_muse_glimmer_chat_profile() {
    static const MuseGlimmerChatProfile kProfile;
    return kProfile;
}

} // namespace phollama
