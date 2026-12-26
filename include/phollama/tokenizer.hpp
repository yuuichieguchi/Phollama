#pragma once

#include "phollama/json.hpp"

#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace phollama {

struct MediaAttachment {
    std::string mime_type;
    std::vector<uint8_t> bytes;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string tool_call_id;
    JsonArray tool_calls;
    std::vector<MediaAttachment> media;
};

struct ParsedAssistantReply {
    std::string content;
    std::string reasoning_content;
    JsonArray tool_calls;
};

class Tokenizer {
public:
    Tokenizer();

    // Initialize default 264-token UTF-8 byte-level vocabulary + optional BPE merges
    void init_byte_level_vocab();

    // Load from HuggingFace tokenizer.json content
    void load_hf_tokenizer_json(std::string_view json_text);

    // Load from raw serialized PHUF vocab + merges
    void load_from_vocab_and_merges(std::vector<std::string> vocab,
                                    std::vector<std::pair<uint32_t, uint32_t>> merges,
                                    uint32_t bos_id,
                                    uint32_t eos_id,
                                    uint32_t pad_id);

    std::vector<uint32_t> encode(std::string_view text, bool add_bos = false) const;
    std::string decode(const std::vector<uint32_t>& ids, bool skip_special = true) const;
    std::string decode_token(uint32_t id, bool skip_special = true) const;

    // Format OpenAI-style chat messages (+ optional tools schema) into ChatML prompt
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const JsonArray& tools = {},
                            bool add_generation_prompt = true) const;

    // Extract `<tool_call>{...}</tool_call>` blocks if generated
    ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const;

    size_t vocab_size() const { return id_to_token_.size(); }
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }
    uint32_t pad_id() const { return pad_id_; }
    uint32_t im_end_id() const { return im_end_id_; }

    const std::vector<std::string>& vocab() const { return id_to_token_; }
    const std::vector<std::pair<uint32_t, uint32_t>>& merges() const { return merges_; }
    bool is_special_id(uint32_t id) const;

private:
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::vector<std::pair<uint32_t, uint32_t>> merges_;
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merge_ranks_; // key=(a<<32|b) -> (rank, merged_id)

    uint32_t pad_id_ = 0;
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    uint32_t im_start_id_ = 3;
    uint32_t im_end_id_ = 4;
    uint32_t tool_start_id_ = 5;
    uint32_t tool_end_id_ = 6;
    uint32_t unk_id_ = 7;

    bool byte_level_mode_ = true;

    void rebuild_lookup();
    std::vector<uint32_t> encode_segment(std::string_view seg) const;
};

struct ParsedToolCallItem {
    std::string name;
    std::string arguments_json;
};

// Parse one or more tool-call payloads (JSON `{"name":..., "arguments":...}`,
// Qwen XML `<function=name><parameter=k>v</parameter></function>`, or DeepSeek DSML
// `<｜DSML｜ calls>...` / `<｜DSML｜tool_calls>...` / `<｜DSML｜function_calls>...`) into `calls_out`.
bool parse_tool_calls_payload(std::string_view payload,
                              std::vector<ParsedToolCallItem>& calls_out);

// Parse a single tool-call payload (returns the first item from `parse_tool_calls_payload`).
bool parse_tool_call_payload(std::string_view payload,
                             std::string& name_out,
                             std::string& args_json_out);

// Shared thinking tag pairs (`<think>...</think>`, `[THINK]...[/THINK]`, `<|channel>thought...<channel|>`)
struct ThinkTagPair {
    std::string_view open;
    std::string_view close;
};

inline constexpr ThinkTagPair kThinkTagPairs[] = {
    {"<think>", "</think>"},
    {"[THINK]", "[/THINK]"},
    {"<|channel>thought", "<channel|>"},
    {"<|channel|>analysis<|message|>", "<|end|>"},
    {"to=self<|message|>", "<|eom|>"},
};

// MuseGlimmer and Harmony assistant reply framing markers stripped from visible content.
// Ordered longest-first so compound headers are removed atomically.
inline constexpr std::string_view kStripAssistantMarkers[] = {
    "<|start|>assistant<|channel|>final<|message|>",
    "<|start|>assistant to=user<|message|>",
    "<|channel|>final<|message|>",
    "<|start|>assistant",
    "to=user<|message|>",
    "<|return|>",
    "<|end|>",
    "<|eom|>",
    "<|eot|>",
};

// Assistant message-turn headers that also implicitly close a preceding
// `to=self<|message|>` or Harmony analysis thought block if the close token was omitted.
inline constexpr std::string_view kMuseImplicitThinkCloseMarkers[] = {
    "<|start|>assistant<|channel|>final<|message|>",
    "<|start|>assistant to=user<|message|>",
    "<|channel|>final<|message|>",
    "to=user<|message|>",
};

struct ThinkTagMatch {
    size_t pos = std::string_view::npos;
    size_t len = 0;
    size_t pair_idx = std::string_view::npos;
};

inline ThinkTagMatch find_earliest_think_open(std::string_view sv, size_t from = 0) {
    ThinkTagMatch best;
    for (size_t i = 0; i < std::size(kThinkTagPairs); ++i) {
        size_t p = sv.find(kThinkTagPairs[i].open, from);
        if (p != std::string_view::npos && (best.pos == std::string_view::npos || p < best.pos)) {
            best = {p, kThinkTagPairs[i].open.size(), i};
        }
    }
    return best;
}

inline ThinkTagMatch find_earliest_think_close(std::string_view sv, size_t from = 0) {
    ThinkTagMatch best;
    for (size_t i = 0; i < std::size(kThinkTagPairs); ++i) {
        size_t p = sv.find(kThinkTagPairs[i].close, from);
        if (p != std::string_view::npos && (best.pos == std::string_view::npos || p < best.pos)) {
            best = {p, kThinkTagPairs[i].close.size(), i};
        }
    }
    return best;
}

inline ThinkTagMatch find_earliest_marker(std::string_view sv,
                                          const std::string_view* markers,
                                          size_t count,
                                          size_t from = 0) {
    ThinkTagMatch best;
    for (size_t i = 0; i < count; ++i) {
        size_t p = sv.find(markers[i], from);
        if (p != std::string_view::npos &&
            (best.pos == std::string_view::npos || p < best.pos ||
             (p == best.pos && markers[i].size() > best.len))) {
            best = {p, markers[i].size(), i};
        }
    }
    return best;
}

// Shared tool-call parser for `<tool_call>...</tool_call>`, `<function=...>`, and DeepSeek DSML blocks
ParsedAssistantReply parse_assistant_output_text(std::string_view raw_text);

} // namespace phollama
