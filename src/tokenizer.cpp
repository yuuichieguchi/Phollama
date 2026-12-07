#include "phollama/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace phollama {

namespace {

uint64_t pair_key(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

std::string byte_token_str(uint8_t b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", static_cast<unsigned>(b));
    return std::string(buf);
}

int parse_byte_token(std::string_view tok) {
    if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>') {
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        int hi = hex(tok[3]);
        int lo = hex(tok[4]);
        if (hi >= 0 && lo >= 0) return (hi << 4) | lo;
    }
    return -1;
}

} // namespace

Tokenizer::Tokenizer() {
    init_byte_level_vocab();
}

void Tokenizer::init_byte_level_vocab() {
    id_to_token_.clear();
    merges_.clear();

    // 8 special tokens (0..7) + 256 byte tokens (8..263) + 56 common ASCII pair merges = 320 (divisible by 32!)
    id_to_token_.push_back("<|pad|>");       // 0
    id_to_token_.push_back("<|bos|>");       // 1
    id_to_token_.push_back("<|eos|>");       // 2
    id_to_token_.push_back("<|im_start|>");  // 3
    id_to_token_.push_back("<|im_end|>");    // 4
    id_to_token_.push_back("<tool_call>");   // 5
    id_to_token_.push_back("</tool_call>");  // 6
    id_to_token_.push_back("<|unk|>");       // 7

    pad_id_ = 0;
    bos_id_ = 1;
    eos_id_ = 2;
    im_start_id_ = 3;
    im_end_id_ = 4;
    tool_start_id_ = 5;
    tool_end_id_ = 6;
    unk_id_ = 7;

    for (int b = 0; b < 256; ++b) {
        id_to_token_.push_back(byte_token_str(static_cast<uint8_t>(b)));
    }

    // Add 56 common English/code/JSON digraph merges so vocab_size == 320 (32-aligned)
    static const char* kCommonPairs[56] = {
        "th", "he", "in", "er", "an", "re", "on", "at",
        "en", "nd", "ti", "es", "or", "te", "of", "ed",
        "is", "it", "al", "ar", "st", "to", "nt", "ng",
        "se", "ha", "as", "ou", "io", "le", "ve", "co",
        "me", "de", "hi", "ri", "ro", "ic", "ne", "ea",
        "ra", "ce", "li", "ch", "ll", "be", "ma", "si",
        "om", "ur", ": ", "\",", "{\"", "\"}", "  ", "\n\n"
    };
    for (const char* pair_str : kCommonPairs) {
        uint8_t b0 = static_cast<uint8_t>(pair_str[0]);
        uint8_t b1 = static_cast<uint8_t>(pair_str[1]);
        uint32_t id0 = 8u + b0;
        uint32_t id1 = 8u + b1;
        merges_.emplace_back(id0, id1);
        id_to_token_.emplace_back(pair_str, 2);
    }

    byte_level_mode_ = true;
    rebuild_lookup();
}

void Tokenizer::rebuild_lookup() {
    token_to_id_.clear();
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        token_to_id_[id_to_token_[i]] = static_cast<uint32_t>(i);
    }
    auto find_special = [&](const char* name, uint32_t fallback) {
        auto it = token_to_id_.find(name);
        return (it != token_to_id_.end()) ? it->second : fallback;
    };
    im_start_id_ = find_special("<|im_start|>", im_start_id_);
    im_end_id_ = find_special("<|im_end|>", im_end_id_);
    tool_start_id_ = find_special("<tool_call>", tool_start_id_);
    tool_end_id_ = find_special("</tool_call>", tool_end_id_);

    merge_ranks_.clear();
    for (size_t rank = 0; rank < merges_.size(); ++rank) {
        auto [a, b] = merges_[rank];
        if (a < id_to_token_.size() && b < id_to_token_.size()) {
            auto resolve_piece = [&](uint32_t tid) -> std::string {
                int bv = parse_byte_token(id_to_token_[tid]);
                if (bv >= 0) return std::string(1, static_cast<char>(bv));
                return id_to_token_[tid];
            };
            std::string combined = resolve_piece(a) + resolve_piece(b);
            auto it = token_to_id_.find(combined);
            if (it == token_to_id_.end()) {
                it = token_to_id_.find(id_to_token_[a] + id_to_token_[b]);
            }
            if (it != token_to_id_.end()) {
                merge_ranks_[pair_key(a, b)] = {static_cast<uint32_t>(rank), it->second};
            }
        }
    }
}

void Tokenizer::load_from_vocab_and_merges(std::vector<std::string> vocab,
                                           std::vector<std::pair<uint32_t, uint32_t>> merges,
                                           uint32_t bos_id,
                                           uint32_t eos_id,
                                           uint32_t pad_id) {
    id_to_token_ = std::move(vocab);
    merges_ = std::move(merges);
    bos_id_ = bos_id;
    eos_id_ = eos_id;
    pad_id_ = pad_id;
    rebuild_lookup();
}

void Tokenizer::load_hf_tokenizer_json(std::string_view json_text) {
    JsonValue root = JsonValue::parse(json_text);
    const JsonValue& model = root.at_or_null("model");
    if (!model.is_object()) {
        throw std::runtime_error("tokenizer.json missing 'model' object");
    }
    const JsonValue& vocab_obj = model.at_or_null("vocab");
    if (!vocab_obj.is_object()) {
        throw std::runtime_error("tokenizer.json missing 'model.vocab'");
    }

    size_t max_id = 0;
    for (const auto& [tok, id_val] : vocab_obj.as_object()) {
        max_id = std::max(max_id, static_cast<size_t>(id_val.as_int(0)));
    }
    const JsonValue& added = root.at_or_null("added_tokens");
    if (added.is_array()) {
        for (const auto& entry : added.as_array()) {
            max_id = std::max(max_id, static_cast<size_t>(entry.at_or_null("id").as_int(0)));
        }
    }

    id_to_token_.assign(max_id + 1, "");
    for (const auto& [tok, id_val] : vocab_obj.as_object()) {
        size_t idx = static_cast<size_t>(id_val.as_int(0));
        id_to_token_[idx] = tok;
    }
    if (added.is_array()) {
        for (const auto& entry : added.as_array()) {
            size_t idx = static_cast<size_t>(entry.at_or_null("id").as_int(0));
            id_to_token_[idx] = entry.at_or_null("content").as_string();
        }
    }

    token_to_id_.clear();
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        if (!id_to_token_[i].empty()) {
            token_to_id_[id_to_token_[i]] = static_cast<uint32_t>(i);
        }
    }

    merges_.clear();
    const JsonValue& merges_arr = model.at_or_null("merges");
    if (merges_arr.is_array()) {
        for (const auto& m : merges_arr.as_array()) {
            std::string a_str, b_str;
            if (m.is_string()) {
                const std::string& s = m.as_string();
                size_t sp = s.find(' ');
                if (sp != std::string::npos) {
                    a_str = s.substr(0, sp);
                    b_str = s.substr(sp + 1);
                }
            } else if (m.is_array() && m.as_array().size() == 2) {
                a_str = m.as_array()[0].as_string();
                b_str = m.as_array()[1].as_string();
            }
            auto ita = token_to_id_.find(a_str);
            auto itb = token_to_id_.find(b_str);
            if (ita != token_to_id_.end() && itb != token_to_id_.end()) {
                merges_.emplace_back(ita->second, itb->second);
            }
        }
    }

    auto find_any = [&](std::initializer_list<const char*> names, uint32_t def) {
        for (const char* n : names) {
            auto it = token_to_id_.find(n);
            if (it != token_to_id_.end()) return it->second;
        }
        return def;
    };
    bos_id_ = find_any({"<s>", "<|begin_of_text|>", "<|bos|>"}, 1);
    eos_id_ = find_any({"</s>", "<|end_of_text|>", "<|eos|>", "<|im_end|>"}, 2);
    pad_id_ = find_any({"<pad>", "<|pad|>"}, 0);
    rebuild_lookup();
}

bool Tokenizer::is_special_id(uint32_t id) const {
    return id == pad_id_ || id == bos_id_ || id == eos_id_ || id == im_start_id_ || id == im_end_id_;
}

std::vector<uint32_t> Tokenizer::encode_segment(std::string_view seg) const {
    if (seg.empty()) return {};
    std::vector<uint32_t> ids;
    ids.reserve(seg.size());

    // Map each byte either via <0xXX> byte fallback or single-char vocab entry
    for (size_t i = 0; i < seg.size();) {
        uint8_t b = static_cast<uint8_t>(seg[i]);
        std::string btok = byte_token_str(b);
        auto it = token_to_id_.find(btok);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
            ++i;
            continue;
        }
        // Try UTF-8 character lookup
        size_t clen = 1;
        if ((b & 0xE0) == 0xC0) clen = 2;
        else if ((b & 0xF0) == 0xE0) clen = 3;
        else if ((b & 0xF8) == 0xF0) clen = 4;
        if (i + clen <= seg.size()) {
            std::string ch(seg.substr(i, clen));
            auto cit = token_to_id_.find(ch);
            if (cit != token_to_id_.end()) {
                ids.push_back(cit->second);
                i += clen;
                continue;
            }
        }
        ids.push_back(unk_id_ < id_to_token_.size() ? unk_id_ : 0);
        ++i;
    }

    // Apply greedy BPE merges in rank order
    while (ids.size() >= 2 && !merge_ranks_.empty()) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_pos = 0;
        uint32_t best_merged = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = merge_ranks_.find(pair_key(ids[i], ids[i + 1]));
            if (it != merge_ranks_.end() && it->second.first < best_rank) {
                best_rank = it->second.first;
                best_pos = i;
                best_merged = it->second.second;
            }
        }
        if (best_rank == std::numeric_limits<uint32_t>::max()) break;
        ids[best_pos] = best_merged;
        ids.erase(ids.begin() + static_cast<ptrdiff_t>(best_pos + 1));
    }
    return ids;
}

std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<uint32_t> out;
    if (add_bos) out.push_back(bos_id_);

    static const char* kSpecialLiterals[] = {
        "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<|bos|>", "<|eos|>", "<|pad|>"
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_pos = std::string_view::npos;
        std::string_view matched_lit;
        uint32_t matched_id = 0;

        for (const char* lit : kSpecialLiterals) {
            auto it = token_to_id_.find(lit);
            if (it == token_to_id_.end()) continue;
            size_t found = text.find(lit, pos);
            if (found != std::string_view::npos && (next_pos == std::string_view::npos || found < next_pos)) {
                next_pos = found;
                matched_lit = lit;
                matched_id = it->second;
            }
        }

        if (next_pos == std::string_view::npos) {
            auto seg_ids = encode_segment(text.substr(pos));
            out.insert(out.end(), seg_ids.begin(), seg_ids.end());
            break;
        }
        if (next_pos > pos) {
            auto seg_ids = encode_segment(text.substr(pos, next_pos - pos));
            out.insert(out.end(), seg_ids.begin(), seg_ids.end());
        }
        out.push_back(matched_id);
        pos = next_pos + matched_lit.size();
    }
    return out;
}

std::string Tokenizer::decode_token(uint32_t id, bool skip_special) const {
    if (id >= id_to_token_.size()) return "";
    if (skip_special && is_special_id(id)) return "";
    const std::string& tok = id_to_token_[id];
    int bv = parse_byte_token(tok);
    if (bv >= 0) {
        return std::string(1, static_cast<char>(bv));
    }
    // SentencePiece leading space replacement '▁' (U+2581 = E2 96 81)
    std::string res;
    for (size_t i = 0; i < tok.size();) {
        if (i + 3 <= tok.size() &&
            static_cast<uint8_t>(tok[i]) == 0xE2 &&
            static_cast<uint8_t>(tok[i + 1]) == 0x96 &&
            static_cast<uint8_t>(tok[i + 2]) == 0x81) {
            res.push_back(' ');
            i += 3;
        } else {
            res.push_back(tok[i]);
            ++i;
        }
    }
    return res;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special) const {
    std::string out;
    for (uint32_t id : ids) {
        out += decode_token(id, skip_special);
    }
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   const JsonArray& tools,
                                   bool add_generation_prompt) const {
    std::string out;
    if (!tools.empty()) {
        out += "<|im_start|>system\nYou may call tools using <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.\nAvailable tools:\n";
        out += JsonValue(tools).dump();
        out += "<|im_end|>\n";
    }
    for (const auto& m : messages) {
        out += "<|im_start|>" + m.role + "\n";
        if (!m.content.empty()) {
            out += m.content;
        }
        if (!m.tool_calls.empty()) {
            for (const auto& tc : m.tool_calls) {
                const JsonValue& fn = tc.at_or_null("function");
                JsonObject call_obj;
                call_obj["name"] = fn.at_or_null("name").as_string();
                const std::string& args_str = fn.at_or_null("arguments").as_string();
                try {
                    call_obj["arguments"] = JsonValue::parse(args_str);
                } catch (...) {
                    call_obj["arguments"] = args_str;
                }
                out += "<tool_call>" + JsonValue(std::move(call_obj)).dump() + "</tool_call>";
            }
        }
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

ParsedAssistantReply parse_assistant_output_text(std::string_view raw_text) {
    ParsedAssistantReply reply;

    std::string visible;
    visible.reserve(raw_text.size());
    bool extracted_think = false;
    size_t tpos = 0;
    while (tpos < raw_text.size()) {
        size_t tstart = raw_text.find("<think>", tpos);
        if (tstart == std::string_view::npos) {
            visible += raw_text.substr(tpos);
            break;
        }
        visible += raw_text.substr(tpos, tstart - tpos);
        size_t tbody = tstart + 7;
        size_t tend = raw_text.find("</think>", tbody);
        std::string_view thought;
        if (tend == std::string_view::npos) {
            thought = raw_text.substr(tbody);
            tpos = raw_text.size();
        } else {
            thought = raw_text.substr(tbody, tend - tbody);
            tpos = tend + 8;
        }
        while (!thought.empty() && (thought.front() == '\n' || thought.front() == '\r')) {
            thought.remove_prefix(1);
        }
        while (!thought.empty() && (thought.back() == '\n' || thought.back() == '\r' ||
                                    thought.back() == ' ' || thought.back() == '\t')) {
            thought.remove_suffix(1);
        }
        if (!thought.empty()) {
            if (!reply.reasoning_content.empty()) reply.reasoning_content += "\n";
            reply.reasoning_content.append(thought);
        }
        extracted_think = true;
    }

    std::string_view rem = visible;
    if (extracted_think) {
        while (!rem.empty() && (rem.front() == '\n' || rem.front() == '\r')) {
            rem.remove_prefix(1);
        }
    }

    size_t pos = 0;
    int call_idx = 0;
    while (pos < rem.size()) {
        size_t start = rem.find("<tool_call>", pos);
        if (start == std::string_view::npos) {
            reply.content += rem.substr(pos);
            break;
        }
        reply.content += rem.substr(pos, start - pos);
        size_t body_start = start + 11;
        size_t end = rem.find("</tool_call>", body_start);
        if (end == std::string_view::npos) {
            reply.content += rem.substr(start);
            break;
        }
        std::string_view payload = rem.substr(body_start, end - body_start);
        while (!payload.empty() && (payload.front() == ' ' || payload.front() == '\t' ||
                                    payload.front() == '\n' || payload.front() == '\r')) {
            payload.remove_prefix(1);
        }
        while (!payload.empty() && (payload.back() == ' ' || payload.back() == '\t' ||
                                    payload.back() == '\n' || payload.back() == '\r')) {
            payload.remove_suffix(1);
        }
        try {
            JsonValue parsed = JsonValue::parse(payload);
            if (parsed.is_object() && parsed.contains("name")) {
                JsonObject fn;
                fn["name"] = parsed.at_or_null("name").as_string();
                const JsonValue& args = parsed.at_or_null("arguments");
                fn["arguments"] = args.is_string() ? args.as_string() : args.dump();

                JsonObject tc;
                tc["id"] = "call_photon_" + std::to_string(call_idx++);
                tc["type"] = "function";
                tc["function"] = JsonValue(std::move(fn));
                reply.tool_calls.emplace_back(std::move(tc));
            } else {
                reply.content += rem.substr(start, (end + 12) - start);
            }
        } catch (...) {
            reply.content += rem.substr(start, (end + 12) - start);
        }
        pos = end + 12;
    }
    return reply;
}

ParsedAssistantReply Tokenizer::parse_assistant_output(std::string_view raw_text) const {
    return parse_assistant_output_text(raw_text);
}

} // namespace phollama
