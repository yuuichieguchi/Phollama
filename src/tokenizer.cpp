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

namespace {

std::string_view trim_ascii_ws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string_view strip_single_newline_pad(std::string_view sv) {
    if (sv.size() >= 2 && sv[0] == '\r' && sv[1] == '\n') sv.remove_prefix(2);
    else if (!sv.empty() && sv.front() == '\n') sv.remove_prefix(1);

    if (sv.size() >= 2 && sv[sv.size() - 2] == '\r' && sv[sv.size() - 1] == '\n') {
        sv.remove_suffix(2);
    } else if (!sv.empty() && sv.back() == '\n') {
        sv.remove_suffix(1);
    }
    return sv;
}

bool looks_like_json_number(std::string_view sv) {
    if (sv.empty()) return false;
    size_t i = 0;
    if (sv[i] == '-') {
        ++i;
        if (i >= sv.size()) return false;
    }
    if (sv[i] == '0') {
        ++i;
        // Reject leading-zero integer strings like "0123" so IDs stay strings.
        if (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') return false;
    } else if (sv[i] >= '1' && sv[i] <= '9') {
        while (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') ++i;
    } else {
        return false;
    }
    if (i < sv.size() && sv[i] == '.') {
        ++i;
        if (i >= sv.size() || sv[i] < '0' || sv[i] > '9') return false;
        while (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') ++i;
    }
    if (i < sv.size() && (sv[i] == 'e' || sv[i] == 'E')) {
        ++i;
        if (i < sv.size() && (sv[i] == '+' || sv[i] == '-')) ++i;
        if (i >= sv.size() || sv[i] < '0' || sv[i] > '9') return false;
        while (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') ++i;
    }
    return i == sv.size();
}

JsonValue parse_xml_param_value(std::string_view raw) {
    std::string_view val = strip_single_newline_pad(raw);
    std::string_view trimmed = trim_ascii_ws(val);
    if (trimmed == "true") return JsonValue(true);
    if (trimmed == "false") return JsonValue(false);
    if (trimmed == "null") return JsonValue(nullptr);
    if (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '[' ||
                             looks_like_json_number(trimmed))) {
        try {
            return JsonValue::parse(trimmed);
        } catch (...) {
        }
    }
    return JsonValue(std::string(val));
}

bool extract_attr_value(std::string_view attrs, std::string_view attr_name, std::string_view& val_out) {
    size_t search_from = 0;
    while (search_from < attrs.size()) {
        size_t pos = attrs.find(attr_name, search_from);
        if (pos == std::string_view::npos) return false;
        if (pos > 0) {
            char prev = attrs[pos - 1];
            if (prev != ' ' && prev != '\t' && prev != '\r' && prev != '\n') {
                search_from = pos + attr_name.size();
                continue;
            }
        }
        size_t after_name = pos + attr_name.size();
        while (after_name < attrs.size() &&
               (attrs[after_name] == ' ' || attrs[after_name] == '\t' ||
                attrs[after_name] == '\r' || attrs[after_name] == '\n')) {
            ++after_name;
        }
        if (after_name >= attrs.size() || attrs[after_name] != '=') {
            search_from = pos + attr_name.size();
            continue;
        }
        std::string_view rest = trim_ascii_ws(attrs.substr(after_name + 1));
        if (!rest.empty() && (rest.front() == '"' || rest.front() == '\'')) {
            char q = rest.front();
            size_t qend = rest.find(q, 1);
            if (qend != std::string_view::npos) {
                val_out = rest.substr(1, qend - 1);
                return true;
            }
        } else if (!rest.empty()) {
            size_t sp = rest.find_first_of(" \t\r\n");
            val_out = (sp == std::string_view::npos) ? rest : rest.substr(0, sp);
            return true;
        }
        return false;
    }
    return false;
}

struct DsmlTagMatch {
    size_t start = std::string_view::npos;
    size_t after_tag = std::string_view::npos;
};

// Matches `<｜DSML｜` + optional space(s) + `tag_word` (e.g. "invoke", "parameter")
// followed by ASCII whitespace or '>'.
DsmlTagMatch find_dsml_open_tag(std::string_view sv, size_t from, std::string_view tag_word) {
    constexpr std::string_view kDsmlOpen = "<｜DSML｜";
    size_t pos = from;
    while (pos < sv.size()) {
        size_t p = sv.find(kDsmlOpen, pos);
        if (p == std::string_view::npos) break;
        size_t q = p + kDsmlOpen.size();
        while (q < sv.size() && sv[q] == ' ') ++q;
        if (q + tag_word.size() <= sv.size() &&
            sv.compare(q, tag_word.size(), tag_word) == 0) {
            size_t after = q + tag_word.size();
            if (after < sv.size() &&
                (sv[after] == ' ' || sv[after] == '\t' || sv[after] == '\r' ||
                 sv[after] == '\n' || sv[after] == '>')) {
                return {p, after};
            }
        }
        pos = p + kDsmlOpen.size();
    }
    return {};
}

// Matches `</｜DSML｜` + optional space(s) + `tag_word` + `>`
DsmlTagMatch find_dsml_close_tag(std::string_view sv, size_t from, std::string_view tag_word) {
    constexpr std::string_view kDsmlClose = "</｜DSML｜";
    size_t pos = from;
    while (pos < sv.size()) {
        size_t p = sv.find(kDsmlClose, pos);
        if (p == std::string_view::npos) break;
        size_t q = p + kDsmlClose.size();
        while (q < sv.size() && sv[q] == ' ') ++q;
        if (q + tag_word.size() < sv.size() &&
            sv.compare(q, tag_word.size(), tag_word) == 0 &&
            sv[q + tag_word.size()] == '>') {
            return {p, q + tag_word.size() + 1};
        }
        pos = p + kDsmlClose.size();
    }
    return {};
}

struct DsmlBlockDelimiter {
    std::string_view open_tag;
    std::string_view close_tag;
};

constexpr DsmlBlockDelimiter kDsmlBlockDelimiters[] = {
    {"<｜DSML｜ calls>", "</｜DSML｜ calls>"},
    {"<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"},
    {"<｜DSML｜function_calls>", "</｜DSML｜function_calls>"},
};

std::pair<size_t, size_t> find_earliest_dsml_block(std::string_view sv, size_t from) {
    size_t best_pos = std::string_view::npos;
    size_t best_idx = std::string_view::npos;
    for (size_t i = 0; i < std::size(kDsmlBlockDelimiters); ++i) {
        size_t p = sv.find(kDsmlBlockDelimiters[i].open_tag, from);
        if (p != std::string_view::npos && (best_pos == std::string_view::npos || p < best_pos)) {
            best_pos = p;
            best_idx = i;
        }
    }
    return {best_pos, best_idx};
}

} // namespace

bool parse_tool_calls_payload(std::string_view payload,
                              std::vector<ParsedToolCallItem>& calls_out) {
    calls_out.clear();
    std::string_view sv = trim_ascii_ws(payload);
    // Strip optional markdown code fences (```json ... ```)
    if (sv.rfind("```", 0) == 0) {
        size_t nl = sv.find('\n');
        if (nl != std::string_view::npos) {
            std::string_view inner = sv.substr(nl + 1);
            size_t end_fence = inner.rfind("```");
            if (end_fence != std::string_view::npos) {
                sv = trim_ascii_ws(inner.substr(0, end_fence));
            }
        }
    }
    if (sv.empty()) return false;

    // 1. DeepSeek DSML format:
    //    V4.1: <｜DSML｜ calls><｜DSML｜ invoke name="fn"><｜DSML｜ parameter name="k" string="true|false">v</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>
    //    V4:   <｜DSML｜tool_calls><｜DSML｜invoke ...>...</｜DSML｜tool_calls>
    //    V3.2: <｜DSML｜function_calls><｜DSML｜invoke ...>...</｜DSML｜function_calls>
    if (sv.find("｜DSML｜") != std::string_view::npos) {
        size_t cur = 0;
        while (cur < sv.size()) {
            DsmlTagMatch inv = find_dsml_open_tag(sv, cur, "invoke");
            if (inv.start == std::string_view::npos) break;
            size_t gt = sv.find('>', inv.after_tag);
            if (gt == std::string_view::npos) break;

            std::string_view inv_attrs = sv.substr(inv.after_tag, gt - inv.after_tag);
            std::string_view fn_name;
            extract_attr_value(inv_attrs, "name", fn_name);
            fn_name = trim_ascii_ws(fn_name);

            size_t body_start = gt + 1;
            DsmlTagMatch inv_close = find_dsml_close_tag(sv, body_start, "invoke");
            size_t body_end = inv_close.start;
            size_t next_cur = inv_close.after_tag;
            if (body_end == std::string_view::npos) {
                DsmlTagMatch next_inv = find_dsml_open_tag(sv, body_start, "invoke");
                body_end = (next_inv.start != std::string_view::npos) ? next_inv.start : sv.size();
                next_cur = body_end;
            }

            if (!fn_name.empty()) {
                std::string_view body = sv.substr(body_start, body_end - body_start);
                JsonObject args_obj;
                size_t pcur = 0;
                while (pcur < body.size()) {
                    DsmlTagMatch pmatch = find_dsml_open_tag(body, pcur, "parameter");
                    if (pmatch.start == std::string_view::npos) break;
                    size_t pgt = body.find('>', pmatch.after_tag);
                    if (pgt == std::string_view::npos) break;

                    std::string_view pattrs = body.substr(pmatch.after_tag, pgt - pmatch.after_tag);
                    std::string_view pkey;
                    std::string_view pstr_flag;
                    extract_attr_value(pattrs, "name", pkey);
                    bool has_str_flag = extract_attr_value(pattrs, "string", pstr_flag);
                    pkey = trim_ascii_ws(pkey);

                    size_t val_start = pgt + 1;
                    DsmlTagMatch pclose = find_dsml_close_tag(body, val_start, "parameter");
                    size_t val_end = pclose.start;
                    size_t next_pcur = pclose.after_tag;
                    if (val_end == std::string_view::npos) {
                        DsmlTagMatch next_p = find_dsml_open_tag(body, val_start, "parameter");
                        val_end = (next_p.start != std::string_view::npos) ? next_p.start : body.size();
                        next_pcur = val_end;
                    }

                    if (!pkey.empty()) {
                        std::string_view raw_val = body.substr(val_start, val_end - val_start);
                        if (has_str_flag && pstr_flag == "true") {
                            // DSML string="true" preserves exact literal strings (e.g. "0123", "true").
                            args_obj[std::string(pkey)] = JsonValue(std::string(raw_val));
                        } else if (has_str_flag && pstr_flag == "false") {
                            std::string_view trimmed_val = trim_ascii_ws(raw_val);
                            if (!trimmed_val.empty()) {
                                try {
                                    args_obj[std::string(pkey)] = JsonValue::parse(trimmed_val);
                                } catch (...) {
                                    args_obj[std::string(pkey)] = JsonValue(std::string(raw_val));
                                }
                            } else {
                                args_obj[std::string(pkey)] = JsonValue(std::string(raw_val));
                            }
                        } else {
                            args_obj[std::string(pkey)] = parse_xml_param_value(raw_val);
                        }
                    }
                    pcur = next_pcur;
                }
                calls_out.push_back({std::string(fn_name), JsonValue(std::move(args_obj)).dump()});
            }
            cur = next_cur;
        }
        return !calls_out.empty();
    }

    // 2. JSON format: {"name": "...", "arguments": {...}}
    if (sv.front() == '{') {
        try {
            JsonValue parsed = JsonValue::parse(sv);
            if (parsed.is_object() && parsed.contains("name")) {
                std::string name = parsed.at_or_null("name").as_string();
                if (!name.empty()) {
                    const JsonValue& args = parsed.contains("arguments")
                                                ? parsed.at_or_null("arguments")
                                                : parsed.at_or_null("parameters");
                    std::string args_json;
                    if (args.is_string()) {
                        const std::string& s = args.as_string();
                        args_json = s.empty() ? "{}" : s;
                    } else if (args.is_null()) {
                        args_json = "{}";
                    } else {
                        args_json = args.dump();
                    }
                    calls_out.push_back({std::move(name), std::move(args_json)});
                    return true;
                }
            }
        } catch (...) {
        }
    }

    // 3. Mistral v15 format: [TOOL_CALLS]fn_name[ARGS]{"k":"v"}
    if (sv.find("[TOOL_CALLS]") != std::string_view::npos &&
        sv.find("[ARGS]") != std::string_view::npos) {
        size_t cur = 0;
        while (cur < sv.size()) {
            size_t tc = sv.find("[TOOL_CALLS]", cur);
            if (tc == std::string_view::npos) break;
            size_t args_pos = sv.find("[ARGS]", tc + 12);
            if (args_pos == std::string_view::npos) break;
            std::string_view fn_name = trim_ascii_ws(sv.substr(tc + 12, args_pos - (tc + 12)));
            size_t json_start = args_pos + 6;
            while (json_start < sv.size() &&
                   (sv[json_start] == ' ' || sv[json_start] == '\t' ||
                    sv[json_start] == '\r' || sv[json_start] == '\n')) {
                ++json_start;
            }
            size_t json_end = std::string_view::npos;
            if (json_start < sv.size() && sv[json_start] == '{') {
                int depth = 0;
                bool in_str = false;
                bool esc = false;
                for (size_t k = json_start; k < sv.size(); ++k) {
                    char ch = sv[k];
                    if (esc) {
                        esc = false;
                    } else if (in_str) {
                        if (ch == '\\') esc = true;
                        else if (ch == '"') in_str = false;
                    } else {
                        if (ch == '"') in_str = true;
                        else if (ch == '{') ++depth;
                        else if (ch == '}') {
                            if (--depth == 0) {
                                json_end = k + 1;
                                break;
                            }
                        }
                    }
                }
            }
            if (fn_name.empty() || json_end == std::string_view::npos) break;
            std::string_view raw_json = sv.substr(json_start, json_end - json_start);
            try {
                JsonValue parsed_args = JsonValue::parse(raw_json);
                calls_out.push_back({std::string(fn_name), parsed_args.dump()});
                cur = json_end;
            } catch (...) {
                break;
            }
        }
        if (!calls_out.empty()) return true;
    }

    // 4. Qwen3-Coder / Qwen3.5 / Qwen4 XML format:
    //    <function=tool_name>\n<parameter=key>\nval\n</parameter>\n</function>
    size_t fn_pos = sv.find("<function=");
    if (fn_pos != std::string_view::npos) {
        size_t name_start = fn_pos + 10;
        size_t name_end = sv.find('>', name_start);
        if (name_end != std::string_view::npos) {
            std::string_view fn_name = trim_ascii_ws(sv.substr(name_start, name_end - name_start));
            if (fn_name.size() >= 2 &&
                ((fn_name.front() == '"' && fn_name.back() == '"') ||
                 (fn_name.front() == '\'' && fn_name.back() == '\''))) {
                fn_name = trim_ascii_ws(fn_name.substr(1, fn_name.size() - 2));
            }
            if (!fn_name.empty()) {
                size_t body_start = name_end + 1;
                size_t fn_close = sv.find("</function>", body_start);
                std::string_view body = (fn_close != std::string_view::npos)
                                            ? sv.substr(body_start, fn_close - body_start)
                                            : sv.substr(body_start);

                auto find_next_param = [&](size_t from, bool& is_attr_out) -> size_t {
                    size_t peq = body.find("<parameter=", from);
                    size_t pattr = body.find("<parameter ", from);
                    if (peq == std::string_view::npos && pattr == std::string_view::npos) {
                        return std::string_view::npos;
                    }
                    if (pattr == std::string_view::npos || (peq != std::string_view::npos && peq < pattr)) {
                        is_attr_out = false;
                        return peq;
                    }
                    is_attr_out = true;
                    return pattr;
                };

                JsonObject args_obj;
                size_t ppos = 0;
                while (ppos < body.size()) {
                    bool is_attr = false;
                    size_t pstart = find_next_param(ppos, is_attr);
                    if (pstart == std::string_view::npos) break;
                    size_t tag_inner_start = pstart + 11;
                    size_t key_end = body.find('>', tag_inner_start);
                    if (key_end == std::string_view::npos) break;
                    std::string_view key;
                    if (!is_attr) {
                        key = trim_ascii_ws(body.substr(tag_inner_start, key_end - tag_inner_start));
                        if (key.size() >= 2 &&
                            ((key.front() == '"' && key.back() == '"') ||
                             (key.front() == '\'' && key.back() == '\''))) {
                            key = trim_ascii_ws(key.substr(1, key.size() - 2));
                        }
                    } else {
                        std::string_view attrs = body.substr(tag_inner_start, key_end - tag_inner_start);
                        extract_attr_value(attrs, "name", key);
                        key = trim_ascii_ws(key);
                    }
                    size_t val_start = key_end + 1;
                    size_t pend = body.find("</parameter>", val_start);
                    if (pend == std::string_view::npos) {
                        // Tolerate truncated closing tag only if no subsequent parameter begins.
                        bool dummy_attr = false;
                        size_t next_p = find_next_param(val_start, dummy_attr);
                        if (next_p == std::string_view::npos) {
                            if (!key.empty()) {
                                args_obj[std::string(key)] = parse_xml_param_value(body.substr(val_start));
                            }
                            break;
                        }
                        if (!key.empty()) {
                            args_obj[std::string(key)] = parse_xml_param_value(body.substr(val_start, next_p - val_start));
                        }
                        ppos = next_p;
                        continue;
                    }
                    if (!key.empty()) {
                        args_obj[std::string(key)] = parse_xml_param_value(body.substr(val_start, pend - val_start));
                    }
                    ppos = pend + 12;
                }

                calls_out.push_back({std::string(fn_name), JsonValue(std::move(args_obj)).dump()});
                return true;
            }
        }
    }
    return false;
}

bool parse_tool_call_payload(std::string_view payload,
                             std::string& name_out,
                             std::string& args_json_out) {
    std::vector<ParsedToolCallItem> calls;
    if (!parse_tool_calls_payload(payload, calls) || calls.empty()) {
        return false;
    }
    name_out = std::move(calls[0].name);
    args_json_out = std::move(calls[0].arguments_json);
    return true;
}

ParsedAssistantReply parse_assistant_output_text(std::string_view raw_text) {
    ParsedAssistantReply reply;

    std::string visible;
    visible.reserve(raw_text.size());
    bool extracted_think = false;
    size_t tpos = 0;
    while (tpos < raw_text.size()) {
        const ThinkTagMatch om = find_earliest_think_open(raw_text, tpos);
        if (om.pos == std::string_view::npos) {
            visible += raw_text.substr(tpos);
            break;
        }
        visible += raw_text.substr(tpos, om.pos - tpos);
        const size_t tbody = om.pos + om.len;
        const std::string_view close_tag = kThinkTagPairs[om.pair_idx].close;
        size_t tend = raw_text.find(close_tag, tbody);
        size_t tend_len = close_tag.size();
        if (close_tag == "<|eom|>") {
            const ThinkTagMatch imp = find_earliest_marker(
                raw_text, kMuseImplicitThinkCloseMarkers, std::size(kMuseImplicitThinkCloseMarkers), tbody);
            if (imp.pos != std::string_view::npos && (tend == std::string_view::npos || imp.pos < tend)) {
                tend = imp.pos;
                tend_len = imp.len;
            }
        }
        auto [dsml_pos, dsml_idx] = find_earliest_dsml_block(raw_text, tbody);
        size_t mtc_pos = raw_text.find("[TOOL_CALLS]", tbody);
        size_t early_tool = dsml_pos;
        if (mtc_pos != std::string_view::npos &&
            (early_tool == std::string_view::npos || mtc_pos < early_tool)) {
            early_tool = mtc_pos;
        }
        std::string_view thought;
        if (early_tool != std::string_view::npos && (tend == std::string_view::npos || early_tool < tend)) {
            thought = raw_text.substr(tbody, early_tool - tbody);
            tpos = early_tool;
        } else if (tend == std::string_view::npos) {
            thought = raw_text.substr(tbody);
            tpos = raw_text.size();
        } else {
            thought = raw_text.substr(tbody, tend - tbody);
            tpos = tend + tend_len;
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

    std::string cleaned_visible;
    {
        cleaned_visible.reserve(visible.size());
        size_t vpos = 0;
        while (vpos < visible.size()) {
            const ThinkTagMatch sm = find_earliest_marker(
                visible, kStripAssistantMarkers, std::size(kStripAssistantMarkers), vpos);
            if (sm.pos == std::string_view::npos) {
                cleaned_visible.append(visible.data() + vpos, visible.size() - vpos);
                break;
            }
            cleaned_visible.append(visible.data() + vpos, sm.pos - vpos);
            vpos = sm.pos + sm.len;
        }
    }
    std::string_view rem = cleaned_visible;
    if (extracted_think) {
        while (!rem.empty() && (rem.front() == '\n' || rem.front() == '\r')) {
            rem.remove_prefix(1);
        }
    }

    auto append_parsed_tools = [&](std::string_view payload) -> bool {
        std::vector<ParsedToolCallItem> items;
        if (!parse_tool_calls_payload(payload, items)) {
            return false;
        }
        for (auto& item : items) {
            JsonObject fn;
            fn["name"] = std::move(item.name);
            fn["arguments"] = std::move(item.arguments_json);

            JsonObject tc;
            tc["id"] = "call_photon_" + std::to_string(reply.tool_calls.size());
            tc["type"] = "function";
            tc["function"] = JsonValue(std::move(fn));
            reply.tool_calls.emplace_back(std::move(tc));
        }
        return true;
    };

    size_t pos = 0;
    while (pos < rem.size()) {
        size_t tc_start = rem.find("<tool_call>", pos);
        size_t fn_start = rem.find("<function=", pos);
        auto [dsml_start, dsml_idx] = find_earliest_dsml_block(rem, pos);
        size_t mtc_start = rem.find("[TOOL_CALLS]", pos);

        size_t best_pos = std::string_view::npos;
        int kind = 0; // 1 = <tool_call>, 2 = <function=, 3 = DSML block, 4 = [TOOL_CALLS]
        if (tc_start != std::string_view::npos) {
            best_pos = tc_start;
            kind = 1;
        }
        if (fn_start != std::string_view::npos && (best_pos == std::string_view::npos || fn_start < best_pos)) {
            best_pos = fn_start;
            kind = 2;
        }
        if (dsml_start != std::string_view::npos && (best_pos == std::string_view::npos || dsml_start < best_pos)) {
            best_pos = dsml_start;
            kind = 3;
        }
        if (mtc_start != std::string_view::npos && (best_pos == std::string_view::npos || mtc_start < best_pos)) {
            best_pos = mtc_start;
            kind = 4;
        }

        if (kind == 1) {
            reply.content += rem.substr(pos, tc_start - pos);
            size_t body_start = tc_start + 11;
            size_t tc_end = rem.find("</tool_call>", body_start);
            if (tc_end == std::string_view::npos) {
                // If EOG occurred right after </function>, still parse the completed function call.
                size_t fn_end = rem.find("</function>", body_start);
                if (fn_end != std::string_view::npos &&
                    append_parsed_tools(rem.substr(body_start, (fn_end + 11) - body_start))) {
                    pos = fn_end + 11;
                    continue;
                }
                reply.content += rem.substr(tc_start);
                break;
            }
            std::string_view payload = rem.substr(body_start, tc_end - body_start);
            if (!append_parsed_tools(payload)) {
                reply.content += rem.substr(tc_start, (tc_end + 12) - tc_start);
            }
            pos = tc_end + 12;
        } else if (kind == 2) {
            size_t fn_end = rem.find("</function>", fn_start + 10);
            if (fn_end == std::string_view::npos) {
                reply.content += rem.substr(pos);
                break;
            }
            reply.content += rem.substr(pos, fn_start - pos);
            std::string_view payload = rem.substr(fn_start, (fn_end + 11) - fn_start);
            if (!append_parsed_tools(payload)) {
                reply.content += payload;
            }
            pos = fn_end + 11;
        } else if (kind == 3) {
            std::string_view prefix_txt = rem.substr(pos, dsml_start - pos);
            std::string_view close_tag = kDsmlBlockDelimiters[dsml_idx].close_tag;
            size_t body_start = dsml_start + kDsmlBlockDelimiters[dsml_idx].open_tag.size();
            size_t dsml_end = rem.find(close_tag, body_start);
            size_t after_end = (dsml_end != std::string_view::npos) ? (dsml_end + close_tag.size()) : rem.size();
            std::string_view block_payload = rem.substr(dsml_start, after_end - dsml_start);

            size_t prev_len = reply.content.size();
            reply.content += prefix_txt;
            if (append_parsed_tools(block_payload)) {
                // Trim the "\n\n" separator emitted right before `<｜DSML｜ calls>`.
                if (reply.content.size() >= prev_len + 2 &&
                    reply.content.compare(reply.content.size() - 2, 2, "\n\n") == 0) {
                    reply.content.erase(reply.content.size() - 2);
                } else if (reply.content.size() > prev_len && reply.content.back() == '\n') {
                    reply.content.pop_back();
                }
            } else if (dsml_end != std::string_view::npos) {
                reply.content += block_payload;
            } else {
                reply.content += rem.substr(dsml_start);
                break;
            }
            pos = after_end;
        } else if (kind == 4) {
            size_t args_pos = rem.find("[ARGS]", mtc_start + 12);
            size_t json_end = std::string_view::npos;
            if (args_pos != std::string_view::npos) {
                size_t js = args_pos + 6;
                while (js < rem.size() &&
                       (rem[js] == ' ' || rem[js] == '\t' || rem[js] == '\r' || rem[js] == '\n')) {
                    ++js;
                }
                if (js < rem.size() && rem[js] == '{') {
                    int depth = 0;
                    bool in_str = false;
                    bool esc = false;
                    for (size_t k = js; k < rem.size(); ++k) {
                        char ch = rem[k];
                        if (esc) {
                            esc = false;
                        } else if (in_str) {
                            if (ch == '\\') esc = true;
                            else if (ch == '"') in_str = false;
                        } else {
                            if (ch == '"') in_str = true;
                            else if (ch == '{') ++depth;
                            else if (ch == '}') {
                                if (--depth == 0) {
                                    json_end = k + 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (json_end == std::string_view::npos) {
                reply.content += rem.substr(pos);
                break;
            }
            reply.content += rem.substr(pos, mtc_start - pos);
            std::string_view payload = rem.substr(mtc_start, json_end - mtc_start);
            if (!append_parsed_tools(payload)) {
                reply.content += payload;
            }
            pos = json_end;
        } else {
            reply.content += rem.substr(pos);
            break;
        }
    }
    return reply;
}

ParsedAssistantReply Tokenizer::parse_assistant_output(std::string_view raw_text) const {
    return parse_assistant_output_text(raw_text);
}

} // namespace phollama
