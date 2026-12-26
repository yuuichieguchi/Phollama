#include "phollama/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace phollama {

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

void escape_json_string(std::string& out, std::string_view sv) {
    out.push_back('"');
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(sv[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            ++i;
            continue;
        }
        // Validate multi-byte UTF-8 per RFC 3629; replace invalid/truncated bytes with U+FFFD.
        size_t len = 0;
        if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            if (b1 >= 0x80 && b1 <= 0xBF) len = 2;
        } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(sv[i + 2]);
            const bool b1_ok = (c == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                             : (c == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                             : (b1 >= 0x80 && b1 <= 0xBF);
            if (b1_ok && b2 >= 0x80 && b2 <= 0xBF) len = 3;
        } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
            const unsigned char b1 = static_cast<unsigned char>(sv[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(sv[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(sv[i + 3]);
            const bool b1_ok = (c == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                             : (c == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                             : (b1 >= 0x80 && b1 <= 0xBF);
            if (b1_ok && b2 >= 0x80 && b2 <= 0xBF && b3 >= 0x80 && b3 <= 0xBF) len = 4;
        }
        if (len > 0) {
            out.append(sv.data() + i, len);
            i += len;
        } else {
            out += "\xef\xbf\xbd";
            ++i;
        }
    }
    out.push_back('"');
}

class Parser {
public:
    explicit Parser(std::string_view s) : src_(s), pos_(0) {}

    JsonValue parse_root() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != src_.size()) {
            throw std::runtime_error("JSON trailing characters at position " + std::to_string(pos_));
        }
        return v;
    }

private:
    std::string_view src_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= src_.size()) throw std::runtime_error("Unexpected end of JSON input");
        return src_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > src_.size()) throw std::runtime_error("Incomplete \\u escape in JSON");
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("Invalid hex digit in \\u escape");
        }
        return val;
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < src_.size()) {
            char c = src_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= src_.size()) throw std::runtime_error("Unterminated escape in JSON string");
                char esc = src_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (pos_ + 2 <= src_.size() && src_[pos_] == '\\' && src_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = parse_hex4();
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error(std::string("Invalid JSON escape \\") + esc);
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) throw std::runtime_error("Malformed JSON number");
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            throw std::runtime_error("Malformed JSON number");
        }

        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                throw std::runtime_error("Malformed JSON decimal");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                throw std::runtime_error("Malformed JSON exponent");
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }

        std::string token(src_.substr(start, pos_ - start));
        if (!is_float) {
            int64_t iv = 0;
            auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), iv);
            if (ec == std::errc() && ptr == token.data() + token.size()) {
                return JsonValue(iv);
            }
        }
        char* endptr = nullptr;
        double dv = std::strtod(token.c_str(), &endptr);
        if (endptr != token.c_str() + token.size()) {
            throw std::runtime_error("Failed to parse JSON float");
        }
        return JsonValue(dv);
    }

    JsonValue parse_value(int depth) {
        if (depth > 128) throw std::runtime_error("JSON nesting too deep");
        skip_ws();
        char c = peek();
        if (c == '"') return JsonValue(parse_string());
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        if (c == '{') {
            ++pos_;
            JsonObject obj;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                return JsonValue(std::move(obj));
            }
            while (true) {
                skip_ws();
                std::string key = parse_string();
                skip_ws();
                if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
                obj.insert_or_assign(std::move(key), parse_value(depth + 1));
                skip_ws();
                char sep = get();
                if (sep == '}') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
            }
            return JsonValue(std::move(obj));
        }
        if (c == '[') {
            ++pos_;
            JsonArray arr;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                return JsonValue(std::move(arr));
            }
            while (true) {
                arr.push_back(parse_value(depth + 1));
                skip_ws();
                char sep = get();
                if (sep == ']') break;
                if (sep != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
            }
            return JsonValue(std::move(arr));
        }
        if (src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            return JsonValue(true);
        }
        if (src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            return JsonValue(false);
        }
        if (src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            return JsonValue(nullptr);
        }
        throw std::runtime_error("Unexpected token in JSON at position " + std::to_string(pos_));
    }
};

} // namespace

JsonValue JsonValue::parse(std::string_view input) {
    Parser p(input);
    return p.parse_root();
}

std::string JsonValue::dump(int indent) const {
    std::string out;
    dump_impl(out, indent, 0);
    return out;
}

void JsonValue::dump_impl(std::string& out, int indent, int depth) const {
    if (std::holds_alternative<std::nullptr_t>(data_)) {
        out += "null";
    } else if (auto* b = std::get_if<bool>(&data_)) {
        out += (*b ? "true" : "false");
    } else if (auto* i = std::get_if<int64_t>(&data_)) {
        out += std::to_string(*i);
    } else if (auto* d = std::get_if<double>(&data_)) {
        if (!std::isfinite(*d)) {
            out += "null";
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.15g", *d);
            out += buf;
        }
    } else if (auto* s = std::get_if<std::string>(&data_)) {
        escape_json_string(out, *s);
    } else if (auto* a = std::get_if<JsonArray>(&data_)) {
        if (a->empty()) {
            out += "[]";
            return;
        }
        out.push_back('[');
        for (size_t idx = 0; idx < a->size(); ++idx) {
            if (idx > 0) out.push_back(',');
            if (indent >= 0) {
                out.push_back('\n');
                out.append(static_cast<size_t>((depth + 1) * indent), ' ');
            }
            (*a)[idx].dump_impl(out, indent, depth + 1);
        }
        if (indent >= 0) {
            out.push_back('\n');
            out.append(static_cast<size_t>(depth * indent), ' ');
        }
        out.push_back(']');
    } else if (auto* o = std::get_if<JsonObject>(&data_)) {
        if (o->empty()) {
            out += "{}";
            return;
        }
        out.push_back('{');
        bool first = true;
        for (const auto& [k, v] : *o) {
            if (!first) out.push_back(',');
            first = false;
            if (indent >= 0) {
                out.push_back('\n');
                out.append(static_cast<size_t>((depth + 1) * indent), ' ');
            }
            escape_json_string(out, k);
            out.push_back(':');
            if (indent >= 0) out.push_back(' ');
            v.dump_impl(out, indent, depth + 1);
        }
        if (indent >= 0) {
            out.push_back('\n');
            out.append(static_cast<size_t>(depth * indent), ' ');
        }
        out.push_back('}');
    }
}

} // namespace phollama
