#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace phollama {

class JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

class JsonValue {
public:
    using Storage = std::variant<std::nullptr_t, bool, double, int64_t, std::string, JsonArray, JsonObject>;

    JsonValue() : data_(nullptr) {}
    JsonValue(std::nullptr_t) : data_(nullptr) {}
    JsonValue(bool b) : data_(b) {}
    JsonValue(int v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(int64_t v) : data_(v) {}
    JsonValue(uint64_t v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(size_t v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(double v) : data_(v) {}
    JsonValue(const char* s) : data_(std::string(s)) {}
    JsonValue(std::string s) : data_(std::move(s)) {}
    JsonValue(JsonArray a) : data_(std::move(a)) {}
    JsonValue(JsonObject o) : data_(std::move(o)) {}

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
    bool is_bool() const { return std::holds_alternative<bool>(data_); }
    bool is_int() const { return std::holds_alternative<int64_t>(data_); }
    bool is_number() const {
        return std::holds_alternative<int64_t>(data_) || std::holds_alternative<double>(data_);
    }
    bool is_string() const { return std::holds_alternative<std::string>(data_); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data_); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data_); }

    bool as_bool(bool fallback = false) const {
        if (auto* p = std::get_if<bool>(&data_)) return *p;
        return fallback;
    }

    int64_t as_int(int64_t fallback = 0) const {
        if (auto* p = std::get_if<int64_t>(&data_)) return *p;
        if (auto* d = std::get_if<double>(&data_)) return static_cast<int64_t>(*d);
        return fallback;
    }

    double as_double(double fallback = 0.0) const {
        if (auto* d = std::get_if<double>(&data_)) return *d;
        if (auto* p = std::get_if<int64_t>(&data_)) return static_cast<double>(*p);
        return fallback;
    }

    const std::string& as_string() const {
        static const std::string empty;
        if (auto* p = std::get_if<std::string>(&data_)) return *p;
        return empty;
    }

    std::string as_string_or(std::string fallback) const {
        if (auto* p = std::get_if<std::string>(&data_)) return *p;
        return fallback;
    }

    const JsonArray& as_array() const {
        static const JsonArray empty;
        if (auto* p = std::get_if<JsonArray>(&data_)) return *p;
        return empty;
    }

    JsonArray& as_array_mut() { return std::get<JsonArray>(data_); }

    const JsonObject& as_object() const {
        static const JsonObject empty;
        if (auto* p = std::get_if<JsonObject>(&data_)) return *p;
        return empty;
    }

    JsonObject& as_object_mut() { return std::get<JsonObject>(data_); }

    bool contains(std::string_view key) const {
        if (auto* o = std::get_if<JsonObject>(&data_)) {
            return o->find(key) != o->end();
        }
        return false;
    }

    const JsonValue& at_or_null(std::string_view key) const {
        static const JsonValue null_val;
        if (auto* o = std::get_if<JsonObject>(&data_)) {
            auto it = o->find(key);
            if (it != o->end()) return it->second;
        }
        return null_val;
    }

    std::string dump(int indent = -1) const;
    static JsonValue parse(std::string_view input);

private:
    Storage data_;
    void dump_impl(std::string& out, int indent, int depth) const;
};

} // namespace phollama
