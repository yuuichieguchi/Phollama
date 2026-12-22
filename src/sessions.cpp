#include "phollama/sessions.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace phollama {

namespace {

std::atomic<uint64_t> g_session_seq{1};

std::string derive_title_from_messages(const JsonArray& msgs) {
    for (const auto& m : msgs) {
        if (!m.is_object()) continue;
        if (m.at_or_null("role").as_string() == "user") {
            const auto& c = m.at_or_null("content");
            std::string txt;
            if (c.is_string()) {
                txt = c.as_string();
            } else if (c.is_array()) {
                for (const auto& part : c.as_array()) {
                    if (part.is_object() && part.at_or_null("type").as_string() == "text") {
                        txt += part.at_or_null("text").as_string();
                    }
                }
            }
            for (char& ch : txt) {
                if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
            }
            if (!txt.empty()) {
                return (txt.size() > 60) ? (txt.substr(0, 57) + "...") : txt;
            }
        }
    }
    return "New chat";
}

} // namespace

bool is_valid_session_id(const std::string& id) {
    if (id.empty() || id.size() > 96) return false;
    for (unsigned char c : id) {
        if (!(std::isalnum(c) || c == '_' || c == '-')) {
            return false;
        }
    }
    return true;
}

std::string default_sessions_dir() {
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && *home != '\0') {
        return (std::filesystem::path(home) / ".phollama" / "sessions").string();
    }
    return ".phollama/sessions";
}

JsonObject session_record_to_json(const SessionRecord& rec) {
    JsonObject obj;
    obj["id"] = rec.id;
    obj["title"] = rec.title;
    obj["model"] = rec.model;
    obj["system_prompt"] = rec.system_prompt;
    obj["parent_id"] = rec.parent_id;
    obj["branch_index"] = rec.branch_index;
    obj["created_at_ms"] = rec.created_at_ms;
    obj["updated_at_ms"] = rec.updated_at_ms;
    obj["messages"] = rec.messages;
    return obj;
}

SessionRecord session_record_from_json(const JsonValue& val) {
    SessionRecord rec;
    if (!val.is_object()) return rec;
    rec.id = val.at_or_null("id").as_string();
    rec.title = val.at_or_null("title").as_string();
    rec.model = val.at_or_null("model").as_string();
    rec.system_prompt = val.at_or_null("system_prompt").as_string();
    rec.parent_id = val.at_or_null("parent_id").as_string();
    rec.branch_index = val.at_or_null("branch_index").as_int(-1);
    rec.created_at_ms = val.at_or_null("created_at_ms").as_int(0);
    rec.updated_at_ms = val.at_or_null("updated_at_ms").as_int(0);
    if (val.at_or_null("messages").is_array()) {
        rec.messages = val.at_or_null("messages").as_array();
    }
    return rec;
}

JsonObject session_summary_to_json(const SessionSummary& sum) {
    JsonObject obj;
    obj["id"] = sum.id;
    obj["title"] = sum.title;
    obj["model"] = sum.model;
    obj["parent_id"] = sum.parent_id;
    obj["branch_index"] = sum.branch_index;
    obj["created_at_ms"] = sum.created_at_ms;
    obj["updated_at_ms"] = sum.updated_at_ms;
    obj["message_count"] = static_cast<int64_t>(sum.message_count);
    return obj;
}

SessionStore::SessionStore(std::string dir)
    : dir_(dir.empty() ? default_sessions_dir() : std::move(dir)) {
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
}

int64_t SessionStore::now_epoch_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string SessionStore::generate_session_id() {
    const int64_t ts = now_epoch_ms();
    const uint64_t seq = g_session_seq.fetch_add(1, std::memory_order_relaxed);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "sess_%lld_%llu",
                  static_cast<long long>(ts),
                  static_cast<unsigned long long>(seq));
    return buf;
}

std::string SessionStore::file_path_for(const std::string& id) const {
    return (std::filesystem::path(dir_) / (id + ".json")).string();
}

std::vector<SessionSummary> SessionStore::list_sessions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<SessionSummary> out;
    std::error_code ec;
    if (!std::filesystem::exists(dir_, ec)) return out;

    for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
        if (ec || !entry.is_regular_file()) continue;
        if (entry.path().extension() != ".json") continue;
        std::ifstream ifs(entry.path());
        if (!ifs) continue;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        try {
            JsonValue parsed = JsonValue::parse(oss.str());
            SessionRecord rec = session_record_from_json(parsed);
            if (!is_valid_session_id(rec.id)) continue;
            SessionSummary s;
            s.id = std::move(rec.id);
            s.title = std::move(rec.title);
            s.model = std::move(rec.model);
            s.parent_id = std::move(rec.parent_id);
            s.branch_index = rec.branch_index;
            s.created_at_ms = rec.created_at_ms;
            s.updated_at_ms = rec.updated_at_ms;
            s.message_count = rec.messages.size();
            out.push_back(std::move(s));
        } catch (...) {
            continue;
        }
    }

    std::sort(out.begin(), out.end(), [](const SessionSummary& a, const SessionSummary& b) {
        return a.updated_at_ms > b.updated_at_ms;
    });
    return out;
}

bool SessionStore::get_session(const std::string& id, SessionRecord& out) const {
    if (!is_valid_session_id(id)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    std::ifstream ifs(file_path_for(id));
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        out = session_record_from_json(JsonValue::parse(oss.str()));
        return is_valid_session_id(out.id);
    } catch (...) {
        return false;
    }
}

bool SessionStore::save_session(SessionRecord rec, SessionRecord& out_saved, std::string& err_out) {
    if (rec.id.empty()) {
        rec.id = generate_session_id();
    } else if (!is_valid_session_id(rec.id)) {
        err_out = "Invalid session id (must match [a-zA-Z0-9_-]{1,96}).";
        return false;
    }
    if (rec.title.empty()) {
        rec.title = derive_title_from_messages(rec.messages);
    }
    const int64_t now = now_epoch_ms();
    if (rec.created_at_ms <= 0) rec.created_at_ms = now;
    rec.updated_at_ms = now;

    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    if (ec) {
        err_out = "Failed to create sessions directory: " + dir_;
        return false;
    }

    const std::string target = file_path_for(rec.id);
    const std::string tmp = target + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err_out = "Failed to open session temp file for writing.";
            return false;
        }
        const std::string dumped = JsonValue(session_record_to_json(rec)).dump();
        ofs.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
        ofs.flush();
        if (!ofs) {
            err_out = "Failed to write session temp file.";
            return false;
        }
    }
    std::filesystem::rename(tmp, target, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        err_out = "Failed to atomically commit session file.";
        return false;
    }
    out_saved = std::move(rec);
    return true;
}

bool SessionStore::delete_session(const std::string& id) {
    if (!is_valid_session_id(id)) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    std::error_code ec;
    return std::filesystem::remove(file_path_for(id), ec) && !ec;
}

bool SessionStore::branch_session(const std::string& source_id,
                                  int64_t at_index,
                                  const std::string& new_title,
                                  SessionRecord& out_branched,
                                  std::string& err_out) {
    SessionRecord src;
    if (!get_session(source_id, src)) {
        err_out = "Source session not found: " + source_id;
        return false;
    }
    SessionRecord child;
    child.id = generate_session_id();
    child.parent_id = src.id;
    child.model = src.model;
    child.system_prompt = src.system_prompt;
    size_t keep = src.messages.size();
    if (at_index >= 0) {
        keep = std::min<size_t>(src.messages.size(), static_cast<size_t>(at_index) + 1);
    }
    child.branch_index = (keep > 0) ? static_cast<int64_t>(keep - 1) : -1;
    child.messages.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
        child.messages.push_back(src.messages[i]);
    }
    if (!new_title.empty()) {
        child.title = new_title;
    } else {
        std::string base = src.title.empty() ? "Chat" : src.title;
        child.title = "Branch of " + base;
    }
    return save_session(std::move(child), out_branched, err_out);
}

} // namespace phollama
