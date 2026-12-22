#pragma once

#include "phollama/json.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace phollama {

struct SessionRecord {
    std::string id;
    std::string title;
    std::string model;
    std::string system_prompt;
    std::string parent_id;
    int64_t branch_index = -1;
    int64_t created_at_ms = 0;
    int64_t updated_at_ms = 0;
    JsonArray messages;
};

struct SessionSummary {
    std::string id;
    std::string title;
    std::string model;
    std::string parent_id;
    int64_t branch_index = -1;
    int64_t created_at_ms = 0;
    int64_t updated_at_ms = 0;
    size_t message_count = 0;
};

bool is_valid_session_id(const std::string& id);
std::string default_sessions_dir();
JsonObject session_record_to_json(const SessionRecord& rec);
SessionRecord session_record_from_json(const JsonValue& val);
JsonObject session_summary_to_json(const SessionSummary& sum);

class SessionStore {
public:
    explicit SessionStore(std::string dir = "");

    const std::string& directory() const { return dir_; }

    std::vector<SessionSummary> list_sessions() const;
    bool get_session(const std::string& id, SessionRecord& out) const;
    bool save_session(SessionRecord rec, SessionRecord& out_saved, std::string& err_out);
    bool delete_session(const std::string& id);
    bool branch_session(const std::string& source_id,
                        int64_t at_index,
                        const std::string& new_title,
                        SessionRecord& out_branched,
                        std::string& err_out);

private:
    std::string file_path_for(const std::string& id) const;
    static std::string generate_session_id();
    static int64_t now_epoch_ms();

    std::string dir_;
    mutable std::mutex mutex_;
};

} // namespace phollama
