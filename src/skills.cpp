#include "phollama/skills.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

namespace phollama {

namespace {

std::string trim_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

std::string to_lower_str(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string strip_quotes(std::string s) {
    s = trim_ws(s);
    if (s.size() >= 2 &&
        ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::vector<std::string> parse_inline_list(const std::string& raw) {
    std::vector<std::string> out;
    std::string s = trim_ws(raw);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = strip_quotes(item);
        if (!item.empty()) out.push_back(std::move(item));
    }
    return out;
}

std::set<std::string> tokenize_keywords(std::string_view text) {
    std::set<std::string> toks;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else {
            if (cur.size() >= 2) toks.insert(std::move(cur));
            cur.clear();
        }
    }
    if (cur.size() >= 2) toks.insert(std::move(cur));
    return toks;
}

std::string sanitize_skill_id(const std::string& name, const std::string& fallback_path) {
    std::string src = name.empty() ? std::filesystem::path(fallback_path).parent_path().filename().string() : name;
    std::string out;
    for (unsigned char c : src) {
        if (std::isalnum(c) || c == '-' || c == '_') {
            out.push_back(static_cast<char>(std::tolower(c)));
        } else if (!out.empty() && out.back() != '-') {
            out.push_back('-');
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? "skill" : out;
}

void collect_skill_files(const std::filesystem::path& dir,
                         int depth,
                         std::vector<std::filesystem::path>& out) {
    if (depth > 3) return;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) return;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) continue;
        if (entry.is_regular_file() && entry.path().filename() == "SKILL.md") {
            out.push_back(entry.path());
        } else if (entry.is_directory()) {
            const std::string dn = entry.path().filename().string();
            if (!dn.empty() && dn[0] == '.' && dn != ".phollama") continue;
            collect_skill_files(entry.path(), depth + 1, out);
        }
    }
}

} // namespace

bool parse_skill_markdown(const std::string& content,
                          const std::string& source_path,
                          SkillEntry& out) {
    out = SkillEntry{};
    out.source_path = source_path;
    std::string body = content;

    if (content.rfind("---", 0) == 0) {
        size_t end_delim = content.find("\n---", 3);
        if (end_delim != std::string::npos) {
            std::string fm = content.substr(3, end_delim - 3);
            size_t body_start = content.find('\n', end_delim + 4);
            body = (body_start == std::string::npos) ? "" : content.substr(body_start + 1);

            std::istringstream iss(fm);
            std::string line;
            std::string active_list_key;
            while (std::getline(iss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::string trimmed = trim_ws(line);
                if (trimmed.empty() || trimmed[0] == '#') continue;

                if (trimmed[0] == '-' && !active_list_key.empty()) {
                    std::string val = strip_quotes(trimmed.substr(1));
                    if (!val.empty()) {
                        if (active_list_key == "triggers" || active_list_key == "keywords") {
                            out.triggers.push_back(std::move(val));
                        } else if (active_list_key == "tools") {
                            out.tools.push_back(std::move(val));
                        }
                    }
                    continue;
                }

                size_t colon = trimmed.find(':');
                if (colon == std::string::npos) continue;
                std::string key = to_lower_str(trim_ws(trimmed.substr(0, colon)));
                std::string val = trim_ws(trimmed.substr(colon + 1));
                active_list_key.clear();

                if (key == "name") {
                    out.name = strip_quotes(val);
                } else if (key == "description") {
                    out.description = strip_quotes(val);
                } else if (key == "triggers" || key == "keywords") {
                    if (val.empty()) {
                        active_list_key = key;
                    } else {
                        auto lst = parse_inline_list(val);
                        out.triggers.insert(out.triggers.end(), lst.begin(), lst.end());
                    }
                } else if (key == "tools") {
                    if (val.empty()) {
                        active_list_key = key;
                    } else {
                        auto lst = parse_inline_list(val);
                        out.tools.insert(out.tools.end(), lst.begin(), lst.end());
                    }
                }
            }
        }
    }

    out.instructions = trim_ws(body);
    if (out.name.empty() && out.instructions.empty()) return false;
    out.id = sanitize_skill_id(out.name, source_path);
    if (out.name.empty()) out.name = out.id;
    return true;
}

size_t SkillCatalog::load_from_directories(const std::vector<std::string>& dirs) {
    std::set<std::string> seen_ids;
    for (const auto& e : entries_) seen_ids.insert(e.id);
    size_t added = 0;
    for (const auto& d : dirs) {
        if (d.empty()) continue;
        std::vector<std::filesystem::path> files;
        collect_skill_files(d, 0, files);
        std::sort(files.begin(), files.end());
        for (const auto& fp : files) {
            std::ifstream ifs(fp);
            if (!ifs) continue;
            std::ostringstream oss;
            oss << ifs.rdbuf();
            SkillEntry entry;
            if (!parse_skill_markdown(oss.str(), fp.string(), entry)) continue;
            if (seen_ids.count(entry.id)) continue;
            seen_ids.insert(entry.id);
            entries_.push_back(std::move(entry));
            ++added;
        }
    }
    return added;
}

void SkillCatalog::clear() {
    entries_.clear();
}

std::vector<SkillMatch> SkillCatalog::match(const std::string& query,
                                            size_t top_k,
                                            double min_score) const {
    if (query.empty() || entries_.empty() || top_k == 0) return {};
    const std::string q_low = to_lower_str(query);
    const std::set<std::string> q_toks = tokenize_keywords(q_low);

    std::vector<SkillMatch> scored;
    for (const auto& s : entries_) {
        double score = 0.0;

        // Exact phrase boost for triggers / keywords
        for (const auto& trig : s.triggers) {
            std::string t_low = to_lower_str(trig);
            if (!t_low.empty() && q_low.find(t_low) != std::string::npos) {
                score += 1.0;
            }
        }

        // Name match boost
        std::string n_low = to_lower_str(s.name);
        if (!n_low.empty() && q_low.find(n_low) != std::string::npos) {
            score += 0.8;
        }

        // Keyword overlap against name + description + triggers
        std::set<std::string> doc_toks = tokenize_keywords(s.name + " " + s.description);
        for (const auto& trig : s.triggers) {
            auto tt = tokenize_keywords(trig);
            doc_toks.insert(tt.begin(), tt.end());
        }
        size_t overlap = 0;
        for (const auto& qt : q_toks) {
            if (doc_toks.count(qt)) ++overlap;
        }
        if (!q_toks.empty() && overlap > 0) {
            double frac = static_cast<double>(overlap) / static_cast<double>(std::max<size_t>(1, q_toks.size()));
            double doc_frac = static_cast<double>(overlap) / static_cast<double>(std::max<size_t>(1, doc_toks.size()));
            score += 0.6 * frac + 0.4 * doc_frac;
        }

        if (score >= min_score) {
            scored.push_back({s, score});
        }
    }

    std::sort(scored.begin(), scored.end(), [](const SkillMatch& a, const SkillMatch& b) {
        return a.score > b.score;
    });
    if (scored.size() > top_k) scored.resize(top_k);
    return scored;
}

JsonValue SkillCatalog::to_json() const {
    JsonArray arr;
    for (const auto& s : entries_) {
        JsonObject o;
        o["id"] = s.id;
        o["name"] = s.name;
        o["description"] = s.description;
        o["source_path"] = s.source_path;
        JsonArray trigs;
        for (const auto& t : s.triggers) trigs.emplace_back(t);
        o["triggers"] = std::move(trigs);
        JsonArray tls;
        for (const auto& t : s.tools) tls.emplace_back(t);
        o["tools"] = std::move(tls);
        o["instruction_bytes"] = static_cast<int64_t>(s.instructions.size());
        arr.emplace_back(std::move(o));
    }
    JsonObject root;
    root["skills"] = std::move(arr);
    root["count"] = static_cast<int64_t>(entries_.size());
    return JsonValue(std::move(root));
}

std::string SkillCatalog::format_system_injection(const std::vector<SkillMatch>& matches) const {
    if (matches.empty()) return "";
    std::ostringstream oss;
    oss << "Active local skills:\n";
    for (const auto& m : matches) {
        oss << "\n### Skill: " << m.skill.name << "\n";
        if (!m.skill.instructions.empty()) {
            oss << m.skill.instructions << "\n";
        }
    }
    return oss.str();
}

std::vector<std::string> default_skill_search_dirs(const std::string& explicit_dir,
                                                   const std::string& workdir) {
    std::vector<std::string> dirs;
    if (!explicit_dir.empty()) dirs.push_back(explicit_dir);
    if (!workdir.empty()) {
        dirs.push_back((std::filesystem::path(workdir) / ".phollama" / "skills").string());
        dirs.push_back((std::filesystem::path(workdir) / "skills").string());
    }
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && *home != '\0') {
        dirs.push_back((std::filesystem::path(home) / ".phollama" / "skills").string());
    }
    return dirs;
}

} // namespace phollama
