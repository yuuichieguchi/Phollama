#pragma once

#include "phollama/json.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace phollama {

struct SkillEntry {
    std::string id;
    std::string name;
    std::string description;
    std::vector<std::string> triggers;
    std::vector<std::string> tools;
    std::string source_path;
    std::string instructions;
};

struct SkillMatch {
    SkillEntry skill;
    double score = 0.0;
};

// Parse a single SKILL.md content (YAML frontmatter delimited by --- + markdown body).
bool parse_skill_markdown(const std::string& content,
                          const std::string& source_path,
                          SkillEntry& out);

class SkillCatalog {
public:
    SkillCatalog() = default;

    // Discover SKILL.md files recursively (max depth 3) under each given directory.
    size_t load_from_directories(const std::vector<std::string>& dirs);
    void clear();

    const std::vector<SkillEntry>& entries() const { return entries_; }
    size_t size() const { return entries_.size(); }

    // Match user query against loaded skills using token overlap + trigger boosts.
    std::vector<SkillMatch> match(const std::string& query,
                                  size_t top_k = 3,
                                  double min_score = 0.15) const;

    JsonValue to_json() const;
    std::string format_system_injection(const std::vector<SkillMatch>& matches) const;

private:
    std::vector<SkillEntry> entries_;
};

std::vector<std::string> default_skill_search_dirs(const std::string& explicit_dir,
                                                   const std::string& workdir);

} // namespace phollama
