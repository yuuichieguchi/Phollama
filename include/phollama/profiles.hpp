#pragma once

#include "phollama/engine.hpp"
#include "phollama/json.hpp"

#include <string>
#include <utility>
#include <vector>

namespace phollama {

struct ModelProfile {
    std::string name;
    std::string model;
    std::string tier;
    std::string provider;
    EngineLoadOptions engine_opts;
    std::vector<std::pair<std::string, std::string>> overrides; // arbitrary KEY=VALUE entries
};

std::string default_profiles_dir();
bool is_valid_profile_name(const std::string& name);

bool load_model_profile(const std::string& name_or_path, ModelProfile& out, std::string& err_out);
bool save_model_profile(const ModelProfile& profile, std::string& saved_path_out, std::string& err_out);
std::vector<std::string> list_model_profiles();

// Apply a single `KEY=VALUE` override onto EngineLoadOptions (and optional profile metadata).
bool apply_profile_key_value(const std::string& key,
                             const std::string& value,
                             EngineLoadOptions& opts,
                             ModelProfile* profile_opt,
                             std::string& err_out);

// Parse "KEY=VALUE" string and apply.
bool parse_and_apply_set_kv(const std::string& kv_str,
                            EngineLoadOptions& opts,
                            ModelProfile* profile_opt,
                            std::string& err_out);

// Interactive / non-interactive setup wizard (`Phollama setup ...`).
int run_setup_wizard_cli(int argc, char** argv);

} // namespace phollama
