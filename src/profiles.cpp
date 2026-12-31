#include "phollama/profiles.hpp"

#include "phollama/catalog.hpp"
#include "phollama/planner.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace phollama {

namespace {

bool parse_bool_val(const std::string& v, bool& out) {
    std::string low = v;
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (low == "1" || low == "true" || low == "on" || low == "yes") {
        out = true;
        return true;
    }
    if (low == "0" || low == "false" || low == "off" || low == "no") {
        out = false;
        return true;
    }
    return false;
}

std::string resolve_profile_path(const std::string& name_or_path) {
    std::error_code ec;
    if (std::filesystem::exists(name_or_path, ec)) return name_or_path;
    if (name_or_path.find('/') != std::string::npos || name_or_path.find('\\') != std::string::npos) {
        return name_or_path;
    }
    std::string fname = name_or_path;
    if (fname.size() < 5 || fname.substr(fname.size() - 5) != ".json") {
        fname += ".json";
    }
    return (std::filesystem::path(default_profiles_dir()) / fname).string();
}

} // namespace

std::string default_profiles_dir() {
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && *home != '\0') {
        return (std::filesystem::path(home) / ".phollama" / "profiles").string();
    }
    return ".phollama/profiles";
}

bool is_valid_profile_name(const std::string& name) {
    if (name.empty() || name.size() > 80) return false;
    for (unsigned char c : name) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    return name.find("..") == std::string::npos;
}

bool apply_profile_key_value(const std::string& key_raw,
                             const std::string& value,
                             EngineLoadOptions& opts,
                             ModelProfile* profile_opt,
                             std::string& err_out) {
    std::string key = key_raw;
    for (char& c : key) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (c == '-') c = '_';
    }
    try {
        bool b = false;
        if (key == "model") {
            if (profile_opt) profile_opt->model = value;
        } else if (key == "tier") {
            opts.tier = value;
            if (profile_opt) profile_opt->tier = value;
            std::string perr;
            if (!apply_tier_preset(value, opts, false, false, false, false, false, perr)) {
                err_out = perr;
                return false;
            }
        } else if (key == "provider") {
            opts.provider = value;
            if (profile_opt) profile_opt->provider = value;
        } else if (key == "ctx_size" || key == "context_size") {
            opts.context_size = static_cast<uint32_t>(std::stoul(value));
        } else if (key == "gpu_layers" || key == "n_gpu_layers") {
            opts.n_gpu_layers = std::stoi(value);
        } else if (key == "threads" || key == "n_threads") {
            opts.n_threads = static_cast<uint32_t>(std::stoul(value));
        } else if (key == "batch_size" || key == "n_batch") {
            opts.n_batch = static_cast<uint32_t>(std::stoul(value));
        } else if (key == "parallel" || key == "n_parallel") {
            opts.n_parallel = std::max<uint32_t>(1u, static_cast<uint32_t>(std::stoul(value)));
        } else if (key == "cache_type_k") {
            opts.cache_type_k = value;
        } else if (key == "cache_type_v") {
            opts.cache_type_v = value;
        } else if (key == "moe_quant") {
            opts.moe_quant = value;
        } else if (key == "dense_quant") {
            opts.dense_quant = value;
        } else if (key == "imatrix" || key == "imatrix_path") {
            opts.imatrix_path = value;
        } else if (key == "imatrix_auto_fetch") {
            if (!parse_bool_val(value, b)) { err_out = "Invalid bool for " + key; return false; }
            opts.imatrix_auto_fetch = b;
        } else if (key == "moe_bpw" || key == "moe_target_bpw") {
            opts.moe_target_bpw = std::stof(value);
        } else if (key == "sensitivity_profile") {
            opts.sensitivity_profile = value;
        } else if (key == "moe_cache_mib") {
            opts.moe_cache_mib = static_cast<size_t>(std::stoull(value));
        } else if (key == "moe_cache_aware") {
            if (!parse_bool_val(value, b)) { err_out = "Invalid bool for " + key; return false; }
            opts.moe_cache_aware = b;
        } else if (key == "moe_cache_bias") {
            opts.moe_cache_bias = std::clamp(std::stof(value), 0.0f, 5.0f);
        } else if (key == "moe_adapt_mid") {
            if (!parse_bool_val(value, b)) { err_out = "Invalid bool for " + key; return false; }
            opts.moe_adapt_mid = b;
        } else if (key == "moe_arena_pin_gib") {
            opts.moe_arena_pin_gib = std::stof(value);
        } else if (key == "cpu_moe") {
            if (!parse_bool_val(value, b)) { err_out = "Invalid bool for " + key; return false; }
            opts.cpu_moe = b;
        } else if (key == "vision" || key == "vision_mode") {
            opts.vision_mode = value;
        } else if (key == "mmproj" || key == "mmproj_path") {
            opts.mmproj_path = value;
        } else if (key == "split_mode") {
            opts.split_mode = value;
        } else if (key == "layer_split" || key == "layer_split_spec") {
            opts.layer_split_spec = value;
        } else if (key == "main_gpu") {
            opts.main_gpu = std::stoi(value);
        } else if (key == "kv_spill_dir") {
            opts.kv_spill_dir = value;
        } else if (key == "kv_spill_max_mib") {
            opts.kv_spill_max_mib = static_cast<size_t>(std::stoull(value));
        } else if (key == "spec_draft_max") {
            opts.spec_draft_max = static_cast<uint32_t>(std::stoul(value));
            opts.spec_draft_max_explicit = true;
        } else if (key == "prefill_skip_tail_layers") {
            opts.prefill_skip_tail_layers = static_cast<uint32_t>(std::stoul(value));
        } else {
            if (profile_opt) profile_opt->overrides.emplace_back(key_raw, value);
        }
        return true;
    } catch (const std::exception& e) {
        err_out = "Invalid value '" + value + "' for '" + key_raw + "': " + e.what();
        return false;
    }
}

bool parse_and_apply_set_kv(const std::string& kv_str,
                            EngineLoadOptions& opts,
                            ModelProfile* profile_opt,
                            std::string& err_out) {
    size_t eq = kv_str.find('=');
    if (eq == std::string::npos || eq == 0) {
        err_out = "Expected KEY=VALUE format, got: " + kv_str;
        return false;
    }
    return apply_profile_key_value(kv_str.substr(0, eq), kv_str.substr(eq + 1), opts, profile_opt, err_out);
}

bool load_model_profile(const std::string& name_or_path, ModelProfile& out, std::string& err_out) {
    std::string path = resolve_profile_path(name_or_path);
    std::ifstream ifs(path);
    if (!ifs) {
        err_out = "Profile not found: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        JsonValue j = JsonValue::parse(oss.str());
        if (!j.is_object()) {
            err_out = "Profile JSON must be an object: " + path;
            return false;
        }
        out = ModelProfile{};
        out.name = j.at_or_null("name").as_string();
        if (out.name.empty()) out.name = std::filesystem::path(path).stem().string();
        out.model = j.at_or_null("model").as_string();
        out.tier = j.at_or_null("tier").as_string();
        out.provider = j.at_or_null("provider").as_string();
        if (!out.tier.empty()) {
            out.engine_opts.tier = out.tier;
            std::string terr;
            apply_tier_preset(out.tier, out.engine_opts, false, false, false, false, false, terr);
        }
        if (!out.provider.empty()) out.engine_opts.provider = out.provider;
        const JsonValue& eo = j.at_or_null("engine");
        if (eo.is_object()) {
            for (const auto& [k, v] : eo.as_object()) {
                std::string vs = v.is_string() ? v.as_string()
                               : (v.is_bool() ? (v.as_bool() ? "true" : "false") : v.dump());
                std::string kerr;
                apply_profile_key_value(k, vs, out.engine_opts, &out, kerr);
            }
        }
        const JsonValue& ov = j.at_or_null("overrides");
        if (ov.is_object()) {
            for (const auto& [k, v] : ov.as_object()) {
                out.overrides.emplace_back(k, v.is_string() ? v.as_string() : v.dump());
            }
        }
        return true;
    } catch (const std::exception& e) {
        err_out = std::string("Failed to parse profile JSON: ") + e.what();
        return false;
    }
}

bool save_model_profile(const ModelProfile& profile, std::string& saved_path_out, std::string& err_out) {
    if (!is_valid_profile_name(profile.name)) {
        err_out = "Invalid profile name: " + profile.name;
        return false;
    }
    const std::string dir = default_profiles_dir();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        err_out = "Failed to create profiles directory: " + dir;
        return false;
    }
    JsonObject eo;
    const auto& o = profile.engine_opts;
    if (o.context_size > 0) eo["ctx_size"] = static_cast<int64_t>(o.context_size);
    eo["gpu_layers"] = static_cast<int64_t>(o.n_gpu_layers);
    eo["parallel"] = static_cast<int64_t>(o.n_parallel);
    eo["cache_type_k"] = o.cache_type_k;
    eo["cache_type_v"] = o.cache_type_v;
    eo["moe_quant"] = o.moe_quant;
    eo["dense_quant"] = o.dense_quant;
    eo["cpu_moe"] = o.cpu_moe;
    eo["moe_cache_mib"] = static_cast<int64_t>(o.moe_cache_mib);
    eo["moe_cache_aware"] = o.moe_cache_aware;
    eo["moe_cache_bias"] = static_cast<double>(std::clamp(o.moe_cache_bias, 0.0f, 5.0f));
    eo["moe_adapt_mid"] = o.moe_adapt_mid;
    eo["vision_mode"] = o.vision_mode;
    if (!o.mmproj_path.empty()) eo["mmproj_path"] = o.mmproj_path;
    eo["split_mode"] = o.split_mode;
    if (!o.layer_split_spec.empty()) eo["layer_split"] = o.layer_split_spec;
    if (!o.kv_spill_dir.empty()) eo["kv_spill_dir"] = o.kv_spill_dir;

    JsonObject ov;
    for (const auto& [k, v] : profile.overrides) ov[k] = v;

    JsonObject root;
    root["name"] = profile.name;
    root["model"] = profile.model;
    root["tier"] = profile.tier;
    root["provider"] = profile.provider.empty() ? "auto" : profile.provider;
    root["engine"] = std::move(eo);
    root["overrides"] = std::move(ov);

    const std::string out_path = (std::filesystem::path(dir) / (profile.name + ".json")).string();
    std::ofstream ofs(out_path, std::ios::trunc);
    if (!ofs) {
        err_out = "Failed to open profile file for writing: " + out_path;
        return false;
    }
    ofs << JsonValue(std::move(root)).dump() << "\n";
    saved_path_out = out_path;
    return static_cast<bool>(ofs);
}

std::vector<std::string> list_model_profiles() {
    std::vector<std::string> out;
    const std::string dir = default_profiles_dir();
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return out;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!ec && e.is_regular_file() && e.path().extension() == ".json") {
            out.push_back(e.path().stem().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

int run_setup_wizard_cli(int argc, char** argv) {
    std::string family;
    std::string tier = "compact";
    std::string vision = "auto";
    std::string save_name;
    uint32_t ctx_size = 8192;
    bool yes = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--family" && i + 1 < argc) family = argv[++i];
        else if (a == "--tier" && i + 1 < argc) tier = argv[++i];
        else if (a == "--vision" && i + 1 < argc) vision = argv[++i];
        else if (a == "--ctx-size" && i + 1 < argc) ctx_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--save-profile" && i + 1 < argc) save_name = argv[++i];
        else if (a == "--yes" || a == "-y") yes = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: Phollama setup [--family <alias>] [--tier compact|balanced|ultra] "
                         "[--ctx-size <n>] [--vision auto|on|off|gpu|cpu] [--save-profile <name>] [--yes]\n";
            return 0;
        }
    }

    auto hw = detect_hardware();
    auto recs = recommend_models(hw);

    if (family.empty()) {
        for (const auto& r : recs) {
            if (r.fit == FitLevel::Optimal) { family = r.entry.alias; break; }
        }
        if (family.empty() && !recs.empty()) family = recs.front().entry.alias;
    }

    bool interactive = !yes;
#if !defined(_WIN32)
    interactive = interactive && (::isatty(STDIN_FILENO) != 0);
#else
    interactive = false;
#endif

    if (interactive) {
        std::cout << "=== Phollama Setup Wizard ===\n"
                  << "Detected: " << hw.cpu_brand << " (" << (hw.total_ram_bytes / (1024ULL * 1024 * 1024)) << " GiB RAM)\n";
        std::cout << "Model alias [" << family << "]: " << std::flush;
        std::string line;
        if (std::getline(std::cin, line) && !line.empty()) family = line;
        std::cout << "Tier (compact/balanced/ultra) [" << tier << "]: " << std::flush;
        if (std::getline(std::cin, line) && !line.empty()) tier = line;
        std::cout << "Context size [" << ctx_size << "]: " << std::flush;
        if (std::getline(std::cin, line) && !line.empty()) ctx_size = static_cast<uint32_t>(std::stoul(line));
        std::cout << "Vision mode (auto/on/off/gpu/cpu) [" << vision << "]: " << std::flush;
        if (std::getline(std::cin, line) && !line.empty()) vision = line;
        if (save_name.empty()) {
            std::cout << "Save profile name [default]: " << std::flush;
            if (std::getline(std::cin, line) && !line.empty()) save_name = line;
            else save_name = "default";
        }
    }

    ModelProfile prof;
    prof.name = save_name.empty() ? "default" : save_name;
    prof.model = family;
    prof.tier = tier;
    prof.engine_opts.context_size = ctx_size;
    prof.engine_opts.vision_mode = vision;
    prof.engine_opts.tier = tier;

    std::string err;
    if (!apply_tier_preset(tier, prof.engine_opts, false, false, false, false, false, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    auto plan = compute_launch_plan(prof.model, prof.engine_opts, hw);
    std::cout << format_launch_plan_text(plan);

    std::string saved_path;
    if (!save_model_profile(prof, saved_path, err)) {
        std::cerr << "Error saving profile: " << err << "\n";
        return 1;
    }
    std::cout << "Saved profile '" << prof.name << "' -> " << saved_path << "\n"
              << "Launch with: Phollama serve --profile " << prof.name << "\n";
    return 0;
}

} // namespace phollama
