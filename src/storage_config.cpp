#include "phollama/storage_config.hpp"

#include "phollama/disk_cache_guard.hpp"
#include "posix_compat.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace phollama {
namespace {

namespace fs = std::filesystem;

std::string env_str(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v != '\0') ? std::string(v) : std::string();
}

std::string home_dir_path() {
#if defined(_WIN32)
    std::string h = env_str("USERPROFILE");
    if (h.empty()) h = env_str("HOME");
#else
    std::string h = env_str("HOME");
#endif
    return h;
}

std::string normalize_abs(const fs::path& p) {
    std::error_code ec;
    fs::path w = fs::weakly_canonical(p, ec);
    if (!ec && !w.empty()) return w.lexically_normal().string();
    fs::path a = fs::absolute(p, ec);
    if (!ec && !a.empty()) return a.lexically_normal().string();
    return p.lexically_normal().string();
}

bool is_same_or_descendant(const fs::path& child_norm, const fs::path& parent_norm) {
    auto ci = child_norm.begin();
    auto pi = parent_norm.begin();
    for (; pi != parent_norm.end(); ++pi, ++ci) {
        if (ci == child_norm.end() || *ci != *pi) return false;
    }
    return true;
}

bool dir_is_writable(const fs::path& dir) {
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return false;
#if defined(_WIN32)
    return true;
#else
    return ::access(dir.c_str(), W_OK | X_OK) == 0;
#endif
}

bool query_fs_space(const fs::path& path, uint64_t& total_out, uint64_t& free_out) {
    total_out = 0;
    free_out = 0;
    std::error_code ec;
    fs::path probe = path;
    while (!probe.empty() && !fs::exists(probe, ec)) {
        fs::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    if (probe.empty()) return false;
#if defined(_WIN32)
    ULARGE_INTEGER avail{}, total{}, free_b{};
    if (GetDiskFreeSpaceExW(probe.c_str(), &avail, &total, &free_b)) {
        total_out = static_cast<uint64_t>(total.QuadPart);
        free_out = static_cast<uint64_t>(avail.QuadPart);
        return true;
    }
    return false;
#else
    struct statvfs st{};
    if (::statvfs(probe.c_str(), &st) != 0) return false;
    const uint64_t bsize = static_cast<uint64_t>(st.f_frsize ? st.f_frsize : st.f_bsize);
    total_out = static_cast<uint64_t>(st.f_blocks) * bsize;
    free_out = static_cast<uint64_t>(st.f_bavail) * bsize;
    return true;
#endif
}

bool same_device(const fs::path& a, const fs::path& b) {
#if defined(_WIN32)
    std::error_code ec;
    return fs::absolute(a, ec).root_name() == fs::absolute(b, ec).root_name();
#else
    struct stat sa{};
    struct stat sb{};
    if (::stat(a.c_str(), &sa) != 0 || ::stat(b.c_str(), &sb) != 0) return false;
    return sa.st_dev == sb.st_dev;
#endif
}

bool is_model_file_ext(const fs::path& p) {
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return ext == ".gguf" || ext == ".phuf";
}

bool is_hf_safetensors_dir(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_directory(p, ec)) return false;
    if (!fs::exists(p / "config.json", ec)) return false;
    for (const auto& de : fs::directory_iterator(p, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec)) continue;
        std::string fn = de.path().filename().string();
        if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
            return true;
        }
    }
    return false;
}

bool copy_file_stream(const fs::path& src,
                      const fs::path& dst,
                      uint64_t& completed_bytes,
                      uint64_t total_bytes,
                      const std::string& model_name,
                      size_t model_index,
                      size_t model_count,
                      const std::function<bool(const MoveModelsProgress&)>& on_progress,
                      std::string& err_out) {
    std::ifstream ifs(src, std::ios::binary);
    if (!ifs) {
        err_out = "Failed to open source file: " + src.string();
        return false;
    }
    std::ofstream ofs(dst, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err_out = "Failed to open destination file: " + dst.string();
        return false;
    }
    std::array<char, 4 * 1024 * 1024> buf{};
    uint64_t since_report = 0;
    while (ifs) {
        ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        ofs.write(buf.data(), got);
        if (!ofs) {
            err_out = "Write failed for destination file: " + dst.string();
            return false;
        }
        completed_bytes += static_cast<uint64_t>(got);
        since_report += static_cast<uint64_t>(got);
        if (on_progress && since_report >= (16ULL << 20)) {
            since_report = 0;
            MoveModelsProgress p;
            p.status = "moving";
            p.model_name = model_name;
            p.model_index = model_index;
            p.model_count = model_count;
            p.completed_bytes = completed_bytes;
            p.total_bytes = total_bytes;
            if (!on_progress(p)) {
                err_out = "Move canceled by caller";
                return false;
            }
        }
    }
    ofs.flush();
    if (!ofs) {
        err_out = "Flush failed for destination file: " + dst.string();
        return false;
    }
    return true;
}

bool copy_tree_stream(const fs::path& src,
                      const fs::path& dst,
                      uint64_t& completed_bytes,
                      uint64_t total_bytes,
                      const std::string& model_name,
                      size_t model_index,
                      size_t model_count,
                      const std::function<bool(const MoveModelsProgress&)>& on_progress,
                      std::string& err_out) {
    std::error_code ec;
    if (fs::is_regular_file(src, ec)) {
        return copy_file_stream(src, dst, completed_bytes, total_bytes, model_name,
                                model_index, model_count, on_progress, err_out);
    }
    if (!fs::is_directory(src, ec)) {
        err_out = "Source path is neither a regular file nor directory: " + src.string();
        return false;
    }
    fs::create_directories(dst, ec);
    if (ec) {
        err_out = "Failed to create destination directory '" + dst.string() + "': " + ec.message();
        return false;
    }
    for (fs::recursive_directory_iterator it(src, fs::directory_options::skip_permission_denied, ec), end;
         it != end; it.increment(ec)) {
        if (ec) {
            err_out = "Error traversing source directory: " + ec.message();
            return false;
        }
        const fs::path rel = fs::relative(it->path(), src, ec);
        if (ec) {
            err_out = "Failed to compute relative path: " + ec.message();
            return false;
        }
        const fs::path out_p = dst / rel;
        if (it->is_directory(ec)) {
            fs::create_directories(out_p, ec);
            if (ec) {
                err_out = "Failed to create subdirectory '" + out_p.string() + "': " + ec.message();
                return false;
            }
        } else if (it->is_regular_file(ec)) {
            fs::create_directories(out_p.parent_path(), ec);
            if (!copy_file_stream(it->path(), out_p, completed_bytes, total_bytes, model_name,
                                  model_index, model_count, on_progress, err_out)) {
                return false;
            }
        }
    }
    return true;
}

std::string unique_temp_sibling(const fs::path& dst_path) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    return dst_path.string() + ".phollama_move_tmp_" +
           std::to_string(static_cast<unsigned long>(phollama_getpid())) + "_" +
           std::to_string(static_cast<long long>(now));
}

bool match_target_name(const fs::path& entry, const std::string& target) {
    if (target.empty()) return false;
    if (entry.filename().string() == target) return true;
    if (entry.stem().string() == target) return true;
    if (normalize_abs(entry) == normalize_abs(fs::path(target))) return true;
    return false;
}

bool should_skip_macos_volume(const std::string& name) {
    return name == "Preboot" || name == "Recovery" || name == "VM" ||
           name == "Update" || name == "xarts" || name == "iSCPreboot" ||
           name == "Hardware" || name == "Time Machine Backups" ||
           name.rfind(".", 0) == 0;
}

fs::path suggested_dir_for_volume(const fs::path& mount_path) {
    std::error_code ec;
    const fs::path ph_dir = mount_path / "Phollama" / "models";
    if (fs::is_directory(ph_dir, ec)) return ph_dir;
    const fs::path plain_dir = mount_path / "models";
    if (fs::is_directory(plain_dir, ec)) return plain_dir;
    return ph_dir;
}

void maybe_add_volume(std::vector<StorageVolumeInfo>& out,
                      std::set<uint64_t>& seen_devs,
                      const std::string& name,
                      const fs::path& mount_path,
                      const fs::path& suggested_models_dir,
                      bool is_external) {
    std::error_code ec;
    if (!fs::exists(mount_path, ec) || !fs::is_directory(mount_path, ec)) return;
    if (!dir_is_writable(mount_path) && !dir_is_writable(suggested_models_dir)) return;

#if !defined(_WIN32)
    struct stat st{};
    if (::stat(mount_path.c_str(), &st) == 0) {
        const uint64_t dev_id = static_cast<uint64_t>(st.st_dev);
        if (seen_devs.count(dev_id)) return;
        seen_devs.insert(dev_id);
    }
#endif

    uint64_t total_b = 0;
    uint64_t free_b = 0;
    if (!query_fs_space(mount_path, total_b, free_b)) return;
    if (total_b == 0) return;

    StorageVolumeInfo info;
    info.name = name;
    info.mount_path = normalize_abs(mount_path);
    info.suggested_models_dir = suggested_models_dir.lexically_normal().string();
    info.total_bytes = total_b;
    info.free_bytes = free_b;
    info.is_external = is_external;
    info.writable = true;
    out.push_back(std::move(info));
}

} // namespace

std::string default_app_config_path() {
    if (const std::string env_cfg = env_str("PHOLLAMA_CONFIG_PATH"); !env_cfg.empty()) {
        return env_cfg;
    }
#if defined(_WIN32)
    std::string base = env_str("APPDATA");
    if (base.empty()) base = home_dir_path();
    if (!base.empty()) return (fs::path(base) / "Phollama" / "config.json").string();
    return "Phollama/config.json";
#else
    std::string xdg = env_str("XDG_CONFIG_HOME");
    if (!xdg.empty()) return (fs::path(xdg) / "phollama" / "config.json").string();
    std::string home = home_dir_path();
    if (!home.empty()) return (fs::path(home) / ".config" / "phollama" / "config.json").string();
    return ".config/phollama/config.json";
#endif
}

AppStorageConfig load_app_storage_config(bool* found_file) {
    AppStorageConfig cfg;
    cfg.cache_dir = default_user_cache_root();
    if (found_file) *found_file = false;

    const std::string path = default_app_config_path();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return cfg;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        JsonValue j = JsonValue::parse(oss.str());
        if (!j.is_object()) return cfg;
        if (found_file) *found_file = true;
        if (j.contains("models_dir")) cfg.models_dir = j.at_or_null("models_dir").as_string();
        if (j.contains("cache_dir")) {
            std::string cd = j.at_or_null("cache_dir").as_string();
            if (!cd.empty()) cfg.cache_dir = cd;
        }
        if (j.contains("setup_completed")) cfg.setup_completed = j.at_or_null("setup_completed").as_bool(false);
        if (j.contains("default_model")) cfg.default_model = j.at_or_null("default_model").as_string();
        if (j.contains("context_size")) {
            const int64_t cs = j.at_or_null("context_size").as_int(0);
            if (cs == 0 || (cs >= 2048 && cs <= 1048576)) {
                cfg.context_size = static_cast<uint32_t>(cs);
            } else {
                cfg.context_size = 0;
            }
        }
        auto lower_copy = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        };
        if (j.contains("kv_virtual_mode")) {
            const std::string m = lower_copy(j.at_or_null("kv_virtual_mode").as_string());
            if (m == "auto" || m == "on" || m == "off") cfg.kv_virtual_mode = m;
            else cfg.kv_virtual_mode = "auto";
        }
        if (j.contains("kv_virtual_quant")) {
            const std::string q = lower_copy(j.at_or_null("kv_virtual_quant").as_string());
            if (q == "hq4_0" || q == "q8_0" || q == "asym") cfg.kv_virtual_quant = q;
            else cfg.kv_virtual_quant = "hq4_0";
        }
        if (j.contains("kv_virtual_hot_tokens")) {
            const int64_t ht = j.at_or_null("kv_virtual_hot_tokens").as_int(512);
            cfg.kv_virtual_hot_tokens = static_cast<uint32_t>(std::clamp<int64_t>(ht, 64, 16384));
        }
        if (j.contains("kv_virtual_max_mib")) {
            const int64_t mm = j.at_or_null("kv_virtual_max_mib").as_int(16384);
            cfg.kv_virtual_max_mib = static_cast<size_t>(std::clamp<int64_t>(mm, 256, 1048576));
        }
        if (j.contains("kv_virtual_dir")) {
            cfg.kv_virtual_dir = j.at_or_null("kv_virtual_dir").as_string();
        }
        if (j.contains("n_parallel")) {
            const int64_t np = j.at_or_null("n_parallel").as_int(0);
            if (np == 0 || (np >= 1 && np <= 16)) {
                cfg.n_parallel = static_cast<uint32_t>(np);
            } else {
                cfg.n_parallel = 0;
            }
        }
        if (j.contains("moe_cache_routing")) {
            const std::string mr = lower_copy(j.at_or_null("moe_cache_routing").as_string());
            if (mr == "off") cfg.moe_cache_bias = 0.0f;
            else if (mr == "on") cfg.moe_cache_bias = 0.30f;
        }
        if (j.contains("moe_cache_bias")) {
            const double mb = j.at_or_null("moe_cache_bias").as_double(0.30);
            cfg.moe_cache_bias = static_cast<float>(std::clamp(mb, 0.0, 5.0));
        }
    } catch (...) {
        return cfg;
    }
    return cfg;
}

bool save_app_storage_config(const AppStorageConfig& cfg, std::string* err_out) {
    const fs::path path(default_app_config_path());
    std::error_code ec;
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path(), ec);
        if (ec) {
            if (err_out) *err_out = "Failed to create config directory: " + ec.message();
            return false;
        }
    }
    JsonObject obj;
    obj["models_dir"] = cfg.models_dir;
    obj["cache_dir"] = cfg.cache_dir.empty() ? default_user_cache_root() : cfg.cache_dir;
    obj["setup_completed"] = cfg.setup_completed;
    obj["default_model"] = cfg.default_model;
    obj["context_size"] = static_cast<int64_t>(cfg.context_size);
    obj["kv_virtual_mode"] = cfg.kv_virtual_mode.empty() ? "auto" : cfg.kv_virtual_mode;
    obj["kv_virtual_quant"] = cfg.kv_virtual_quant.empty() ? "hq4_0" : cfg.kv_virtual_quant;
    obj["kv_virtual_hot_tokens"] = static_cast<int64_t>(std::clamp<uint32_t>(cfg.kv_virtual_hot_tokens, 64u, 16384u));
    obj["kv_virtual_max_mib"] = static_cast<int64_t>(std::clamp<size_t>(cfg.kv_virtual_max_mib, 256u, 1048576u));
    obj["kv_virtual_dir"] = cfg.kv_virtual_dir;
    obj["n_parallel"] = static_cast<int64_t>(cfg.n_parallel <= 16u ? cfg.n_parallel : 0u);
    obj["moe_cache_bias"] = static_cast<double>(std::clamp(cfg.moe_cache_bias, 0.0f, 5.0f));
    const std::string payload = JsonValue(std::move(obj)).dump(2) + "\n";

    const fs::path tmp_path(unique_temp_sibling(path));
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err_out) *err_out = "Failed to write temp config: " + tmp_path.string();
            return false;
        }
        ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        ofs.flush();
        if (!ofs) {
            fs::remove(tmp_path, ec);
            if (err_out) *err_out = "Failed to flush temp config: " + tmp_path.string();
            return false;
        }
    }
    fs::rename(tmp_path, path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        if (err_out) *err_out = "Failed to finalize config file: " + ec.message();
        return false;
    }
    return true;
}

std::vector<StorageVolumeInfo> list_storage_volumes(const std::string& extra_dir) {
    std::vector<StorageVolumeInfo> vols;
    std::set<uint64_t> seen_devs;

    const std::string home = home_dir_path();
    const fs::path default_dir = home.empty() ? fs::path(".phollama/models")
                                              : (fs::path(home) / ".phollama" / "models");

#if defined(_WIN32)
    wchar_t drives[512] = {};
    const DWORD n = GetLogicalDriveStringsW(511, drives);
    for (DWORD i = 0; i < n; ) {
        std::wstring root(drives + i);
        i += static_cast<DWORD>(root.size() + 1);
        if (root.empty()) continue;
        const UINT dtype = GetDriveTypeW(root.c_str());
        if (dtype != DRIVE_FIXED && dtype != DRIVE_REMOVABLE) continue;
        fs::path mp(root);
        const bool is_sys = !home.empty() &&
                            mp.root_name().string() == fs::path(home).root_name().string();
        fs::path suggested = is_sys ? default_dir : suggested_dir_for_volume(mp);
        std::string label = mp.string();
        if (is_sys) label += " (Internal)";
        maybe_add_volume(vols, seen_devs, label, mp, suggested, !is_sys);
    }
#elif defined(__APPLE__)
    if (!home.empty()) {
        maybe_add_volume(vols, seen_devs, "Home (Internal)", fs::path(home), default_dir, false);
    }
    std::error_code ec;
    const fs::path vroot("/Volumes");
    if (fs::is_directory(vroot, ec)) {
        for (const auto& de : fs::directory_iterator(vroot, ec)) {
            if (ec) break;
            const std::string name = de.path().filename().string();
            if (should_skip_macos_volume(name)) continue;
            if (!de.is_directory(ec)) continue;
            maybe_add_volume(vols, seen_devs, name, de.path(), suggested_dir_for_volume(de.path()), true);
        }
    }
#else
    if (!home.empty()) {
        maybe_add_volume(vols, seen_devs, "Home (Internal)", fs::path(home), default_dir, false);
    }
    std::error_code ec;
    for (const char* base : {"/mnt", "/media", "/run/media"}) {
        fs::path bp(base);
        if (!fs::is_directory(bp, ec)) continue;
        for (const auto& de : fs::directory_iterator(bp, ec)) {
            if (ec || !de.is_directory(ec)) continue;
            const std::string n1 = de.path().filename().string();
            if (std::string(base) == "/mnt") {
                maybe_add_volume(vols, seen_devs, n1, de.path(), suggested_dir_for_volume(de.path()), true);
            } else {
                for (const auto& sub : fs::directory_iterator(de.path(), ec)) {
                    if (ec || !sub.is_directory(ec)) continue;
                    const std::string n2 = sub.path().filename().string();
                    maybe_add_volume(vols, seen_devs, n2, sub.path(), suggested_dir_for_volume(sub.path()), true);
                }
            }
        }
    }
#endif

    if (!extra_dir.empty()) {
        fs::path ep(extra_dir);
        std::error_code ec;
        fs::path probe = ep;
        while (!probe.empty() && !fs::exists(probe, ec)) {
            fs::path par = probe.parent_path();
            if (par == probe) break;
            probe = par;
        }
        if (!probe.empty()) {
            maybe_add_volume(vols, seen_devs, ep.filename().empty() ? ep.string() : ep.filename().string(),
                             probe, ep, false);
        }
    }
    return vols;
}

JsonValue storage_volume_to_json(const StorageVolumeInfo& v) {
    JsonObject o;
    o["name"] = v.name;
    o["mount_path"] = v.mount_path;
    o["suggested_models_dir"] = v.suggested_models_dir;
    o["total_bytes"] = static_cast<int64_t>(v.total_bytes);
    o["free_bytes"] = static_cast<int64_t>(v.free_bytes);
    o["is_external"] = v.is_external;
    o["writable"] = v.writable;
    return JsonValue(std::move(o));
}

bool measure_path_tree(const std::string& path,
                       uint64_t& bytes_out,
                       uint64_t& files_out,
                       std::string* err_out) {
    bytes_out = 0;
    files_out = 0;
    std::error_code ec;
    fs::path p(path);
    if (!fs::exists(p, ec)) {
        if (err_out) *err_out = "Path does not exist: " + path;
        return false;
    }
    if (fs::is_regular_file(p, ec)) {
        bytes_out = fs::file_size(p, ec);
        if (ec) {
            if (err_out) *err_out = "Failed to stat file size: " + ec.message();
            return false;
        }
        files_out = 1;
        return true;
    }
    if (!fs::is_directory(p, ec)) {
        if (err_out) *err_out = "Unsupported filesystem entry: " + path;
        return false;
    }
    for (fs::recursive_directory_iterator it(p, fs::directory_options::skip_permission_denied, ec), end;
         it != end; it.increment(ec)) {
        if (ec) {
            if (err_out) *err_out = "Failed scanning directory: " + ec.message();
            return false;
        }
        if (it->is_regular_file(ec)) {
            const uint64_t sz = it->file_size(ec);
            if (!ec) {
                bytes_out += sz;
                ++files_out;
            }
        }
    }
    return true;
}

MoveModelsResult move_models(
    const MoveModelsOptions& opts,
    const std::function<bool(const MoveModelsProgress&)>& on_progress) {
    MoveModelsResult res;
    if (opts.dst_dir.empty()) {
        res.error = "Destination models directory is empty.";
        return res;
    }

    const fs::path src_dir_p = fs::path(opts.src_dir.empty() ? "." : opts.src_dir);
    const fs::path dst_dir_p = fs::path(opts.dst_dir);
    const std::string src_norm_str = normalize_abs(src_dir_p);
    const std::string dst_norm_str = normalize_abs(dst_dir_p);
    const fs::path src_norm(src_norm_str);
    const fs::path dst_norm(dst_norm_str);

    if (src_norm == dst_norm) {
        res.error = "Source and destination directories are identical: " + dst_norm_str;
        return res;
    }
    if (is_same_or_descendant(dst_norm, src_norm)) {
        res.error = "Destination directory cannot be inside the source directory (cycle rejected): " + dst_norm_str;
        return res;
    }

    // Collect candidate model entries.
    struct Candidate {
        fs::path src;
        std::string name;
        uint64_t bytes = 0;
        uint64_t files = 0;
    };
    std::vector<Candidate> cands;
    std::error_code ec;

    if (!opts.move_all && !opts.model_target.empty() && fs::exists(fs::path(opts.model_target), ec)) {
        fs::path tp(opts.model_target);
        if (is_same_or_descendant(dst_norm, fs::path(normalize_abs(tp)))) {
            res.error = "Destination directory cannot be inside the source model directory (cycle rejected).";
            return res;
        }
        Candidate c;
        c.src = fs::path(normalize_abs(tp));
        c.name = c.src.filename().string();
        if (!measure_path_tree(c.src.string(), c.bytes, c.files, &res.error)) return res;
        cands.push_back(std::move(c));
    } else if (fs::is_directory(src_norm, ec)) {
        for (const auto& de : fs::directory_iterator(src_norm, ec)) {
            if (ec) break;
            const fs::path ep = de.path();
            const std::string fn = ep.filename().string();
            if (fn.find(".phollama_move_tmp_") != std::string::npos) continue;
            const bool is_model = (de.is_regular_file(ec) && is_model_file_ext(ep)) ||
                                  (de.is_directory(ec) && is_hf_safetensors_dir(ep));
            if (!is_model) continue;
            if (!opts.move_all && !match_target_name(ep, opts.model_target)) continue;
            Candidate c;
            c.src = ep;
            c.name = fn;
            if (!measure_path_tree(ep.string(), c.bytes, c.files, &res.error)) return res;
            cands.push_back(std::move(c));
        }
    }

    if (cands.empty()) {
        if (opts.move_all) {
            if (opts.set_default_dir) {
                fs::create_directories(dst_norm, ec);
                if (ec) {
                    res.error = "Failed to create destination directory '" + dst_norm_str + "': " + ec.message();
                    return res;
                }
                AppStorageConfig cfg = load_app_storage_config();
                cfg.models_dir = dst_norm_str;
                if (!save_app_storage_config(cfg, &res.error)) return res;
            }
            res.ok = true;
            return res;
        }
        res.error = "Model not found to move: " + opts.model_target;
        return res;
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        return a.name < b.name;
    });

    // Pre-validate destinations and no-overwrite invariant before mutating anything.
    uint64_t total_bytes = 0;
    for (const auto& c : cands) {
        total_bytes += c.bytes;
        const fs::path dst_p = dst_norm / c.name;
        if (normalize_abs(dst_p) == normalize_abs(c.src)) {
            res.error = "Source and destination model paths are identical: " + dst_p.string();
            return res;
        }
        if (fs::exists(dst_p, ec) && !opts.overwrite) {
            res.error = "Destination already exists (use overwrite to replace): " + dst_p.string();
            return res;
        }
    }
    res.total_bytes = total_bytes;

    // Ensure destination directory exists and check target free space for cross-device copies.
    fs::create_directories(dst_norm, ec);
    if (ec) {
        res.error = "Failed to create destination directory '" + dst_norm_str + "': " + ec.message();
        return res;
    }

    uint64_t cross_bytes_needed = 0;
    for (const auto& c : cands) {
        if (!same_device(c.src, dst_norm)) {
            cross_bytes_needed += c.bytes;
        }
    }
    if (cross_bytes_needed > 0) {
        uint64_t tot_vol = 0;
        uint64_t free_vol = 0;
        if (query_fs_space(dst_norm, tot_vol, free_vol)) {
            const uint64_t required = cross_bytes_needed + opts.reserve_bytes;
            if (free_vol < required) {
                res.error = "Insufficient free disk space on destination volume (free=" +
                            std::to_string(free_vol) + " bytes, required=" +
                            std::to_string(required) + " bytes including reserve).";
                return res;
            }
        }
    }

    uint64_t completed_bytes = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        const fs::path dst_p = dst_norm / c.name;
        const bool is_cross = !same_device(c.src, dst_norm);

        if (on_progress) {
            MoveModelsProgress p;
            p.status = "moving";
            p.model_name = c.name;
            p.model_index = i;
            p.model_count = cands.size();
            p.completed_bytes = completed_bytes;
            p.total_bytes = total_bytes;
            if (!on_progress(p)) {
                res.error = "Move canceled by caller";
                return res;
            }
        }

        if (!is_cross) {
            if (fs::exists(dst_p, ec) && opts.overwrite) {
                fs::remove_all(dst_p, ec);
            }
            fs::rename(c.src, dst_p, ec);
            if (!ec) {
                completed_bytes += c.bytes;
                MovedModelEntry me;
                me.name = c.name;
                me.old_path = c.src.string();
                me.new_path = dst_p.string();
                me.bytes = c.bytes;
                me.cross_device = false;
                res.moved.push_back(std::move(me));
                continue;
            }
            // Fall through to copy+verify+delete if rename failed across mount boundaries.
            ec.clear();
        }

        const fs::path tmp_p(unique_temp_sibling(dst_p));
        std::string cerr;
        if (!copy_tree_stream(c.src, tmp_p, completed_bytes, total_bytes, c.name,
                              i, cands.size(), on_progress, cerr)) {
            fs::remove_all(tmp_p, ec);
            res.error = cerr;
            return res;
        }

        if (on_progress) {
            MoveModelsProgress p;
            p.status = "verifying";
            p.model_name = c.name;
            p.model_index = i;
            p.model_count = cands.size();
            p.completed_bytes = completed_bytes;
            p.total_bytes = total_bytes;
            on_progress(p);
        }

        uint64_t got_bytes = 0;
        uint64_t got_files = 0;
        if (!measure_path_tree(tmp_p.string(), got_bytes, got_files, &cerr) ||
            got_bytes != c.bytes || got_files != c.files) {
            fs::remove_all(tmp_p, ec);
            res.error = "Verification mismatch after copying '" + c.name + "' (expected " +
                        std::to_string(c.bytes) + " bytes / " + std::to_string(c.files) +
                        " files, got " + std::to_string(got_bytes) + " bytes / " +
                        std::to_string(got_files) + " files). Source preserved.";
            return res;
        }

        if (fs::exists(dst_p, ec) && opts.overwrite) {
            fs::remove_all(dst_p, ec);
        }
        fs::rename(tmp_p, dst_p, ec);
        if (ec) {
            fs::remove_all(tmp_p, ec);
            res.error = "Failed to finalize moved model '" + c.name + "': " + ec.message() + ". Source preserved.";
            return res;
        }

        if (on_progress) {
            MoveModelsProgress p;
            p.status = "cleaning";
            p.model_name = c.name;
            p.model_index = i;
            p.model_count = cands.size();
            p.completed_bytes = completed_bytes;
            p.total_bytes = total_bytes;
            on_progress(p);
        }

        fs::remove_all(c.src, ec);
        if (ec) {
            res.error = "Model copied and verified at '" + dst_p.string() +
                        "', but failed removing source '" + c.src.string() + "': " + ec.message();
            return res;
        }

        MovedModelEntry me;
        me.name = c.name;
        me.old_path = c.src.string();
        me.new_path = dst_p.string();
        me.bytes = c.bytes;
        me.cross_device = true;
        res.moved.push_back(std::move(me));
    }

    if (opts.set_default_dir) {
        AppStorageConfig cfg = load_app_storage_config();
        cfg.models_dir = dst_norm_str;
        if (!save_app_storage_config(cfg, &res.error)) return res;
    }

    if (on_progress) {
        MoveModelsProgress p;
        p.status = "done";
        p.model_index = cands.size();
        p.model_count = cands.size();
        p.completed_bytes = total_bytes;
        p.total_bytes = total_bytes;
        on_progress(p);
    }

    res.ok = true;
    return res;
}

} // namespace phollama
