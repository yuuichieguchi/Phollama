#include "phollama/pull.hpp"
#include "phollama/catalog.hpp"
#include "phollama/json.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <filesystem>

#if defined(PHOLLAMA_HAS_CURL)
#include <curl/curl.h>
#endif

namespace phollama {

namespace {

std::string to_lower_str(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    std::string tail = to_lower_str(s.substr(s.size() - suffix.size()));
    return tail == to_lower_str(suffix);
}

bool is_model_filename(std::string_view name) {
    return ends_with_ci(name, ".gguf") || ends_with_ci(name, ".phuf") || ends_with_ci(name, ".photon");
}

std::string extract_filename_from_url(const std::string& url) {
    std::string clean = url;
    size_t q = clean.find_first_of("?#");
    if (q != std::string::npos) clean.resize(q);
    while (!clean.empty() && clean.back() == '/') clean.pop_back();
    size_t slash = clean.find_last_of('/');
    std::string name = (slash == std::string::npos) ? clean : clean.substr(slash + 1);
    if (name.empty()) name = "model.gguf";
    return name;
}

uint64_t regular_file_size(const std::string& path) {
    std::error_code ec;
    auto size = std::filesystem::file_size(path, ec);
    return ec ? 0 : size;
}

} // namespace

ParsedPullSpec parse_pull_spec(const std::string& spec) {
    if (spec.empty()) {
        throw std::runtime_error("Empty model pull specification");
    }
    ParsedPullSpec out;
    if (spec.rfind("https://", 0) == 0 || spec.rfind("http://", 0) == 0 || spec.rfind("file://", 0) == 0) {
        out.is_direct_url = true;
        out.direct_url = spec;
        return out;
    }

    std::string s = spec;
    if (s.rfind("hf://", 0) == 0) s = s.substr(5);
    else if (s.rfind("hf:", 0) == 0) s = s.substr(3);
    else if (s.rfind("hf.co/", 0) == 0) s = s.substr(6);
    else if (s.rfind("huggingface.co/", 0) == 0) s = s.substr(15);

    // Optional quant suffix `:Q4_K_M`
    size_t colon = s.rfind(':');
    if (colon != std::string::npos) {
        out.quant_hint = s.substr(colon + 1);
        s = s.substr(0, colon);
    }

    // Optional revision `@main`
    size_t at = s.rfind('@');
    if (at != std::string::npos) {
        out.revision = s.substr(at + 1);
        if (out.revision.empty()) out.revision = "main";
        s = s.substr(0, at);
    }

    // Split into org/repo(/optional/file.gguf)
    size_t s1 = s.find('/');
    if (s1 == std::string::npos || s1 == 0 || s1 + 1 >= s.size()) {
        throw std::runtime_error("Invalid model spec '" + spec +
                                 "' (expected hf://org/repo[:quant], hf:org/repo[:quant], org/repo/file.gguf, or http(s):// / file:// URL)");
    }
    size_t s2 = s.find('/', s1 + 1);
    if (s2 == std::string::npos) {
        out.hf_repo = s;
    } else {
        out.hf_repo = s.substr(0, s2);
        out.hf_filename = s.substr(s2 + 1);
        // Strip `/resolve/<rev>/` or `/blob/<rev>/` if pasted from a browser URL
        if (out.hf_filename.rfind("resolve/", 0) == 0 || out.hf_filename.rfind("blob/", 0) == 0) {
            size_t p1 = out.hf_filename.find('/');
            size_t p2 = out.hf_filename.find('/', p1 + 1);
            if (p2 != std::string::npos) {
                out.revision = out.hf_filename.substr(p1 + 1, p2 - p1 - 1);
                out.hf_filename = out.hf_filename.substr(p2 + 1);
            }
        }
    }
    return out;
}

bool has_pull_support() {
#if defined(PHOLLAMA_HAS_CURL)
    return true;
#else
    return false;
#endif
}

#if defined(PHOLLAMA_HAS_CURL)

namespace {

std::once_flag g_curl_init_once;

void ensure_curl_init() {
    std::call_once(g_curl_init_once, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

size_t curl_write_string_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t total = size * nmemb;
    auto* buf = static_cast<std::string*>(userdata);
    buf->append(ptr, total);
    return total;
}

size_t curl_write_file_cb(void* ptr, size_t size, size_t nmemb, void* userdata) {
    FILE* fp = static_cast<FILE*>(userdata);
    return std::fwrite(ptr, size, nmemb, fp);
}

struct DownloadProgressCtx {
    CURL* curl = nullptr;
    bool is_http = false;
    uint64_t expected_total = 0;
    std::string filename;
    uint64_t resume_offset = 0;
    const std::function<bool(const PullProgress&)>* on_progress = nullptr;
};

int curl_xfer_cb(void* clientp,
                 curl_off_t dltotal,
                 curl_off_t dlnow,
                 curl_off_t /*ultotal*/,
                 curl_off_t /*ulnow*/) {
    auto* pctx = static_cast<DownloadProgressCtx*>(clientp);
    if (!pctx || !pctx->on_progress || !(*pctx->on_progress)) return 0;
    if (pctx->is_http && pctx->curl != nullptr) {
        long http_code = 0;
        curl_easy_getinfo(pctx->curl, CURLINFO_RESPONSE_CODE, &http_code);
        // Ignore pre-header (0), HTTP 3xx redirect bodies (e.g. HF 1.10 KiB 302), and >=400 error responses.
        if (http_code < 200 || http_code >= 300) {
            return 0;
        }
    }
    uint64_t done = pctx->resume_offset + static_cast<uint64_t>(std::max<curl_off_t>(0, dlnow));
    uint64_t total = (dltotal > 0)
        ? (pctx->resume_offset + static_cast<uint64_t>(dltotal))
        : pctx->expected_total;
    if (total == 0 && done == 0) {
        return 0;
    }
    PullProgress prog{"downloading", pctx->filename, done, total};
    return (*pctx->on_progress)(prog) ? 0 : 1; // Non-zero aborts libcurl transfer
}

std::string resolve_hf_token(const PullOptions& opts) {
    if (!opts.hf_token.empty()) return opts.hf_token;
    if (const char* t = std::getenv("HF_TOKEN")) {
        if (t[0] != '\0') return std::string(t);
    }
    if (const char* t = std::getenv("HUGGING_FACE_HUB_TOKEN")) {
        if (t[0] != '\0') return std::string(t);
    }
    return "";
}

std::string http_get_text(const std::string& url, const std::string& bearer_token) {
    ensure_curl_init();
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");

    std::string body;
    struct curl_slist* headers = nullptr;
    if (!bearer_token.empty()) {
        std::string auth = "Authorization: Bearer " + bearer_token;
        headers = curl_slist_append(headers, auth.c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "Phollama/0.2");
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_string_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);

    CURLcode res = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    if (headers) curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        throw std::runtime_error("Failed to query '" + url + "': " + curl_easy_strerror(res) +
                                 (code > 0 ? (" (HTTP " + std::to_string(code) + ")") : ""));
    }
    return body;
}

struct HfFileEntry {
    std::string path;
    uint64_t size_bytes = 0;
};

struct PullPlan {
    bool is_safetensors_dir = false;
    std::string primary_filename;
    std::string dest_dir; // for SafeTensors dir pull
    struct FileTarget {
        std::string url;
        std::string rel_path;
        std::string dest_path;
        uint64_t size_bytes = 0;
    };
    std::vector<FileTarget> files;
    uint64_t total_expected_bytes = 0;
};

bool try_parse_split_gguf_shard(const std::string& path,
                                std::string& prefix_out,
                                uint32_t& shard_idx_out,
                                uint32_t& shard_total_out) {
    if (!ends_with_ci(path, ".gguf") || path.size() < 20) return false;
    std::string stem = path.substr(0, path.size() - 5);
    if (stem.size() < 15 || stem.compare(stem.size() - 9, 4, "-of-") != 0) return false;
    if (stem[stem.size() - 15] != '-') return false;
    auto is_5_digits = [](const std::string& s) {
        if (s.size() != 5) return false;
        for (char c : s) if (c < '0' || c > '9') return false;
        return true;
    };
    std::string s_idx = stem.substr(stem.size() - 14, 5);
    std::string s_tot = stem.substr(stem.size() - 5, 5);
    if (!is_5_digits(s_idx) || !is_5_digits(s_tot)) return false;
    shard_idx_out = static_cast<uint32_t>(std::stoul(s_idx));
    shard_total_out = static_cast<uint32_t>(std::stoul(s_tot));
    if (shard_total_out <= 1) return false;
    prefix_out = stem.substr(0, stem.size() - 15);
    return true;
}

bool is_hf_safetensors_repo_file(const std::string& p) {
    std::string lp = to_lower_str(p);
    if (lp == "config.json" || lp == "tokenizer.json" || lp == "tokenizer_config.json" ||
        lp == "generation_config.json" || lp == "tokenizer.model" ||
        lp == "special_tokens_map.json" || lp == "model.safetensors.index.json") {
        return true;
    }
    if (ends_with_ci(p, ".safetensors") || ends_with_ci(p, ".safetensors.index.json")) {
        return p.find('/') == std::string::npos;
    }
    if (lp.rfind("encoding/", 0) == 0 || lp.rfind("tokenizer-compat/", 0) == 0) {
        return true;
    }
    return false;
}

std::string sanitize_repo_dir_name(const std::string& repo) {
    size_t slash = repo.find_last_of('/');
    std::string tail = (slash == std::string::npos) ? repo : repo.substr(slash + 1);
    for (char& c : tail) {
        if (c == ':' || c == '\\' || c == ' ') c = '-';
    }
    return tail.empty() ? "safetensors-model" : tail;
}

void ensure_sufficient_disk_space(const std::string& target_dir, uint64_t required_bytes) {
    if (required_bytes == 0) return;
    std::error_code ec;
    auto si = std::filesystem::space(target_dir, ec);
    if (!ec && si.available > 0 && si.available < required_bytes) {
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "Insufficient free disk space in '%s': need %.1f GiB, have %.1f GiB free "
                      "(set PHOLLAMA_MODELS to an external SSD)",
                      target_dir.c_str(),
                      static_cast<double>(required_bytes) / kGiB,
                      static_cast<double>(si.available) / kGiB);
        throw std::runtime_error(msg);
    }
}

PullPlan resolve_hf_pull_plan(const ParsedPullSpec& spec,
                              const std::string& base_dir,
                              const std::string& token) {
    std::string api_url = "https://huggingface.co/api/models/" + spec.hf_repo +
                          "/tree/" + spec.revision + "?recursive=true";
    std::string json_str = http_get_text(api_url, token);
    JsonValue arr = JsonValue::parse(json_str);
    if (!arr.is_array()) {
        throw std::runtime_error("Unexpected HuggingFace API response for " + spec.hf_repo);
    }

    std::vector<HfFileEntry> all_files;
    std::vector<HfFileEntry> model_candidates;
    bool has_config_json = false;
    bool has_safetensors = false;
    for (const auto& entry : arr.as_array()) {
        if (!entry.is_object()) continue;
        if (entry.at_or_null("type").as_string() != "file") continue;
        std::string p = entry.at_or_null("path").as_string();
        uint64_t sz = static_cast<uint64_t>(std::max<int64_t>(0, entry.at_or_null("size").as_int(0)));
        if (p == "config.json") has_config_json = true;
        if (ends_with_ci(p, ".safetensors") && p.find('/') == std::string::npos) has_safetensors = true;
        all_files.push_back({p, sz});
        if (is_model_filename(p)) {
            model_candidates.push_back({p, sz});
        }
    }

    const bool want_safetensors = (to_lower_str(spec.quant_hint) == "safetensors") ||
                                  (model_candidates.empty() && has_config_json && has_safetensors);
    PullPlan plan;
    if (want_safetensors) {
        if (!has_config_json || !has_safetensors) {
            throw std::runtime_error("Repo '" + spec.hf_repo + "' does not appear to be a valid SafeTensors directory");
        }
        plan.is_safetensors_dir = true;
        plan.primary_filename = sanitize_repo_dir_name(spec.hf_repo);
        plan.dest_dir = (std::filesystem::path(base_dir) / plan.primary_filename).string();
        for (const auto& fe : all_files) {
            if (!is_hf_safetensors_repo_file(fe.path)) continue;
            PullPlan::FileTarget ft;
            ft.url = "https://huggingface.co/" + spec.hf_repo + "/resolve/" + spec.revision + "/" + fe.path;
            ft.rel_path = fe.path;
            ft.dest_path = (std::filesystem::path(plan.dest_dir) / fe.path).string();
            ft.size_bytes = fe.size_bytes;
            plan.total_expected_bytes += fe.size_bytes;
            plan.files.push_back(std::move(ft));
        }
        std::sort(plan.files.begin(), plan.files.end(),
                  [](const PullPlan::FileTarget& a, const PullPlan::FileTarget& b) {
                      return a.rel_path < b.rel_path;
                  });
        return plan;
    }

    if (model_candidates.empty()) {
        throw std::runtime_error("No .gguf, .phuf, or SafeTensors model files found in repo '" + spec.hf_repo + "'");
    }

    auto is_auxiliary_gguf_path = [](std::string_view rel_path) -> bool {
        const std::string lp = to_lower_str(rel_path);
        const size_t slash = lp.find_last_of('/');
        const std::string_view base = (slash == std::string::npos) ? std::string_view(lp) : std::string_view(lp).substr(slash + 1);
        if (base.rfind("mmproj", 0) == 0 || lp.find("mmproj") != std::string::npos) return true;
        if (base.find("imatrix") != std::string::npos || lp.find("imatrix") != std::string::npos) return true;
        if (base.rfind("mtp-", 0) == 0 || lp.rfind("mtp/", 0) == 0 || lp.find("/mtp/") != std::string::npos) return true;
        if (ends_with_ci(base, "-mtp.gguf") || ends_with_ci(base, "_mtp.gguf")) return true;
        return false;
    };

    const std::string hint_lower = to_lower_str(spec.quant_hint);
    const bool hint_requests_aux =
        hint_lower.find("mmproj") != std::string::npos ||
        hint_lower.find("mtp") != std::string::npos ||
        hint_lower.find("imatrix") != std::string::npos;

    std::vector<HfFileEntry> primary_candidates;
    if (!hint_requests_aux) {
        for (const auto& c : model_candidates) {
            if (!is_auxiliary_gguf_path(c.path)) {
                primary_candidates.push_back(c);
            }
        }
    }
    if (primary_candidates.empty()) {
        primary_candidates = model_candidates;
    }

    auto normalize_quant_alias = [](const std::string& q) -> std::string {
        std::string l = to_lower_str(q);
        if (l == "iq2_xss") return "iq2_xxs";
        if (l == "iq3_xss") return "iq3_xxs";
        return l;
    };

    std::string chosen = spec.hf_filename;
    if (chosen.empty()) {
        auto find_best = [&](const std::string& substr) -> std::string {
            std::string needle = to_lower_str(substr);
            std::string fallback_split;
            for (const auto& c : primary_candidates) {
                std::string lc = to_lower_str(c.path);
                if (lc.find(needle) == std::string::npos) continue;
                std::string sp_prefix;
                uint32_t sp_idx = 0, sp_tot = 0;
                if (try_parse_split_gguf_shard(c.path, sp_prefix, sp_idx, sp_tot)) {
                    if (sp_idx == 1 && fallback_split.empty()) {
                        fallback_split = c.path;
                    }
                    continue;
                }
                return c.path;
            }
            return fallback_split;
        };
        if (!spec.quant_hint.empty()) {
            chosen = find_best(spec.quant_hint);
            if (chosen.empty()) {
                const std::string norm_hint = normalize_quant_alias(spec.quant_hint);
                if (norm_hint != hint_lower) {
                    chosen = find_best(norm_hint);
                }
            }
            if (chosen.empty()) {
                std::string avail;
                const size_t limit = std::min<size_t>(primary_candidates.size(), 12);
                for (size_t i = 0; i < limit; ++i) {
                    if (i > 0) avail += ", ";
                    avail += primary_candidates[i].path;
                }
                if (primary_candidates.size() > limit) avail += ", ...";
                throw std::runtime_error(
                    "No model file matching '" + spec.quant_hint + "' in repo '" + spec.hf_repo +
                    "'. Available: " + avail);
            }
        }
        if (chosen.empty()) {
            for (const char* pref : {"q4_k_m", "q4_k_s", "q4_0", "mxfp4", "iq3_xxs", "q3_k_m", "q2_k", "iq2_xxs", "q8_0", ".phuf", ".photon"}) {
                chosen = find_best(pref);
                if (!chosen.empty()) break;
            }
        }
        if (chosen.empty()) {
            chosen = primary_candidates.front().path;
        }
    }

    std::string split_prefix;
    uint32_t split_idx = 0;
    uint32_t split_tot = 0;
    if (try_parse_split_gguf_shard(chosen, split_prefix, split_idx, split_tot)) {
        std::vector<HfFileEntry> shards;
        for (const auto& fe : model_candidates) {
            std::string p2;
            uint32_t i2 = 0, t2 = 0;
            if (try_parse_split_gguf_shard(fe.path, p2, i2, t2) &&
                p2 == split_prefix && t2 == split_tot) {
                shards.push_back(fe);
            }
        }
        std::sort(shards.begin(), shards.end(),
                  [](const HfFileEntry& a, const HfFileEntry& b) { return a.path < b.path; });
        if (!shards.empty()) {
            plan.primary_filename = extract_filename_from_url(shards.front().path);
            for (const auto& sh : shards) {
                std::string fname = extract_filename_from_url(sh.path);
                PullPlan::FileTarget ft;
                ft.url = "https://huggingface.co/" + spec.hf_repo + "/resolve/" + spec.revision + "/" + sh.path;
                ft.rel_path = sh.path;
                ft.dest_path = (std::filesystem::path(base_dir) / fname).string();
                ft.size_bytes = sh.size_bytes;
                plan.total_expected_bytes += sh.size_bytes;
                plan.files.push_back(std::move(ft));
            }
            return plan;
        }
    }

    uint64_t chosen_sz = 0;
    for (const auto& fe : model_candidates) {
        if (fe.path == chosen) {
            chosen_sz = fe.size_bytes;
            break;
        }
    }
    plan.primary_filename = extract_filename_from_url(chosen);
    PullPlan::FileTarget ft;
    ft.url = "https://huggingface.co/" + spec.hf_repo + "/resolve/" + spec.revision + "/" + chosen;
    ft.rel_path = chosen;
    ft.dest_path = (std::filesystem::path(base_dir) / plan.primary_filename).string();
    ft.size_bytes = chosen_sz;
    plan.total_expected_bytes = chosen_sz;
    plan.files.push_back(std::move(ft));
    return plan;
}

void download_url_to_file(const std::string& url,
                          const std::string& dest_part,
                          const std::string& filename,
                          const std::string& bearer_token,
                          bool allow_resume,
                          uint64_t expected_size,
                          const std::function<bool(const PullProgress&)>& on_progress) {
    ensure_curl_init();

    bool is_http = (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0);
    uint64_t existing = allow_resume ? regular_file_size(dest_part) : 0;

    for (int attempt = 0; attempt < 2; ++attempt) {
        const char* mode = (existing > 0) ? "ab" : "wb";
        FILE* fp = std::fopen(dest_part.c_str(), mode);
        if (!fp) {
            throw std::runtime_error("Cannot open download file for writing: " + dest_part);
        }

        CURL* curl = curl_easy_init();
        if (!curl) {
            std::fclose(fp);
            throw std::runtime_error("curl_easy_init failed");
        }

        struct curl_slist* headers = nullptr;
        if (is_http && !bearer_token.empty()) {
            std::string auth = "Authorization: Bearer " + bearer_token;
            headers = curl_slist_append(headers, auth.c_str());
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
        }

        DownloadProgressCtx pctx{curl, is_http, expected_size, filename, existing, &on_progress};

        curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
        curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "Phollama/0.2");
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_file_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, curl_xfer_cb);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &pctx);

        if (existing > 0) {
            curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, static_cast<curl_off_t>(existing));
        }

        CURLcode res = curl_easy_perform(curl);
        long http_code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);

        if (headers) curl_slist_free_all(headers);
        curl_easy_cleanup(curl);
        std::fclose(fp);

        // If resume was requested but server rejected range (416) or ignored Range (200), restart from 0
        if (existing > 0 && attempt == 0 &&
            ((res == CURLE_HTTP_RETURNED_ERROR && http_code == 416) ||
             res == CURLE_RANGE_ERROR ||
             (res == CURLE_OK && is_http && http_code == 200))) {
            existing = 0;
            std::remove(dest_part.c_str());
            continue;
        }

        if (res != CURLE_OK) {
            if (res == CURLE_ABORTED_BY_CALLBACK) {
                throw std::runtime_error("Model download cancelled");
            }
            throw std::runtime_error("Failed to download '" + url + "': " + curl_easy_strerror(res) +
                                     (http_code > 0 ? (" (HTTP " + std::to_string(http_code) + ")") : ""));
        }
        return;
    }
}

} // namespace

PullResult pull_model(const std::string& spec,
                      const PullOptions& opts,
                      const std::function<bool(const PullProgress&)>& on_progress) {
    ParsedPullSpec parsed = parse_pull_spec(resolve_model_alias(spec));
    std::string token = resolve_hf_token(opts);

    if (on_progress) {
        if (!on_progress(PullProgress{"resolving", spec, 0, 0})) {
            throw std::runtime_error("Model pull cancelled");
        }
    }

    std::string base_dir = opts.output_path.empty()
        ? (opts.models_dir.empty() ? default_models_dir() : opts.models_dir)
        : std::filesystem::path(opts.output_path).parent_path().string();
    if (base_dir.empty()) base_dir = ".";

    PullPlan plan;
    if (parsed.is_direct_url) {
        std::string fname = extract_filename_from_url(parsed.direct_url);
        const std::filesystem::path leaf(fname);
        if (leaf.has_parent_path() || leaf.has_root_name() || leaf == "." || leaf == "..") {
            throw std::runtime_error("Invalid model filename: " + fname);
        }
        std::string dpath = opts.output_path.empty()
            ? (std::filesystem::path(base_dir) / leaf).string()
            : opts.output_path;
        plan.primary_filename = fname;
        plan.files.push_back({parsed.direct_url, fname, dpath, 0});
    } else if (!parsed.hf_filename.empty()) {
        std::string sp_pfx;
        uint32_t sp_i = 0, sp_tot = 0;
        if (try_parse_split_gguf_shard(parsed.hf_filename, sp_pfx, sp_i, sp_tot)) {
            plan = resolve_hf_pull_plan(parsed, base_dir, token);
        } else {
            std::string fname = extract_filename_from_url(parsed.hf_filename);
            const std::filesystem::path leaf(fname);
            if (leaf.has_parent_path() || leaf.has_root_name() || leaf == "." || leaf == "..") {
                throw std::runtime_error("Invalid model filename: " + fname);
            }
            std::string dpath = opts.output_path.empty()
                ? (std::filesystem::path(base_dir) / leaf).string()
                : opts.output_path;
            std::string url = "https://huggingface.co/" + parsed.hf_repo +
                              "/resolve/" + parsed.revision + "/" + parsed.hf_filename;
            plan.primary_filename = fname;
            plan.files.push_back({url, fname, dpath, 0});
        }
    } else {
        plan = resolve_hf_pull_plan(parsed, base_dir, token);
        if (!opts.output_path.empty() && !plan.is_safetensors_dir && plan.files.size() == 1) {
            plan.files[0].dest_path = opts.output_path;
        }
    }

    uint64_t already_downloaded = 0;
    for (const auto& ft : plan.files) {
        uint64_t existing = regular_file_size(ft.dest_path);
        if (existing > 0) {
            already_downloaded += existing;
        } else if (opts.allow_resume) {
            already_downloaded += regular_file_size(ft.dest_path + ".part");
        }
    }
    const uint64_t needed_bytes = (plan.total_expected_bytes > already_downloaded)
        ? (plan.total_expected_bytes - already_downloaded)
        : 0;
    if (needed_bytes > 0 && !plan.files.empty()) {
        std::string probe_dir = std::filesystem::path(plan.files.front().dest_path).parent_path().string();
        if (!probe_dir.empty()) std::filesystem::create_directories(probe_dir);
        ensure_sufficient_disk_space(probe_dir.empty() ? base_dir : probe_dir, needed_bytes);
    }

    uint64_t total_downloaded_bytes = 0;
    for (size_t fi = 0; fi < plan.files.size(); ++fi) {
        const auto& ft = plan.files[fi];
        auto parent = std::filesystem::path(ft.dest_path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);

        if (ft.size_bytes > 0 && regular_file_size(ft.dest_path) == ft.size_bytes) {
            total_downloaded_bytes += ft.size_bytes;
            continue;
        }

        const std::string label = (plan.files.size() > 1)
            ? ("[" + std::to_string(fi + 1) + "/" + std::to_string(plan.files.size()) + "] " + ft.rel_path)
            : ft.rel_path;
        std::string part_path = ft.dest_path + ".part";
        download_url_to_file(ft.url, part_path, label, token, opts.allow_resume, ft.size_bytes, on_progress);

        if (opts.verify_magic && !plan.is_safetensors_dir && fi == 0) {
            ModelFormat f0 = detect_model_format(part_path);
            if (f0 == ModelFormat::Unknown) {
                std::remove(part_path.c_str());
                throw std::runtime_error("Downloaded file is neither a valid GGUF nor PHUF model: " + ft.rel_path);
            }
        }

        std::error_code ec;
        std::filesystem::rename(part_path, ft.dest_path, ec);
        if (ec) {
            throw std::runtime_error("Failed to move downloaded file into place: " + ft.dest_path);
        }
        total_downloaded_bytes += regular_file_size(ft.dest_path);
    }

    const std::string final_path = plan.is_safetensors_dir ? plan.dest_dir : plan.files.front().dest_path;
    if (on_progress) {
        on_progress(PullProgress{"verifying", plan.primary_filename, total_downloaded_bytes, total_downloaded_bytes});
    }

    ModelFormat fmt = detect_model_format(final_path);
    if (opts.verify_magic && fmt == ModelFormat::Unknown) {
        throw std::runtime_error("Downloaded model failed format verification: " + final_path);
    }

    if (on_progress) {
        on_progress(PullProgress{"success", plan.primary_filename, total_downloaded_bytes, total_downloaded_bytes});
    }

    PullResult res;
    res.saved_path = final_path;
    res.filename = plan.primary_filename;
    res.resolved_url = plan.files.front().url;
    res.total_bytes = total_downloaded_bytes;
    res.format = fmt;
    return res;
}

#else

PullResult pull_model(const std::string& spec,
                      const PullOptions& /*opts*/,
                      const std::function<bool(const PullProgress&)>& /*on_progress*/) {
    (void)spec;
    throw std::runtime_error("Phollama was built without libcurl support (PHOLLAMA_HAS_CURL not enabled)");
}

#endif

} // namespace phollama
