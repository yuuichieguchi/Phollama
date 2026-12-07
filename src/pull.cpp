#include "phollama/pull.hpp"
#include "phollama/json.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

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

void ensure_dir_recursive(const std::string& dir) {
    if (dir.empty()) return;
    std::string cur;
    size_t i = 0;
    if (dir[0] == '/') {
        cur = "/";
        i = 1;
    }
    while (i <= dir.size()) {
        size_t next = dir.find('/', i);
        std::string part = (next == std::string::npos) ? dir.substr(i) : dir.substr(i, next - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                throw std::runtime_error("Failed to create directory: " + cur);
            }
        }
        if (next == std::string::npos) break;
        i = next + 1;
    }
}

std::string parent_dir(const std::string& path) {
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return "";
    return path.substr(0, slash);
}

uint64_t regular_file_size(const std::string& path) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    return static_cast<uint64_t>(st.st_size);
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
                                 "' (expected hf://org/repo[:quant], org/repo/file.gguf, or http(s):// / file:// URL)");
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
    uint64_t done = pctx->resume_offset + static_cast<uint64_t>(std::max<curl_off_t>(0, dlnow));
    uint64_t total = (dltotal > 0) ? (pctx->resume_offset + static_cast<uint64_t>(dltotal)) : 0;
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

std::string pick_hf_model_file(const ParsedPullSpec& spec, const std::string& token) {
    std::string api_url = "https://huggingface.co/api/models/" + spec.hf_repo +
                          "/tree/" + spec.revision + "?recursive=true";
    std::string json_str = http_get_text(api_url, token);
    JsonValue arr = JsonValue::parse(json_str);
    if (!arr.is_array()) {
        throw std::runtime_error("Unexpected HuggingFace API response for " + spec.hf_repo);
    }

    std::vector<std::string> candidates;
    for (const auto& entry : arr.as_array()) {
        if (!entry.is_object()) continue;
        if (entry.at_or_null("type").as_string() != "file") continue;
        std::string p = entry.at_or_null("path").as_string();
        if (is_model_filename(p)) {
            candidates.push_back(std::move(p));
        }
    }
    if (candidates.empty()) {
        throw std::runtime_error("No .gguf or .phuf model files found in repo '" + spec.hf_repo + "'");
    }

    auto find_best = [&](const std::string& substr) -> std::string {
        std::string needle = to_lower_str(substr);
        std::string fallback_split;
        for (const auto& c : candidates) {
            std::string lc = to_lower_str(c);
            if (lc.find(needle) != std::string::npos) {
                if (lc.find("-00001-of-") == std::string::npos) return c;
                if (fallback_split.empty()) fallback_split = c;
            }
        }
        return fallback_split;
    };

    if (!spec.quant_hint.empty()) {
        std::string match = find_best(spec.quant_hint);
        if (!match.empty()) return match;
    }
    for (const char* pref : {"q4_k_m", "q4_k_s", "q8_0", ".phuf", ".photon"}) {
        std::string match = find_best(pref);
        if (!match.empty()) return match;
    }
    return candidates.front();
}

void download_url_to_file(const std::string& url,
                          const std::string& dest_part,
                          const std::string& filename,
                          const std::string& bearer_token,
                          bool allow_resume,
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

        DownloadProgressCtx pctx{filename, existing, &on_progress};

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
    ParsedPullSpec parsed = parse_pull_spec(spec);
    std::string token = resolve_hf_token(opts);

    if (on_progress) {
        if (!on_progress(PullProgress{"resolving", spec, 0, 0})) {
            throw std::runtime_error("Model pull cancelled");
        }
    }

    std::string download_url;
    std::string filename;
    if (parsed.is_direct_url) {
        download_url = parsed.direct_url;
        filename = extract_filename_from_url(download_url);
    } else {
        std::string rel_path = parsed.hf_filename.empty()
                                   ? pick_hf_model_file(parsed, token)
                                   : parsed.hf_filename;
        download_url = "https://huggingface.co/" + parsed.hf_repo +
                       "/resolve/" + parsed.revision + "/" + rel_path;
        filename = extract_filename_from_url(rel_path);
    }

    std::string dest_path = opts.output_path;
    if (dest_path.empty()) {
        std::string dir = opts.models_dir.empty() ? "./models" : opts.models_dir;
        ensure_dir_recursive(dir);
        dest_path = dir;
        if (dest_path.back() != '/') dest_path.push_back('/');
        dest_path += filename;
    } else {
        ensure_dir_recursive(parent_dir(dest_path));
    }

    std::string part_path = dest_path + ".part";
    download_url_to_file(download_url, part_path, filename, token, opts.allow_resume, on_progress);

    if (on_progress) {
        uint64_t sz = regular_file_size(part_path);
        on_progress(PullProgress{"verifying", filename, sz, sz});
    }

    ModelFormat fmt = detect_model_format(part_path);
    if (opts.verify_magic && fmt == ModelFormat::Unknown) {
        std::remove(part_path.c_str());
        throw std::runtime_error("Downloaded file is neither a valid GGUF nor PHUF model: " + filename);
    }

    if (std::rename(part_path.c_str(), dest_path.c_str()) != 0) {
        throw std::runtime_error("Failed to move downloaded file into place: " + dest_path);
    }

    uint64_t final_bytes = regular_file_size(dest_path);
    if (on_progress) {
        on_progress(PullProgress{"success", filename, final_bytes, final_bytes});
    }

    PullResult res;
    res.saved_path = dest_path;
    res.filename = filename;
    res.resolved_url = download_url;
    res.total_bytes = final_bytes;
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
