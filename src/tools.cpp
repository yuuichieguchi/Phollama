#include "phollama/tools.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/version.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifdef PHOLLAMA_HAS_CURL
#include <curl/curl.h>
#endif

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace phollama {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
    if (s.size() < suffix.size()) return false;
    size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

bool is_ssrf_blocked_ipv4_host_order(uint32_t ip) {
    if ((ip >> 24) == 0u) return true;                          // 0.0.0.0/8
    if ((ip >> 24) == 10u) return true;                         // 10.0.0.0/8
    if (ip >= 0x64400000u && ip <= 0x647FFFFFu) return true;    // 100.64.0.0/10 CGNAT
    if ((ip >> 24) == 127u) return true;                        // 127.0.0.0/8 loopback
    if ((ip >> 16) == 0xA9FEu) return true;                     // 169.254.0.0/16 link-local / metadata
    if ((ip & 0xFFF00000u) == 0xAC100000u) return true;         // 172.16.0.0/12
    if ((ip & 0xFFFFFF00u) == 0xC0000000u) return true;         // 192.0.0.0/24
    if ((ip >> 16) == 0xC0A8u) return true;                     // 192.168.0.0/16
    if ((ip >> 28) >= 14u) return true;                         // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved
    return false;
}

bool is_ssrf_blocked_ipv6_addr(const struct in6_addr& a6) {
    bool all_zero = true;
    for (int i = 0; i < 16; ++i) {
        if (a6.s6_addr[i] != 0) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) return true; // ::/128

    bool loopback = true;
    for (int i = 0; i < 15; ++i) {
        if (a6.s6_addr[i] != 0) {
            loopback = false;
            break;
        }
    }
    if (loopback && a6.s6_addr[15] == 1) return true; // ::1/128

    if ((a6.s6_addr[0] & 0xFEu) == 0xFCu) return true; // fc00::/7 ULA
    if (a6.s6_addr[0] == 0xFEu && (a6.s6_addr[1] & 0xC0u) == 0x80u) return true; // fe80::/10 link-local
    if (a6.s6_addr[0] == 0xFFu) return true; // ff00::/8 multicast

    // IPv4-mapped ::ffff:0:0/96
    bool is_v4_mapped = true;
    for (int i = 0; i < 10; ++i) {
        if (a6.s6_addr[i] != 0) {
            is_v4_mapped = false;
            break;
        }
    }
    if (is_v4_mapped && a6.s6_addr[10] == 0xFFu && a6.s6_addr[11] == 0xFFu) {
        uint32_t v4 = (static_cast<uint32_t>(a6.s6_addr[12]) << 24) |
                      (static_cast<uint32_t>(a6.s6_addr[13]) << 16) |
                      (static_cast<uint32_t>(a6.s6_addr[14]) << 8) |
                      static_cast<uint32_t>(a6.s6_addr[15]);
        return is_ssrf_blocked_ipv4_host_order(v4);
    }

    // IPv4-compatible ::/96
    bool is_v4_compat = true;
    for (int i = 0; i < 12; ++i) {
        if (a6.s6_addr[i] != 0) {
            is_v4_compat = false;
            break;
        }
    }
    if (is_v4_compat) {
        uint32_t v4 = (static_cast<uint32_t>(a6.s6_addr[12]) << 24) |
                      (static_cast<uint32_t>(a6.s6_addr[13]) << 16) |
                      (static_cast<uint32_t>(a6.s6_addr[14]) << 8) |
                      static_cast<uint32_t>(a6.s6_addr[15]);
        return is_ssrf_blocked_ipv4_host_order(v4);
    }
    return false;
}

struct ParsedHttpUrl {
    std::string scheme;
    std::string authority;
    std::string host;
    std::string port;
    std::string path_query;
};

bool parse_http_url_parts(const std::string& url, ParsedHttpUrl& out, std::string& err_out) {
    std::string u = trim_ascii(url);
    size_t scheme_end = u.find("://");
    if (scheme_end == std::string::npos) {
        err_out = "URL must include http:// or https:// scheme";
        return false;
    }
    out.scheme = to_lower_ascii(u.substr(0, scheme_end));
    if (out.scheme != "http" && out.scheme != "https") {
        err_out = "Only http:// and https:// URLs are allowed";
        return false;
    }
    size_t auth_start = scheme_end + 3;
    size_t path_start = u.find_first_of("/?#", auth_start);
    out.authority = (path_start == std::string::npos)
                        ? u.substr(auth_start)
                        : u.substr(auth_start, path_start - auth_start);
    out.path_query = (path_start == std::string::npos) ? "/" : u.substr(path_start);
    if (out.authority.empty()) {
        err_out = "URL is missing a host";
        return false;
    }
    if (out.authority.find('@') != std::string::npos) {
        err_out = "Embedded credentials in URL are not allowed";
        return false;
    }

    if (out.authority.front() == '[') {
        size_t close_br = out.authority.find(']');
        if (close_br == std::string::npos) {
            err_out = "Invalid IPv6 host in URL";
            return false;
        }
        out.host = out.authority.substr(1, close_br - 1);
        if (close_br + 1 < out.authority.size()) {
            if (out.authority[close_br + 1] != ':') {
                err_out = "Invalid port separator in URL";
                return false;
            }
            out.port = out.authority.substr(close_br + 2);
        }
    } else {
        size_t colon = out.authority.rfind(':');
        if (colon != std::string::npos && out.authority.find(':') == colon) {
            out.host = out.authority.substr(0, colon);
            out.port = out.authority.substr(colon + 1);
        } else {
            out.host = out.authority;
        }
    }

    if (out.host.empty()) {
        err_out = "URL host is empty";
        return false;
    }
    if (out.port.empty()) {
        out.port = (out.scheme == "https") ? "443" : "80";
    }
    return true;
}

std::string resolve_redirect_url(const ParsedHttpUrl& base, const std::string& location_raw) {
    std::string loc = trim_ascii(location_raw);
    if (loc.empty()) return "";
    if (starts_with_ci(loc, "http://") || starts_with_ci(loc, "https://")) {
        return loc;
    }
    if (loc.rfind("//", 0) == 0) {
        return base.scheme + ":" + loc;
    }
    if (loc.front() == '/') {
        return base.scheme + "://" + base.authority + loc;
    }
    std::string cur_path = base.path_query;
    size_t q = cur_path.find_first_of("?#");
    if (q != std::string::npos) cur_path.resize(q);
    size_t slash = cur_path.rfind('/');
    std::string dir = (slash == std::string::npos) ? "/" : cur_path.substr(0, slash + 1);
    return base.scheme + "://" + base.authority + dir + loc;
}

std::string url_encode(std::string_view sv) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(sv.size() * 2);
    for (unsigned char c : sv) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0x0Fu]);
            out.push_back(kHex[c & 0x0Fu]);
        }
    }
    return out;
}

std::string url_decode(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '%' && i + 2 < sv.size() &&
            std::isxdigit(static_cast<unsigned char>(sv[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(sv[i + 2]))) {
            auto hex_val = [](char ch) -> int {
                if (ch >= '0' && ch <= '9') return ch - '0';
                if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
                return ch - 'A' + 10;
            };
            char decoded = static_cast<char>((hex_val(sv[i + 1]) << 4) | hex_val(sv[i + 2]));
            out.push_back(decoded);
            i += 2;
        } else if (sv[i] == '+') {
            out.push_back(' ');
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

std::string decode_html_entities(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '&') {
            out.push_back(s[i]);
            continue;
        }
        size_t semi = s.find(';', i + 1);
        if (semi == std::string_view::npos || semi - i > 12) {
            out.push_back(s[i]);
            continue;
        }
        std::string_view ent = s.substr(i + 1, semi - (i + 1));
        if (ent == "amp") { out.push_back('&'); i = semi; }
        else if (ent == "lt") { out.push_back('<'); i = semi; }
        else if (ent == "gt") { out.push_back('>'); i = semi; }
        else if (ent == "quot") { out.push_back('"'); i = semi; }
        else if (ent == "apos" || ent == "#39") { out.push_back('\''); i = semi; }
        else if (ent == "nbsp") { out.push_back(' '); i = semi; }
        else if (!ent.empty() && ent.front() == '#') {
            uint32_t cp = 0;
            bool ok = false;
            if (ent.size() >= 2 && (ent[1] == 'x' || ent[1] == 'X')) {
                ok = ent.size() > 2;
                for (size_t j = 2; j < ent.size(); ++j) {
                    if (!std::isxdigit(static_cast<unsigned char>(ent[j]))) { ok = false; break; }
                    cp = (cp << 4) | static_cast<uint32_t>(
                        std::isdigit(static_cast<unsigned char>(ent[j]))
                            ? (ent[j] - '0')
                            : (std::tolower(static_cast<unsigned char>(ent[j])) - 'a' + 10));
                }
            } else {
                ok = ent.size() > 1;
                for (size_t j = 1; j < ent.size(); ++j) {
                    if (!std::isdigit(static_cast<unsigned char>(ent[j]))) { ok = false; break; }
                    cp = cp * 10 + static_cast<uint32_t>(ent[j] - '0');
                }
            }
            if (ok && cp > 0 && cp <= 0x10FFFFu) {
                append_utf8(out, cp);
                i = semi;
            } else {
                out.push_back(s[i]);
            }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

size_t find_ci(std::string_view hay, std::string_view needle, size_t pos = 0) {
    if (needle.empty()) return pos;
    if (pos >= hay.size() || needle.size() > hay.size() - pos) return std::string_view::npos;
    for (size_t i = pos; i <= hay.size() - needle.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            if (std::tolower(static_cast<unsigned char>(hay[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return i;
    }
    return std::string_view::npos;
}

#ifdef PHOLLAMA_HAS_CURL
std::once_flag g_tools_curl_init_once;
void ensure_tools_curl_init() {
    std::call_once(g_tools_curl_init_once, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

struct WebFetchCapture {
    std::string body;
    std::string content_type;
    std::string location;
    size_t max_bytes = 2 * 1024 * 1024;
    bool overflow = false;
};

size_t web_curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* cap = static_cast<WebFetchCapture*>(userdata);
    size_t bytes = size * nmemb;
    if (cap->body.size() + bytes > cap->max_bytes) {
        size_t take = (cap->max_bytes > cap->body.size()) ? (cap->max_bytes - cap->body.size()) : 0;
        if (take > 0) cap->body.append(ptr, take);
        cap->overflow = true;
        return 0;
    }
    cap->body.append(ptr, bytes);
    return bytes;
}

size_t web_curl_header_cb(char* buffer, size_t size, size_t nitems, void* userdata) {
    auto* cap = static_cast<WebFetchCapture*>(userdata);
    size_t bytes = size * nitems;
    std::string_view sv(buffer, bytes);
    size_t colon = sv.find(':');
    if (colon != std::string_view::npos) {
        std::string key = to_lower_ascii(trim_ascii(sv.substr(0, colon)));
        std::string val = trim_ascii(sv.substr(colon + 1));
        if (key == "content-type") cap->content_type = val;
        else if (key == "location") cap->location = val;
    }
    return bytes;
}

struct HttpFetchOutput {
    long status = 0;
    std::string final_url;
    std::string content_type;
    std::string body;
};

HttpFetchOutput perform_http_get_with_ssrf_guard(const std::string& start_url,
                                                 uint32_t timeout_ms,
                                                 bool validate_ssrf,
                                                 bool allow_private_for_test) {
    ensure_tools_curl_init();
    std::string current_url = start_url;

    for (int hop = 0; hop <= 5; ++hop) {
        if (validate_ssrf) {
            std::string err;
            if (!validate_public_http_url(current_url, err, allow_private_for_test)) {
                throw std::runtime_error("Blocked URL: " + err);
            }
        }

        ParsedHttpUrl parsed;
        std::string perr;
        if (!parse_http_url_parts(current_url, parsed, perr)) {
            throw std::runtime_error(perr);
        }

        CURL* curl = curl_easy_init();
        if (!curl) throw std::runtime_error("curl_easy_init failed");

        WebFetchCapture cap;
        cap.max_bytes = 2 * 1024 * 1024;
        const long tmo = static_cast<long>(timeout_ms > 0 ? timeout_ms : 30000);

        curl_easy_setopt(curl, CURLOPT_URL, current_url.c_str());
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L); // Handle redirects manually for SSRF re-validation
        curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, tmo);
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, std::min<long>(tmo, 10000L));
        const std::string ua = "Mozilla/5.0 (compatible; Phollama/" + std::string(version_string()) + ")";
        curl_easy_setopt(curl, CURLOPT_USERAGENT, ua.c_str());
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, web_curl_write_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &cap);
        curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, web_curl_header_cb);
        curl_easy_setopt(curl, CURLOPT_HEADERDATA, &cap);

        CURLcode res = curl_easy_perform(curl);
        long status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        curl_easy_cleanup(curl);

        if (res != CURLE_OK && !cap.overflow) {
            throw std::runtime_error(std::string("HTTP fetch failed: ") + curl_easy_strerror(res));
        }
        if ((status == 301 || status == 302 || status == 303 || status == 307 || status == 308) &&
            !cap.location.empty()) {
            if (hop == 5) throw std::runtime_error("Too many HTTP redirects");
            current_url = resolve_redirect_url(parsed, cap.location);
            continue;
        }
        return {status, current_url, cap.content_type, std::move(cap.body)};
    }
    throw std::runtime_error("Redirect loop exceeded");
}
#endif

// Strict workspace path jail: rejects NUL bytes, '..' in non-existent tail, and symlink escapes.
std::filesystem::path resolve_jailed_path(const std::string& workdir_str,
                                          const std::string& user_path,
                                          std::string& err_out) {
    if (workdir_str.empty()) {
        err_out = "Local tools workdir is not configured";
        return {};
    }
    if (user_path.find('\0') != std::string::npos) {
        err_out = "Invalid NUL byte in path";
        return {};
    }

    std::error_code ec;
    std::filesystem::path root = std::filesystem::canonical(std::filesystem::path(workdir_str), ec);
    if (ec) {
        root = std::filesystem::weakly_canonical(std::filesystem::path(workdir_str), ec);
    }
    if (ec || root.empty()) {
        err_out = "Invalid tools workdir '" + workdir_str + "'";
        return {};
    }

    std::filesystem::path raw = user_path.empty() ? std::filesystem::path(".") : std::filesystem::path(user_path);
    std::filesystem::path combined = raw.is_absolute() ? raw : (root / raw);
    combined = combined.lexically_normal();

    // Verify any existing prefix via canonical(), and forbid '..' in non-existent tail.
    std::filesystem::path probe = combined;
    std::vector<std::filesystem::path> tail;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        // Also reject broken symlinks along the path
        std::filesystem::file_status st = std::filesystem::symlink_status(probe, ec);
        if (!ec && std::filesystem::is_symlink(st)) {
            err_out = "Symlink path is outside or unsafe: " + user_path;
            return {};
        }
        std::filesystem::path fn = probe.filename();
        if (fn == "..") {
            err_out = "Path escapes workspace directory";
            return {};
        }
        if (!fn.empty() && fn != ".") {
            tail.push_back(fn);
        }
        std::filesystem::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }

    if (!std::filesystem::exists(probe, ec)) {
        err_out = "Path escapes workspace root";
        return {};
    }

    std::filesystem::path canon_base = std::filesystem::canonical(probe, ec);
    if (ec) {
        err_out = "Failed to canonicalize path: " + ec.message();
        return {};
    }

    std::filesystem::path resolved = canon_base;
    for (auto it = tail.rbegin(); it != tail.rend(); ++it) {
        resolved /= *it;
    }
    resolved = resolved.lexically_normal();

    auto root_it = root.begin();
    auto res_it = resolved.begin();
    for (; root_it != root.end(); ++root_it, ++res_it) {
        if (res_it == resolved.end() || *root_it != *res_it) {
            err_out = "Access denied: path is outside workspace '" + root.string() + "'";
            return {};
        }
    }
    return resolved;
}

bool contains_nul_byte(std::string_view sv) {
    return sv.find('\0') != std::string_view::npos;
}

std::string make_relative_display(const std::filesystem::path& root, const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::path rel = std::filesystem::relative(p, root, ec);
    if (ec || rel.empty()) return p.string();
    return rel.generic_string();
}

JsonObject make_schema_obj(std::initializer_list<std::pair<std::string, JsonValue>> props,
                           std::initializer_list<std::string> required_keys) {
    JsonObject props_obj;
    for (const auto& [k, v] : props) {
        props_obj[k] = v;
    }
    JsonArray req_arr;
    for (const auto& r : required_keys) {
        req_arr.emplace_back(r);
    }
    JsonObject schema;
    schema["type"] = "object";
    schema["properties"] = std::move(props_obj);
    if (!req_arr.empty()) schema["required"] = std::move(req_arr);
    return schema;
}

JsonValue prop_str(std::string desc) {
    JsonObject o;
    o["type"] = "string";
    o["description"] = std::move(desc);
    return JsonValue(std::move(o));
}

JsonValue prop_int(std::string desc) {
    JsonObject o;
    o["type"] = "integer";
    o["description"] = std::move(desc);
    return JsonValue(std::move(o));
}

JsonValue prop_bool(std::string desc) {
    JsonObject o;
    o["type"] = "boolean";
    o["description"] = std::move(desc);
    return JsonValue(std::move(o));
}

} // namespace

std::filesystem::path resolve_workspace_jailed_path(const std::string& workdir_str,
                                                    const std::string& user_path,
                                                    std::string& err_out) {
    return resolve_jailed_path(workdir_str, user_path, err_out);
}

std::vector<std::string> list_workspace_editable_files(const std::string& workdir_str,
                                                       size_t max_files,
                                                       size_t max_file_bytes) {
    std::vector<std::string> out;
    if (workdir_str.empty()) return out;
    std::error_code ec;
    std::filesystem::path root = std::filesystem::canonical(std::filesystem::path(workdir_str), ec);
    if (ec || root.empty()) return out;

    std::filesystem::recursive_directory_iterator it(
        root, std::filesystem::directory_options::skip_permission_denied, ec);
    for (std::filesystem::recursive_directory_iterator end; !ec && it != end; it.increment(ec)) {
        if (out.size() >= max_files) break;
        std::error_code e2;
        if (it->is_symlink(e2)) {
            if (it->is_directory(e2)) it.disable_recursion_pending();
            continue;
        }
        if (it->is_directory(e2)) {
            const std::string fn = it->path().filename().string();
            if (fn == ".git" || fn == "node_modules" || fn == "build" || fn == ".worktrees" || fn == "dist") {
                it.disable_recursion_pending();
            }
            continue;
        }
        if (!it->is_regular_file(e2)) continue;
        const uint64_t sz = it->file_size(e2);
        if (e2 || sz > max_file_bytes) continue;
        std::ifstream ifs(it->path(), std::ios::binary);
        if (!ifs.good()) continue;
        char probe[1024];
        ifs.read(probe, sizeof(probe));
        const std::streamsize n = ifs.gcount();
        if (n > 0 && contains_nul_byte(std::string_view(probe, static_cast<size_t>(n)))) continue;
        out.push_back(make_relative_display(root, it->path()));
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool read_workspace_text_file_exact(const std::string& workdir_str,
                                    const std::string& user_path,
                                    std::string& out_content,
                                    uint64_t* out_mtime_ns,
                                    std::string& err_out,
                                    size_t max_bytes) {
    out_content.clear();
    std::filesystem::path target = resolve_jailed_path(workdir_str, user_path, err_out);
    if (target.empty()) return false;
    std::error_code ec;
    auto st = std::filesystem::symlink_status(target, ec);
    if (!ec && std::filesystem::is_symlink(st)) {
        err_out = "Refusing to read symlink: " + user_path;
        return false;
    }
    if (!std::filesystem::is_regular_file(target, ec)) {
        err_out = "Not a regular file: " + user_path;
        return false;
    }
    const uint64_t sz = std::filesystem::file_size(target, ec);
    if (ec || sz > max_bytes) {
        err_out = "File too large or unreadable: " + user_path;
        return false;
    }
    std::ifstream ifs(target, std::ios::binary);
    if (!ifs.good()) {
        err_out = "Failed to open file: " + user_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out_content = oss.str();
    if (contains_nul_byte(out_content)) {
        out_content.clear();
        err_out = "Binary file: " + user_path;
        return false;
    }
    if (out_mtime_ns) {
        auto ft = std::filesystem::last_write_time(target, ec);
        *out_mtime_ns = ec ? 0 : static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                           ft.time_since_epoch()).count());
    }
    return true;
}

bool is_ssrf_blocked_ip(const std::string& ip_str) {
    std::string s = trim_ascii(ip_str);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    size_t pct = s.find('%');
    if (pct != std::string::npos) {
        s.resize(pct);
    }
    struct in_addr v4{};
    if (::inet_pton(AF_INET, s.c_str(), &v4) == 1) {
        return is_ssrf_blocked_ipv4_host_order(ntohl(v4.s_addr));
    }
    struct in6_addr v6{};
    if (::inet_pton(AF_INET6, s.c_str(), &v6) == 1) {
        return is_ssrf_blocked_ipv6_addr(v6);
    }
    return false;
}

bool validate_public_http_url(const std::string& url,
                              std::string& err_out,
                              bool allow_private_for_test) {
    ParsedHttpUrl parsed;
    if (!parse_http_url_parts(url, parsed, err_out)) {
        return false;
    }
    if (allow_private_for_test) {
        return true;
    }

    std::string hlow = to_lower_ascii(parsed.host);
    if (hlow == "localhost" || ends_with_ci(hlow, ".localhost") || ends_with_ci(hlow, ".local")) {
        err_out = "Localhost / .local addresses are blocked";
        return false;
    }
    if (is_ssrf_blocked_ip(parsed.host)) {
        err_out = "Private or reserved IP address is blocked: " + parsed.host;
        return false;
    }

#if defined(_WIN32)
    static std::once_flag wsa_once;
    std::call_once(wsa_once, []() {
        WSADATA wsa{};
        ::WSAStartup(MAKEWORD(2, 2), &wsa);
    });
#endif

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    int rc = ::getaddrinfo(parsed.host.c_str(), parsed.port.c_str(), &hints, &res);
    if (rc != 0 || !res) {
        err_out = "DNS resolution failed for host '" + parsed.host + "'";
        return false;
    }

    bool saw_addr = false;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        if (p->ai_family == AF_INET) {
            saw_addr = true;
            auto* sin = reinterpret_cast<const struct sockaddr_in*>(p->ai_addr);
            if (is_ssrf_blocked_ipv4_host_order(ntohl(sin->sin_addr.s_addr))) {
                ::freeaddrinfo(res);
                err_out = "Resolved IPv4 address for '" + parsed.host + "' is private or reserved";
                return false;
            }
        } else if (p->ai_family == AF_INET6) {
            saw_addr = true;
            auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(p->ai_addr);
            if (is_ssrf_blocked_ipv6_addr(sin6->sin6_addr)) {
                ::freeaddrinfo(res);
                err_out = "Resolved IPv6 address for '" + parsed.host + "' is private or reserved";
                return false;
            }
        }
    }
    ::freeaddrinfo(res);
    if (!saw_addr) {
        err_out = "No IPv4/IPv6 addresses resolved for '" + parsed.host + "'";
        return false;
    }
    return true;
}

std::string html_to_readable_text(std::string_view html, std::string* title_out) {
    if (title_out) title_out->clear();

    if (title_out) {
        size_t t0 = find_ci(html, "<title");
        if (t0 != std::string_view::npos) {
            size_t gt = html.find('>', t0);
            size_t t1 = (gt != std::string_view::npos) ? find_ci(html, "</title>", gt + 1) : std::string_view::npos;
            if (t1 != std::string_view::npos) {
                *title_out = trim_ascii(decode_html_entities(html.substr(gt + 1, t1 - (gt + 1))));
            }
        }
    }

    std::string out;
    out.reserve(html.size() / 2);

    size_t i = 0;
    while (i < html.size()) {
        if (html[i] == '<') {
            if (html.substr(i, 4) == "<!--") {
                size_t end_c = html.find("-->", i + 4);
                i = (end_c == std::string_view::npos) ? html.size() : (end_c + 3);
                continue;
            }
            size_t gt = html.find('>', i + 1);
            if (gt == std::string_view::npos) break;
            std::string tag_inner = trim_ascii(html.substr(i + 1, gt - (i + 1)));
            std::string tag_name;
            for (char c : tag_inner) {
                if (std::isspace(static_cast<unsigned char>(c)) || c == '>') break;
                tag_name.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            }
            if (tag_name == "script" || tag_name == "style" || tag_name == "noscript" || tag_name == "svg") {
                std::string close_tag = "</" + tag_name;
                size_t end_t = find_ci(html, close_tag, gt + 1);
                if (end_t == std::string_view::npos) {
                    i = html.size();
                } else {
                    size_t end_gt = html.find('>', end_t);
                    i = (end_gt == std::string_view::npos) ? html.size() : (end_gt + 1);
                }
                continue;
            }
            if (tag_name == "br" || tag_name == "/p" || tag_name == "/div" || tag_name == "/li" ||
                tag_name == "/tr" || tag_name == "/h1" || tag_name == "/h2" || tag_name == "/h3" ||
                tag_name == "/h4" || tag_name == "/h5" || tag_name == "/h6" || tag_name == "p" ||
                tag_name == "li" || tag_name == "h1" || tag_name == "h2" || tag_name == "h3") {
                if (!out.empty() && out.back() != '\n') out.push_back('\n');
            } else if (!out.empty() && !std::isspace(static_cast<unsigned char>(out.back()))) {
                out.push_back(' ');
            }
            i = gt + 1;
        } else {
            size_t next_lt = html.find('<', i);
            std::string_view chunk = (next_lt == std::string_view::npos)
                                         ? html.substr(i)
                                         : html.substr(i, next_lt - i);
            out += decode_html_entities(chunk);
            i = (next_lt == std::string_view::npos) ? html.size() : next_lt;
        }
    }

    // Normalize whitespace line by line
    std::istringstream iss(out);
    std::string line;
    std::string clean;
    int blank_run = 0;
    while (std::getline(iss, line)) {
        std::string collapsed;
        collapsed.reserve(line.size());
        bool prev_space = true;
        for (char c : line) {
            if (c == ' ' || c == '\t' || c == '\r') {
                if (!prev_space) {
                    collapsed.push_back(' ');
                    prev_space = true;
                }
            } else {
                collapsed.push_back(c);
                prev_space = false;
            }
        }
        if (!collapsed.empty() && collapsed.back() == ' ') collapsed.pop_back();
        if (collapsed.empty()) {
            if (blank_run == 0 && !clean.empty()) {
                clean.push_back('\n');
                blank_run = 1;
            }
        } else {
            if (!clean.empty() && clean.back() != '\n') clean.push_back('\n');
            clean += collapsed;
            clean.push_back('\n');
            blank_run = 0;
        }
    }
    return trim_ascii(clean);
}

JsonArray parse_duckduckgo_html_results(std::string_view html, size_t max_results) {
    JsonArray out;
    size_t pos = 0;
    while (out.size() < max_results) {
        size_t cls_pos = find_ci(html, "result__a", pos);
        if (cls_pos == std::string_view::npos) break;
        size_t tag_start = html.rfind('<', cls_pos);
        size_t tag_end = html.find('>', cls_pos);
        if (tag_start == std::string_view::npos || tag_end == std::string_view::npos) break;

        std::string_view a_open = html.substr(tag_start, tag_end - tag_start + 1);
        std::string href;
        size_t href_pos = find_ci(a_open, "href=");
        if (href_pos != std::string_view::npos) {
            size_t q_start = href_pos + 5;
            if (q_start < a_open.size() && (a_open[q_start] == '"' || a_open[q_start] == '\'')) {
                char q = a_open[q_start];
                size_t q_end = a_open.find(q, q_start + 1);
                if (q_end != std::string_view::npos) {
                    href = decode_html_entities(a_open.substr(q_start + 1, q_end - (q_start + 1)));
                }
            }
        }

        size_t close_a = find_ci(html, "</a>", tag_end + 1);
        if (close_a == std::string_view::npos) break;
        std::string title = html_to_readable_text(html.substr(tag_end + 1, close_a - (tag_end + 1)));

        // Unwrap DuckDuckGo uddg= redirect target if present
        std::string resolved_url = href;
        size_t uddg = href.find("uddg=");
        if (uddg != std::string::npos) {
            size_t val_start = uddg + 5;
            size_t val_end = href.find('&', val_start);
            resolved_url = url_decode(val_end == std::string::npos
                                          ? std::string_view(href).substr(val_start)
                                          : std::string_view(href).substr(val_start, val_end - val_start));
        } else if (resolved_url.rfind("//", 0) == 0) {
            resolved_url = "https:" + resolved_url;
        }

        std::string snippet;
        size_t next_result = find_ci(html, "result__a", close_a + 4);
        size_t snip_cls = find_ci(html, "result__snippet", close_a + 4);
        if (snip_cls != std::string_view::npos &&
            (next_result == std::string_view::npos || snip_cls < next_result)) {
            size_t s_gt = html.find('>', snip_cls);
            if (s_gt != std::string_view::npos) {
                size_t s_end_a = find_ci(html, "</a>", s_gt + 1);
                size_t s_end_d = find_ci(html, "</div>", s_gt + 1);
                size_t s_end = std::min(s_end_a, s_end_d);
                if (s_end != std::string_view::npos) {
                    snippet = html_to_readable_text(html.substr(s_gt + 1, s_end - (s_gt + 1)));
                }
            }
        }

        if (!title.empty() && !resolved_url.empty()) {
            JsonObject item;
            item["title"] = std::move(title);
            item["url"] = std::move(resolved_url);
            item["snippet"] = std::move(snippet);
            out.emplace_back(std::move(item));
        }
        pos = close_a + 4;
    }
    return out;
}

ToolRuntime::ToolRuntime(const ServerConfig& cfg)
    : cfg_(cfg),
      mcp_(std::make_unique<McpManager>(cfg.enable_mcp_stdio,
                                        cfg.tool_timeout_ms > 0 ? cfg.tool_timeout_ms : 30000,
                                        cfg.tool_max_output_bytes > 0 ? cfg.tool_max_output_bytes : 65536)) {
    if (cfg_.enable_local_tools && cfg_.tools_workdir.empty()) {
        std::error_code ec;
        cfg_.tools_workdir = std::filesystem::current_path(ec).string();
    }
    if (cfg_.enable_mcp && !cfg_.mcp_config_path.empty()) {
        try {
            mcp_->load_config_file(cfg_.mcp_config_path);
        } catch (const std::exception& e) {
            std::cerr << "[mcp] Warning: failed to load --mcp-config '" << cfg_.mcp_config_path
                      << "': " << e.what() << "\n";
        }
    }
    if (cfg_.enable_speculative_tools) {
        for (int i = 0; i < 2; ++i) {
            spec_workers_.emplace_back(&ToolRuntime::spec_worker_loop, this);
        }
    }
}

ToolRuntime::~ToolRuntime() {
    {
        std::lock_guard<std::mutex> lk(spec_q_mu_);
        spec_stop_ = true;
    }
    spec_q_cv_.notify_all();
    paste_cv_.notify_all();
    for (auto& t : spec_workers_) {
        if (t.joinable()) t.join();
    }
}

void ToolRuntime::spec_worker_loop() {
    while (true) {
        std::function<void()> fn;
        {
            std::unique_lock<std::mutex> lk(spec_q_mu_);
            spec_q_cv_.wait(lk, [this]() { return spec_stop_ || !spec_q_.empty(); });
            if (spec_stop_) return;
            fn = std::move(spec_q_.front());
            spec_q_.pop_front();
        }
        try {
            fn();
        } catch (...) {
        }
    }
}

bool ToolRuntime::enqueue_spec_task(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lk(spec_q_mu_);
        if (spec_stop_ || spec_workers_.empty() || spec_q_.size() >= 48) return false;
        spec_q_.push_back(std::move(fn));
    }
    spec_q_cv_.notify_one();
    return true;
}

void ToolRuntime::invalidate_speculative_caches() {
    mutation_epoch_.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(paste_mu_);
        paste_cache_.clear();
    }
    paste_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(swan_mu_);
        swan_cache_.clear();
        swan_bytes_ = 0;
    }
}

SpeculativeToolStats ToolRuntime::speculative_stats() const {
    SpeculativeToolStats s;
    s.paste_enqueued = paste_enqueued_.load(std::memory_order_relaxed);
    s.paste_hits = paste_hits_.load(std::memory_order_relaxed);
    s.paste_rejected_unsafe = paste_rejected_unsafe_.load(std::memory_order_relaxed);
    s.swan_prefetches = swan_prefetches_.load(std::memory_order_relaxed);
    s.swan_hits = swan_hits_.load(std::memory_order_relaxed);
    s.kv_pre_prefills = kv_pre_prefills_.load(std::memory_order_relaxed);
    s.kv_pre_prefill_aborts = kv_pre_prefill_aborts_.load(std::memory_order_relaxed);
    return s;
}

void ToolRuntime::record_kv_pre_prefill(bool aborted) {
    if (aborted) kv_pre_prefill_aborts_.fetch_add(1, std::memory_order_relaxed);
    else kv_pre_prefills_.fetch_add(1, std::memory_order_relaxed);
}

bool ToolRuntime::is_speculatable_readonly_tool(const std::string& name) const {
    if (!cfg_.safety_gate_path.empty()) {
        // When a custom external safety gate is configured, avoid speculative execution
        // of tools whose policy might dynamically deny or require approval.
        return false;
    }
    if (name == "read_file" || name == "list_dir" || name == "search_files") return cfg_.enable_local_tools;
    if (name == "web_fetch" || name == "web_search") return cfg_.enable_web_tools;
    if (name == "write_file" || name == "edit_file" || name == "run_shell") return false;
    if (computer_use::is_computer_use_tool_name(name)) return false;
    return cfg_.enable_mcp && mcp_ && mcp_->is_read_only_tool(name);
}

SafetyGateVerdict run_safety_gate_process(const std::string& gate_path,
                                          const std::string& tool_name,
                                          const JsonObject& args,
                                          const std::string& workdir,
                                          const std::string& category,
                                          uint32_t timeout_ms) {
    SafetyGateVerdict v;
    v.ok = false;
    v.decision = "deny";
#if defined(_WIN32)
    (void)gate_path; (void)tool_name; (void)args; (void)workdir; (void)category; (void)timeout_ms;
    v.reason = "External safety gate is not supported on Windows.";
    return v;
#else
    if (gate_path.empty()) {
        v.ok = true;
        v.decision = "allow";
        return v;
    }

    JsonObject payload;
    payload["tool"] = tool_name;
    payload["category"] = category;
    payload["workdir"] = workdir;
    payload["arguments"] = args;
    const std::string req_json = JsonValue(std::move(payload)).dump() + "\n";

    std::string ext = std::filesystem::path(gate_path).extension().string();
    std::string ext_low = to_lower_ascii(ext);
    std::vector<std::string> argv_s;
    if (ext_low == ".mjs" || ext_low == ".js" || ext_low == ".cjs") {
        argv_s.push_back("node");
    } else if (ext_low == ".py") {
        argv_s.push_back("python3");
    } else if (ext_low == ".sh") {
        argv_s.push_back("sh");
    }
    argv_s.push_back(gate_path);

    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0) {
        if (in_pipe[0] >= 0) ::close(in_pipe[0]);
        if (in_pipe[1] >= 0) ::close(in_pipe[1]);
        v.reason = "Safety gate pipe() failed (fail-closed).";
        return v;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        v.reason = "Safety gate fork() failed (fail-closed).";
        return v;
    }
    if (pid == 0) {
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]);
        ::close(out_pipe[1]);
        std::vector<char*> cargv;
        cargv.reserve(argv_s.size() + 1);
        for (auto& s : argv_s) cargv.push_back(s.data());
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    size_t written = 0;
    while (written < req_json.size()) {
        ssize_t nw = ::write(in_pipe[1], req_json.data() + written, req_json.size() - written);
        if (nw <= 0) {
            if (nw < 0 && errno == EINTR) continue;
            break;
        }
        written += static_cast<size_t>(nw);
    }
    ::close(in_pipe[1]);

    std::string stdout_buf;
    const uint32_t limit_ms = (timeout_ms > 0) ? timeout_ms : 5000u;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms);
    int status = 0;
    bool exited = false;
    bool timed_out = false;
    char tmp[1024];
    while (!exited) {
        struct pollfd pfd{};
        pfd.fd = out_pipe[0];
        pfd.events = POLLIN;
        if (::poll(&pfd, 1, 25) > 0 && (pfd.revents & POLLIN)) {
            ssize_t nr = ::read(out_pipe[0], tmp, sizeof(tmp));
            if (nr > 0 && stdout_buf.size() < 16384) stdout_buf.append(tmp, static_cast<size_t>(nr));
        }
        pid_t wp = ::waitpid(pid, &status, WNOHANG);
        if (wp == pid || (wp < 0 && errno != EINTR)) {
            exited = true;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
            break;
        }
    }
    for (;;) {
        ssize_t nr = ::read(out_pipe[0], tmp, sizeof(tmp));
        if (nr <= 0) break;
        if (stdout_buf.size() < 16384) stdout_buf.append(tmp, static_cast<size_t>(nr));
    }
    ::close(out_pipe[0]);

    if (timed_out) {
        v.reason = "Safety gate timed out (fail-closed).";
        return v;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        v.reason = "Safety gate exited non-zero (fail-closed).";
        return v;
    }
    try {
        JsonValue parsed = JsonValue::parse(trim_ascii(stdout_buf));
        if (!parsed.is_object()) {
            v.reason = "Safety gate returned non-object JSON (fail-closed).";
            return v;
        }
        std::string dec = to_lower_ascii(parsed.at_or_null("decision").as_string());
        std::string reason = parsed.at_or_null("reason").as_string();
        if (dec != "allow" && dec != "readonly" && dec != "require_approval" && dec != "deny") {
            v.reason = "Safety gate returned unknown decision '" + dec + "' (fail-closed).";
            return v;
        }
        v.ok = true;
        v.decision = dec;
        v.reason = reason;
        return v;
    } catch (const std::exception& e) {
        v.reason = std::string("Safety gate returned invalid JSON (fail-closed): ") + e.what();
        return v;
    }
#endif
}

SafetyGateVerdict ToolRuntime::evaluate_safety_gate(const std::string& name,
                                                    const JsonObject& args,
                                                    const std::string& category) const {
    return run_safety_gate_process(
        cfg_.safety_gate_path, name, args, cfg_.tools_workdir, category, cfg_.safety_gate_timeout_ms);
}

namespace {
std::string paste_key(const std::string& name, const JsonObject& args) {
    return name + "\n" + JsonValue(args).dump();
}
bool parse_tool_args_object(const JsonValue& v, JsonObject& out) {
    if (v.is_object()) {
        out = v.as_object();
        return true;
    }
    if (v.is_null()) {
        out.clear();
        return true;
    }
    if (v.is_string()) {
        const std::string s = trim_ascii(v.as_string());
        if (s.empty()) {
            out.clear();
            return true;
        }
        try {
            JsonValue parsed = JsonValue::parse(s);
            if (!parsed.is_object()) return false;
            out = parsed.as_object();
            return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}
uint64_t file_mtime_ns(const std::filesystem::path& p) {
    std::error_code ec;
    auto ft = std::filesystem::last_write_time(p, ec);
    return ec ? 0 : static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
}
constexpr std::chrono::seconds kPasteTtl{30};
} // namespace

void ToolRuntime::speculate_readonly_tool(const std::string& name, const JsonValue& arguments_val) {
    if (!is_speculatable_readonly_tool(name)) {
        paste_rejected_unsafe_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!cfg_.enable_speculative_tools) return;
    JsonObject args;
    if (!parse_tool_args_object(arguments_val, args)) return;
    const std::string key = paste_key(name, args);
    const auto now = std::chrono::steady_clock::now();
    uint64_t epoch = 0;
    {
        std::lock_guard<std::mutex> lk(paste_mu_);
        epoch = mutation_epoch_.load(std::memory_order_acquire);
        auto it = paste_cache_.find(key);
        if (it != paste_cache_.end() && it->second.epoch == epoch && (now - it->second.created) < kPasteTtl) {
            return;
        }
        if (paste_cache_.size() >= 64) {
            auto oldest = paste_cache_.begin();
            for (auto jt = paste_cache_.begin(); jt != paste_cache_.end(); ++jt) {
                if (jt->second.created < oldest->second.created) oldest = jt;
            }
            paste_cache_.erase(oldest);
        }
        PasteEntry e;
        e.epoch = epoch;
        e.in_flight = true;
        e.created = now;
        paste_cache_[key] = std::move(e);
    }
    const bool queued = enqueue_spec_task([this, name, args, key, epoch]() {
        ToolExecutionResult res = dispatch_tool_object(name, args);
        std::lock_guard<std::mutex> lk(paste_mu_);
        auto it = paste_cache_.find(key);
        if (it == paste_cache_.end() || it->second.epoch != epoch) {
            paste_cv_.notify_all();
            return;
        }
        const bool cacheable = (mutation_epoch_.load(std::memory_order_acquire) == epoch) &&
                               (res.ok || (name != "web_fetch" && name != "web_search"));
        if (cacheable) {
            it->second.in_flight = false;
            it->second.ready = true;
            it->second.result = std::move(res);
            it->second.ready_tp = std::chrono::steady_clock::now();
        } else {
            paste_cache_.erase(it);
        }
        paste_cv_.notify_all();
    });
    if (queued) {
        paste_enqueued_.fetch_add(1, std::memory_order_relaxed);
    } else {
        std::lock_guard<std::mutex> lk(paste_mu_);
        auto it = paste_cache_.find(key);
        if (it != paste_cache_.end() && it->second.in_flight && it->second.epoch == epoch) paste_cache_.erase(it);
    }
}

bool ToolRuntime::wait_for_speculated_result(const std::string& name,
                                             const JsonValue& arguments_val,
                                             uint32_t max_wait_ms,
                                             ToolExecutionResult& out) {
    JsonObject args;
    if (!parse_tool_args_object(arguments_val, args)) return false;
    const std::string key = paste_key(name, args);
    std::unique_lock<std::mutex> lk(paste_mu_);
    auto settled = [&]() {
        auto it = paste_cache_.find(key);
        return it == paste_cache_.end() || !it->second.in_flight;
    };
    paste_cv_.wait_for(lk, std::chrono::milliseconds(max_wait_ms), settled);
    auto it = paste_cache_.find(key);
    if (it == paste_cache_.end() || !it->second.ready ||
        it->second.epoch != mutation_epoch_.load(std::memory_order_acquire)) {
        return false;
    }
    out = it->second.result;
    return true;
}

void ToolRuntime::speculate_swan_path(const std::string& candidate_path) {
    if (!cfg_.enable_speculative_tools || !cfg_.enable_local_tools || candidate_path.empty() ||
        candidate_path.size() > 512) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(swan_mu_);
        if (!swan_inflight_.insert(candidate_path).second) return;
    }
    const bool queued = enqueue_spec_task([this, candidate_path]() {
        struct Done {
            ToolRuntime* self;
            const std::string& p;
            ~Done() {
                std::lock_guard<std::mutex> lk(self->swan_mu_);
                self->swan_inflight_.erase(p);
            }
        } done{this, candidate_path};

        const uint64_t start_epoch = mutation_epoch_.load(std::memory_order_acquire);
        std::string err;
        std::filesystem::path target = resolve_jailed_path(cfg_.tools_workdir, candidate_path, err);
        if (target.empty()) return;
        std::error_code ec;
        if (std::filesystem::is_directory(target, ec)) {
            JsonObject a;
            a["path"] = candidate_path;
            speculate_readonly_tool("list_dir", JsonValue(std::move(a)));
            return;
        }
        if (!std::filesystem::is_regular_file(target, ec)) return;
        const uint64_t sz = std::filesystem::file_size(target, ec);
        if (ec || sz > 2ULL * 1024 * 1024) return;
        std::ifstream ifs(target, std::ios::binary);
        if (!ifs.good()) return;
        char probe[4096];
        ifs.read(probe, sizeof(probe));
        const std::streamsize nread = ifs.gcount();
        if (nread > 0 && contains_nul_byte(std::string_view(probe, static_cast<size_t>(nread)))) return;
        ifs.clear();
        ifs.seekg(0);
        auto sw = std::make_shared<SwanFile>();
        sw->canonical_path = target.string();
        sw->mtime_ns = file_mtime_ns(target);
        sw->file_size = sz;
        std::string line;
        size_t bytes = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bytes += line.size() + 32;
            sw->lines.push_back(line);
        }
        sw->approx_bytes = bytes;
        // The file must still match what was stat'ed before reading.
        if (file_mtime_ns(target) != sw->mtime_ns) return;
        std::lock_guard<std::mutex> lk(swan_mu_);
        if (mutation_epoch_.load(std::memory_order_acquire) != start_epoch) return;
        sw->epoch = start_epoch;
        sw->last_used_tick = ++swan_tick_;
        auto old = swan_cache_.find(sw->canonical_path);
        if (old != swan_cache_.end()) {
            swan_bytes_ -= std::min(swan_bytes_, old->second->approx_bytes);
            swan_cache_.erase(old);
        }
        while (!swan_cache_.empty() && (swan_cache_.size() >= 32 || swan_bytes_ + sw->approx_bytes > (16ULL << 20))) {
            auto victim = swan_cache_.begin();
            for (auto it = swan_cache_.begin(); it != swan_cache_.end(); ++it) {
                if (it->second->last_used_tick < victim->second->last_used_tick) victim = it;
            }
            swan_bytes_ -= std::min(swan_bytes_, victim->second->approx_bytes);
            swan_cache_.erase(victim);
        }
        swan_bytes_ += sw->approx_bytes;
        swan_cache_[sw->canonical_path] = sw;
        swan_prefetches_.fetch_add(1, std::memory_order_relaxed);
    });
    if (!queued) {
        std::lock_guard<std::mutex> lk(swan_mu_);
        swan_inflight_.erase(candidate_path);
    }
}

std::shared_ptr<const ToolRuntime::SwanFile> ToolRuntime::swan_lookup(const std::filesystem::path& target) {
    if (!cfg_.enable_speculative_tools) return nullptr;
    std::lock_guard<std::mutex> lk(swan_mu_);
    if (swan_cache_.empty()) return nullptr;
    auto it = swan_cache_.find(target.string());
    if (it == swan_cache_.end()) return nullptr;
    std::error_code ec;
    const uint64_t sz = std::filesystem::file_size(target, ec);
    if (ec || it->second->epoch != mutation_epoch_.load(std::memory_order_acquire) ||
        it->second->file_size != sz || it->second->mtime_ns != file_mtime_ns(target)) {
        return nullptr;
    }
    it->second->last_used_tick = ++swan_tick_;
    return it->second;
}

std::vector<ToolDefinition> ToolRuntime::build_builtin_definitions() const {
    std::vector<ToolDefinition> defs;

    const bool web_ok = cfg_.enable_web_tools;
    const std::string web_reason = web_ok ? "" : "Web tools disabled (--no-web-tools)";
    {
        ToolDefinition d;
        d.name = "web_search";
        d.display_name = "Web Search";
        d.description = "Search the web for recent facts, documentation, or URLs and return titles, links, and snippets.";
        d.category = "web";
        d.source = "builtin";
        d.requires_approval = false;
        d.enabled = web_ok;
        d.disabled_reason = web_reason;
        d.parameters = make_schema_obj(
            {{"query", prop_str("Search query keywords")},
             {"max_results", prop_int("Maximum number of search results (1-10, default 5)")}},
            {"query"});
        defs.push_back(std::move(d));
    }
    {
        ToolDefinition d;
        d.name = "web_fetch";
        d.display_name = "Web Fetch";
        d.description = "Fetch a public http(s) web page and extract clean readable text (SSRF-guarded).";
        d.category = "web";
        d.source = "builtin";
        d.requires_approval = false;
        d.enabled = web_ok;
        d.disabled_reason = web_reason;
        d.parameters = make_schema_obj(
            {{"url", prop_str("Public http:// or https:// URL to fetch")},
             {"max_chars", prop_int("Maximum characters to return (default 12000)")},
             {"raw", prop_bool("If true, return raw response text instead of stripping HTML")}},
            {"url"});
        defs.push_back(std::move(d));
    }

    const bool local_ok = cfg_.enable_local_tools;
    const std::string local_reason = local_ok ? "" : "Start Phollama serve with --enable-local-tools or --tools-workdir <dir>";
    {
        ToolDefinition d;
        d.name = "list_dir";
        d.display_name = "List Directory";
        d.description = "List files and subdirectories inside the allowed workspace directory.";
        d.category = "local_read";
        d.source = "builtin";
        d.requires_approval = false;
        d.enabled = local_ok;
        d.disabled_reason = local_reason;
        d.parameters = make_schema_obj(
            {{"path", prop_str("Relative path inside workspace (default '.')")},
             {"max_entries", prop_int("Maximum entries to list (default 200)")}},
            {});
        defs.push_back(std::move(d));
    }
    {
        ToolDefinition d;
        d.name = "read_file";
        d.display_name = "Read File";
        d.description = "Read a UTF-8/text file inside the workspace with line numbers.";
        d.category = "local_read";
        d.source = "builtin";
        d.requires_approval = false;
        d.enabled = local_ok;
        d.disabled_reason = local_reason;
        d.parameters = make_schema_obj(
            {{"path", prop_str("Path to file inside workspace")},
             {"start_line", prop_int("1-based starting line number (default 1)")},
             {"end_line", prop_int("1-based ending line number inclusive (0 = read up to 400 lines)")}},
            {"path"});
        defs.push_back(std::move(d));
    }
    {
        ToolDefinition d;
        d.name = "search_files";
        d.display_name = "Search Files";
        d.description = "Search for a text substring across text files in the workspace.";
        d.category = "local_read";
        d.source = "builtin";
        d.requires_approval = false;
        d.enabled = local_ok;
        d.disabled_reason = local_reason;
        d.parameters = make_schema_obj(
            {{"pattern", prop_str("Substring to search for")},
             {"path", prop_str("Subdirectory or file inside workspace (default '.')")},
             {"max_matches", prop_int("Maximum matches to return (default 50)")},
             {"case_sensitive", prop_bool("Match exact case (default false)")}},
            {"pattern"});
        defs.push_back(std::move(d));
    }
    {
        ToolDefinition d;
        d.name = "write_file";
        d.display_name = "Write File";
        d.description = "Create, overwrite, or append to a file inside the workspace (requires user approval).";
        d.category = "local_write";
        d.source = "builtin";
        d.requires_approval = true;
        d.enabled = local_ok;
        d.disabled_reason = local_reason;
        d.parameters = make_schema_obj(
            {{"path", prop_str("Destination path inside workspace")},
             {"content", prop_str("Text content to write")},
             {"append", prop_bool("Append instead of overwriting (default false)")}},
            {"path", "content"});
        defs.push_back(std::move(d));
    }
    {
        ToolDefinition d;
        d.name = "edit_file";
        d.display_name = "Edit File";
        d.description = "Replace exact text inside a workspace file (requires user approval).";
        d.category = "local_write";
        d.source = "builtin";
        d.requires_approval = true;
        d.enabled = local_ok;
        d.disabled_reason = local_reason;
        d.parameters = make_schema_obj(
            {{"path", prop_str("Path to file inside workspace")},
             {"old_text", prop_str("Exact existing text to replace")},
             {"new_text", prop_str("Replacement text")},
             {"replace_all", prop_bool("Replace all occurrences (default false)")}},
            {"path", "old_text", "new_text"});
        defs.push_back(std::move(d));
    }

    const bool shell_ok = cfg_.enable_local_tools && cfg_.enable_shell_tool;
    const std::string shell_reason = shell_ok
                                         ? ""
                                         : (local_ok ? "Shell tool disabled (--no-shell-tool)" : local_reason);
    {
        ToolDefinition d;
        d.name = "run_shell";
        d.display_name = "Run Shell";
        d.description = "Execute a shell command inside the workspace with timeout protection (requires user approval).";
        d.category = "local_exec";
        d.source = "builtin";
        d.requires_approval = true;
        d.enabled = shell_ok;
        d.disabled_reason = shell_reason;
        d.parameters = make_schema_obj(
            {{"command", prop_str("Shell command to execute")},
             {"cwd", prop_str("Working directory inside workspace (default '.')")},
             {"timeout_ms", prop_int("Timeout in milliseconds (clamped to server max)")}},
            {"command"});
        defs.push_back(std::move(d));
    }

    const bool cu_ok = cfg_.enable_computer_use;
    const std::string cu_reason = cu_ok
                                      ? ""
                                      : "Disabled on server (use PhollamaDesktop or pass --enable-computer-use)";
    {
        ToolDefinition d;
        d.name = "computer_inspect";
        d.display_name = "Computer Inspect";
        d.description = "Read-only desktop inspection: call list_windows to find window pid/window_id, ax_tree(pid=...) to inspect controls and readouts, screenshot for visual state, status for permissions, or cursor_position.";
        d.category = "computer_use";
        d.source = "builtin";
        d.requires_approval = false;
        d.enabled = cu_ok;
        d.disabled_reason = cu_reason;
        d.parameters = computer_use::computer_inspect_parameters_schema();
        defs.push_back(std::move(d));
    }
    {
        ToolDefinition d;
        d.name = "computer";
        d.display_name = "Computer Control";
        d.description = "Native desktop GUI control. Prefer list_windows -> ax_tree(pid) -> computer(action='batch', pid=..., include_screenshot=false, actions=[...]) for multi-step flows (such as calculator clicks or focus_window + type). Use left_click with target (element label) or coordinate + coordinate_space='screen'.";
        d.category = "computer_use";
        d.source = "builtin";
        d.requires_approval = true;
        d.enabled = cu_ok;
        d.disabled_reason = cu_reason;
        d.parameters = computer_use::computer_control_parameters_schema();
        defs.push_back(std::move(d));
    }
    return defs;
}

JsonValue ToolRuntime::list_tools_json() const {
    JsonObject caps;
    caps["web_tools"] = cfg_.enable_web_tools;
    caps["web_search_backend"] = cfg_.web_search_url.empty() ? "duckduckgo_html" : "custom_searxng";
    caps["local_tools"] = cfg_.enable_local_tools;
    caps["shell_tool"] = (cfg_.enable_local_tools && cfg_.enable_shell_tool);
    caps["computer_use"] = cfg_.enable_computer_use;
    caps["tools_workdir"] = cfg_.enable_local_tools ? cfg_.tools_workdir : "";
    caps["mcp"] = cfg_.enable_mcp;
    caps["mcp_stdio"] = (cfg_.enable_mcp && cfg_.enable_mcp_stdio);
    caps["tool_timeout_ms"] = static_cast<int64_t>(cfg_.tool_timeout_ms);
    caps["tool_max_output_bytes"] = static_cast<int64_t>(cfg_.tool_max_output_bytes);
    caps["speculative_tools"] = cfg_.enable_speculative_tools;
    caps["entity_grounding"] = cfg_.enable_entity_grounding;

    JsonArray tools_arr;
    auto push_def = [&](const ToolDefinition& d) {
        JsonObject o;
        o["name"] = d.name;
        o["display_name"] = d.display_name;
        o["description"] = d.description;
        o["category"] = d.category;
        o["source"] = d.source;
        o["requires_approval"] = d.requires_approval;
        o["read_only"] = !d.requires_approval;
        o["enabled"] = d.enabled;
        o["disabled_reason"] = d.disabled_reason;
        o["parameters"] = d.parameters;
        tools_arr.emplace_back(std::move(o));
    };

    for (const auto& d : build_builtin_definitions()) {
        push_def(d);
    }
    if (cfg_.enable_mcp) {
        for (const auto& mt : mcp_->all_tools()) {
            ToolDefinition d;
            d.name = mt.exposed_name;
            d.display_name = mt.original_name;
            d.description = mt.description;
            d.category = "mcp";
            d.source = "mcp:" + mt.server_id;
            d.requires_approval = !mt.read_only;
            d.enabled = true;
            d.parameters = mt.input_schema;
            push_def(d);
        }
    }

    JsonObject root;
    root["capabilities"] = std::move(caps);
    root["tools"] = std::move(tools_arr);
    root["mcp_servers"] = list_mcp_servers_json();
    {
        const SpeculativeToolStats ss = speculative_stats();
        JsonObject so;
        so["paste_enqueued"] = static_cast<int64_t>(ss.paste_enqueued);
        so["paste_hits"] = static_cast<int64_t>(ss.paste_hits);
        so["paste_rejected_unsafe"] = static_cast<int64_t>(ss.paste_rejected_unsafe);
        so["swan_prefetches"] = static_cast<int64_t>(ss.swan_prefetches);
        so["swan_hits"] = static_cast<int64_t>(ss.swan_hits);
        so["kv_pre_prefills"] = static_cast<int64_t>(ss.kv_pre_prefills);
        so["kv_pre_prefill_aborts"] = static_cast<int64_t>(ss.kv_pre_prefill_aborts);
        root["speculative_stats"] = std::move(so);
    }
    return JsonValue(std::move(root));
}

JsonValue ToolRuntime::list_mcp_servers_json() const {
    JsonArray arr;
    if (cfg_.enable_mcp) {
        for (const auto& st : mcp_->list_servers()) {
            arr.emplace_back(server_status_to_json(st));
        }
    }
    return JsonValue(std::move(arr));
}

McpServerStatus ToolRuntime::add_mcp_server(const JsonValue& body) {
    if (!cfg_.enable_mcp) {
        throw std::runtime_error("MCP support is disabled (--no-mcp)");
    }
    if (!body.is_object()) {
        throw std::runtime_error("MCP server payload must be a JSON object");
    }
    McpServerConfig cfg;
    cfg.id = body.at_or_null("id").as_string();
    cfg.name = body.at_or_null("name").as_string();
    cfg.transport = body.at_or_null("transport").as_string();
    cfg.url = body.at_or_null("url").as_string();
    cfg.command = body.at_or_null("command").as_string();
    if (body.at_or_null("timeout_ms").is_number()) {
        cfg.timeout_ms = static_cast<uint32_t>(std::max<int64_t>(1000, body.at_or_null("timeout_ms").as_int(30000)));
    } else {
        cfg.timeout_ms = cfg_.tool_timeout_ms;
    }
    if (body.at_or_null("headers").is_object()) {
        for (const auto& [k, v] : body.at_or_null("headers").as_object()) {
            if (v.is_string()) cfg.headers[k] = v.as_string();
        }
    }
    if (body.at_or_null("args").is_array()) {
        for (const auto& a : body.at_or_null("args").as_array()) {
            if (a.is_string()) cfg.args.push_back(a.as_string());
        }
    }
    if (body.at_or_null("env").is_object()) {
        for (const auto& [k, v] : body.at_or_null("env").as_object()) {
            if (v.is_string()) cfg.env[k] = v.as_string();
        }
    }
    return mcp_->add_server(std::move(cfg));
}

McpServerStatus ToolRuntime::refresh_mcp_server(const std::string& id) {
    if (!cfg_.enable_mcp) {
        throw std::runtime_error("MCP support is disabled (--no-mcp)");
    }
    return mcp_->refresh_server(id);
}

bool ToolRuntime::remove_mcp_server(const std::string& id) {
    if (!cfg_.enable_mcp) return false;
    return mcp_->remove_server(id);
}

ToolExecutionResult ToolRuntime::execute_tool(const std::string& name, const JsonValue& arguments_val) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    JsonObject args;
    if (arguments_val.is_object()) {
        args = arguments_val.as_object();
    } else if (arguments_val.is_string()) {
        std::string s = trim_ascii(arguments_val.as_string());
        if (!s.empty()) {
            try {
                JsonValue parsed = JsonValue::parse(s);
                if (!parsed.is_object()) {
                    return {false, "", "Tool arguments JSON must be an object", 400, elapsed(), false};
                }
                args = parsed.as_object();
            } catch (const std::exception& e) {
                return {false, "", std::string("Invalid tool arguments JSON: ") + e.what(), 400, elapsed(), false};
            }
        }
    } else if (!arguments_val.is_null()) {
        return {false, "", "'arguments' must be a JSON object or JSON string", 400, elapsed(), false};
    }

    if (!is_speculatable_readonly_tool(name)) {
        // Any tool that might mutate state bumps the mutation epoch before and after it runs, so a
        // speculative result computed before (or during) the mutation can never be served after it.
        invalidate_speculative_caches();
        ToolExecutionResult r = dispatch_tool_object(name, args);
        invalidate_speculative_caches();
        EntityGroundingCache::instance().clear();
        return r;
    }

    if (cfg_.enable_speculative_tools) {
        const std::string key = paste_key(name, args);
        std::unique_lock<std::mutex> lk(paste_mu_);
        const uint64_t epoch = mutation_epoch_.load(std::memory_order_acquire);
        auto it = paste_cache_.find(key);
        const auto now = std::chrono::steady_clock::now();
        if (it != paste_cache_.end() && it->second.epoch == epoch && (now - it->second.created) < kPasteTtl) {
            if (it->second.in_flight) {
                paste_cv_.wait_for(lk, std::chrono::milliseconds(cfg_.tool_timeout_ms > 0 ? cfg_.tool_timeout_ms : 30000),
                                   [&]() {
                                       auto jt = paste_cache_.find(key);
                                       return jt == paste_cache_.end() || !jt->second.in_flight;
                                   });
                it = paste_cache_.find(key);
            }
            if (it != paste_cache_.end() && it->second.ready && it->second.epoch == epoch &&
                mutation_epoch_.load(std::memory_order_acquire) == epoch &&
                (std::chrono::steady_clock::now() - it->second.ready_tp) < kPasteTtl) {
                paste_hits_.fetch_add(1, std::memory_order_relaxed);
                return it->second.result;
            }
        }
    }
    return dispatch_tool_object(name, args);
}

ToolExecutionResult ToolRuntime::dispatch_tool_object(const std::string& name, const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    if (!cfg_.safety_gate_path.empty()) {
        std::string cat = "unknown";
        if (name == "web_fetch" || name == "web_search") cat = "web";
        else if (name == "read_file" || name == "list_dir" || name == "search_files") cat = "local_read";
        else if (name == "write_file" || name == "edit_file") cat = "local_write";
        else if (name == "run_shell") cat = "local_exec";
        else if (computer_use::is_computer_use_tool_name(name)) cat = "computer_use";
        else if (cfg_.enable_mcp && mcp_->has_tool(name)) cat = "mcp";

        bool approved = false;
        if (auto ap = args.find("_approved"); ap != args.end() && ap->second.as_bool(false)) {
            approved = true;
        }
        SafetyGateVerdict verdict = evaluate_safety_gate(name, args, cat);
        if (!verdict.ok || verdict.decision == "deny") {
            return {false, "", "Blocked by safety gate: " + (verdict.reason.empty() ? "deny" : verdict.reason), 403, elapsed(), false};
        }
        if (verdict.decision == "require_approval" && !approved) {
            return {false, "", "approval_required: " + (verdict.reason.empty() ? "explicit approval required" : verdict.reason), 403, elapsed(), false};
        }
    }

    if (name == "web_fetch") return exec_web_fetch(args);
    if (name == "web_search") return exec_web_search(args);
    if (name == "list_dir") return exec_list_dir(args);
    if (name == "read_file") return exec_read_file(args);
    if (name == "search_files") return exec_search_files(args);
    if (name == "write_file") return exec_write_file(args);
    if (name == "edit_file") return exec_edit_file(args);
    if (name == "run_shell") return exec_run_shell(args);
    if (computer_use::is_computer_use_tool_name(name)) {
        if (!cfg_.enable_computer_use) {
            return {false, "", "Computer Use is disabled on server (use PhollamaDesktop or pass --enable-computer-use)", 403, elapsed(), false};
        }
        auto cu = computer_use::shared_computer_use_driver().execute_tool(name, JsonValue(args));
        ToolExecutionResult out;
        out.ok = cu.ok;
        out.content = std::move(cu.content);
        out.error = std::move(cu.error);
        out.http_status = 200;
        out.duration_ms = cu.duration_ms;
        out.truncated = false;
        for (auto& img : cu.images) {
            out.images.push_back({std::move(img.mime_type), std::move(img.data_base64)});
        }
        return out;
    }

    if (cfg_.enable_mcp && mcp_->has_tool(name)) {
        auto r = mcp_->call_tool(name, args);
        ToolExecutionResult out;
        out.ok = r.ok;
        out.content = std::move(r.content);
        out.error = std::move(r.error);
        out.http_status = 200;
        out.duration_ms = r.duration_ms;
        out.truncated = r.truncated;
        for (auto& img : r.images) {
            out.images.push_back({std::move(img.mime_type), std::move(img.data_base64)});
        }
        return out;
    }

    return {false, "", "Unknown tool: " + name, 404, elapsed(), false};
}

ToolExecutionResult ToolRuntime::exec_web_fetch(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_web_tools) {
        return {false, "", "Web tools are disabled (--no-web-tools)", 403, elapsed(), false};
    }
    auto it = args.find("url");
    std::string url = (it != args.end()) ? trim_ascii(it->second.as_string()) : "";
    if (url.empty()) {
        return {false, "", "Missing required argument 'url'", 400, elapsed(), false};
    }
    std::string ssrf_err;
    if (!validate_public_http_url(url, ssrf_err, cfg_.allow_private_web_urls_for_test)) {
        return {false, "", ssrf_err, 403, elapsed(), false};
    }
#ifndef PHOLLAMA_HAS_CURL
    return {false, "", "web_fetch requires libcurl (PHOLLAMA_HAS_CURL)", 200, elapsed(), false};
#else
    size_t max_chars = 12000;
    if (auto mc = args.find("max_chars"); mc != args.end() && mc->second.is_number()) {
        max_chars = static_cast<size_t>(std::clamp<int64_t>(mc->second.as_int(12000), 256, static_cast<int64_t>(cfg_.tool_max_output_bytes)));
    }
    max_chars = std::min(max_chars, cfg_.tool_max_output_bytes);
    bool raw = false;
    if (auto rw = args.find("raw"); rw != args.end()) {
        raw = rw->second.as_bool(false);
    }

    try {
        auto resp = perform_http_get_with_ssrf_guard(url, cfg_.tool_timeout_ms, true, cfg_.allow_private_web_urls_for_test);
        std::string title;
        std::string body_text;
        bool is_html = (to_lower_ascii(resp.content_type).find("html") != std::string::npos) ||
                       (find_ci(resp.body.substr(0, std::min<size_t>(512, resp.body.size())), "<html") != std::string_view::npos);
        if (!raw && is_html) {
            body_text = html_to_readable_text(resp.body, &title);
        } else {
            body_text = std::move(resp.body);
        }
        std::ostringstream oss;
        oss << "URL: " << resp.final_url << "\n";
        oss << "HTTP Status: " << resp.status << "\n";
        if (!title.empty()) oss << "Title: " << title << "\n";
        oss << "\n" << body_text;
        std::string out = oss.str();
        bool truncated = false;
        if (out.size() > max_chars) {
            out.resize(max_chars);
            truncated = true;
        }
        return {resp.status >= 200 && resp.status < 400, std::move(out), "", 200, elapsed(), truncated};
    } catch (const std::exception& e) {
        return {false, "", e.what(), 200, elapsed(), false};
    }
#endif
}

ToolExecutionResult ToolRuntime::exec_web_search(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_web_tools) {
        return {false, "", "Web tools are disabled (--no-web-tools)", 403, elapsed(), false};
    }
    auto it = args.find("query");
    std::string query = (it != args.end()) ? trim_ascii(it->second.as_string()) : "";
    if (query.empty()) {
        return {false, "", "Missing required argument 'query'", 400, elapsed(), false};
    }
    size_t max_results = 5;
    if (auto mr = args.find("max_results"); mr != args.end() && mr->second.is_number()) {
        max_results = static_cast<size_t>(std::clamp<int64_t>(mr->second.as_int(5), 1, 10));
    }

#ifndef PHOLLAMA_HAS_CURL
    (void)max_results;
    return {false, "", "web_search requires libcurl (PHOLLAMA_HAS_CURL)", 200, elapsed(), false};
#else
    try {
        JsonArray results;
        if (!cfg_.web_search_url.empty()) {
            std::string sep = (cfg_.web_search_url.find('?') == std::string::npos) ? "?" : "&";
            std::string search_url = cfg_.web_search_url + sep + "q=" + url_encode(query) + "&format=json";
            auto resp = perform_http_get_with_ssrf_guard(search_url, cfg_.tool_timeout_ms, false, true);
            if (resp.status < 200 || resp.status >= 300) {
                throw std::runtime_error("Search endpoint returned HTTP " + std::to_string(resp.status));
            }
            JsonValue j = JsonValue::parse(resp.body);
            const JsonValue& arr = j.at_or_null("results");
            if (arr.is_array()) {
                for (const auto& r : arr.as_array()) {
                    if (!r.is_object()) continue;
                    if (results.size() >= max_results) break;
                    JsonObject item;
                    item["title"] = r.at_or_null("title").as_string();
                    item["url"] = r.at_or_null("url").as_string();
                    std::string snip = r.at_or_null("content").as_string();
                    if (snip.empty()) snip = r.at_or_null("snippet").as_string();
                    item["snippet"] = std::move(snip);
                    results.emplace_back(std::move(item));
                }
            }
        } else {
            std::string ddg_url = "https://html.duckduckgo.com/html/?q=" + url_encode(query);
            auto resp = perform_http_get_with_ssrf_guard(ddg_url, cfg_.tool_timeout_ms, true, cfg_.allow_private_web_urls_for_test);
            if (resp.status < 200 || resp.status >= 300) {
                throw std::runtime_error("DuckDuckGo search returned HTTP " + std::to_string(resp.status));
            }
            results = parse_duckduckgo_html_results(resp.body, max_results);
        }

        JsonObject out;
        out["query"] = query;
        out["count"] = static_cast<int64_t>(results.size());
        out["results"] = std::move(results);
        std::string dumped = JsonValue(std::move(out)).dump(2);
        bool truncated = false;
        if (dumped.size() > cfg_.tool_max_output_bytes) {
            dumped.resize(cfg_.tool_max_output_bytes);
            truncated = true;
        }
        return {true, std::move(dumped), "", 200, elapsed(), truncated};
    } catch (const std::exception& e) {
        return {false, "", e.what(), 200, elapsed(), false};
    }
#endif
}

ToolExecutionResult ToolRuntime::exec_list_dir(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_local_tools) {
        return {false, "", "Local workspace tools are disabled; start with --enable-local-tools", 403, elapsed(), false};
    }

    std::string rel = ".";
    if (auto it = args.find("path"); it != args.end() && it->second.is_string() && !it->second.as_string().empty()) {
        rel = it->second.as_string();
    }
    size_t max_entries = 200;
    if (auto it = args.find("max_entries"); it != args.end() && it->second.is_number()) {
        max_entries = static_cast<size_t>(std::clamp<int64_t>(it->second.as_int(200), 1, 1000));
    }

    std::string err;
    std::filesystem::path target = resolve_jailed_path(cfg_.tools_workdir, rel, err);
    if (target.empty()) {
        return {false, "", err, 403, elapsed(), false};
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(target, ec)) {
        return {false, "", "Not a directory: " + rel, 200, elapsed(), false};
    }

    struct EntryRow {
        bool is_dir = false;
        std::string name;
        uint64_t size = 0;
        bool is_symlink = false;
    };
    std::vector<EntryRow> rows;
    for (const auto& de : std::filesystem::directory_iterator(target, std::filesystem::directory_options::skip_permission_denied, ec)) {
        EntryRow r;
        r.name = de.path().filename().string();
        r.is_symlink = de.is_symlink(ec);
        r.is_dir = !r.is_symlink && de.is_directory(ec);
        if (!r.is_dir && !r.is_symlink) {
            r.size = de.file_size(ec);
            if (ec) r.size = 0;
        }
        rows.push_back(std::move(r));
        if (rows.size() >= max_entries * 2) break;
    }
    std::sort(rows.begin(), rows.end(), [](const EntryRow& a, const EntryRow& b) {
        if (a.is_dir != b.is_dir) return a.is_dir > b.is_dir;
        return a.name < b.name;
    });

    bool truncated = rows.size() > max_entries;
    if (truncated) rows.resize(max_entries);

    std::ostringstream oss;
    std::filesystem::path root = std::filesystem::weakly_canonical(cfg_.tools_workdir, ec);
    oss << "Directory: " << make_relative_display(root, target) << "\n";
    for (const auto& r : rows) {
        if (r.is_symlink) oss << "[symlink] " << r.name << "\n";
        else if (r.is_dir) oss << "[dir]     " << r.name << "/\n";
        else oss << "[file]    " << r.name << " (" << r.size << " B)\n";
    }
    std::string out = oss.str();
    if (out.size() > cfg_.tool_max_output_bytes) {
        out.resize(cfg_.tool_max_output_bytes);
        truncated = true;
    }
    return {true, std::move(out), "", 200, elapsed(), truncated};
}

ToolExecutionResult ToolRuntime::exec_read_file(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_local_tools) {
        return {false, "", "Local workspace tools are disabled; start with --enable-local-tools", 403, elapsed(), false};
    }

    auto it = args.find("path");
    std::string rel = (it != args.end()) ? it->second.as_string() : "";
    if (rel.empty()) {
        return {false, "", "Missing required argument 'path'", 400, elapsed(), false};
    }

    std::string err;
    std::filesystem::path target = resolve_jailed_path(cfg_.tools_workdir, rel, err);
    if (target.empty()) {
        return {false, "", err, 403, elapsed(), false};
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(target, ec)) {
        return {false, "", "File does not exist or is not a regular file: " + rel, 200, elapsed(), false};
    }

    int64_t start_line = 1;
    if (auto sl = args.find("start_line"); sl != args.end() && sl->second.is_number()) {
        start_line = std::max<int64_t>(1, sl->second.as_int(1));
    }
    int64_t end_line = 0;
    if (auto el = args.find("end_line"); el != args.end() && el->second.is_number()) {
        end_line = el->second.as_int(0);
    }
    if (end_line <= 0) end_line = start_line + 399;
    if (end_line < start_line) end_line = start_line;

    if (auto sw = swan_lookup(target)) {
        std::ostringstream soss;
        bool struncated = false;
        for (size_t li = 0; li < sw->lines.size(); ++li) {
            const int64_t ln = static_cast<int64_t>(li) + 1;
            if (ln < start_line) continue;
            if (ln > end_line) {
                struncated = true;
                break;
            }
            std::string row = std::to_string(ln) + ": " + sw->lines[li] + "\n";
            if (soss.tellp() >= 0 && static_cast<size_t>(soss.tellp()) + row.size() > cfg_.tool_max_output_bytes) {
                struncated = true;
                break;
            }
            soss << row;
        }
        swan_hits_.fetch_add(1, std::memory_order_relaxed);
        return {true, soss.str(), "", 200, elapsed(), struncated};
    }

    std::ifstream ifs(target, std::ios::binary);
    if (!ifs.good()) {
        return {false, "", "Failed to open file: " + rel, 200, elapsed(), false};
    }
    char probe[4096];
    ifs.read(probe, sizeof(probe));
    std::streamsize nread = ifs.gcount();
    if (nread > 0 && contains_nul_byte(std::string_view(probe, static_cast<size_t>(nread)))) {
        return {false, "", "Cannot read binary file: " + rel, 200, elapsed(), false};
    }
    ifs.clear();
    ifs.seekg(0);

    std::ostringstream oss;
    std::string line;
    int64_t line_no = 0;
    bool truncated = false;
    while (std::getline(ifs, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line_no < start_line) continue;
        if (line_no > end_line) {
            truncated = true;
            break;
        }
        std::string row = std::to_string(line_no) + ": " + line + "\n";
        if (oss.tellp() >= 0 && static_cast<size_t>(oss.tellp()) + row.size() > cfg_.tool_max_output_bytes) {
            truncated = true;
            break;
        }
        oss << row;
    }
    return {true, oss.str(), "", 200, elapsed(), truncated};
}

ToolExecutionResult ToolRuntime::exec_search_files(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_local_tools) {
        return {false, "", "Local workspace tools are disabled; start with --enable-local-tools", 403, elapsed(), false};
    }

    auto pat_it = args.find("pattern");
    std::string pattern = (pat_it != args.end()) ? pat_it->second.as_string() : "";
    if (pattern.empty()) {
        return {false, "", "Missing required argument 'pattern'", 400, elapsed(), false};
    }
    std::string rel = ".";
    if (auto p_it = args.find("path"); p_it != args.end() && p_it->second.is_string() && !p_it->second.as_string().empty()) {
        rel = p_it->second.as_string();
    }
    size_t max_matches = 50;
    if (auto mm = args.find("max_matches"); mm != args.end() && mm->second.is_number()) {
        max_matches = static_cast<size_t>(std::clamp<int64_t>(mm->second.as_int(50), 1, 200));
    }
    bool case_sensitive = false;
    if (auto cs = args.find("case_sensitive"); cs != args.end()) {
        case_sensitive = cs->second.as_bool(false);
    }

    std::string err;
    std::filesystem::path target = resolve_jailed_path(cfg_.tools_workdir, rel, err);
    if (target.empty()) {
        return {false, "", err, 403, elapsed(), false};
    }

    std::error_code ec;
    std::filesystem::path root = std::filesystem::weakly_canonical(cfg_.tools_workdir, ec);
    std::ostringstream oss;
    size_t matches = 0;
    bool truncated = false;

    auto search_one_file = [&](const std::filesystem::path& fp) {
        if (matches >= max_matches) return;
        std::error_code fec;
        if (!std::filesystem::is_regular_file(fp, fec)) return;
        auto sz = std::filesystem::file_size(fp, fec);
        if (fec || sz > 2 * 1024 * 1024) return;

        if (auto sw = swan_lookup(fp)) {
            const std::string rel_name_sw = make_relative_display(root, fp);
            for (size_t li = 0; li < sw->lines.size(); ++li) {
                const std::string& line_sw = sw->lines[li];
                bool found_sw = case_sensitive
                                    ? (line_sw.find(pattern) != std::string::npos)
                                    : (find_ci(line_sw, pattern) != std::string_view::npos);
                if (!found_sw) continue;
                std::string snippet = line_sw;
                if (snippet.size() > 240) snippet.resize(240);
                std::string row = rel_name_sw + ":" + std::to_string(li + 1) + ": " + snippet + "\n";
                if (oss.tellp() >= 0 && static_cast<size_t>(oss.tellp()) + row.size() > cfg_.tool_max_output_bytes) {
                    truncated = true;
                    matches = max_matches;
                    break;
                }
                oss << row;
                ++matches;
                if (matches >= max_matches) {
                    truncated = true;
                    break;
                }
            }
            swan_hits_.fetch_add(1, std::memory_order_relaxed);
            return;
        }

        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs.good()) return;
        char probe[1024];
        ifs.read(probe, sizeof(probe));
        if (ifs.gcount() > 0 && contains_nul_byte(std::string_view(probe, static_cast<size_t>(ifs.gcount())))) {
            return;
        }
        ifs.clear();
        ifs.seekg(0);

        std::string rel_name = make_relative_display(root, fp);
        std::string line;
        int64_t line_no = 0;
        while (std::getline(ifs, line)) {
            ++line_no;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bool found = case_sensitive
                             ? (line.find(pattern) != std::string::npos)
                             : (find_ci(line, pattern) != std::string_view::npos);
            if (found) {
                std::string snippet = line;
                if (snippet.size() > 240) snippet.resize(240);
                std::string row = rel_name + ":" + std::to_string(line_no) + ": " + snippet + "\n";
                if (oss.tellp() >= 0 && static_cast<size_t>(oss.tellp()) + row.size() > cfg_.tool_max_output_bytes) {
                    truncated = true;
                    matches = max_matches;
                    return;
                }
                oss << row;
                ++matches;
                if (matches >= max_matches) {
                    truncated = true;
                    return;
                }
            }
        }
    };

    if (std::filesystem::is_regular_file(target, ec)) {
        search_one_file(target);
    } else if (std::filesystem::is_directory(target, ec)) {
        std::filesystem::recursive_directory_iterator it(
            target, std::filesystem::directory_options::skip_permission_denied, ec);
        for (std::filesystem::recursive_directory_iterator end; it != end && matches < max_matches; it.increment(ec)) {
            if (ec) { ec.clear(); continue; }
            if (it->is_symlink(ec)) {
                if (it->is_directory(ec)) it.disable_recursion_pending();
                continue;
            }
            if (it->is_directory(ec)) {
                std::string fn = it->path().filename().string();
                if (fn == ".git" || fn == "node_modules" || fn == "build" || fn == ".worktrees" || fn == "dist") {
                    it.disable_recursion_pending();
                }
                continue;
            }
            search_one_file(it->path());
        }
    } else {
        return {false, "", "Path does not exist: " + rel, 200, elapsed(), false};
    }

    std::string out = oss.str();
    if (out.empty()) out = "(no matches)";
    return {true, std::move(out), "", 200, elapsed(), truncated};
}

ToolExecutionResult ToolRuntime::exec_write_file(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_local_tools) {
        return {false, "", "Local workspace tools are disabled; start with --enable-local-tools", 403, elapsed(), false};
    }

    auto p_it = args.find("path");
    auto c_it = args.find("content");
    std::string rel = (p_it != args.end()) ? p_it->second.as_string() : "";
    if (rel.empty() || c_it == args.end() || !c_it->second.is_string()) {
        return {false, "", "write_file requires string 'path' and 'content'", 400, elapsed(), false};
    }
    const std::string& content = c_it->second.as_string();
    bool append = false;
    if (auto a_it = args.find("append"); a_it != args.end()) append = a_it->second.as_bool(false);

    std::string err;
    std::filesystem::path target = resolve_jailed_path(cfg_.tools_workdir, rel, err);
    if (target.empty()) {
        return {false, "", err, 403, elapsed(), false};
    }
    std::error_code ec;
    auto st = std::filesystem::symlink_status(target, ec);
    if (!ec && std::filesystem::is_symlink(st)) {
        return {false, "", "Refusing to write through symlink: " + rel, 403, elapsed(), false};
    }
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path(), ec);
        if (ec) {
            return {false, "", "Failed to create parent directories: " + ec.message(), 200, elapsed(), false};
        }
    }

    std::ios::openmode mode = std::ios::binary | (append ? std::ios::app : std::ios::trunc);
    std::ofstream ofs(target, mode);
    if (!ofs.good()) {
        return {false, "", "Failed to open file for writing: " + rel, 200, elapsed(), false};
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs.good()) {
        return {false, "", "Write failed for: " + rel, 200, elapsed(), false};
    }

    JsonObject out;
    out["path"] = rel;
    out["bytes_written"] = static_cast<int64_t>(content.size());
    out["append"] = append;
    return {true, JsonValue(std::move(out)).dump(2), "", 200, elapsed(), false};
}

ToolExecutionResult ToolRuntime::exec_edit_file(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_local_tools) {
        return {false, "", "Local workspace tools are disabled; start with --enable-local-tools", 403, elapsed(), false};
    }

    auto find_alias = [&args](std::initializer_list<const char*> keys) {
        for (const char* k : keys) {
            auto it = args.find(k);
            if (it != args.end() && it->second.is_string()) return it;
        }
        return args.end();
    };
    auto p_it = find_alias({"path", "file_path", "filepath", "target_file"});
    auto old_it = find_alias({"old_text", "old_string", "old_str", "Target", "target"});
    auto new_it = find_alias({"new_text", "new_string", "new_str", "Replacement", "replacement"});
    std::string rel = (p_it != args.end()) ? p_it->second.as_string() : "";
    if (rel.empty() || old_it == args.end() || new_it == args.end()) {
        return {false, "", "edit_file requires 'path', 'old_text', and 'new_text'", 400, elapsed(), false};
    }
    const std::string& old_text = old_it->second.as_string();
    const std::string& new_text = new_it->second.as_string();
    if (old_text.empty()) {
        return {false, "", "'old_text' must not be empty", 400, elapsed(), false};
    }
    bool replace_all = false;
    if (auto r_it = args.find("replace_all"); r_it != args.end()) replace_all = r_it->second.as_bool(false);

    std::string err;
    std::filesystem::path target = resolve_jailed_path(cfg_.tools_workdir, rel, err);
    if (target.empty()) {
        return {false, "", err, 403, elapsed(), false};
    }
    std::error_code ec;
    auto st = std::filesystem::symlink_status(target, ec);
    if (!ec && std::filesystem::is_symlink(st)) {
        return {false, "", "Refusing to edit symlink: " + rel, 403, elapsed(), false};
    }
    if (!std::filesystem::is_regular_file(target, ec)) {
        return {false, "", "File does not exist: " + rel, 200, elapsed(), false};
    }

    std::ifstream ifs(target, std::ios::binary);
    std::ostringstream iss;
    iss << ifs.rdbuf();
    std::string content = iss.str();
    ifs.close();
    if (contains_nul_byte(content)) {
        return {false, "", "Cannot edit binary file: " + rel, 200, elapsed(), false};
    }

    size_t count = 0;
    size_t pos = 0;
    while ((pos = content.find(old_text, pos)) != std::string::npos) {
        ++count;
        pos += old_text.size();
    }
    if (count == 0) {
        return {false, "", "Target 'old_text' not found in " + rel, 200, elapsed(), false};
    }
    if (count > 1 && !replace_all) {
        return {false, "", "Target 'old_text' matched " + std::to_string(count) + " times; set replace_all=true or provide more context", 200, elapsed(), false};
    }

    std::string updated;
    updated.reserve(content.size());
    pos = 0;
    size_t replaced = 0;
    while (true) {
        size_t hit = content.find(old_text, pos);
        if (hit == std::string::npos) {
            updated.append(content, pos, content.size() - pos);
            break;
        }
        updated.append(content, pos, hit - pos);
        updated.append(new_text);
        pos = hit + old_text.size();
        ++replaced;
        if (!replace_all) {
            updated.append(content, pos, content.size() - pos);
            break;
        }
    }

    std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        return {false, "", "Failed to write edited file: " + rel, 200, elapsed(), false};
    }
    ofs.write(updated.data(), static_cast<std::streamsize>(updated.size()));
    ofs.flush();
    if (!ofs.good()) {
        return {false, "", "Write failed for edited file: " + rel, 200, elapsed(), false};
    }

    JsonObject out;
    out["path"] = rel;
    out["replacements"] = static_cast<int64_t>(replaced);
    return {true, JsonValue(std::move(out)).dump(2), "", 200, elapsed(), false};
}

ToolExecutionResult ToolRuntime::exec_run_shell(const JsonObject& args) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (!cfg_.enable_local_tools || !cfg_.enable_shell_tool) {
        return {false, "", "Shell tool is disabled; start with --enable-local-tools (without --no-shell-tool)", 403, elapsed(), false};
    }

    auto cmd_it = args.find("command");
    std::string cmd = (cmd_it != args.end()) ? cmd_it->second.as_string() : "";
    if (trim_ascii(cmd).empty()) {
        return {false, "", "Missing required argument 'command'", 400, elapsed(), false};
    }
    std::string rel_cwd = ".";
    if (auto cwd_it = args.find("cwd"); cwd_it != args.end() && cwd_it->second.is_string() && !cwd_it->second.as_string().empty()) {
        rel_cwd = cwd_it->second.as_string();
    }
    std::string err;
    std::filesystem::path cwd_path = resolve_jailed_path(cfg_.tools_workdir, rel_cwd, err);
    if (cwd_path.empty()) {
        return {false, "", err, 403, elapsed(), false};
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(cwd_path, ec)) {
        return {false, "", "cwd is not a directory: " + rel_cwd, 200, elapsed(), false};
    }

    uint32_t max_tmo = cfg_.tool_timeout_ms > 0 ? cfg_.tool_timeout_ms : 30000;
    uint32_t req_tmo = max_tmo;
    if (auto t_it = args.find("timeout_ms"); t_it != args.end() && t_it->second.is_number()) {
        req_tmo = static_cast<uint32_t>(std::clamp<int64_t>(t_it->second.as_int(max_tmo), 200, max_tmo));
    }

#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE r_pipe = nullptr, w_pipe = nullptr;
    if (!::CreatePipe(&r_pipe, &w_pipe, &sa, 0)) {
        return {false, "", "CreatePipe failed", 200, elapsed(), false};
    }
    ::SetHandleInformation(r_pipe, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = w_pipe;
    si.hStdError = w_pipe;
    si.hStdInput = ::GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi{};
    std::string full_cmd = "cmd.exe /c " + cmd;
    BOOL ok = ::CreateProcessA(nullptr, full_cmd.data(), nullptr, nullptr, TRUE,
                               CREATE_NO_WINDOW, nullptr, cwd_path.string().c_str(), &si, &pi);
    ::CloseHandle(w_pipe);
    if (!ok) {
        ::CloseHandle(r_pipe);
        return {false, "", "CreateProcessA failed", 200, elapsed(), false};
    }
    std::string output;
    bool truncated = false;
    char buf[4096];
    DWORD read_n = 0;
    while (::ReadFile(r_pipe, buf, sizeof(buf), &read_n, nullptr) && read_n > 0) {
        if (output.size() < cfg_.tool_max_output_bytes) {
            size_t take = std::min<size_t>(read_n, cfg_.tool_max_output_bytes - output.size());
            output.append(buf, take);
            if (take < read_n) truncated = true;
        } else {
            truncated = true;
        }
    }
    ::CloseHandle(r_pipe);
    DWORD wait_rc = ::WaitForSingleObject(pi.hProcess, req_tmo);
    bool timed_out = (wait_rc == WAIT_TIMEOUT);
    if (timed_out) {
        ::TerminateProcess(pi.hProcess, 137);
        ::WaitForSingleObject(pi.hProcess, 2000);
    }
    DWORD exit_code = 1;
    ::GetExitCodeProcess(pi.hProcess, &exit_code);
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    JsonObject out;
    out["exit_code"] = static_cast<int64_t>(exit_code);
    out["timed_out"] = timed_out;
    out["truncated"] = truncated;
    out["output"] = std::move(output);
    return {!timed_out && exit_code == 0, JsonValue(std::move(out)).dump(2),
            timed_out ? "Command timed out" : "", 200, elapsed(), truncated};
#else
    int pfd[2] = {-1, -1};
    if (::pipe(pfd) != 0) {
        return {false, "", std::string("pipe() failed: ") + std::strerror(errno), 200, elapsed(), false};
    }

    int close_limit = 8192;
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        close_limit = static_cast<int>(std::clamp<rlim_t>(rl.rlim_cur, 256, 65536));
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pfd[0]);
        ::close(pfd[1]);
        return {false, "", std::string("fork() failed: ") + std::strerror(errno), 200, elapsed(), false};
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
        }
        ::dup2(pfd[1], STDOUT_FILENO);
        ::dup2(pfd[1], STDERR_FILENO);
        for (int fd = 3; fd < close_limit; ++fd) {
            ::close(fd);
        }
        if (::chdir(cwd_path.c_str()) != 0) {
            _exit(126);
        }
        const char* argv[] = {"/bin/sh", "-c", cmd.c_str(), nullptr};
        ::execv("/bin/sh", const_cast<char* const*>(argv));
        _exit(127);
    }

    ::setpgid(pid, pid);
    ::close(pfd[1]);
    (void)::fcntl(pfd[0], F_SETFD, FD_CLOEXEC);
    int fl = ::fcntl(pfd[0], F_GETFL, 0);
    if (fl >= 0) (void)::fcntl(pfd[0], F_SETFL, fl | O_NONBLOCK);

    std::string output;
    bool truncated = false;
    bool timed_out = false;
    bool pipe_eof = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(req_tmo);

    while (!pipe_eof) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            break;
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd fds{};
        fds.fd = pfd[0];
        fds.events = POLLIN | POLLHUP;
        int pr = ::poll(&fds, 1, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            timed_out = true;
            break;
        }
        char buf[4096];
        while (true) {
            ssize_t n = ::read(pfd[0], buf, sizeof(buf));
            if (n > 0) {
                if (output.size() < cfg_.tool_max_output_bytes) {
                    size_t take = std::min<size_t>(static_cast<size_t>(n), cfg_.tool_max_output_bytes - output.size());
                    output.append(buf, take);
                    if (take < static_cast<size_t>(n)) truncated = true;
                } else {
                    truncated = true;
                }
            } else if (n == 0) {
                pipe_eof = true;
                break;
            } else {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                pipe_eof = true;
                break;
            }
        }
    }

    if (timed_out) {
        ::kill(-pid, SIGKILL);
    }
    ::close(pfd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    int exit_code = -1;
    if (WIFEXITED(status)) exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) exit_code = 128 + WTERMSIG(status);

    JsonObject out;
    out["exit_code"] = static_cast<int64_t>(exit_code);
    out["timed_out"] = timed_out;
    out["truncated"] = truncated;
    out["output"] = std::move(output);
    return {!timed_out && exit_code == 0, JsonValue(std::move(out)).dump(2),
            timed_out ? ("Command timed out after " + std::to_string(req_tmo) + " ms") : "",
            200, elapsed(), truncated};
#endif
}

} // namespace phollama
