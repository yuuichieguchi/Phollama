#include "phollama/image_gen.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace phollama {

namespace {

int64_t now_unix_sec() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

int64_t now_unix_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    std::streamoff sz = ifs.tellg();
    if (sz < 0) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        out.clear();
        return false;
    }
    return true;
}

std::string default_output_dir() {
    std::filesystem::path base = std::filesystem::temp_directory_path() / "phollama-images";
    std::error_code ec;
    std::filesystem::create_directories(base, ec);
    return base.string();
}

} // namespace

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!data || len == 0) return "";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTable[(v >> 18) & 0x3Fu]);
        out.push_back(kTable[(v >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTable[(v >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTable[v & 0x3Fu] : '=');
    }
    return out;
}

bool base64_decode(const std::string& input, std::vector<uint8_t>& out) {
    out.clear();
    if (input.empty()) return true;

    auto decode_char = [](unsigned char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return (c - 'a') + 26;
        if (c >= '0' && c <= '9') return (c - '0') + 52;
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };

    out.reserve((input.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    for (unsigned char c : input) {
        if (c == '=' || std::isspace(c)) {
            if (c == '=') break;
            continue;
        }
        int val = decode_char(c);
        if (val < 0) {
            out.clear();
            return false;
        }
        buf = (buf << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    return true;
}

bool parse_image_size(const std::string& size_str, uint32_t& width_out, uint32_t& height_out) {
    if (size_str.empty()) return false;
    size_t x = size_str.find_first_of("xX");
    if (x == std::string::npos || x == 0 || x + 1 >= size_str.size()) return false;
    try {
        uint64_t w = std::stoull(size_str.substr(0, x));
        uint64_t h = std::stoull(size_str.substr(x + 1));
        if (w < 64 || w > 4096 || h < 64 || h > 4096) return false;
        width_out = static_cast<uint32_t>(w);
        height_out = static_cast<uint32_t>(h);
        return true;
    } catch (...) {
        return false;
    }
}

bool is_valid_artifact_filename(const std::string& name) {
    if (name.empty() || name.size() > 160) return false;
    if (name == "." || name == "..") return false;
    for (unsigned char c : name) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
            return false;
        }
    }
    if (name.find("..") != std::string::npos) return false;
    return true;
}

ImageGenResult generate_images_via_subprocess(const ImageGenConfig& cfg,
                                              const ImageGenRequest& req) {
    ImageGenResult res;
    res.created = now_unix_sec();
    if (!cfg.configured()) {
        res.ok = false;
        res.http_status = 501;
        res.error = "Image generation backend is not configured (pass --image-gen-bin and --image-gen-model).";
        return res;
    }
    if (req.prompt.empty()) {
        res.ok = false;
        res.http_status = 400;
        res.error = "Missing or empty 'prompt'.";
        return res;
    }
#if defined(_WIN32)
    res.ok = false;
    res.http_status = 501;
    res.error = "Subprocess image generation is not supported on this platform build.";
    return res;
#else
    const std::string out_dir = cfg.output_dir.empty() ? default_output_dir() : cfg.output_dir;
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        res.ok = false;
        res.http_status = 500;
        res.error = "Failed to create image output directory: " + out_dir;
        return res;
    }

    const uint32_t n = std::clamp<uint32_t>(req.n == 0 ? 1u : req.n, 1u, 8u);
    const uint32_t steps = (req.steps > 0) ? req.steps : std::max<uint32_t>(1u, cfg.default_steps);
    const float cfg_scale = (req.cfg_scale >= 0.0f) ? req.cfg_scale : cfg.default_cfg;
    const int64_t base_seed = (req.seed >= 0) ? req.seed : (now_unix_ms() & 0x7FFFFFFFLL);
    const uint32_t w = std::clamp<uint32_t>(req.width, 64u, 4096u);
    const uint32_t h = std::clamp<uint32_t>(req.height, 64u, 4096u);

    for (uint32_t idx = 0; idx < n; ++idx) {
        const int64_t seed = base_seed + static_cast<int64_t>(idx);
        char fname[96];
        std::snprintf(fname, sizeof(fname), "img_%lld_%u.png",
                      static_cast<long long>(now_unix_ms()), idx);
        std::string out_path = (std::filesystem::path(out_dir) / fname).string();

        std::vector<std::string> argv_strs;
        argv_strs.push_back(cfg.bin_path);
        argv_strs.push_back("-m");
        argv_strs.push_back(cfg.model_path);
        argv_strs.push_back("-p");
        argv_strs.push_back(req.prompt);
        if (!req.negative_prompt.empty()) {
            argv_strs.push_back("-n");
            argv_strs.push_back(req.negative_prompt);
        }
        argv_strs.push_back("-W");
        argv_strs.push_back(std::to_string(w));
        argv_strs.push_back("-H");
        argv_strs.push_back(std::to_string(h));
        argv_strs.push_back("--steps");
        argv_strs.push_back(std::to_string(steps));
        char cfg_buf[32];
        std::snprintf(cfg_buf, sizeof(cfg_buf), "%.3f", cfg_scale);
        argv_strs.push_back("--cfg-scale");
        argv_strs.push_back(cfg_buf);
        argv_strs.push_back("-s");
        argv_strs.push_back(std::to_string(seed));
        argv_strs.push_back("-o");
        argv_strs.push_back(out_path);

        int err_pipe[2]{-1, -1};
        if (::pipe(err_pipe) != 0) {
            res.ok = false;
            res.http_status = 500;
            res.error = "Failed to create pipe for image generator subprocess.";
            return res;
        }

        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(err_pipe[0]);
            ::close(err_pipe[1]);
            res.ok = false;
            res.http_status = 500;
            res.error = "fork() failed for image generator subprocess.";
            return res;
        }
        if (pid == 0) {
            ::close(err_pipe[0]);
            int devnull = ::open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                ::dup2(devnull, STDIN_FILENO);
                ::dup2(devnull, STDOUT_FILENO);
                ::close(devnull);
            }
            ::dup2(err_pipe[1], STDERR_FILENO);
            ::close(err_pipe[1]);

            std::vector<char*> cargv;
            cargv.reserve(argv_strs.size() + 1);
            for (auto& s : argv_strs) cargv.push_back(s.data());
            cargv.push_back(nullptr);
            ::execvp(cargv[0], cargv.data());
            const char* msg = "execvp failed for image generation binary\n";
            (void)::write(STDERR_FILENO, msg, std::strlen(msg));
            ::_exit(127);
        }

        ::close(err_pipe[1]);
        std::string stderr_buf;
        auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(std::max<uint32_t>(1000u, cfg.timeout_ms));
        int status = 0;
        bool exited = false;
        bool timed_out = false;
        char read_tmp[1024];

        while (!exited) {
            struct pollfd pfd{};
            pfd.fd = err_pipe[0];
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, 50);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                ssize_t nr = ::read(err_pipe[0], read_tmp, sizeof(read_tmp));
                if (nr > 0 && stderr_buf.size() < 4096) {
                    stderr_buf.append(read_tmp, static_cast<size_t>(nr));
                }
            }
            pid_t wp = ::waitpid(pid, &status, WNOHANG);
            if (wp == pid) {
                exited = true;
                break;
            }
            if (wp < 0 && errno != EINTR) {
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
        // Drain remaining stderr
        for (;;) {
            ssize_t nr = ::read(err_pipe[0], read_tmp, sizeof(read_tmp));
            if (nr <= 0) break;
            if (stderr_buf.size() < 4096) {
                stderr_buf.append(read_tmp, static_cast<size_t>(nr));
            }
        }
        ::close(err_pipe[0]);

        if (timed_out) {
            res.ok = false;
            res.http_status = 504;
            res.error = "Image generation subprocess timed out.";
            return res;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            res.ok = false;
            res.http_status = 500;
            res.error = "Image generator exited with error" +
                        (stderr_buf.empty() ? std::string(".") : (": " + stderr_buf));
            return res;
        }

        std::vector<uint8_t> img_bytes;
        if (!read_file_bytes(out_path, img_bytes) || img_bytes.empty()) {
            res.ok = false;
            res.http_status = 500;
            res.error = "Image generator succeeded but output file was missing or empty: " + out_path;
            return res;
        }

        GeneratedImageItem item;
        item.filename = fname;
        item.revised_prompt = req.prompt;
        item.seed = seed;
        if (req.response_format == "url") {
            item.url = std::string("/v1/artifacts/") + fname;
        } else {
            item.b64_json = base64_encode(img_bytes.data(), img_bytes.size());
        }
        res.data.push_back(std::move(item));
    }

    res.ok = true;
    res.http_status = 200;
    return res;
#endif
}

} // namespace phollama
