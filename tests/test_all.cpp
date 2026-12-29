#include "phollama/catalog.hpp"
#include "phollama/chat.hpp"
#include "phollama/code_verifier.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/connect.hpp"
#include "phollama/daemon.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/engine.hpp"
#include "phollama/fusion.hpp"
#include "phollama/grammar.hpp"
#include "phollama/image_gen.hpp"
#include "phollama/imatrix.hpp"
#include "phollama/json.hpp"
#include "phollama/kv_disk_cache.hpp"
#include "phollama/nvme_kv_store.hpp"
#include "phollama/llama_engine.hpp"
#include "phollama/mcp.hpp"
#include "phollama/mcp_server.hpp"
#include "phollama/model_chat_profile.hpp"
#include "phollama/model_convert_profile.hpp"
#include "phollama/moe_coactivation.hpp"
#include "phollama/photon.hpp"
#include "phollama/phuf.hpp"
#include "phollama/planner.hpp"
#include "phollama/profiles.hpp"
#include "phollama/pull.hpp"
#include "phollama/registry.hpp"
#include "phollama/remote.hpp"
#include "phollama/safetensors_gguf.hpp"
#include "phollama/safetensors_vision.hpp"
#include "phollama/security.hpp"
#include "phollama/storage_config.hpp"
#include "phollama/server.hpp"
#include "phollama/session_runner.hpp"
#include "phollama/sessions.hpp"
#include "phollama/skills.hpp"
#include "phollama/telemetry.hpp"
#include "phollama/tensor.hpp"
#include "phollama/tokenizer.hpp"
#include "phollama/tools.hpp"
#include "phollama/tui.hpp"
#include "phollama/updater.hpp"
#include "phollama/version.hpp"
#include "phollama/webui.hpp"

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#if defined(PHOLLAMA_HAS_MTMD)
#include "mtmd.h"
#include "mtmd-helper.h"
#endif
#include <dirent.h>
#include <fcntl.h>
#endif

#include <arpa/inet.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <queue>
#include <random>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

#define CHECK(cond)                                                                     \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n";  \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

std::string read_all_fd(int fd) {
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::read(fd, buf, sizeof(buf));
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    return resp;
}

std::string http_request_socketpair(const phollama::HttpServer& srv, const std::string& raw_req) {
    int sv[2] = {-1, -1};
    CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    std::thread worker([&srv, server_fd = sv[1]]() {
        srv.serve_stream(server_fd, server_fd, false);
        ::close(server_fd);
    });
    CHECK(::write(sv[0], raw_req.data(), raw_req.size()) == static_cast<ssize_t>(raw_req.size()));
    ::shutdown(sv[0], SHUT_WR);
    std::string resp = read_all_fd(sv[0]);
    ::close(sv[0]);
    worker.join();
    return resp;
}

std::string http_request_tcp(uint16_t port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    CHECK(::write(fd, raw_req.data(), raw_req.size()) == static_cast<ssize_t>(raw_req.size()));
    std::string resp = read_all_fd(fd);
    ::close(fd);
    return resp;
}

bool can_loopback_tcp() {
    int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) return false;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv_fd, 4) != 0) {
        ::close(srv_fd);
        return false;
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(srv_fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
        ::close(srv_fd);
        return false;
    }
    int cli_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    bool ok = false;
    if (cli_fd >= 0) {
        ok = (::connect(cli_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        ::close(cli_fd);
    }
    ::close(srv_fd);
    return ok;
}

std::string extract_http_body(const std::string& raw_resp) {
    size_t pos = raw_resp.find("\r\n\r\n");
    CHECK(pos != std::string::npos);
    return raw_resp.substr(pos + 4);
}

// Mock engine used to deterministically test SSE tool-call splitting across arbitrary token boundaries.
class MockToolEngine final : public phollama::InferenceEngine {
public:
    MockToolEngine() {
        meta_.model_name = "mock-tool-model";
        meta_.architecture = "qwen2";
        meta_.format = "gguf";
        meta_.quantization = "Q4_K_M";
        meta_.vocab_size = 1000;
        meta_.max_context_tokens = 2048;
        meta_.is_photon = false;
        meta_.supports_prefix_cache = true;
    }

    const phollama::ModelMetadata& metadata() const override { return meta_; }
    std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
        return std::vector<uint32_t>(std::max<size_t>(1, text.size() / 4), 1);
    }
    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
        return "prompt";
    }
    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
        return phollama::parse_assistant_output_text(raw_text);
    }
    std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
    std::string inspect_report() const override { return "MockToolEngine\n"; }

    phollama::GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const phollama::SamplingParams&,
        const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
        std::vector<std::string> pieces = {
            "Let me ",
            "check that.<to",
            "ol_call>{\"name\":\"read_file\",",
            "\"arguments\":{\"path\":\"src/main.cpp\"}}</tool_",
            "call>Done."
        };
        phollama::GenerationResult res;
        res.stats.prompt_tokens = prompt_tokens.size();
        res.stats.completion_tokens = pieces.size();
        res.stats.is_photon = false;
        res.stats.backend = "mock";
        res.stats.architecture = "qwen2";
        res.finish_reason = "stop";
        for (size_t i = 0; i < pieces.size(); ++i) {
            res.token_ids.push_back(static_cast<uint32_t>(10 + i));
            res.text += pieces[i];
            if (on_token && !on_token(static_cast<uint32_t>(10 + i), pieces[i])) {
                break;
            }
        }
        return res;
    }

private:
    phollama::ModelMetadata meta_;
};

void test_json() {
    std::cout << "[1/15] Testing JSON parser & serializer...\n";
    std::string src = R"({"name":"photon","levels":[4,4],"unicode":"\u65e5\u672c\u8a9e","ok":true})";
    auto v = phollama::JsonValue::parse(src);
    CHECK(v.at_or_null("name").as_string() == "photon");
    CHECK(v.at_or_null("unicode").as_string() == "日本語");
    CHECK(v.at_or_null("ok").as_bool() == true);
    CHECK(v.at_or_null("levels").as_array().size() == 2);

    auto reparsed = phollama::JsonValue::parse(v.dump());
    CHECK(reparsed.at_or_null("unicode").as_string() == "日本語");

    // Regression: JsonValue::dump() must preserve valid multi-byte UTF-8 and replace invalid/truncated bytes with U+FFFD.
    auto check_valid_utf8 = [](std::string_view s) {
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            const uint8_t b0 = static_cast<uint8_t>(s[i]);
            if (b0 < 0x80) { ++i; continue; }
            if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                if (b1 >= 0x80 && b1 <= 0xBF) { i += 2; continue; }
            } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                const bool b1_ok = (b0 == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                                 : (b0 == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                 : (b1 >= 0x80 && b1 <= 0xBF);
                if (b1_ok && b2 >= 0x80 && b2 <= 0xBF) { i += 3; continue; }
            } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n) {
                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
                const bool b1_ok = (b0 == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                                 : (b0 == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                                 : (b1 >= 0x80 && b1 <= 0xBF);
                if (b1_ok && b2 >= 0x80 && b2 <= 0xBF && b3 >= 0x80 && b3 <= 0xBF) { i += 4; continue; }
            }
            return false;
        }
        return true;
    };
    {
        phollama::JsonObject obj;
        obj["ja"] = "木漏れ日";
        obj["emoji"] = std::string("\xf0\x9f\x98\x80");
        obj["trunc"] = std::string("日本語\xe3\x80");
        obj["bad"] = std::string("A\xff\xfe\x80\xc0\xaf""B");
        obj["surrogate"] = std::string("\xed\xa0\x80");
        const std::string dumped = phollama::JsonValue(std::move(obj)).dump();
        CHECK(check_valid_utf8(dumped));
        auto p = phollama::JsonValue::parse(dumped);
        CHECK(p.at_or_null("ja").as_string() == "木漏れ日");
        CHECK(p.at_or_null("emoji").as_string() == "\xf0\x9f\x98\x80");
        CHECK(p.at_or_null("trunc").as_string() == "日本語\xef\xbf\xbd\xef\xbf\xbd");
        CHECK(p.at_or_null("bad").as_string() == "A\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd""B");
        CHECK(p.at_or_null("surrogate").as_string() == "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
    }
}

void test_fp16_encoding_ieee_rounding() {
    struct Case {
        float f;
        uint16_t bits;
    };
    const Case cases[] = {
        {0.0f, 0x0000},
        {-0.0f, 0x8000},
        {1.0f, 0x3C00},
        {-2.0f, 0xC000},
        {-0.499982327f, 0xB800},        // mantissa carry into odd exponent: -0.5, not -0.25
        {0.0312461853f, 0x2800},        // same carry, positive: 2^-5
        {1.0f + 0x1p-11f, 0x3C00},      // tie rounds down to even
        {1.0f + 3 * 0x1p-11f, 0x3C02},  // tie rounds up to even
        {0x1p-24f, 0x0001},             // smallest subnormal
        {0x1p-25f, 0x0000},             // tie between zero and smallest subnormal
        {0x1.8p-25f, 0x0001},
        {0x1.ffcp-15f, 0x0400},         // tie on largest subnormal carries into smallest normal
        {65504.0f, 0x7BFF},             // largest finite fp16
        {65520.0f, 0x7C00},             // tie above largest finite overflows to infinity
        {1e9f, 0x7C00},
        {-1e9f, 0xFC00},
    };
    for (const Case& c : cases) {
        CHECK(phollama::fp32_to_fp16(c.f) == c.bits);
        CHECK(phollama::fp32_to_fp16_portable(c.f) == c.bits);
    }

    for (uint32_t h = 0; h < 0x10000u; ++h) {
        if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0) continue;
        const uint16_t bits = static_cast<uint16_t>(h);
        CHECK(phollama::fp32_to_fp16(phollama::fp16_to_fp32(bits)) == bits);
        CHECK(phollama::fp32_to_fp16_portable(phollama::fp16_to_fp32(bits)) == bits);
    }

    uint32_t lcg = 0x1234567u;
    for (int iter = 0; iter < 200000; ++iter) {
        lcg = lcg * 1664525u + 1013904223u;
        const int e = static_cast<int>((lcg >> 8) % 43u) - 28; // 2^-28 .. 2^14
        lcg = lcg * 1664525u + 1013904223u;
        const float mag = std::ldexp(1.0f + static_cast<float>(lcg >> 9) * 0x1p-23f, e);
        const float f = (lcg & 1u) ? -mag : mag;
        for (uint16_t h : {phollama::fp32_to_fp16(f), phollama::fp32_to_fp16_portable(f)}) {
            const uint16_t sign = h & 0x8000u;
            const uint16_t m = h & 0x7FFFu;
            CHECK(sign == (f < 0.0f ? 0x8000u : 0u));
            CHECK(m <= 0x7BFFu);
            const double err = std::fabs(static_cast<double>(phollama::fp16_to_fp32(h)) - f);
            if (m > 0) {
                const double lo = std::fabs(static_cast<double>(phollama::fp16_to_fp32(static_cast<uint16_t>(sign | (m - 1)))) - f);
                CHECK(err <= lo);
                if (err == lo) CHECK((m & 1u) == 0);
            }
            if (m < 0x7BFFu) {
                const double hi = std::fabs(static_cast<double>(phollama::fp16_to_fp32(static_cast<uint16_t>(sign | (m + 1)))) - f);
                CHECK(err <= hi);
                if (err == hi) CHECK((m & 1u) == 0);
            }
        }
    }

    // Fast Q2_K quantizer delegates superblock d16 to fp32_to_fp16 and must keep rounding carry.
    {
        const float s = 15.0f * 0.0312461853f; // d = s / 15 -> 2^-5
        const float levels[4] = {-1.5f * s, -0.5f * s, 0.5f * s, 1.5f * s};
        std::vector<float> row(256);
        for (size_t i = 0; i < row.size(); ++i) row[i] = levels[i % 4];
        std::vector<uint8_t> q(84);
        phollama::quantize_rows_q2_K_fast(row.data(), q.data(), 1, 256);
        uint16_t d16 = 0;
        std::memcpy(&d16, q.data() + 80, sizeof(d16));
        CHECK(d16 == 0x2800);
    }
}

void test_tensor_and_quantization() {
    std::cout << "[2/15] Testing F32 / F16 / Q8_0 tensor kernels...\n";
    test_fp16_encoding_ieee_rounding();
    const size_t M = 3, K = 64, N = 16;
    std::vector<float> x(M * K);
    std::vector<float> w(N * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f);
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.5f;

    auto w_f32_bytes = phollama::encode_weights(w.data(), N, K, phollama::DType::F32);
    auto w_f16_bytes = phollama::encode_weights(w.data(), N, K, phollama::DType::F16);
    auto w_q8_bytes = phollama::encode_weights(w.data(), N, K, phollama::DType::Q8_0);

    std::vector<float> y_f32(M * N), y_f16(M * N), y_q8(M * N);
    phollama::linear_forward(x.data(), M, K, {w_f32_bytes.data(), N, K, phollama::DType::F32}, nullptr, y_f32.data());
    phollama::linear_forward(x.data(), M, K, {w_f16_bytes.data(), N, K, phollama::DType::F16}, nullptr, y_f16.data());
    phollama::linear_forward(x.data(), M, K, {w_q8_bytes.data(), N, K, phollama::DType::Q8_0}, nullptr, y_q8.data());

    for (size_t i = 0; i < M * N; ++i) {
        CHECK(std::fabs(y_f32[i] - y_f16[i]) < 1e-2f);
        CHECK(std::fabs(y_f32[i] - y_q8[i]) < 5e-2f);
    }
}

void test_tokenizer() {
    std::cout << "[3/15] Testing UTF-8 Byte-level BPE Tokenizer...\n";
    phollama::Tokenizer tok;
    std::string text = "Hello PHOTON! 階層型モデル推論テスト {\"x\": 42}";
    auto ids = tok.encode(text, true);
    CHECK(ids.front() == tok.bos_id());
    std::string decoded = tok.decode(ids, true);
    CHECK(decoded == text);

    std::string open_tag = std::string("<tool") + "_call>";
    std::string close_tag = std::string("</tool") + "_call>";
    auto parsed = tok.parse_assistant_output(
        "Checking file..." + open_tag + "{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.txt\"}}" + close_tag);
    CHECK(parsed.content == "Checking file...");
    CHECK(parsed.tool_calls.size() == 1);
    CHECK(parsed.tool_calls[0].at_or_null("function").at_or_null("name").as_string() == "read_file");
}

void test_safetensors_converter(const std::string& tmp_dir) {
    std::cout << "[4/15] Testing SafeTensors -> PHUF converter...\n";
    std::string st_dir = tmp_dir + "/st_in";
    ::mkdir(st_dir.c_str(), 0755);

    std::string ref_phuf = tmp_dir + "/ref_f32.phuf";
    phollama::create_toy_phuf_model(ref_phuf, phollama::DType::F32, 99);

    phollama::PhufFile pf;
    pf.open(ref_phuf);
    {
        std::ofstream cfg_ofs(st_dir + "/config.json");
        cfg_ofs << phollama::JsonValue(pf.config().to_json()).dump(2);
    }

    phollama::JsonObject st_header;
    std::vector<uint8_t> body;
    uint64_t offset = 0;
    for (const auto& [name, info] : pf.tensors()) {
        phollama::JsonArray shape_arr;
        uint64_t elems = 1;
        for (uint64_t d : info.shape) {
            shape_arr.emplace_back(static_cast<int64_t>(d));
            elems *= d;
        }
        std::vector<float> f32_buf(elems);
        if (info.shape.size() == 2) {
            auto wv = pf.get_weight_2d(name, info.shape[0], info.shape[1]);
            for (size_t r = 0; r < info.shape[0]; ++r) {
                phollama::decode_weight_row(wv, r, f32_buf.data() + r * info.shape[1]);
            }
        } else {
            const float* p = pf.get_f32_1d(name, info.shape[0]);
            std::memcpy(f32_buf.data(), p, elems * sizeof(float));
        }

        uint64_t byte_len = elems * sizeof(float);
        phollama::JsonArray offs;
        offs.emplace_back(static_cast<int64_t>(offset));
        offs.emplace_back(static_cast<int64_t>(offset + byte_len));

        phollama::JsonObject entry;
        entry["dtype"] = "F32";
        entry["shape"] = std::move(shape_arr);
        entry["data_offsets"] = std::move(offs);
        st_header[name] = std::move(entry);

        size_t old_sz = body.size();
        body.resize(old_sz + byte_len);
        std::memcpy(body.data() + old_sz, f32_buf.data(), byte_len);
        offset += byte_len;
    }

    std::string hdr_str = phollama::JsonValue(std::move(st_header)).dump();
    uint64_t hdr_len = hdr_str.size();
    {
        std::ofstream st_ofs(st_dir + "/model.safetensors", std::ios::binary);
        st_ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
        st_ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
        st_ofs.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
    }

    std::string converted_q8 = tmp_dir + "/converted_q8.phuf";
    phollama::convert_safetensors_dir_to_phuf(st_dir, converted_q8, phollama::DType::Q8_0);

    phollama::PhufFile pf_q8;
    pf_q8.open(converted_q8);
    CHECK(pf_q8.primary_dtype() == phollama::DType::Q8_0);
    phollama::PhotonEngine eng_q8(pf_q8);

    phollama::SamplingParams sp;
    sp.max_tokens = 20;
    sp.temperature = 0.0f;
    auto res = eng_q8.generate({1, 15, 20, 25, 30, 35, 40}, sp);
    CHECK(res.token_ids.size() == 20);
}

void test_theorem_a6_and_arbitrary_prompt_lengths(const std::string& tmp_dir) {
    std::cout << "[5/15] Testing PHOTON Theorem A.6 (RecGen == HierGen under bottleneck consistency) & arbitrary prompt lengths...\n";

    std::string eq_model_path = tmp_dir + "/eq_theorem_a6.phuf";
    phollama::create_toy_phuf_model(eq_model_path, phollama::DType::F32, 777, /*enforce_exact_bottleneck_identity=*/true);

    phollama::PhufFile pf_eq;
    pf_eq.open(eq_model_path);
    phollama::PhotonEngine eng_eq(pf_eq);

    std::vector<uint32_t> prompt(16, 42);
    auto trace_rec = eng_eq.trace_top_level_states(prompt, 3, phollama::InferenceMode::RecGen, 123);
    auto trace_hier = eng_eq.trace_top_level_states(prompt, 3, phollama::InferenceMode::HierGen, 123);
    CHECK(trace_rec.size() == trace_hier.size());
    for (size_t step = 0; step < trace_rec.size(); ++step) {
        for (size_t d = 0; d < trace_rec[step].size(); ++d) {
            CHECK(std::fabs(trace_rec[step][d] - trace_hier[step][d]) < 1e-5f);
        }
    }

    std::string std_path = tmp_dir + "/std_f32.phuf";
    phollama::create_toy_phuf_model(std_path, phollama::DType::F32, 42, false);
    phollama::PhufFile pf_std;
    pf_std.open(std_path);
    phollama::PhotonEngine eng_std(pf_std);

    for (size_t plen : {1ULL, 7ULL, 16ULL, 23ULL}) {
        std::vector<uint32_t> p(plen, 50);
        phollama::SamplingParams sp_rec;
        sp_rec.mode = phollama::InferenceMode::RecGen;
        sp_rec.max_tokens = 25;
        sp_rec.temperature = 0.0f;
        auto r_rec = eng_std.generate(p, sp_rec);
        CHECK(r_rec.token_ids.size() == 25);

        phollama::SamplingParams sp_hier = sp_rec;
        sp_hier.mode = phollama::InferenceMode::HierGen;
        auto r_hier = eng_std.generate(p, sp_hier);
        CHECK(r_hier.token_ids.size() == 25);

        CHECK(r_rec.stats.global_kv_bytes < r_hier.stats.global_kv_bytes);
        CHECK(r_rec.stats.kv_reduction_ratio > 2.0);
    }
}

void verify_all_http_endpoints(const std::function<std::string(const std::string&)>& send_req) {
    // GET /health
    {
        auto raw = send_req("GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        auto j = phollama::JsonValue::parse(extract_http_body(raw));
        CHECK(j.at_or_null("status").as_string() == "ok");
        CHECK(j.at_or_null("architecture").as_string() == "photon");
    }

    // GET /v1/models
    {
        auto raw = send_req("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        auto j = phollama::JsonValue::parse(extract_http_body(raw));
        CHECK(j.at_or_null("object").as_string() == "list");
        CHECK(j.at_or_null("data").as_array().size() == 1);
        CHECK(j.at_or_null("data").as_array()[0].at_or_null("id").as_string() == "photon-toy-2level");
    }

    // POST /v1/chat/completions (non-streaming)
    {
        std::string body = R"({"model":"photon-toy-2level","messages":[{"role":"user","content":"Hello!"}],"max_tokens":12,"temperature":0.0})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto raw = send_req(req);
        auto j = phollama::JsonValue::parse(extract_http_body(raw));
        CHECK(j.at_or_null("object").as_string() == "chat.completion");
        CHECK(j.at_or_null("choices").as_array().size() == 1);
        CHECK(j.at_or_null("usage").at_or_null("completion_tokens").as_int() == 12);
        CHECK(j.at_or_null("x_photon_metrics").at_or_null("mode").as_string() == "recgen");
    }

    // POST /v1/chat/completions (SSE streaming)
    {
        std::string body = R"({"model":"photon-toy-2level","messages":[{"role":"user","content":"Stream test"}],"max_tokens":8,"temperature":0.0,"stream":true})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto raw = send_req(req);
        CHECK(raw.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(raw.find("\"chat.completion.chunk\"") != std::string::npos);
        CHECK(raw.find("data: [DONE]\n\n") != std::string::npos);
    }

    // GET /api/tags & POST /api/chat (Ollama-compatible)
    {
        auto raw = send_req("GET /api/tags HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        auto j = phollama::JsonValue::parse(extract_http_body(raw));
        CHECK(j.at_or_null("models").as_array().size() == 1);

        std::string body = R"({"model":"photon-toy-2level","messages":[{"role":"user","content":"Hi"}],"stream":false,"options":{"num_predict":5,"temperature":0.0}})";
        std::string req = "POST /api/chat HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto chat_raw = send_req(req);
        auto cj = phollama::JsonValue::parse(extract_http_body(chat_raw));
        CHECK(cj.at_or_null("done").as_bool() == true);
        CHECK(cj.at_or_null("eval_count").as_int() == 5);
    }
}

void test_http_server(const std::string& tmp_dir) {
    std::cout << "[6/15] Testing HTTP/1.1 Server (/health, /v1/models, /v1/chat/completions non-stream & SSE, /api/chat)...\n";
    std::string mpath = tmp_dir + "/srv.phuf";
    phollama::create_toy_phuf_model(mpath, phollama::DType::F16, 101);

    phollama::PhufFile pf;
    pf.open(mpath);
    phollama::PhotonEngine eng(pf);

    // 1. Full wire-level HTTP/SSE verification over POSIX socketpair (works in network-isolated sandboxes too)
    {
        phollama::ServerConfig sp_cfg;
        sp_cfg.ollama_compat = true;
        phollama::HttpServer sp_srv(eng, sp_cfg);
        verify_all_http_endpoints([&](const std::string& r) { return http_request_socketpair(sp_srv, r); });
    }

    // 2. Live AF_INET TCP listener verification when loopback TCP connect is permitted by host OS sandbox
    if (can_loopback_tcp()) {
        phollama::ServerConfig tcp_cfg;
        tcp_cfg.host = "127.0.0.1";
        tcp_cfg.port = 0;
        tcp_cfg.ollama_compat = true;
        phollama::HttpServer tcp_srv(eng, tcp_cfg);
        tcp_srv.bind_listener();
        uint16_t port = tcp_srv.bound_port();
        CHECK(port > 0);
        std::thread tcp_thread([&]() { tcp_srv.run(); });
        verify_all_http_endpoints([&](const std::string& r) { return http_request_tcp(port, r); });
        tcp_srv.stop();
        tcp_thread.join();
    }

    // 3. Streaming SSE Tool-Call State Machine verification across split token boundaries
    {
        phollama::ModelRegistry mock_reg;
        mock_reg.register_external_engine(std::make_shared<MockToolEngine>());
        phollama::ServerConfig cfg;
        phollama::HttpServer mock_srv(mock_reg, cfg);

        std::string body = R"({"model":"mock-tool-model","messages":[{"role":"user","content":"Read main.cpp"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],"stream":true,"stream_options":{"include_usage":true}})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string raw = http_request_socketpair(mock_srv, req);
        CHECK(raw.find("Content-Type: text/event-stream") != std::string::npos);
        size_t p_role = raw.find(R"("role":"assistant")");
        size_t p_text1 = raw.find(R"("content":"Let me ")");
        size_t p_text2 = raw.find(R"("content":"check that.")");
        size_t p_tc = raw.find(R"("tool_calls")");
        size_t p_fn = raw.find(R"("read_file")");
        size_t p_text3 = raw.find(R"("content":"Done.")");
        size_t p_fin = raw.find(R"("finish_reason":"tool_calls")");
        size_t p_usage = raw.find(R"("usage")");
        size_t p_done = raw.find("data: [DONE]\n\n");
        CHECK(p_role != std::string::npos);
        CHECK(p_text1 != std::string::npos && p_role < p_text1);
        CHECK(p_text2 != std::string::npos && p_text1 < p_text2);
        CHECK(p_tc != std::string::npos && p_text2 < p_tc);
        CHECK(p_fn != std::string::npos && p_tc < p_fn);
        CHECK(p_text3 != std::string::npos && p_fn < p_text3);
        CHECK(p_fin != std::string::npos && p_text3 < p_fin);
        CHECK(p_usage != std::string::npos && p_fin < p_usage);
        CHECK(p_done != std::string::npos && p_usage < p_done);
        // Ensure raw <tool_call> opening tag was intercepted and did NOT leak into delta.content
        CHECK(raw.find("<tool_call>") == std::string::npos);
    }
}

void test_cli_binary_subprocess_e2e(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[7/15] Testing real CLI binary subprocess (`serve --stdio` keep-alive & `count-tokens`)...\n";
    std::string mpath = tmp_dir + "/cli_q8.phuf";
    std::string init_cmd = "\"" + bin_path + "\" init-toy --out \"" + mpath + "\" --quant q8_0 >/dev/null";
    CHECK(std::system(init_cmd.c_str()) == 0);

    // Verify count-tokens stdin -> integer stdout
    {
        std::string cnt_out = tmp_dir + "/cnt.txt";
        std::string cnt_cmd = "printf 'Hello PHOTON world' | \"" + bin_path + "\" count-tokens --model \"" + mpath + "\" -q > \"" + cnt_out + "\"";
        CHECK(std::system(cnt_cmd.c_str()) == 0);
        std::ifstream ifs(cnt_out);
        int token_count = 0;
        ifs >> token_count;
        CHECK(token_count > 0);
    }

    // Spawn `Phollama serve --model <mpath> --stdio` as a real child process and run multiple keep-alive HTTP requests!
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    CHECK(::pipe(in_pipe) == 0);
    CHECK(::pipe(out_pipe) == 0);

    pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::execl(bin_path.c_str(), bin_path.c_str(), "serve", "--model", mpath.c_str(), "--stdio", nullptr);
        std::_Exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    std::string chat_body = R"({"messages":[{"role":"user","content":"Subprocess E2E"}],"max_tokens":6,"temperature":0.0})";
    std::string pipelined =
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n"
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body;

    CHECK(::write(in_pipe[1], pipelined.data(), pipelined.size()) == static_cast<ssize_t>(pipelined.size()));
    ::close(in_pipe[1]);

    std::string combined_resp = read_all_fd(out_pipe[0]);
    ::close(out_pipe[0]);

    int status = 0;
    ::waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    CHECK(combined_resp.find("\"photon-toy-2level\"") != std::string::npos);
    CHECK(combined_resp.find("\"chat.completion\"") != std::string::npos);
    CHECK(combined_resp.find("\"completion_tokens\":6") != std::string::npos);
}

void test_long_context_tail_and_needle_sensitivity(const std::string& tmp_dir) {
    std::cout << "[8/15] Testing long-context multi-resolution tail prefill & needle sensitivity...\n";
    std::string mpath = tmp_dir + "/long_ctx.phuf";
    phollama::create_toy_phuf_model(mpath, phollama::DType::F32, 2026, false);

    phollama::PhufFile pf;
    pf.open(mpath);
    phollama::PhotonEngine eng(pf);

    // Prompt length T = 71 = 4 * 16 (0..63) + 4 (completed l=1 tail chunk: 64..67) + 3 (68..70)
    std::vector<uint32_t> base_prompt(71);
    for (size_t i = 0; i < base_prompt.size(); ++i) {
        base_prompt[i] = static_cast<uint32_t>(10 + (i % 200));
    }

    phollama::SamplingParams sp;
    sp.mode = phollama::InferenceMode::RecGen;
    sp.temperature = 0.0f;
    sp.top_k = 1;
    sp.max_tokens = 32;

    auto base_res = eng.generate(base_prompt, sp);
    CHECK(base_res.token_ids.size() == 32);

    // Perturb ONLY token 65 inside the completed tail sub-chunk [64..67]
    std::vector<uint32_t> tail_perturbed = base_prompt;
    tail_perturbed[65] = 310;
    auto tail_res = eng.generate(tail_perturbed, sp);
    CHECK(tail_res.token_ids != base_res.token_ids);

    // Perturb ONLY early needle region [2..12] in the very first meta-context [0..15]
    std::vector<uint32_t> early_perturbed = base_prompt;
    for (size_t i = 2; i <= 12; ++i) early_perturbed[i] = 315;
    auto early_res = eng.generate(early_perturbed, sp);
    CHECK(early_res.token_ids != base_res.token_ids);
}

#if defined(PHOLLAMA_HAS_LLAMACPP)

void create_toy_gguf_llama_model(const std::string& out_path,
                                 uint32_t seed = 42,
                                 const char* chat_template_override = nullptr) {
    const uint32_t n_vocab = 261;
    const uint32_t n_embd = 64;
    const uint32_t n_layer = 2;
    const uint32_t n_ff = 128;
    const uint32_t n_head = 4;
    const uint32_t n_head_kv = 2;
    const uint32_t head_dim = n_embd / n_head;
    const uint32_t n_ctx = 1024;

    gguf_context* gf = gguf_init_empty();
    CHECK(gf != nullptr);

    gguf_set_val_str(gf, "general.architecture", "llama");
    gguf_set_val_str(gf, "general.name", "toy-llama-gguf");
    gguf_set_val_u32(gf, "general.file_type", 0); // ALL_F32
    gguf_set_val_u32(gf, "llama.vocab_size", n_vocab);
    gguf_set_val_u32(gf, "llama.context_length", n_ctx);
    gguf_set_val_u32(gf, "llama.embedding_length", n_embd);
    gguf_set_val_u32(gf, "llama.block_count", n_layer);
    gguf_set_val_u32(gf, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(gf, "llama.attention.head_count", n_head);
    gguf_set_val_u32(gf, "llama.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gf, "llama.rope.dimension_count", head_dim);
    gguf_set_val_f32(gf, "llama.rope.freq_base", 10000.0f);

    // Byte-level SentencePiece vocabulary (0=<unk>, 1=<s>, 2=</s>, 3=<|im_end|>, 4..259=<0x00>..<0xFF>)
    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char*> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> tok_types(n_vocab, 6); // BYTE

    tok_strs[0] = "<unk>";
    tok_types[0] = 2; // UNKNOWN
    tok_strs[1] = "<s>";
    tok_types[1] = 3; // CONTROL
    tok_strs[2] = "</s>";
    tok_types[2] = 3; // CONTROL
    tok_strs[3] = "<|im_end|>";
    tok_types[3] = 3; // CONTROL
    tok_strs[4] = "\xE2\x96\x81"; // SentencePiece space marker '▁'
    tok_types[4] = 1; // NORMAL
    for (uint32_t b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        tok_strs[5 + b] = buf;
        tok_types[5 + b] = 6; // BYTE
    }
    for (uint32_t i = 0; i < n_vocab; ++i) tok_ptrs[i] = tok_strs[i].c_str();

    gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
    gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_bool(gf, "tokenizer.ggml.add_space_prefix", false);
    gguf_set_val_str(
        gf,
        "tokenizer.chat_template",
        chat_template_override
            ? chat_template_override
            : "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}");

    // Allocate ggml context with room for all tensors
    const size_t n_tensors = 3 + n_layer * 9;
    const size_t meta_mem = ggml_tensor_overhead() * (n_tensors + 4) + 4096;
    ggml_init_params gparams{meta_mem, nullptr, true};
    ggml_context* gctx = ggml_init(gparams);
    CHECK(gctx != nullptr);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::vector<std::vector<float>> storage;
    storage.reserve(n_tensors);

    auto add_1d_ones = [&](const std::string& name, int64_t n0) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0), 1.0f);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };

    auto add_2d_rand = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1));
        for (float& v : storage.back()) v = dist(rng);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };

    add_2d_rand("token_embd.weight", n_embd, n_vocab);
    add_1d_ones("output_norm.weight", n_embd);
    add_2d_rand("output.weight", n_embd, n_vocab);
    // Keep control/EOG rows (0..3) at 0 so random seed/stdlib differences never emit early EOS.
    std::fill(storage.back().begin(), storage.back().begin() + static_cast<size_t>(4 * n_embd), 0.0f);

    int64_t kv_dim = static_cast<int64_t>(n_head_kv * head_dim);
    for (uint32_t i = 0; i < n_layer; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        add_1d_ones(p + "attn_norm.weight", n_embd);
        add_2d_rand(p + "attn_q.weight", n_embd, n_embd);
        add_2d_rand(p + "attn_k.weight", n_embd, kv_dim);
        add_2d_rand(p + "attn_v.weight", n_embd, kv_dim);
        add_2d_rand(p + "attn_output.weight", n_embd, n_embd);
        add_1d_ones(p + "ffn_norm.weight", n_embd);
        add_2d_rand(p + "ffn_gate.weight", n_embd, n_ff);
        add_2d_rand(p + "ffn_up.weight", n_embd, n_ff);
        add_2d_rand(p + "ffn_down.weight", n_ff, n_embd);
    }

    CHECK(gguf_write_to_file(gf, out_path.c_str(), false));
    ggml_free(gctx);
    gguf_free(gf);
}

void test_gguf_llama_engine_and_prefix_cache(const std::string& tmp_dir) {
    std::cout << "[9/15] Testing GGUF LlamaEngine (format probe, tokenize, chat template, Metal/CPU generate, Prefix KV Cache)...\n";
    std::string gguf_path = tmp_dir + "/toy-llama.gguf";
    create_toy_gguf_llama_model(gguf_path, 77);

    CHECK(phollama::detect_model_format(gguf_path) == phollama::ModelFormat::Gguf);
    auto probed = phollama::probe_model_metadata(gguf_path);
    CHECK(probed.architecture == "llama");
    CHECK(probed.model_name == "toy-llama-gguf");
    CHECK(probed.format == "gguf");
    CHECK(probed.max_context_tokens == 1024);
    CHECK(probed.vocab_size == 261);

    phollama::EngineLoadOptions opts;
    opts.context_size = 256;
    opts.enable_prefix_cache = true;
    auto eng = phollama::load_engine(gguf_path, opts);
    CHECK(!eng->metadata().is_photon);
    CHECK(eng->metadata().architecture == "llama");
    CHECK(eng->metadata().supports_prefix_cache);

    std::string sample = "Hello Llama GGUF! {\"tool\": 1}";
    auto ids = eng->tokenize(sample, false);
    CHECK(!ids.empty());
    CHECK(eng->detokenize(ids, true) == sample);

    std::vector<phollama::ChatMessage> msgs = {{"user", "Write hello world", "", {}}};
    phollama::JsonArray tools;
    phollama::JsonObject fn;
    fn["name"] = "read_file";
    phollama::JsonObject tool;
    tool["type"] = "function";
    tool["function"] = std::move(fn);
    tools.emplace_back(std::move(tool));

    std::string chat_prompt = eng->format_chat(msgs, tools, true);
    CHECK(chat_prompt.find("read_file") != std::string::npos);
    CHECK(chat_prompt.find("Write hello world") != std::string::npos);

    auto p1 = eng->tokenize("The quick brown fox jumps over", true);
    phollama::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 10;

    auto r1 = eng->generate(p1, sp);
    CHECK(r1.token_ids.size() == 10);
    CHECK(r1.stats.cached_prompt_tokens == 0);
    CHECK(r1.stats.prefill_ms > 0.0);
    CHECK(r1.stats.decode_ms > 0.0);
    CHECK(eng->telemetry_snapshot().last_prefill_tps > 0.0);
    CHECK(r1.stats.backend == "llama.cpp");
    CHECK(r1.stats.architecture == "llama");

    // Second turn extending the exact same prefix must reuse KV cache!
    std::vector<uint32_t> p2 = p1;
    p2.insert(p2.end(), r1.token_ids.begin(), r1.token_ids.begin() + 4);
    auto r2 = eng->generate(p2, sp);
    CHECK(r2.token_ids.size() == 10);
    CHECK(r2.stats.cached_prompt_tokens == p1.size() + 3);
    CHECK(r2.stats.prefill_ms > 0.0);
    CHECK(r2.stats.decode_ms > 0.0);
    CHECK(eng->telemetry_snapshot().last_prefill_tps > 0.0);
}

void test_hybrid_registry_and_http_server(const std::string& tmp_dir) {
    std::cout << "[10/15] Testing Multi-Model ModelRegistry (PHUF + GGUF hybrid, LRU eviction) & unified HTTP endpoints...\n";
    std::string mix_dir = tmp_dir + "/mixed_models";
    ::mkdir(mix_dir.c_str(), 0755);

    std::string phuf_path = mix_dir + "/photon-a.phuf";
    std::string gguf_path = mix_dir + "/llama-b.gguf";
    phollama::create_toy_phuf_model(phuf_path, phollama::DType::Q8_0, 123);
    create_toy_gguf_llama_model(gguf_path, 456);

    phollama::EngineLoadOptions lopts;
    lopts.context_size = 256;
    // max_loaded_models = 1 forces LRU eviction when switching between PHUF and GGUF!
    phollama::ModelRegistry reg(lopts, /*max_loaded_models=*/1);
    size_t discovered = reg.scan_directory(mix_dir, true);
    CHECK(discovered == 2);
    CHECK(reg.model_count() == 2);
    CHECK(reg.loaded_count() == 0); // Lazy loading before first request

    phollama::ServerConfig scfg;
    scfg.ollama_compat = true;
    phollama::HttpServer srv(reg, scfg);

    // 1. /health lists both backends and 2 registered models
    {
        auto raw = http_request_socketpair(srv, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        auto j = phollama::JsonValue::parse(extract_http_body(raw));
        CHECK(j.at_or_null("status").as_string() == "ok");
        CHECK(j.at_or_null("models_registered").as_int() == 2);
        CHECK(j.at_or_null("backends").as_array().size() == 2);
    }

    // 2. /v1/models lists both PHUF and GGUF models
    {
        auto raw = http_request_socketpair(srv, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        auto j = phollama::JsonValue::parse(extract_http_body(raw));
        const auto& data = j.at_or_null("data").as_array();
        CHECK(data.size() == 2);
        bool saw_photon = false, saw_llama = false;
        for (const auto& entry : data) {
            if (entry.at_or_null("architecture").as_string() == "photon") saw_photon = true;
            if (entry.at_or_null("architecture").as_string() == "llama") saw_llama = true;
            int64_t cw = entry.at_or_null("context_window").as_int();
            int64_t cl = entry.at_or_null("context_length").as_int();
            int64_t mml = entry.at_or_null("max_model_len").as_int();
            int64_t mcl = entry.at_or_null("max_context_length").as_int();
            int64_t nct = entry.at_or_null("meta").at_or_null("n_ctx_train").as_int();
            CHECK(cw > 0);
            CHECK(cl == cw);
            CHECK(mml == cw);
            CHECK(mcl == cw);
            CHECK(nct == cw);
        }
        CHECK(saw_photon && saw_llama);

        auto props_raw = http_request_socketpair(srv, "GET /props HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        auto props_j = phollama::JsonValue::parse(extract_http_body(props_raw));
        CHECK(props_j.at_or_null("default_generation_settings").at_or_null("n_ctx").as_int() > 0);
    }

    // 3. Request to PHOTON model loads it (loaded_count == 1)
    {
        std::string body = R"({"model":"photon-toy-2level","messages":[{"role":"user","content":"Hi PHOTON"}],"max_tokens":8,"temperature":0.0})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        CHECK(j.at_or_null("x_photon_metrics").at_or_null("mode").as_string() == "recgen");
        CHECK(j.at_or_null("x_phollama_metrics").at_or_null("backend").as_string() == "photon");
        CHECK(reg.loaded_count() == 1);
    }

    // 4. Request to GGUF model evicts PHOTON (LRU) and serves GGUF cleanly
    {
        std::string body = R"({"model":"toy-llama-gguf","messages":[{"role":"user","content":"Hi Llama"}],"max_tokens":8,"temperature":0.0})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        CHECK(j.at_or_null("model").as_string() == "toy-llama-gguf");
        CHECK(j.at_or_null("usage").at_or_null("completion_tokens").as_int() == 8);
        CHECK(j.at_or_null("x_phollama_metrics").at_or_null("backend").as_string() == "llama.cpp");
        CHECK(j.at_or_null("x_phollama_metrics").at_or_null("architecture").as_string() == "llama");
        CHECK(!j.contains("x_photon_metrics"));
        CHECK(reg.loaded_count() == 1);
    }

    // 5. Second GGUF request with shared prefix checks cached_tokens > 0 in usage!
    {
        std::string body = R"({"model":"toy-llama-gguf","messages":[{"role":"user","content":"Hi Llama"}],"max_tokens":6,"temperature":0.0})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        CHECK(j.at_or_null("usage").at_or_null("prompt_tokens_details").at_or_null("cached_tokens").as_int() > 0);
    }

    // 6. /v1/completions, /v1/tokenize, /api/ps, /api/show, /api/generate
    {
        std::string tok_body = R"({"model":"toy-llama-gguf","text":"hello world"})";
        std::string tok_req = "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                              std::to_string(tok_body.size()) + "\r\n\r\n" + tok_body;
        auto tj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, tok_req)));
        CHECK(tj.at_or_null("count").as_int() > 0);

        std::string cmpl_body = R"({"model":"toy-llama-gguf","prompt":"Hello","max_tokens":5,"temperature":0.0})";
        std::string cmpl_req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                               std::to_string(cmpl_body.size()) + "\r\n\r\n" + cmpl_body;
        auto cj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, cmpl_req)));
        CHECK(cj.at_or_null("object").as_string() == "text_completion");

        auto ps_j = phollama::JsonValue::parse(extract_http_body(
            http_request_socketpair(srv, "GET /api/ps HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")));
        CHECK(ps_j.at_or_null("models").as_array().size() == 1);
        CHECK(ps_j.at_or_null("models").as_array()[0].at_or_null("context_length").as_int() > 0);

        std::string show_body = R"({"model":"toy-llama-gguf"})";
        std::string show_req = "POST /api/show HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                               std::to_string(show_body.size()) + "\r\n\r\n" + show_body;
        auto sj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, show_req)));
        CHECK(sj.at_or_null("model_info").at_or_null("general.architecture").as_string() == "llama");
        CHECK(sj.at_or_null("parameters").as_string().find("num_ctx ") != std::string::npos);
    }
}

void test_gguf_cli_subprocess_e2e(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[11/15] Testing real CLI binary with GGUF & mixed `--models-dir --stdio`...\n";
    std::string mix_dir = tmp_dir + "/cli_mixed";
    ::mkdir(mix_dir.c_str(), 0755);

    std::string phuf_path = mix_dir + "/photon.phuf";
    std::string gguf_path = mix_dir + "/llama.gguf";
    CHECK(std::system(("\"" + bin_path + "\" init-toy --out \"" + phuf_path + "\" --quant q8_0 >/dev/null").c_str()) == 0);
    create_toy_gguf_llama_model(gguf_path, 999);

    CHECK(std::system(("\"" + bin_path + "\" inspect \"" + gguf_path + "\" >/dev/null").c_str()) == 0);
    CHECK(std::system(("\"" + bin_path + "\" models --models-dir \"" + mix_dir + "\" >/dev/null").c_str()) == 0);
    CHECK(std::system(("\"" + bin_path + "\" run \"" + gguf_path + "\" -p \"Hi\" --max-tokens 6 --temp 0 >/dev/null").c_str()) == 0);
    CHECK(std::system(("\"" + bin_path + "\" bench --model \"" + gguf_path + "\" --prompt-tokens 12 --gen-tokens 6 >/dev/null").c_str()) == 0);

    std::string cnt_out = tmp_dir + "/gguf_cnt.txt";
    CHECK(std::system(("printf 'Hello Llama' | \"" + bin_path + "\" count-tokens --model \"" + gguf_path + "\" -q > \"" + cnt_out + "\"").c_str()) == 0);
    {
        std::ifstream ifs(cnt_out);
        int cnt = 0;
        ifs >> cnt;
        CHECK(cnt > 0);
    }

    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    CHECK(::pipe(in_pipe) == 0);
    CHECK(::pipe(out_pipe) == 0);

    pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::execl(bin_path.c_str(), bin_path.c_str(), "serve", "--models-dir", mix_dir.c_str(), "--stdio", nullptr);
        std::_Exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);

    std::string b1 = R"({"model":"photon-toy-2level","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0})";
    std::string b2 = R"({"model":"toy-llama-gguf","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0.0})";
    std::string reqs =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(b1.size()) + "\r\n\r\n" + b1 +
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
        std::to_string(b2.size()) + "\r\n\r\n" + b2;

    CHECK(::write(in_pipe[1], reqs.data(), reqs.size()) == static_cast<ssize_t>(reqs.size()));
    ::close(in_pipe[1]);

    std::string resp = read_all_fd(out_pipe[0]);
    ::close(out_pipe[0]);

    int status = 0;
    ::waitpid(pid, &status, 0);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

    // Ensure stdout starts cleanly with HTTP/1.1 (no llama.cpp log pollution on stdout!)
    CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0);
    CHECK(resp.find("\"photon-toy-2level\"") != std::string::npos);
    CHECK(resp.find("\"toy-llama-gguf\"") != std::string::npos);
    CHECK(resp.find("\"llama.cpp\"") != std::string::npos);
}

void test_gbnf_grammar_and_tool_enforcement(const std::string& tmp_dir) {
    std::cout << "[12/15] Testing GBNF Grammar Compiler + strict response_format & tool_choice enforcement on LlamaEngine...\n";

    auto schema = phollama::JsonValue::parse(R"({
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["ok", "err"]},
            "retry": {"type": "boolean"}
        },
        "required": ["status", "retry"]
    })");
    std::string gbnf = phollama::json_schema_to_gbnf(schema);
    CHECK(gbnf.find("root ::=") != std::string::npos);
    CHECK(gbnf.find("\"\\\"ok\\\"\"") != std::string::npos);

    std::string gguf_path = tmp_dir + "/toy-gbnf.gguf";
    create_toy_gguf_llama_model(gguf_path, 314);

    phollama::EngineLoadOptions lopts;
    lopts.context_size = 1024;
    lopts.n_parallel = 2;
    auto reg = std::make_shared<phollama::ModelRegistry>(lopts, 2);
    reg->register_model(gguf_path, "toy-gbnf", true);

    phollama::ServerConfig scfg;
    phollama::HttpServer srv(*reg, scfg);

    // 1. response_format json_schema strict enforcement
    {
        std::string body = R"({
            "model": "toy-gbnf",
            "messages": [{"role": "user", "content": "Return status"}],
            "max_tokens": 384,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["ok", "err"]},
                            "retry": {"type": "boolean"}
                        },
                        "required": ["status", "retry"]
                    }
                }
            }
        })";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto resp_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        std::string content = resp_j.at_or_null("choices").as_array()[0].at_or_null("message").at_or_null("content").as_string();
        auto parsed_content = phollama::JsonValue::parse(content);
        std::string st = parsed_content.at_or_null("status").as_string();
        CHECK(st == "ok" || st == "err");
        CHECK(parsed_content.at_or_null("retry").is_bool());
    }

    // 2. tools + tool_choice="required" strict GBNF enforcement
    {
        std::string body = R"({
            "model": "toy-gbnf",
            "messages": [{"role": "user", "content": "Call tool"}],
            "max_tokens": 512,
            "temperature": 0.0,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "check_flag",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "flag": {"type": "boolean"}
                        },
                        "required": ["flag"]
                    }
                }
            }],
            "tool_choice": "required"
        })";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto resp_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        const auto& choice = resp_j.at_or_null("choices").as_array()[0];
        CHECK(choice.at_or_null("finish_reason").as_string() == "tool_calls");
        const auto& tcs = choice.at_or_null("message").at_or_null("tool_calls").as_array();
        CHECK(!tcs.empty());
        CHECK(tcs[0].at_or_null("function").at_or_null("name").as_string() == "check_flag");
        auto args = phollama::JsonValue::parse(tcs[0].at_or_null("function").at_or_null("arguments").as_string());
        CHECK(args.at_or_null("flag").is_bool());
    }
}

void test_continuous_batching_multislot(const std::string& tmp_dir) {
    std::cout << "[14/15] Testing Continuous Batching Multi-Slot concurrent inference (`n_parallel=4`)...\n";
    std::string gguf_path = tmp_dir + "/toy-cb.gguf";
    create_toy_gguf_llama_model(gguf_path, 512);

    phollama::EngineLoadOptions lopts;
    lopts.context_size = 128;
    lopts.n_parallel = 4;
    lopts.enable_prefix_cache = true;
    auto eng = phollama::load_engine(gguf_path, lopts);

    std::vector<std::string> prompts = {
        "Alpha prompt for slot zero",
        "Beta prompt for slot one",
        "Gamma prompt for slot two",
        "Delta prompt for slot three"
    };
    std::vector<std::vector<uint32_t>> tok_prompts(4);
    std::vector<std::vector<uint32_t>> ref_outputs(4);

    phollama::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 12;

    for (size_t i = 0; i < 4; ++i) {
        tok_prompts[i] = eng->tokenize(prompts[i], true);
        ref_outputs[i] = eng->generate(tok_prompts[i], sp).token_ids;
        CHECK(ref_outputs[i].size() == 12);
    }

    // Now launch 4 concurrent threads hammering the engine simultaneously
    std::vector<phollama::GenerationResult> concurrent_res(4);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < 4; ++i) {
        threads.emplace_back([&, i]() {
            concurrent_res[i] = eng->generate(tok_prompts[i], sp);
        });
    }
    for (auto& th : threads) th.join();

    for (size_t i = 0; i < 4; ++i) {
        CHECK(concurrent_res[i].token_ids == ref_outputs[i]);
    }

    // Second concurrent wave extending each prompt verifies per-slot Prefix-Affinity KV Cache!
    std::vector<phollama::GenerationResult> wave2(4);
    std::vector<std::thread> threads2;
    for (size_t i = 0; i < 4; ++i) {
        threads2.emplace_back([&, i]() {
            auto p2 = tok_prompts[i];
            p2.insert(p2.end(), ref_outputs[i].begin(), ref_outputs[i].begin() + 3);
            wave2[i] = eng->generate(p2, sp);
        });
    }
    for (auto& th : threads2) th.join();

    size_t cache_hits = 0;
    for (size_t i = 0; i < 4; ++i) {
        CHECK(wave2[i].token_ids.size() == 12);
        if (wave2[i].stats.cached_prompt_tokens > 0) ++cache_hits;
    }
    CHECK(cache_hits == 4);
}

#endif // PHOLLAMA_HAS_LLAMACPP

class MockReasoningToolEngine final : public phollama::InferenceEngine {
public:
    MockReasoningToolEngine() {
        meta_.model_name = "mock-reasoner";
        meta_.architecture = "qwen3";
        meta_.format = "gguf";
        meta_.quantization = "Q4_K_M";
        meta_.vocab_size = 1000;
        meta_.max_context_tokens = 2048;
        meta_.is_photon = false;
        meta_.supports_prefix_cache = true;
    }

    const phollama::ModelMetadata& metadata() const override { return meta_; }
    std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
        return std::vector<uint32_t>(std::max<size_t>(1, text.size() / 4), 1);
    }
    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
        return "prompt";
    }
    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
        return phollama::parse_assistant_output_text(raw_text);
    }
    std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
    std::string inspect_report() const override { return "MockReasoningToolEngine\n"; }

    phollama::GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const phollama::SamplingParams&,
        const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
        std::vector<std::string> pieces = {
            "<thi",
            "nk>Step 1: inspect file.\n",
            "Step 2: call tool.</th",
            "ink>\n\nCalling now.<to",
            "ol_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.cpp\"}}</tool_",
            "call>Done."
        };
        phollama::GenerationResult res;
        res.stats.prompt_tokens = prompt_tokens.size();
        res.stats.completion_tokens = pieces.size();
        res.stats.is_photon = false;
        res.stats.backend = "mock";
        res.stats.architecture = "qwen3";
        res.finish_reason = "stop";
        for (size_t i = 0; i < pieces.size(); ++i) {
            res.token_ids.push_back(static_cast<uint32_t>(20 + i));
            res.text += pieces[i];
            if (on_token && !on_token(static_cast<uint32_t>(20 + i), pieces[i])) {
                break;
            }
        }
        return res;
    }

private:
    phollama::ModelMetadata meta_;
};

void test_reasoning_content_separation() {
    std::cout << "[13/15] Testing `<think>...</think>` reasoning_content separation (non-stream & SSE streaming)...\n";

    auto p1 = phollama::parse_assistant_output_text(
        "<think>Let me think.\nLine 2</think>\n\nHello!<tool_call>{\"name\":\"ls\",\"arguments\":{}}</tool_call>");
    CHECK(p1.reasoning_content == "Let me think.\nLine 2");
    CHECK(p1.content == "Hello!");
    CHECK(p1.tool_calls.size() == 1);

    auto p2 = phollama::parse_assistant_output_text("<think>Truncated thought");
    CHECK(p2.reasoning_content == "Truncated thought");
    CHECK(p2.content.empty());

    // Gemma 4 `<|channel>thought...<channel|>` and Mistral `[THINK]...[/THINK]`
    {
        auto pg_empty = phollama::parse_assistant_output_text(
            "<|channel>thought\n<channel|>Hello! How can I help you today?");
        CHECK(pg_empty.reasoning_content.empty());
        CHECK(pg_empty.content == "Hello! How can I help you today?");

        auto pg_nonempty = phollama::parse_assistant_output_text(
            "<|channel>thought\nStep 1.\n<channel|>Final answer.");
        CHECK(pg_nonempty.reasoning_content == "Step 1.");
        CHECK(pg_nonempty.content == "Final answer.");

        auto pg_trailing = phollama::parse_assistant_output_text(
            "Hello!<|channel>thought\n<channel|>");
        CHECK(pg_trailing.reasoning_content.empty());
        CHECK(pg_trailing.content == "Hello!");

        auto pm_mis = phollama::parse_assistant_output_text("[THINK]\nPlan\n[/THINK]\nDone");
        CHECK(pm_mis.reasoning_content == "Plan");
        CHECK(pm_mis.content == "Done");

        auto mg_eom = phollama::parse_assistant_output_text(
            "to=self<|message|>Plan step<|eom|><|start|>assistant to=user<|message|>Answer!<|eot|>");
        CHECK(mg_eom.reasoning_content == "Plan step");
        CHECK(mg_eom.content == "Answer!");

        auto mg_no_eom = phollama::parse_assistant_output_text(
            "to=self<|message|>Hello user<|start|>assistant to=user<|message|>Hello! How can I help you today?");
        CHECK(mg_no_eom.reasoning_content == "Hello user");
        CHECK(mg_no_eom.content == "Hello! How can I help you today?");

        auto mg_reply_only = phollama::parse_assistant_output_text(
            "to=user<|message|>Hello there!<|eot|>");
        CHECK(mg_reply_only.reasoning_content.empty());
        CHECK(mg_reply_only.content == "Hello there!");
    }

    phollama::ModelRegistry reg;
    reg.register_external_engine(std::make_shared<MockReasoningToolEngine>());
    phollama::ServerConfig scfg;
    phollama::HttpServer srv(reg, scfg);

    // Non-streaming JSON
    {
        std::string body = R"({"model":"mock-reasoner","messages":[{"role":"user","content":"Check"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],"stream":false})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        const auto& msg = j.at_or_null("choices").as_array()[0].at_or_null("message");
        CHECK(msg.at_or_null("reasoning_content").as_string() == "Step 1: inspect file.\nStep 2: call tool.");
        CHECK(msg.at_or_null("content").as_string() == "Calling now.Done.");
        CHECK(msg.at_or_null("tool_calls").as_array().size() == 1);
        CHECK(j.at_or_null("choices").as_array()[0].at_or_null("finish_reason").as_string() == "tool_calls");
    }

    // SSE Streaming
    {
        std::string body = R"({"model":"mock-reasoner","messages":[{"role":"user","content":"Check"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],"stream":true})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string raw = http_request_socketpair(srv, req);
        CHECK(raw.find("\"reasoning_content\"") != std::string::npos);
        CHECK(raw.find("\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("<think>") == std::string::npos);
        CHECK(raw.find("</think>") == std::string::npos);
        CHECK(raw.find("<tool_call>") == std::string::npos);
        CHECK(raw.find("</tool_call>") == std::string::npos);
    }

    // Gemma 4 `<|channel>thought\n<channel|>` SSE streaming (split across control tokens, empty thought suppressed)
    {
        class MockGemmaChannelEngine final : public phollama::InferenceEngine {
        public:
            MockGemmaChannelEngine() {
                meta_.model_name = "mock-gemma4";
                meta_.architecture = "gemma4";
                meta_.format = "gguf";
                meta_.quantization = "Q4_K_M";
                meta_.vocab_size = 1000;
                meta_.max_context_tokens = 2048;
            }
            const phollama::ModelMetadata& metadata() const override { return meta_; }
            std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
                return std::vector<uint32_t>(std::max<size_t>(1, text.size() / 4), 1);
            }
            std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
            std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                return "prompt";
            }
            phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
                return phollama::parse_assistant_output_text(raw_text);
            }
            std::vector<std::string> default_stop_sequences() const override { return {"<turn|>"}; }
            std::string inspect_report() const override { return "MockGemmaChannelEngine\n"; }
            phollama::GenerationResult generate(
                const std::vector<uint32_t>& prompt_tokens,
                const phollama::SamplingParams&,
                const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
                std::vector<std::string> pieces = {
                    "<|channel>", "thought", "\n", "<channel|>", "Hello!"
                };
                phollama::GenerationResult res;
                res.stats.prompt_tokens = prompt_tokens.size();
                res.stats.completion_tokens = pieces.size();
                res.stats.backend = "mock";
                res.stats.architecture = "gemma4";
                res.finish_reason = "stop";
                for (size_t i = 0; i < pieces.size(); ++i) {
                    res.token_ids.push_back(static_cast<uint32_t>(30 + i));
                    res.text += pieces[i];
                    if (on_token && !on_token(static_cast<uint32_t>(30 + i), pieces[i])) {
                        break;
                    }
                }
                return res;
            }
        private:
            phollama::ModelMetadata meta_;
        };

        phollama::ModelRegistry greg;
        greg.register_external_engine(std::make_shared<MockGemmaChannelEngine>());
        phollama::HttpServer gsrv(greg, scfg);
        std::string body = R"({"model":"mock-gemma4","messages":[{"role":"user","content":"Hello"}],"stream":true})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string raw = http_request_socketpair(gsrv, req);
        CHECK(raw.find("\"content\":\"Hello!\"") != std::string::npos);
        CHECK(raw.find("<|channel>") == std::string::npos);
        CHECK(raw.find("<channel|>") == std::string::npos);
        CHECK(raw.find("\"reasoning_content\"") == std::string::npos);
    }
}

void test_native_pull_and_live_registration(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[15/15] Testing native model pull (`parse_pull_spec`, `.part` resume, CLI `pull`, `/api/pull` live registration)...\n";

    auto s1 = phollama::parse_pull_spec("hf://Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M");
    CHECK(!s1.is_direct_url && s1.hf_repo == "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF" && s1.quant_hint == "Q4_K_M");

    auto s2 = phollama::parse_pull_spec("bartowski/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-Q8_0.gguf");
    CHECK(!s2.is_direct_url && s2.hf_repo == "bartowski/Llama-3.2-1B-Instruct-GGUF" &&
          s2.hf_filename == "Llama-3.2-1B-Instruct-Q8_0.gguf");

    auto s3 = phollama::parse_pull_spec("https://example.com/model.gguf?download=true");
    CHECK(s3.is_direct_url && s3.direct_url == "https://example.com/model.gguf?download=true");

    // `hf:` prefix (returned by `resolve_model_alias`) with and without `:quant` suffix
    auto s4 = phollama::parse_pull_spec("hf:Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M");
    CHECK(!s4.is_direct_url && s4.hf_repo == "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF" && s4.quant_hint == "Q4_K_M");

    auto s5 = phollama::parse_pull_spec("hf:Qwen/Qwen2.5-Coder-7B-Instruct-GGUF");
    CHECK(!s5.is_direct_url && s5.hf_repo == "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF" && s5.quant_hint == "Q4_K_M");

    for (const auto& entry : phollama::curated_catalog()) {
        auto parsed_alias = phollama::parse_pull_spec(phollama::resolve_model_alias(entry.alias));
        CHECK(!parsed_alias.is_direct_url);
        CHECK(parsed_alias.hf_repo.find("hf:") == std::string::npos);
        CHECK(parsed_alias.hf_repo.find('/') != std::string::npos);
        CHECK(!parsed_alias.quant_hint.empty());
    }

    // Verify `default_models_dir()` honors PHOLLAMA_MODELS and falls back to $HOME/.phollama/models
    {
        const char* orig_ph_models = std::getenv("PHOLLAMA_MODELS");
        const char* orig_home = std::getenv("HOME");
        std::string saved_ph_models = orig_ph_models ? orig_ph_models : "";
        bool had_ph_models = (orig_ph_models != nullptr);
        std::string saved_home = orig_home ? orig_home : "";
        bool had_home = (orig_home != nullptr);

        std::string custom_models_dir = tmp_dir + "/env_models";
        ::setenv("PHOLLAMA_MODELS", custom_models_dir.c_str(), 1);
        CHECK(phollama::default_models_dir() == custom_models_dir);

        std::string test_home = tmp_dir + "/env_home";
        ::unsetenv("PHOLLAMA_MODELS");
        ::setenv("HOME", test_home.c_str(), 1);
        CHECK(phollama::default_models_dir() == test_home + "/.phollama/models");

        if (had_ph_models) ::setenv("PHOLLAMA_MODELS", saved_ph_models.c_str(), 1);
        else ::unsetenv("PHOLLAMA_MODELS");
        if (had_home) ::setenv("HOME", saved_home.c_str(), 1);
        else ::unsetenv("HOME");
    }

    if (!phollama::has_pull_support()) {
        std::cout << "  (libcurl disabled; skipping transfer tests)\n";
        return;
    }

    // Create source model (use PHUF so test works in both full and PHOTON-only builds!)
    std::string src_model = tmp_dir + "/source-pull.phuf";
    phollama::create_toy_phuf_model(src_model, phollama::DType::Q8_0, 888);
    std::string file_url = "file://" + src_model;

    // 1. CLI `Phollama pull`
    std::string cli_models_dir = tmp_dir + "/cli_pulled";
    if (!bin_path.empty()) {
        std::string cmd = "\"" + bin_path + "\" pull \"" + file_url + "\" --models-dir \"" + cli_models_dir + "\" >/dev/null 2>&1";
        CHECK(std::system(cmd.c_str()) == 0);
        CHECK(phollama::detect_model_format(cli_models_dir + "/source-pull.phuf") == phollama::ModelFormat::Phuf);

        // 1b. End-to-end default models dir consistency across `pull`, `models`, and `serve` (no --models-dir)
        std::string fake_home = tmp_dir + "/fake_home_pull_serve";
        std::filesystem::create_directories(fake_home);
        std::string pull_def_cmd = "HOME=\"" + fake_home + "\" PHOLLAMA_MODELS=\"\" \"" + bin_path + "\" pull \"" + file_url + "\" >/dev/null 2>&1";
        CHECK(std::system(pull_def_cmd.c_str()) == 0);
        CHECK(phollama::detect_model_format(fake_home + "/.phollama/models/source-pull.phuf") == phollama::ModelFormat::Phuf);

        std::string models_out_path = tmp_dir + "/default_models_out.txt";
        std::string models_def_cmd = "HOME=\"" + fake_home + "\" PHOLLAMA_MODELS=\"\" \"" + bin_path + "\" models > \"" + models_out_path + "\" 2>&1";
        CHECK(std::system(models_def_cmd.c_str()) == 0);
        {
            std::ifstream ifs(models_out_path);
            std::string out((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            CHECK(out.find("photon-toy-2level") != std::string::npos);
        }

        int in_pipe[2] = {-1, -1};
        int out_pipe[2] = {-1, -1};
        CHECK(::pipe(in_pipe) == 0);
        CHECK(::pipe(out_pipe) == 0);
        pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            ::setenv("HOME", fake_home.c_str(), 1);
            ::unsetenv("PHOLLAMA_MODELS");
            ::dup2(in_pipe[0], STDIN_FILENO);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::close(in_pipe[0]);
            ::close(in_pipe[1]);
            ::close(out_pipe[0]);
            ::close(out_pipe[1]);
            ::execl(bin_path.c_str(), bin_path.c_str(), "serve", "--stdio", nullptr);
            std::_Exit(127);
        }
        ::close(in_pipe[0]);
        ::close(out_pipe[1]);

        std::string req = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        CHECK(::write(in_pipe[1], req.data(), req.size()) == static_cast<ssize_t>(req.size()));
        ::close(in_pipe[1]);

        std::string resp = read_all_fd(out_pipe[0]);
        ::close(out_pipe[0]);

        int status = 0;
        ::waitpid(pid, &status, 0);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0);
        auto srv_models_j = phollama::JsonValue::parse(extract_http_body(resp));
        const auto& srv_data = srv_models_j.at_or_null("data").as_array();
        CHECK(srv_data.size() == 1);
        CHECK(srv_data[0].at_or_null("id").as_string() == "photon-toy-2level");
    }

    // 2. Partial `.part` resume verification
    std::string resume_dest = tmp_dir + "/resumed.phuf";
    std::string part_file = resume_dest + ".part";
    std::string orig_bytes;
    {
        std::ifstream ifs(src_model, std::ios::binary);
        orig_bytes.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::ofstream ofs(part_file, std::ios::binary);
        ofs.write(orig_bytes.data(), static_cast<std::streamsize>(orig_bytes.size() / 2));
    }
    phollama::PullOptions r_opts;
    r_opts.output_path = resume_dest;
    r_opts.allow_resume = true;
    auto r_res = phollama::pull_model(file_url, r_opts);
    CHECK(r_res.total_bytes == orig_bytes.size());
    {
        std::ifstream ifs(resume_dest, std::ios::binary);
        std::string got((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(got == orig_bytes);
    }

    // 3. HTTP POST /api/pull (NDJSON) -> live registration in ModelRegistry -> immediate inference!
    std::string srv_models_dir = tmp_dir + "/srv_pulled";
    phollama::ModelRegistry reg;
    phollama::ServerConfig scfg;
    scfg.ollama_compat = true;
    scfg.models_dir = srv_models_dir;
    phollama::HttpServer srv(reg, scfg);

    std::string pull_body = "{\"name\":\"" + file_url + "\",\"stream\":true}";
    std::string pull_req = "POST /api/pull HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(pull_body.size()) + "\r\n\r\n" + pull_body;
    std::string pull_resp = http_request_socketpair(srv, pull_req);
    CHECK(pull_resp.find("\"status\":\"success\"") != std::string::npos);
    CHECK(reg.model_count() == 1);

    auto models_j = phollama::JsonValue::parse(extract_http_body(
        http_request_socketpair(srv, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")));
    CHECK(models_j.at_or_null("data").as_array().size() == 1);

    std::string chat_body = R"({"model":"photon-toy-2level","messages":[{"role":"user","content":"Hello pulled model"}],"max_tokens":4,"temperature":0.0})";
    std::string chat_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body;
    auto chat_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, chat_req)));
    CHECK(chat_j.at_or_null("usage").at_or_null("completion_tokens").as_int() == 4);

    // 4. Regression test: HTTP 302 redirect (1.10 KiB body) must NOT emit false `downloading` progress
    if (can_loopback_tcp()) {
        int srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(srv_fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        socklen_t alen = sizeof(addr);
        CHECK(::getsockname(srv_fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
        const uint16_t rport = ntohs(addr.sin_port);
        CHECK(::listen(srv_fd, 4) == 0);

        std::thread redir_srv([srv_fd, rport, orig_bytes]() {
            const std::string redir_body(1126, 'R'); // 1.10 KiB dummy HF 302 body
            for (int req_i = 0; req_i < 2; ++req_i) {
                int cfd = ::accept(srv_fd, nullptr, nullptr);
                if (cfd < 0) break;
                char buf[2048];
                (void)::read(cfd, buf, sizeof(buf));
                if (req_i == 0) {
                    std::string hdr =
                        "HTTP/1.1 302 Found\r\n"
                        "Location: http://127.0.0.1:" + std::to_string(rport) + "/real.phuf\r\n"
                        "Content-Length: " + std::to_string(redir_body.size()) + "\r\n"
                        "Connection: close\r\n\r\n";
                    (void)::write(cfd, hdr.data(), hdr.size());
                    (void)::write(cfd, redir_body.data(), redir_body.size());
                } else {
                    std::string hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Length: " + std::to_string(orig_bytes.size()) + "\r\n"
                        "Connection: close\r\n\r\n";
                    (void)::write(cfd, hdr.data(), hdr.size());
                    size_t off = 0;
                    while (off < orig_bytes.size()) {
                        ssize_t w = ::write(cfd, orig_bytes.data() + off, orig_bytes.size() - off);
                        if (w <= 0) break;
                        off += static_cast<size_t>(w);
                    }
                }
                ::close(cfd);
            }
            ::close(srv_fd);
        });

        std::vector<phollama::PullProgress> events;
        phollama::PullOptions redir_opts;
        redir_opts.output_path = tmp_dir + "/redirected.phuf";
        redir_opts.allow_resume = false;
        auto redir_res = phollama::pull_model(
            "http://127.0.0.1:" + std::to_string(rport) + "/redirect.phuf",
            redir_opts,
            [&](const phollama::PullProgress& p) {
                events.push_back(p);
                return true;
            });
        redir_srv.join();

        CHECK(redir_res.total_bytes == orig_bytes.size());
        CHECK(phollama::detect_model_format(redir_opts.output_path) == phollama::ModelFormat::Phuf);
        bool saw_real_dl = false;
        for (const auto& ev : events) {
            if (ev.status == "downloading") {
                CHECK(ev.total_bytes != 1126);
                if (ev.total_bytes == orig_bytes.size()) {
                    saw_real_dl = true;
                }
            }
        }
        CHECK(saw_real_dl);
    }
}

#if defined(PHOLLAMA_HAS_LLAMACPP)

void create_toy_gguf_custom_model(const std::string& out_path,
                                  uint32_t seed,
                                  uint32_t n_embd,
                                  uint32_t n_head,
                                  uint32_t n_head_kv,
                                  uint32_t n_expert = 0,
                                  uint32_t n_expert_used = 0) {
    const uint32_t n_vocab = 261;
    const uint32_t n_layer = 2;
    const uint32_t n_ff = 128;
    const uint32_t head_dim = n_embd / n_head;
    const uint32_t n_ctx = 1024;

    gguf_context* gf = gguf_init_empty();
    CHECK(gf != nullptr);

    gguf_set_val_str(gf, "general.architecture", "llama");
    gguf_set_val_str(gf, "general.name", n_expert > 0 ? "toy-moe-gguf" : "toy-hd64-gguf");
    gguf_set_val_u32(gf, "general.file_type", 0);
    gguf_set_val_u32(gf, "llama.vocab_size", n_vocab);
    gguf_set_val_u32(gf, "llama.context_length", n_ctx);
    gguf_set_val_u32(gf, "llama.embedding_length", n_embd);
    gguf_set_val_u32(gf, "llama.block_count", n_layer);
    gguf_set_val_u32(gf, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(gf, "llama.attention.head_count", n_head);
    gguf_set_val_u32(gf, "llama.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gf, "llama.rope.dimension_count", head_dim);
    gguf_set_val_f32(gf, "llama.rope.freq_base", 10000.0f);
    if (n_expert > 0) {
        gguf_set_val_u32(gf, "llama.expert_count", n_expert);
        gguf_set_val_u32(gf, "llama.expert_used_count", n_expert_used);
    }

    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char*> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> tok_types(n_vocab, 6);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>"; tok_types[1] = 3;
    tok_strs[2] = "</s>"; tok_types[2] = 3;
    tok_strs[3] = "<|im_end|>"; tok_types[3] = 3;
    tok_strs[4] = "\xE2\x96\x81"; tok_types[4] = 1;
    for (uint32_t b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        tok_strs[5 + b] = buf;
        tok_types[5 + b] = 6;
    }
    for (uint32_t i = 0; i < n_vocab; ++i) tok_ptrs[i] = tok_strs[i].c_str();

    gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
    gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_bool(gf, "tokenizer.ggml.add_space_prefix", false);
    gguf_set_val_str(gf, "tokenizer.chat_template",
                     "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}");

    const size_t n_tensors = 3 + n_layer * 12;
    const size_t meta_mem = ggml_tensor_overhead() * (n_tensors + 8) + 8192;
    ggml_init_params gparams{meta_mem, nullptr, true};
    ggml_context* gctx = ggml_init(gparams);
    CHECK(gctx != nullptr);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::vector<std::vector<float>> storage;
    storage.reserve(n_tensors);

    auto add_1d_ones = [&](const std::string& name, int64_t n0) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0), 1.0f);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };

    auto add_2d_rand = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1));
        for (float& v : storage.back()) v = dist(rng);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };

    auto add_3d_rand = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1 * n2));
        for (float& v : storage.back()) v = dist(rng);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };

    add_2d_rand("token_embd.weight", n_embd, n_vocab);
    add_1d_ones("output_norm.weight", n_embd);
    add_2d_rand("output.weight", n_embd, n_vocab);
    // Keep control/EOG rows (0..3) at 0 so random seed/stdlib differences never emit early EOS.
    std::fill(storage.back().begin(), storage.back().begin() + static_cast<size_t>(4 * n_embd), 0.0f);

    int64_t kv_dim = static_cast<int64_t>(n_head_kv * head_dim);
    for (uint32_t i = 0; i < n_layer; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        add_1d_ones(p + "attn_norm.weight", n_embd);
        add_2d_rand(p + "attn_q.weight", n_embd, n_embd);
        add_2d_rand(p + "attn_k.weight", n_embd, kv_dim);
        add_2d_rand(p + "attn_v.weight", n_embd, kv_dim);
        add_2d_rand(p + "attn_output.weight", n_embd, n_embd);
        add_1d_ones(p + "ffn_norm.weight", n_embd);
        if (n_expert == 0) {
            add_2d_rand(p + "ffn_gate.weight", n_embd, n_ff);
            add_2d_rand(p + "ffn_up.weight", n_embd, n_ff);
            add_2d_rand(p + "ffn_down.weight", n_ff, n_embd);
        } else {
            add_2d_rand(p + "ffn_gate_inp.weight", n_embd, n_expert);
            add_3d_rand(p + "ffn_gate_exps.weight", n_embd, n_ff, n_expert);
            add_3d_rand(p + "ffn_up_exps.weight", n_embd, n_ff, n_expert);
            add_3d_rand(p + "ffn_down_exps.weight", n_ff, n_embd, n_expert);
        }
    }

    CHECK(gguf_write_to_file(gf, out_path.c_str(), false));
    ggml_free(gctx);
    gguf_free(gf);
}

void test_cross_slot_radix_kv_and_quantized_kv(const std::string& tmp_dir) {
    std::cout << "[16/20] Testing Cross-Slot Shared Radix Prefix KV Cache & Quantized KV Cache (q8_0 / q4_0)...\n";
    std::string gguf_hd64 = tmp_dir + "/toy-hd64.gguf";
    // n_embd=128, n_head=2 => head_dim=64 (divisible by Q8_0 / Q4_0 block size 32)
    create_toy_gguf_custom_model(gguf_hd64, 2026, 128, 2, 2, 0, 0);

    // Reference uncached engine for bit-exact equivalence verification
    phollama::EngineLoadOptions ref_opts;
    ref_opts.context_size = 256;
    ref_opts.n_parallel = 1;
    ref_opts.enable_prefix_cache = false;
    phollama::LlamaEngine ref_eng(gguf_hd64, ref_opts);

    // 1. Virtual Radix Snapshot survival across complete active-slot eviction (n_parallel=2, radix_seqs=6)
    {
        phollama::EngineLoadOptions r_opts;
        r_opts.context_size = 256;
        r_opts.n_parallel = 2;
        r_opts.radix_cache_sequences = 6;
        r_opts.enable_prefix_cache = true;
        phollama::LlamaEngine radix_eng(gguf_hd64, r_opts);

        std::string shared_prefix =
            "Shared coding agent instructions: inspect all headers, preserve invariants, and verify types. ";
        auto pA = radix_eng.tokenize(shared_prefix + "Task Alpha", true);
        auto pB = radix_eng.tokenize(shared_prefix + "Task Beta", true);

        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 10;

        auto rA = radix_eng.generate(pA, sp);
        CHECK(rA.stats.cached_prompt_tokens == 0);
        CHECK(radix_eng.radix_cache_entry_count() >= 1);

        // Overwrite BOTH active slots (0 and 1) concurrently with unrelated prompts so pA only lives in virtual Radix pool
        auto u1 = radix_eng.tokenize("Completely unrelated prompt number one XYZ", true);
        auto u2 = radix_eng.tokenize("Another unrelated prompt number two UVW", true);
        std::thread t1([&]() { (void)radix_eng.generate(u1, sp); });
        std::thread t2([&]() { (void)radix_eng.generate(u2, sp); });
        t1.join();
        t2.join();

        // Now run pB: must fork zero-copy from virtual Radix snapshot!
        auto rB = radix_eng.generate(pB, sp);
        auto rB_ref = ref_eng.generate(pB, sp);
        CHECK(rB.stats.radix_cache_hit == true);
        CHECK(rB.stats.cached_prompt_tokens >= 60);
        CHECK(rB.token_ids == rB_ref.token_ids);

        // Cold-start concurrent shared-prefix coalescing across parallel threads
        radix_eng.clear_prefix_cache();
        CHECK(radix_eng.radix_cache_entry_count() == 0);
        auto c1 = radix_eng.tokenize(shared_prefix + "Branch 1", true);
        auto c2 = radix_eng.tokenize(shared_prefix + "Branch 2", true);
        phollama::GenerationResult cr1, cr2;
        std::thread ct1([&]() { cr1 = radix_eng.generate(c1, sp); });
        std::thread ct2([&]() { cr2 = radix_eng.generate(c2, sp); });
        ct1.join();
        ct2.join();
        CHECK(cr1.stats.radix_cache_hit || cr2.stats.radix_cache_hit);
        CHECK(cr1.stats.cached_prompt_tokens >= 60 || cr2.stats.cached_prompt_tokens >= 60);
        CHECK(cr1.token_ids == ref_eng.generate(c1, sp).token_ids);
        CHECK(cr2.token_ids == ref_eng.generate(c2, sp).token_ids);
    }

    // 2. Native Quantized KV Cache (K=q8_0, V=q4_0)
    {
        phollama::EngineLoadOptions q_opts;
        q_opts.context_size = 256;
        q_opts.n_parallel = 2;
        q_opts.cache_type_k = "q8_0";
        q_opts.cache_type_v = "q4_0";
        q_opts.flash_attn = true;
        auto q_eng = phollama::load_engine(gguf_hd64, q_opts);

        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 8;
        auto qr = q_eng->generate(q_eng->tokenize("Quantized KV cache test", true), sp);
        CHECK(qr.token_ids.size() == 8);
        CHECK(qr.stats.kv_cache_type_k == "q8_0");
        CHECK(qr.stats.kv_cache_type_v == "q4_0");
        CHECK(qr.stats.kv_reduction_ratio > 2.4);
    }
}

void test_speculative_decoding_ngram_and_draft_model(const std::string& tmp_dir) {
    std::cout << "[17/20] Testing Speculative Decoding (Zero-Weight N-gram Prompt Lookup & Companion Draft GGUF)...\n";
    std::string target_path = tmp_dir + "/spec-target.gguf";
    std::string mismatch_draft_path = tmp_dir + "/spec-draft-mismatch.gguf";
    create_toy_gguf_llama_model(target_path, 601);
    create_toy_gguf_llama_model(mismatch_draft_path, 909);

    phollama::EngineLoadOptions base_opts;
    base_opts.context_size = 512;
    base_opts.n_parallel = 1;
    base_opts.enable_prefix_cache = false;
    base_opts.spec_ngram = false;
    auto base_eng = phollama::load_engine(target_path, base_opts);

    phollama::SamplingParams greedy_sp;
    greedy_sp.temperature = 0.0f;
    greedy_sp.max_tokens = 16;

    // 1. Zero-Weight N-gram Prompt Lookup: seed prompt with target's greedy continuation to test hits + rejections
    {
        auto probe_prompt = base_eng->tokenize("REPEAT_KEY:", true);
        auto probe_out = base_eng->generate(probe_prompt, greedy_sp);
        std::vector<uint32_t> seeded_prompt = probe_prompt;
        seeded_prompt.insert(seeded_prompt.end(), probe_out.token_ids.begin(), probe_out.token_ids.end());
        auto suffix = base_eng->tokenize("\nAgain REPEAT_KEY:", false);
        seeded_prompt.insert(seeded_prompt.end(), suffix.begin(), suffix.end());

        auto ref_res = base_eng->generate(seeded_prompt, greedy_sp);

        phollama::EngineLoadOptions ng_opts = base_opts;
        ng_opts.spec_ngram = true;
        ng_opts.spec_draft_max = 5;
        ng_opts.spec_ngram_min = 2;
        ng_opts.spec_ngram_max = 4;
        auto ng_eng = phollama::load_engine(target_path, ng_opts);

        auto ng_res = ng_eng->generate(seeded_prompt, greedy_sp);
        CHECK(ng_res.stats.drafted_tokens > 0);
        CHECK(ng_res.token_ids == ref_res.token_ids);
    }

    // 2. Companion Draft GGUF Model: matched draft (100% acceptance) AND mismatched draft (rejection + KV rollback)
    {
        auto test_prompt = base_eng->tokenize("Speculative companion draft verification test", true);
        auto ref_res = base_eng->generate(test_prompt, greedy_sp);

        // 2a. Matched draft == target -> 100% acceptance rate + bit-exact match
        phollama::EngineLoadOptions match_opts = base_opts;
        match_opts.draft_model_path = target_path;
        match_opts.spec_draft_max = 4;
        auto match_eng = phollama::load_engine(target_path, match_opts);
        auto match_res = match_eng->generate(test_prompt, greedy_sp);
        CHECK(match_res.stats.drafted_tokens > 0);
        CHECK(match_res.stats.accepted_draft_tokens == match_res.stats.drafted_tokens);
        CHECK(match_res.token_ids == ref_res.token_ids);

        // 2b. Mismatched draft != target -> forces rejections & KV rollbacks, MUST STILL be bit-exact!
        phollama::EngineLoadOptions mis_opts = base_opts;
        mis_opts.draft_model_path = mismatch_draft_path;
        mis_opts.spec_draft_max = 5;
        auto mis_eng = phollama::load_engine(target_path, mis_opts);
        auto mis_res = mis_eng->generate(test_prompt, greedy_sp);
        CHECK(mis_res.stats.drafted_tokens > 0);
        CHECK(mis_res.token_ids == ref_res.token_ids);

        // 2c. GBNF grammar + Speculative Decoding
        phollama::SamplingParams gbnf_sp = greedy_sp;
        gbnf_sp.max_tokens = 64;
        gbnf_sp.grammar = phollama::json_schema_to_gbnf(phollama::JsonValue::parse(
            R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})"));
        auto gbnf_res = mis_eng->generate(test_prompt, gbnf_sp);
        auto parsed_j = phollama::JsonValue::parse(gbnf_res.text);
        CHECK(parsed_j.at_or_null("ok").is_bool());

        // 2d. Stochastic Speculative Rejection Sampling (temperature > 0)
        phollama::SamplingParams stoch_sp;
        stoch_sp.temperature = 0.8f;
        stoch_sp.top_k = 16;
        stoch_sp.top_p = 0.9f;
        stoch_sp.max_tokens = 14;
        stoch_sp.seed = 4242;
        auto stoch_res = mis_eng->generate(test_prompt, stoch_sp);
        CHECK(stoch_res.token_ids.size() == 14);
        CHECK(stoch_res.stats.drafted_tokens > 0);

        // 2e. Stochastic Speculative Decoding + GBNF grammar (verifies zero double-accept corruption)
        phollama::SamplingParams stoch_gbnf_sp = gbnf_sp;
        stoch_gbnf_sp.temperature = 0.7f;
        stoch_gbnf_sp.top_k = 16;
        stoch_gbnf_sp.seed = 5151;
        auto stoch_gbnf_res = mis_eng->generate(test_prompt, stoch_gbnf_sp);
        auto parsed_sg = phollama::JsonValue::parse(stoch_gbnf_res.text);
        CHECK(parsed_sg.at_or_null("ok").is_bool());
    }
}

void test_strata_moe_gguf_offloading(const std::string& tmp_dir) {
    std::cout << "[18/20] Testing Strata-Style MoE GGUF Tensor Offloading (--cpu-moe, --n-cpu-moe, --moe-cache-mib, --warmup)...\n";
    std::string moe_path = tmp_dir + "/toy-moe.gguf";
    // 4-expert Top-2 Mixtral/Llama MoE GGUF model
    create_toy_gguf_custom_model(moe_path, 707, 64, 4, 2, /*n_expert=*/4, /*n_expert_used=*/2);

    phollama::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 12;

    phollama::EngineLoadOptions std_opts;
    std_opts.context_size = 256;
    std_opts.n_parallel = 1;
    auto std_eng = phollama::load_engine(moe_path, std_opts);
    auto prompt = std_eng->tokenize("Route tokens across 4 experts", true);
    auto std_res = std_eng->generate(prompt, sp);
    CHECK(std_res.token_ids.size() == 12);

    // Load with Strata-style CPU MoE expert pinning + MoE cache + warmup
    phollama::EngineLoadOptions strata_opts;
    strata_opts.context_size = 256;
    strata_opts.n_parallel = 2;
    strata_opts.cpu_moe = true;
    strata_opts.moe_cache_mib = 8;
    strata_opts.moe_cache_cpu_share = 0.5f;
    strata_opts.load_mode = "mmap";
    strata_opts.lazy_mode = "auto";
    strata_opts.warmup = true;
    auto strata_eng = phollama::load_engine(moe_path, strata_opts);

    CHECK(strata_eng->metadata().extra_details.at("moe_cpu_offload").as_bool() == true);
    CHECK(strata_eng->inspect_report().find("CPU/RAM expert tiering active") != std::string::npos);
    auto strata_res = strata_eng->generate(prompt, sp);
    CHECK(strata_res.token_ids == std_res.token_ids);

    // Partial layer offload (--n-cpu-moe 1)
    phollama::EngineLoadOptions partial_opts;
    partial_opts.context_size = 256;
    partial_opts.n_parallel = 1;
    partial_opts.n_cpu_moe = 1;
    auto partial_eng = phollama::load_engine(moe_path, partial_opts);
    CHECK(partial_eng->metadata().extra_details.at("moe_cpu_offload").as_bool() == true);
    auto partial_res = partial_eng->generate(prompt, sp);
    CHECK(partial_res.token_ids == std_res.token_ids);
}

#endif // PHOLLAMA_HAS_LLAMACPP

// Mock engine that thinks endlessly unless `</think>` appears in the prompt, used to test budget guard.
class MockEndlessThinkEngine final : public phollama::InferenceEngine {
public:
    MockEndlessThinkEngine() {
        meta_.model_name = "mock-endless-think";
        meta_.architecture = "qwen3";
        meta_.format = "gguf";
        meta_.quantization = "Q4_K_M";
        meta_.vocab_size = 256;
        meta_.max_context_tokens = 2048;
        meta_.is_photon = false;
        meta_.supports_prefix_cache = true;
    }

    const phollama::ModelMetadata& metadata() const override { return meta_; }
    std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
        std::vector<uint32_t> out;
        out.reserve(text.size());
        for (unsigned char c : text) out.push_back(static_cast<uint32_t>(c));
        return out;
    }
    std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
        std::string s;
        s.reserve(ids.size());
        for (uint32_t id : ids) s.push_back(static_cast<char>(id & 0xFF));
        return s;
    }
    std::string format_chat(const std::vector<phollama::ChatMessage>& msgs,
                            const phollama::JsonArray&,
                            bool) const override {
        std::string out;
        for (const auto& m : msgs) out += m.role + ":" + m.content + "\n";
        out += "assistant:";
        return out;
    }
    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
        return phollama::parse_assistant_output_text(raw_text);
    }
    std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
    std::string inspect_report() const override { return "MockEndlessThinkEngine\n"; }

    phollama::GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const phollama::SamplingParams& params,
        const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
        std::string p_str = detokenize(prompt_tokens, true);
        phollama::GenerationResult res;
        res.stats.prompt_tokens = prompt_tokens.size();
        res.stats.is_photon = false;
        res.stats.backend = "mock";
        res.stats.architecture = "qwen3";
        res.finish_reason = "stop";

        std::vector<std::string> pieces;
        if (p_str.find("</think>") != std::string::npos) {
            pieces = {"Final ", "answer: ", "42"};
        } else {
            pieces.push_back("<think>");
            for (uint32_t i = 0; i < params.max_tokens; ++i) {
                pieces.push_back("hmm ");
            }
        }

        for (size_t i = 0; i < pieces.size() && res.token_ids.size() < params.max_tokens; ++i) {
            res.token_ids.push_back(65u);
            res.text += pieces[i];
            if (on_token && !on_token(65u, pieces[i])) {
                break;
            }
        }
        res.stats.completion_tokens = res.token_ids.size();
        if (res.token_ids.size() >= params.max_tokens) res.finish_reason = "length";
        return res;
    }

private:
    phollama::ModelMetadata meta_;
};

void test_thinking_budget_and_answer_room_enforcement(const std::string& tmp_dir) {
    std::cout << "[19/20] Testing Enforced Thinking Budget & Answer Room (PhotonEngine, LlamaEngine & HTTP Server)...\n";

    // 1. Native PhotonEngine KV-loop ForcedWrapup
    {
        std::string phuf_path = tmp_dir + "/think-photon.phuf";
        phollama::create_toy_phuf_model(phuf_path, phollama::DType::F32, 303);
        phollama::PhufFile pf;
        pf.open(phuf_path);
        phollama::PhotonEngine peng(pf);

        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 24;
        sp.prompt_opens_think = true;
        sp.reasoning_budget_tokens = 3;
        sp.reasoning_budget_message = "wrap-now";

        auto pres = peng.generate({1, 20, 30, 40}, sp);
        CHECK(pres.stats.thinking_budget_forced_close == true);
        CHECK(pres.stats.thinking_tokens == 3);
        CHECK(pres.text.find("wrap-now\n</think>\n\n") != std::string::npos);
        CHECK(pres.token_ids.size() == 24);

        // Default SamplingParams enables Answer Room automatically (triggers before random EOS at tok 9)
        phollama::SamplingParams sp_def;
        CHECK(sp_def.enable_answer_room == true);
        CHECK(sp_def.reasoning_budget_tokens == -1);
        sp_def.temperature = 0.0f;
        sp_def.max_tokens = 20;
        sp_def.prompt_opens_think = true;
        auto pres_def = peng.generate({1, 20, 30, 40}, sp_def);
        CHECK(pres_def.stats.thinking_budget_forced_close == true);
        CHECK(pres_def.text.find("</think>") != std::string::npos);

        // Explicit enable_answer_room = false disables Answer Room forced close
        phollama::SamplingParams sp_off = sp_def;
        sp_off.enable_answer_room = false;
        auto pres_off = peng.generate({1, 20, 30, 40}, sp_off);
        CHECK(pres_off.stats.thinking_budget_forced_close == false);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 2. Native LlamaEngine KV-loop ForcedWrapup (single pass, zero re-prefill)
    {
        std::string gguf_path = tmp_dir + "/think-llama.gguf";
        create_toy_gguf_llama_model(gguf_path, 404);
        phollama::EngineLoadOptions lopts;
        lopts.context_size = 256;
        lopts.n_parallel = 1;
        auto leng = phollama::load_engine(gguf_path, lopts);

        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 28;
        sp.prompt_opens_think = true;
        sp.reasoning_budget_tokens = 4;
        sp.reasoning_budget_message = "stop-think";

        auto lres = leng->generate(leng->tokenize("Solve:<think>", true), sp);
        CHECK(lres.stats.thinking_budget_forced_close == true);
        CHECK(lres.stats.thinking_tokens == 4);
        CHECK(lres.text.find("stop-think\n</think>\n\n") != std::string::npos);
        CHECK(lres.token_ids.size() == 28);

        // Default SamplingParams enables Answer Room automatically on LlamaEngine
        {
            phollama::SamplingParams sp_ldef;
            CHECK(sp_ldef.enable_answer_room == true);
            sp_ldef.temperature = 0.0f;
            sp_ldef.max_tokens = 48;
            sp_ldef.prompt_opens_think = true;
            auto lres_def = leng->generate(leng->tokenize("Solve:<think>", true), sp_ldef);
            CHECK(lres_def.stats.thinking_budget_forced_close == true);
            CHECK(lres_def.text.find("</think>") != std::string::npos);

            phollama::SamplingParams sp_loff = sp_ldef;
            sp_loff.enable_answer_room = false;
            auto lres_off = leng->generate(leng->tokenize("Solve:<think>", true), sp_loff);
            CHECK(lres_off.stats.thinking_budget_forced_close == false);
        }

        // Context-clamped Answer Room: max_tokens >> context_size still forces </think> before context exhaustion
        phollama::EngineLoadOptions lopts_small;
        lopts_small.context_size = 64;
        lopts_small.n_parallel = 1;
        auto leng_small = phollama::load_engine(gguf_path, lopts_small);

        phollama::SamplingParams sp_ctx;
        sp_ctx.temperature = 0.0f;
        sp_ctx.max_tokens = 4096;
        sp_ctx.prompt_opens_think = true;
        sp_ctx.enable_answer_room = true;
        sp_ctx.reasoning_budget_tokens = -1;

        auto lres_ctx = leng_small->generate(leng_small->tokenize("Solve:<think>", true), sp_ctx);
        CHECK(lres_ctx.stats.thinking_budget_forced_close == true);
        size_t close_pos = lres_ctx.text.find("</think>");
        CHECK(close_pos != std::string::npos);
        CHECK(lres_ctx.text.size() > close_pos + 8);
        CHECK(lres_ctx.token_ids.size() < sp_ctx.max_tokens);
        if (lres_ctx.finish_reason == "length") {
            CHECK(lres_ctx.stats.hit_context_limit == true);
        }

        // Test A: Penalty ring buffer resets at forced `</think>` -> answer boundary
        // so thinking/wrap-up tokens do not penalize the first final-answer tokens.
        {
            const std::string prompt_str = "Solve:<think>";
            const auto prompt_ids = leng->tokenize(prompt_str, true);

            phollama::SamplingParams sp_pen;
            sp_pen.temperature = 0.0f;
            sp_pen.max_tokens = 32;
            sp_pen.prompt_opens_think = true;
            sp_pen.reasoning_budget_tokens = 4;
            sp_pen.reasoning_budget_message = "stop-think";
            sp_pen.presence_penalty = 5.0f;
            sp_pen.repeat_penalty = 1.0f;
            sp_pen.frequency_penalty = 0.0f;

            auto res_forced = leng->generate(prompt_ids, sp_pen);
            CHECK(res_forced.stats.thinking_budget_forced_close == true);
            const std::string marker = "stop-think\n</think>\n\n";
            const size_t mpos = res_forced.text.find(marker);
            CHECK(mpos != std::string::npos);
            const std::string forced_after = res_forced.text.substr(mpos + marker.size());
            CHECK(!forced_after.empty());

            // Fresh prefill of the exact same prompt + thinking + wrap-up prefix with identical penalties.
            const auto marker_toks = leng->tokenize("\nstop-think\n</think>\n\n", false);
            std::vector<uint32_t> fresh_prompt = prompt_ids;
            size_t prefix_end = 0;
            for (size_t i = 0; i + marker_toks.size() <= res_forced.token_ids.size(); ++i) {
                if (std::equal(marker_toks.begin(), marker_toks.end(), res_forced.token_ids.begin() + static_cast<ptrdiff_t>(i))) {
                    prefix_end = i + marker_toks.size();
                    break;
                }
            }
            CHECK(prefix_end > 0);
            CHECK(prefix_end < res_forced.token_ids.size());
            fresh_prompt.insert(fresh_prompt.end(), res_forced.token_ids.begin(), res_forced.token_ids.begin() + static_cast<ptrdiff_t>(prefix_end));

            phollama::SamplingParams sp_fresh;
            sp_fresh.temperature = 0.0f;
            sp_fresh.max_tokens = static_cast<uint32_t>(res_forced.token_ids.size() - prefix_end);
            sp_fresh.prompt_opens_think = false;
            sp_fresh.reasoning_budget_tokens = -1;
            sp_fresh.presence_penalty = 5.0f;
            sp_fresh.repeat_penalty = 1.0f;
            sp_fresh.frequency_penalty = 0.0f;

            auto res_fresh = leng->generate(fresh_prompt, sp_fresh);
            CHECK(res_fresh.text == forced_after);
        }

        // Test B: Post-close suppression prevents stray second non-EOG `</think>` tokens
        // after natural close, budget=0 forced close, and budget>0 forced close.
        {
            const std::string sup_path = tmp_dir + "/think-suppress-close.gguf";
            const uint32_t n_vocab = 264;
            const uint32_t n_embd = 64;
            const uint32_t n_layer = 1;
            const uint32_t n_ff = 128;
            const uint32_t n_head = 4;
            const uint32_t n_head_kv = 2;
            const uint32_t head_dim = n_embd / n_head;

            gguf_context* gf = gguf_init_empty();
            CHECK(gf != nullptr);
            gguf_set_val_str(gf, "general.architecture", "llama");
            gguf_set_val_str(gf, "general.name", "toy-think-suppress");
            gguf_set_val_u32(gf, "general.file_type", 0);
            gguf_set_val_u32(gf, "llama.vocab_size", n_vocab);
            gguf_set_val_u32(gf, "llama.context_length", 256);
            gguf_set_val_u32(gf, "llama.embedding_length", n_embd);
            gguf_set_val_u32(gf, "llama.block_count", n_layer);
            gguf_set_val_u32(gf, "llama.feed_forward_length", n_ff);
            gguf_set_val_u32(gf, "llama.attention.head_count", n_head);
            gguf_set_val_u32(gf, "llama.attention.head_count_kv", n_head_kv);
            gguf_set_val_f32(gf, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
            gguf_set_val_u32(gf, "llama.rope.dimension_count", head_dim);
            gguf_set_val_f32(gf, "llama.rope.freq_base", 10000.0f);

            std::vector<std::string> tok_strs(n_vocab);
            std::vector<const char*> tok_ptrs(n_vocab);
            std::vector<float> scores(n_vocab, 0.0f);
            std::vector<int32_t> tok_types(n_vocab, 6);
            tok_strs[0] = "<unk>"; tok_types[0] = 2;
            tok_strs[1] = "<s>"; tok_types[1] = 3;
            tok_strs[2] = "</s>"; tok_types[2] = 3;
            tok_strs[3] = "<|im_end|>"; tok_types[3] = 3;
            tok_strs[4] = "\xE2\x96\x81"; tok_types[4] = 1;
            for (uint32_t b = 0; b < 256; ++b) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                tok_strs[5 + b] = buf;
                tok_types[5 + b] = 6;
            }
            tok_strs[261] = "<think>"; tok_types[261] = 4;   // USER_DEFINED
            tok_strs[262] = "</think>"; tok_types[262] = 4;  // USER_DEFINED (non-EOG)
            tok_strs[263] = "A"; tok_types[263] = 1;
            for (uint32_t i = 0; i < n_vocab; ++i) tok_ptrs[i] = tok_strs[i].c_str();

            gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
            gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
            gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
            gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
            gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1);
            gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2);
            gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0);
            gguf_set_val_bool(gf, "tokenizer.ggml.add_space_prefix", false);

            const size_t n_tensors = 3 + n_layer * 9;
            ggml_init_params gparams{ggml_tensor_overhead() * (n_tensors + 4) + 4096, nullptr, true};
            ggml_context* gctx = ggml_init(gparams);
            CHECK(gctx != nullptr);
            std::vector<std::vector<float>> storage;
            storage.reserve(n_tensors);
            auto add_1d = [&](const std::string& name, int64_t n0, float val) {
                ggml_tensor* t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n0);
                ggml_set_name(t, name.c_str());
                storage.emplace_back(static_cast<size_t>(n0), val);
                gguf_add_tensor(gf, t);
                gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
            };
            auto add_2d = [&](const std::string& name, int64_t n0, int64_t n1, float val) {
                ggml_tensor* t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n0, n1);
                ggml_set_name(t, name.c_str());
                storage.emplace_back(static_cast<size_t>(n0 * n1), val);
                gguf_add_tensor(gf, t);
                gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
            };

            // Constant +1 embeddings and zero transformer weights => output_norm(hidden) = +1 vector.
            // Output row 262 (`</think>`) has highest logit (+10), row 263 (`A`) is second (+1), others 0.
            add_2d("token_embd.weight", n_embd, n_vocab, 1.0f);
            add_1d("output_norm.weight", n_embd, 1.0f);
            add_2d("output.weight", n_embd, n_vocab, 0.0f);
            auto& out_w = storage.back();
            std::fill(out_w.begin() + static_cast<size_t>(262 * n_embd),
                      out_w.begin() + static_cast<size_t>(263 * n_embd), 10.0f);
            std::fill(out_w.begin() + static_cast<size_t>(263 * n_embd),
                      out_w.begin() + static_cast<size_t>(264 * n_embd), 1.0f);

            int64_t kv_dim = static_cast<int64_t>(n_head_kv * head_dim);
            add_1d("blk.0.attn_norm.weight", n_embd, 1.0f);
            add_2d("blk.0.attn_q.weight", n_embd, n_embd, 0.0f);
            add_2d("blk.0.attn_k.weight", n_embd, kv_dim, 0.0f);
            add_2d("blk.0.attn_v.weight", n_embd, kv_dim, 0.0f);
            add_2d("blk.0.attn_output.weight", n_embd, n_embd, 0.0f);
            add_1d("blk.0.ffn_norm.weight", n_embd, 1.0f);
            add_2d("blk.0.ffn_gate.weight", n_embd, n_ff, 0.0f);
            add_2d("blk.0.ffn_up.weight", n_embd, n_ff, 0.0f);
            add_2d("blk.0.ffn_down.weight", n_ff, n_embd, 0.0f);
            CHECK(gguf_write_to_file(gf, sup_path.c_str(), false));
            ggml_free(gctx);
            gguf_free(gf);

            phollama::EngineLoadOptions lopts_sup;
            lopts_sup.context_size = 256;
            lopts_sup.n_parallel = 1;
            auto seng = phollama::load_engine(sup_path, lopts_sup);

            auto count_occurrences = [](const std::string& hay, const std::string& needle) -> size_t {
                size_t cnt = 0, pos = 0;
                while ((pos = hay.find(needle, pos)) != std::string::npos) {
                    ++cnt;
                    pos += needle.size();
                }
                return cnt;
            };

            // 1. budget=0 forced close: exactly one `</think>`, followed by `A`s
            phollama::SamplingParams sp0;
            sp0.temperature = 0.0f;
            sp0.max_tokens = 12;
            sp0.prompt_opens_think = true;
            sp0.reasoning_budget_tokens = 0;
            auto r0 = seng->generate(seng->tokenize("Hi<think>", true), sp0);
            CHECK(count_occurrences(r0.text, "</think>") == 1);
            CHECK(r0.text.find("AAAA") != std::string::npos);

            // 2. natural close (budget=-1): model emits `</think>` on token 0, then all remaining tokens are `A`
            phollama::SamplingParams sp_nat;
            sp_nat.temperature = 0.0f;
            sp_nat.max_tokens = 8;
            sp_nat.prompt_opens_think = true;
            sp_nat.reasoning_budget_tokens = -1;
            auto r_nat = seng->generate(seng->tokenize("Hi<think>", true), sp_nat);
            CHECK(count_occurrences(r_nat.text, "</think>") == 1);
            CHECK(r_nat.text == "</think>AAAAAAA");

            // 3. Stochastic sampling (temp=1.0, top_k=20) after natural close: zero stray `</think>`
            phollama::SamplingParams sp_stoch;
            sp_stoch.temperature = 1.0f;
            sp_stoch.top_k = 20;
            sp_stoch.max_tokens = 10;
            sp_stoch.prompt_opens_think = true;
            sp_stoch.reasoning_budget_tokens = -1;
            sp_stoch.presence_penalty = 0.25f;
            sp_stoch.repeat_penalty = 1.0f;
            auto r_stoch = seng->generate(seng->tokenize("Hi<think>", true), sp_stoch);
            CHECK(count_occurrences(r_stoch.text, "</think>") == 1);
            CHECK(r_stoch.text.rfind("</think>", 0) == 0);
        }
    }
#endif

    // 3. HTTP Server Thinking Budget + Answer Room (non-streaming, SSE streaming & /v1/sessions/<id>/runs)
    {
        phollama::ModelRegistry reg;
        reg.register_external_engine(std::make_shared<MockEndlessThinkEngine>());
        phollama::ServerConfig scfg;
        CHECK(scfg.default_answer_room == true);
        scfg.sessions_dir = tmp_dir + "/sessions_ar_test";
        phollama::HttpServer srv(reg, scfg);

        // Default Answer Room enabled on /v1/chat/completions (no answer_room key in JSON)
        std::string def_body = R"({"model":"mock-endless-think","messages":[{"role":"user","content":"Default AR"}],"max_tokens":48,"stream":false})";
        std::string def_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                              std::to_string(def_body.size()) + "\r\n\r\n" + def_body;
        auto def_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, def_req)));
        const auto& def_msg = def_j.at_or_null("choices").as_array()[0].at_or_null("message");
        CHECK(def_msg.at_or_null("content").as_string() == "Final answer: 42");
        CHECK(def_j.at_or_null("x_phollama_metrics").at_or_null("thinking_budget_forced_close").as_bool() == true);

        // Explicit answer_room: false disables Answer Room on /v1/chat/completions
        std::string off_body = R"({"model":"mock-endless-think","messages":[{"role":"user","content":"Off AR"}],"max_tokens":48,"answer_room":false,"stream":false})";
        std::string off_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                              std::to_string(off_body.size()) + "\r\n\r\n" + off_body;
        auto off_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, off_req)));
        const auto& off_msg = off_j.at_or_null("choices").as_array()[0].at_or_null("message");
        CHECK(off_msg.at_or_null("content").as_string().empty());
        CHECK(off_j.at_or_null("x_phollama_metrics").at_or_null("thinking_budget_forced_close").as_bool() == false);

        // Default Answer Room enabled on /v1/sessions/<id>/runs (no answer_room key in JSON)
        {
            std::string s_def_body = R"({"model":"mock-endless-think","max_tokens":48,"append_user_message":{"role":"user","content":"Session default AR"}})";
            std::string s_def_req = "POST /v1/sessions/sess_ar_default/runs HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(s_def_body.size()) + "\r\n\r\n" + s_def_body;
            std::string s_def_resp = http_request_socketpair(srv, s_def_req);
            CHECK(s_def_resp.find("200 OK") != std::string::npos);
            std::string s_def_rid = phollama::JsonValue::parse(extract_http_body(s_def_resp)).at_or_null("run_id").as_string();
            CHECK(!s_def_rid.empty());
            std::string ev_resp = http_request_socketpair(
                srv, "GET /v1/sessions/sess_ar_default/events?after_seq=0&run_id=" + s_def_rid +
                     " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(ev_resp.find("data: [DONE]") != std::string::npos);
            std::string get_resp = http_request_socketpair(
                srv, "GET /v1/sessions/sess_ar_default HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            auto gj = phollama::JsonValue::parse(extract_http_body(get_resp));
            CHECK(gj.at_or_null("messages").is_array());
            CHECK(!gj.at_or_null("messages").as_array().empty());
            CHECK(gj.at_or_null("messages").as_array().back().at_or_null("content").as_string() == "Final answer: 42");
        }

        // Explicit answer_room: false disables Answer Room on /v1/sessions/<id>/runs
        {
            std::string s_off_body = R"({"model":"mock-endless-think","max_tokens":48,"answer_room":false,"append_user_message":{"role":"user","content":"Session off AR"}})";
            std::string s_off_req = "POST /v1/sessions/sess_ar_off/runs HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(s_off_body.size()) + "\r\n\r\n" + s_off_body;
            std::string s_off_resp = http_request_socketpair(srv, s_off_req);
            CHECK(s_off_resp.find("200 OK") != std::string::npos);
            std::string s_off_rid = phollama::JsonValue::parse(extract_http_body(s_off_resp)).at_or_null("run_id").as_string();
            CHECK(!s_off_rid.empty());
            std::string ev_resp = http_request_socketpair(
                srv, "GET /v1/sessions/sess_ar_off/events?after_seq=0&run_id=" + s_off_rid +
                     " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(ev_resp.find("data: [DONE]") != std::string::npos);
            std::string get_resp = http_request_socketpair(
                srv, "GET /v1/sessions/sess_ar_off HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            auto gj = phollama::JsonValue::parse(extract_http_body(get_resp));
            CHECK(gj.at_or_null("messages").is_array());
            CHECK(!gj.at_or_null("messages").as_array().empty());
            CHECK(gj.at_or_null("messages").as_array().back().at_or_null("content").as_string().empty());
        }

        // Non-streaming with reasoning_budget_tokens = 4 -> wraps up thinking and emits "Final answer: 42"
        std::string body = R"({"model":"mock-endless-think","messages":[{"role":"user","content":"What is 6*7?"}],"max_tokens":32,"reasoning_budget_tokens":4})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        const auto& msg = j.at_or_null("choices").as_array()[0].at_or_null("message");
        CHECK(msg.at_or_null("content").as_string() == "Final answer: 42");
        CHECK(!msg.at_or_null("reasoning_content").as_string().empty());
        CHECK(j.at_or_null("x_phollama_metrics").at_or_null("thinking_budget_forced_close").as_bool() == true);
        CHECK(j.at_or_null("usage").at_or_null("completion_tokens_details").at_or_null("reasoning_tokens").as_int() == 4);

        // SSE streaming with answer_room_tokens = 6 on tight max_tokens = 24
        std::string sbody = R"({"model":"mock-endless-think","messages":[{"role":"user","content":"Stream answer room"}],"max_tokens":24,"answer_room_tokens":6,"stream":true})";
        std::string sreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(sbody.size()) + "\r\n\r\n" + sbody;
        std::string sraw = http_request_socketpair(srv, sreq);
        CHECK(sraw.find("\"reasoning_content\"") != std::string::npos);
        CHECK(sraw.find("Final ") != std::string::npos);
        CHECK(sraw.find("42") != std::string::npos);

        // Non-streaming with max_tokens >> max_context_tokens (2048) + answer_room:
        // must clamp Answer Room to context window so thinking closes and emits Final answer.
        std::string ctx_body = R"({"model":"mock-endless-think","messages":[{"role":"user","content":"Huge max_tokens"}],"max_tokens":16912,"answer_room":true,"stream":false})";
        std::string ctx_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                              std::to_string(ctx_body.size()) + "\r\n\r\n" + ctx_body;
        auto ctx_j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, ctx_req)));
        const auto& ctx_msg = ctx_j.at_or_null("choices").as_array()[0].at_or_null("message");
        CHECK(ctx_msg.at_or_null("content").as_string() == "Final answer: 42");
        CHECK(ctx_j.at_or_null("x_phollama_metrics").at_or_null("thinking_budget_forced_close").as_bool() == true);
        CHECK(ctx_j.at_or_null("x_phollama_metrics").contains("hit_context_limit"));

        // Native wrap-up emission must not be interrupted mid-word by run_engine_with_budget_guard.
        struct MockNativeWrapEngine final : public phollama::InferenceEngine {
            MockNativeWrapEngine() {
                meta_.model_name = "mock-native-wrap";
                meta_.architecture = "deepseek41";
                meta_.format = "safetensors";
                meta_.quantization = "MXFP4";
                meta_.vocab_size = 256;
                meta_.max_context_tokens = 2048;
                meta_.supports_prefix_cache = true;
            }
            const phollama::ModelMetadata& metadata() const override { return meta_; }
            std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
                std::vector<uint32_t> out;
                out.reserve(text.size());
                for (unsigned char c : text) out.push_back(static_cast<uint32_t>(c));
                return out;
            }
            std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                std::string s;
                s.reserve(ids.size());
                for (uint32_t id : ids) s.push_back(static_cast<char>(id & 0xFF));
                return s;
            }
            std::string format_chat(const std::vector<phollama::ChatMessage>& msgs,
                                    const phollama::JsonArray&,
                                    bool) const override {
                std::string out;
                for (const auto& m : msgs) out += m.role + ":" + m.content + "\n";
                out += "<｜Assistant｜><think>";
                return out;
            }
            phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
                return phollama::parse_assistant_output_text(raw_text);
            }
            std::vector<std::string> default_stop_sequences() const override { return {"<｜end▁of▁sentence｜>"}; }
            std::string inspect_report() const override { return "MockNativeWrapEngine\n"; }
            phollama::GenerationResult generate(
                const std::vector<uint32_t>& prompt_tokens,
                const phollama::SamplingParams&,
                const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
                ++calls;
                phollama::GenerationResult res;
                res.stats.prompt_tokens = prompt_tokens.size();
                res.stats.backend = "mock";
                res.stats.architecture = "deepseek41";
                res.finish_reason = "stop";
                res.stats.thinking_budget_forced_close = true;
                std::vector<std::string> pieces;
                // Emit 275 thinking tokens so token #278 (above 512 - 235 = 277) lands inside
                // the multi-token native wrap-up phrase, just as observed with LlamaEngine.
                for (int i = 0; i < 275; ++i) pieces.push_back("a");
                pieces.push_back("\nConsidering the ");
                pieces.push_back("limited time by the user, I have to give the solution ");
                pieces.push_back("based on the thinking direc");
                pieces.push_back("tly now.\n</think>\n\n");
                pieces.push_back("Final answer.");
                for (const auto& p : pieces) {
                    res.token_ids.push_back(65u);
                    res.text += p;
                    if (on_token && !on_token(65u, p)) {
                        break;
                    }
                }
                res.stats.completion_tokens = res.token_ids.size();
                return res;
            }
            mutable int calls = 0;
            phollama::ModelMetadata meta_;
        };
        auto native_eng = std::make_shared<MockNativeWrapEngine>();
        phollama::ModelRegistry reg_native;
        reg_native.register_external_engine(native_eng);
        phollama::HttpServer srv_native(reg_native, scfg);
        std::string nbody = R"({"model":"mock-native-wrap","messages":[{"role":"user","content":"Think carefully"}],"max_tokens":512,"stream":false})";
        std::string nreq = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(nbody.size()) + "\r\n\r\n" + nbody;
        auto nj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv_native, nreq)));
        CHECK(native_eng->calls == 1);
        const auto& nmsg = nj.at_or_null("choices").as_array()[0].at_or_null("message");
        CHECK(nmsg.at_or_null("content").as_string() == "Final answer.");
        CHECK(nmsg.at_or_null("reasoning_content").as_string().find("direc") != std::string::npos);
    }
}

void test_anthropic_messages_and_openai_responses_apis(const std::string& tmp_dir) {
    (void)tmp_dir;
    std::cout << "[20/20] Testing Anthropic `/v1/messages` (+ `count_tokens`) & OpenAI `/v1/responses` APIs...\n";

    phollama::ModelRegistry reg;
    reg.register_external_engine(std::make_shared<MockReasoningToolEngine>());
    phollama::ServerConfig scfg;
    scfg.api_key = "phollama-test-token";
    phollama::HttpServer srv(reg, scfg);

    // 1. Verify API key auth enforcement (401 without key, 200 with x-api-key or Bearer)
    {
        std::string body = R"({"model":"claude-sonnet-4-20250514","messages":[{"role":"user","content":"Hi"}]})";
        std::string unauth_req = "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string unauth_raw = http_request_socketpair(srv, unauth_req);
        CHECK(unauth_raw.rfind("HTTP/1.1 401", 0) == 0);

        std::string auth_req = "POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nx-api-key: phollama-test-token\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                               std::to_string(body.size()) + "\r\n\r\n" + body;
        auto cj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, auth_req)));
        CHECK(cj.at_or_null("input_tokens").as_int() > 0);
    }

    // 2. Anthropic POST /v1/messages non-streaming (claude-* fallback, thinking + text + tool_use + tool_result)
    {
        std::string body = R"({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 256,
            "system": [{"type": "text", "text": "You are Claude Code running on Phollama."}],
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "tools": [{
                "name": "read_file",
                "description": "Read file contents",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
            }],
            "messages": [
                {"role": "user", "content": "Inspect b.cpp"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_prev", "name": "read_file", "input": {"path": "a.cpp"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_prev", "content": "int a = 1;"}, {"type": "text", "text": "Now read b.cpp"}]}
            ]
        })";
        std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: phollama-test-token\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        CHECK(j.at_or_null("type").as_string() == "message");
        CHECK(j.at_or_null("stop_reason").as_string() == "tool_use");
        const auto& content = j.at_or_null("content").as_array();
        CHECK(content.size() == 3);
        CHECK(content[0].at_or_null("type").as_string() == "thinking");
        CHECK(content[0].at_or_null("thinking").as_string().find("Step 1") != std::string::npos);
        CHECK(content[1].at_or_null("type").as_string() == "text");
        CHECK(content[2].at_or_null("type").as_string() == "tool_use");
        CHECK(content[2].at_or_null("name").as_string() == "read_file");
        CHECK(content[2].at_or_null("input").at_or_null("path").as_string() == "b.cpp");
    }

    // 3. Anthropic POST /v1/messages SSE streaming
    {
        std::string body = R"({"model":"claude-3-7-sonnet-latest","max_tokens":256,"stream":true,"tools":[{"name":"read_file","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"Stream"}]})";
        std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nx-api-key: phollama-test-token\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string raw = http_request_socketpair(srv, req);
        CHECK(raw.find("event: message_start") != std::string::npos);
        CHECK(raw.find("\"thinking_delta\"") != std::string::npos);
        CHECK(raw.find("\"signature_delta\"") != std::string::npos);
        CHECK(raw.find("\"text_delta\"") != std::string::npos);
        CHECK(raw.find("\"input_json_delta\"") != std::string::npos);
        CHECK(raw.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        CHECK(raw.find("event: message_stop") != std::string::npos);
        CHECK(raw.find("<think>") == std::string::npos);
        CHECK(raw.find("<tool_call>") == std::string::npos);
    }

    // 4. OpenAI POST /v1/responses non-streaming & SSE streaming
    {
        std::string body = R"({
            "model": "mock-reasoner",
            "instructions": "You are Codex CLI.",
            "tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}],
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Read b.cpp"}]},
                {"type": "function_call", "call_id": "call_prev", "name": "read_file", "arguments": "{\"path\":\"a.cpp\"}"},
                {"type": "function_call_output", "call_id": "call_prev", "output": "ok"}
            ]
        })";
        std::string req = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer phollama-test-token\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto j = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, req)));
        CHECK(j.at_or_null("object").as_string() == "response");
        CHECK(j.at_or_null("status").as_string() == "completed");
        const auto& out_items = j.at_or_null("output").as_array();
        CHECK(out_items.size() == 3);
        CHECK(out_items[0].at_or_null("type").as_string() == "reasoning");
        CHECK(out_items[1].at_or_null("type").as_string() == "message");
        CHECK(out_items[2].at_or_null("type").as_string() == "function_call");
        CHECK(out_items[2].at_or_null("name").as_string() == "read_file");

        std::string sbody = R"({"model":"mock-reasoner","stream":true,"tools":[{"type":"function","name":"read_file","parameters":{"type":"object"}}],"input":"Stream Codex"})";
        std::string sreq = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer phollama-test-token\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(sbody.size()) + "\r\n\r\n" + sbody;
        std::string sraw = http_request_socketpair(srv, sreq);
        CHECK(sraw.find("event: response.created") != std::string::npos);
        CHECK(sraw.find("event: response.reasoning_summary_text.delta") != std::string::npos);
        CHECK(sraw.find("event: response.output_text.delta") != std::string::npos);
        CHECK(sraw.find("event: response.function_call_arguments.done") != std::string::npos);
        CHECK(sraw.find("event: response.completed") != std::string::npos);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 5. Real LlamaEngine GBNF enforcement on `/v1/messages` (`tool_choice: any`) & `/v1/responses` (`text.format`)
    {
        std::string gguf_path = tmp_dir + "/api-gbnf.gguf";
        create_toy_gguf_llama_model(gguf_path, 818);
        phollama::EngineLoadOptions lopts;
        lopts.context_size = 512;
        lopts.n_parallel = 1;
        phollama::ModelRegistry lreg(lopts, 1);
        lreg.register_model(gguf_path, "api-gbnf", true);
        phollama::ServerConfig lscfg;
        phollama::HttpServer lsrv(lreg, lscfg);

        std::string abody = R"({
            "model": "claude-opus-4-20250514",
            "max_tokens": 160,
            "temperature": 0.0,
            "tools": [{"name": "ping_host", "input_schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}],
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "Ping"}]
        })";
        std::string areq = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(abody.size()) + "\r\n\r\n" + abody;
        auto aj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(lsrv, areq)));
        CHECK(aj.at_or_null("stop_reason").as_string() == "tool_use");
        const auto& acontent = aj.at_or_null("content").as_array();
        CHECK(!acontent.empty() && acontent.back().at_or_null("name").as_string() == "ping_host");
        CHECK(acontent.back().at_or_null("input").at_or_null("ok").is_bool());

        std::string rbody = R"({
            "model": "api-gbnf",
            "max_output_tokens": 160,
            "temperature": 0.0,
            "input": "Return JSON",
            "text": {"format": {"type": "json_schema", "name": "res", "schema": {"type": "object", "properties": {"ready": {"type": "boolean"}}, "required": ["ready"]}}}
        })";
        std::string rreq = "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(rbody.size()) + "\r\n\r\n" + rbody;
        auto rj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(lsrv, rreq)));
        auto out_parsed = phollama::JsonValue::parse(rj.at_or_null("output_text").as_string());
        CHECK(out_parsed.at_or_null("ready").is_bool());
    }
#endif
}

void test_safetensors_quant_repack_math() {
    std::cout << "[21/22] Testing MLX NVFP4 repack & MXFP8/NVFP4 dequant math...\n";
    // 1 superblock = 64 elements = 32 packed bytes + 4 UE4M3 scale bytes
    std::vector<uint8_t> packed(32, 0);
    std::vector<uint8_t> scales(4, 0x38); // UE4M3 0x38 -> exp=7 (bias 7 => 2^0), man=0 => scale = 1.0
    // Subblock 0 (bytes 0..7): set element 0 = nibble 0x2 (1.0), element 8 = nibble 0x4 (2.0), element 1 = nibble 0x3 (1.5)
    packed[0] = 0x32; // elem 0 = 0x2 (1.0), elem 1 = 0x3 (1.5)
    packed[4] = 0x04; // elem 8 = 0x4 (2.0), elem 9 = 0x0 (0.0)

    std::vector<float> deq(64, 0.0f);
    phollama::dequant_mlx_nvfp4_row(packed.data(), scales.data(), 0.5f, deq.data(), 64);
    CHECK(std::fabs(deq[0] - 0.5f) < 1e-6f);
    CHECK(std::fabs(deq[1] - 0.75f) < 1e-6f);
    CHECK(std::fabs(deq[8] - 1.0f) < 1e-6f);

    std::vector<uint8_t> ggml_blk(36, 0);
    phollama::repack_mlx_nvfp4_to_ggml(packed.data(), scales.data(), ggml_blk.data(), 1, 64);
    CHECK(ggml_blk[0] == 0x38 && ggml_blk[1] == 0x38 && ggml_blk[2] == 0x38 && ggml_blk[3] == 0x38);
    // In block_nvfp4 sub-block 0 (qs[0..7]), byte 0 packs elem 0 (low) and elem 8 (high): 0x42
    CHECK(ggml_blk[4] == 0x42);

#if defined(PHOLLAMA_HAS_LLAMACPP)
    const auto* traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    CHECK(traits && traits->to_float != nullptr);
    std::vector<float> ggml_deq(64, 0.0f);
    traits->to_float(ggml_blk.data(), ggml_deq.data(), 64);
    CHECK(std::fabs(ggml_deq[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(ggml_deq[1] - 1.5f) < 1e-6f);
    CHECK(std::fabs(ggml_deq[8] - 2.0f) < 1e-6f);
#endif

    // MXFP8: 32 elements, scale 127 => 2^(127-127)=1.0, fp8 e4m3 0x38 => 1.0, 0xB8 => -1.0
    std::vector<uint8_t> fp8_pk(32, 0x38);
    fp8_pk[5] = 0xB8;
    std::vector<uint8_t> fp8_sc(1, 127);
    std::vector<float> fp8_deq(32, 0.0f);
    phollama::dequant_mlx_mxfp8_row(fp8_pk.data(), fp8_sc.data(), fp8_deq.data(), 32);
    CHECK(std::fabs(fp8_deq[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(fp8_deq[5] + 1.0f) < 1e-6f);
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
static void write_safetensors_single(const std::string& path,
                                     const std::string& quant_type,
                                     const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& tensors) {
    phollama::JsonObject hdr;
    if (!quant_type.empty()) {
        phollama::JsonObject meta;
        meta["quant_type"] = quant_type;
        hdr["__metadata__"] = std::move(meta);
    }
    uint64_t off = 0;
    for (const auto& [name, dtype, shape, bytes] : tensors) {
        phollama::JsonObject t;
        t["dtype"] = dtype;
        phollama::JsonArray shp;
        for (int64_t d : shape) shp.emplace_back(d);
        t["shape"] = std::move(shp);
        phollama::JsonArray offs;
        offs.emplace_back(static_cast<int64_t>(off));
        off += bytes.size();
        offs.emplace_back(static_cast<int64_t>(off));
        t["data_offsets"] = std::move(offs);
        hdr[name] = std::move(t);
    }
    std::string hstr = phollama::JsonValue(std::move(hdr)).dump();
    uint64_t hlen = hstr.size();
    std::ofstream ofs(path, std::ios::binary);
    CHECK(static_cast<bool>(ofs));
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hstr.data(), static_cast<std::streamsize>(hlen));
    for (const auto& [name, dtype, shape, bytes] : tensors) {
        (void)name; (void)dtype; (void)shape;
        if (!bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
    }
}

void test_hf_safetensors_and_ollama_manifest_loading(const std::string& tmp_dir) {
    std::cout << "[22/22] Testing HF SafeTensors directory & Ollama SafeTensors/GGUF manifest store...\n";

    const uint32_t n_embd = 64;
    const uint32_t n_ff = 128;
    const uint32_t n_head = 2;
    const uint32_t n_kv = 2;
    const uint32_t head_dim = 32;
    const uint32_t n_vocab = 261;

    // Build shared tokenizer.json (GPT2 byte-level BPE with 261 tokens)
    phollama::JsonObject vocab_obj;
    vocab_obj["<unk>"] = 0;
    vocab_obj["<s>"] = 1;
    vocab_obj["</s>"] = 2;
    vocab_obj["<|im_end|>"] = 3;
    vocab_obj[" "] = 4;
    for (uint32_t b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab_obj[std::string(buf)] = static_cast<int64_t>(5 + b);
    }
    phollama::JsonArray added_toks;
    {
        phollama::JsonObject a;
        a["id"] = 3;
        a["content"] = "<|im_end|>";
        a["special"] = true;
        added_toks.emplace_back(std::move(a));
    }
    phollama::JsonArray merges_arr;
    merges_arr.emplace_back(phollama::JsonArray{"<0x48>", "<0x69>"});
    phollama::JsonObject mod_obj;
    mod_obj["type"] = "BPE";
    mod_obj["vocab"] = std::move(vocab_obj);
    mod_obj["merges"] = std::move(merges_arr);
    phollama::JsonObject tok_root;
    tok_root["version"] = "1.0";
    tok_root["model"] = std::move(mod_obj);
    tok_root["added_tokens"] = std::move(added_toks);
    std::string tok_json_str = phollama::JsonValue(std::move(tok_root)).dump();

    std::string cfg_json_str = R"({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 261,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": 2
    })";
    std::string tcfg_json_str = R"({
        "bos_token": "<s>",
        "eos_token": "</s>",
        "chat_template": "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    })";

    // 1. HF SafeTensors directory
    std::string hf_dir = tmp_dir + "/hf_toy_llama";
    ::mkdir(hf_dir.c_str(), 0755);
    {
        std::ofstream(hf_dir + "/config.json") << cfg_json_str;
        std::ofstream(hf_dir + "/tokenizer.json") << tok_json_str;
        std::ofstream(hf_dir + "/tokenizer_config.json") << tcfg_json_str;

        std::mt19937 rng(123);
        std::normal_distribution<float> dist(0.0f, 0.04f);
        auto make_f32 = [&](size_t n, bool ones) {
            std::vector<uint8_t> b(n * 4);
            std::vector<float> f(n, 1.0f);
            if (!ones) for (float& v : f) v = dist(rng);
            std::memcpy(b.data(), f.data(), b.size());
            return b;
        };
        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        ts.emplace_back("model.embed_tokens.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32(n_vocab * n_embd, false));
        ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, true));
        ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32(n_vocab * n_embd, false));
        ts.emplace_back("model.layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, true));
        ts.emplace_back("model.layers.0.self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd}, make_f32(n_embd * n_embd, false));
        ts.emplace_back("model.layers.0.self_attn.k_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, false));
        ts.emplace_back("model.layers.0.self_attn.v_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, false));
        ts.emplace_back("model.layers.0.self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd}, make_f32(n_embd * n_embd, false));
        ts.emplace_back("model.layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, true));
        ts.emplace_back("model.layers.0.mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, false));
        ts.emplace_back("model.layers.0.mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, false));
        ts.emplace_back("model.layers.0.mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32(n_embd * n_ff, false));
        write_safetensors_single(hf_dir + "/model.safetensors", "", ts);
    }

    auto count_gguf_files_in_dir = [](const std::string& d) -> size_t {
        size_t cnt = 0;
        if (DIR* dp = ::opendir(d.c_str())) {
            while (dirent* ent = ::readdir(dp)) {
                std::string nm = ent->d_name;
                if (nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".gguf") == 0) ++cnt;
            }
            ::closedir(dp);
        }
        return cnt;
    };

    CHECK(phollama::detect_model_format(hf_dir) == phollama::ModelFormat::SafeTensors);
    auto hf_meta = phollama::probe_model_metadata(hf_dir);
    CHECK(hf_meta.architecture == "llama");
    CHECK(hf_meta.format == "safetensors");
    {
        phollama::EngineLoadOptions lopts;
        lopts.n_gpu_layers = 0;
        lopts.n_parallel = 1;
        lopts.context_size = 128;
        lopts.gguf_cache_dir = tmp_dir + "/hf_cache";
        auto eng = phollama::load_engine(hf_dir, lopts);
        CHECK(eng->metadata().format == "safetensors");
        CHECK(!eng->metadata().extra_details.count("mmap_cache_path"));
        CHECK(count_gguf_files_in_dir(lopts.gguf_cache_dir) == 0);
        auto toks = eng->tokenize("Hi", true);
        CHECK(!toks.empty());
        phollama::SamplingParams sp;
        sp.max_tokens = 8;
        sp.temperature = 0.0f;
        auto gen = eng->generate(toks, sp);
        CHECK(gen.token_ids.size() > 0 && gen.token_ids.size() <= 8);

        // Second native load produces identical deterministic output with zero GGUF cache writes
        auto eng2 = phollama::load_engine(hf_dir, lopts);
        CHECK(!eng2->metadata().extra_details.count("mmap_cache_path"));
        CHECK(count_gguf_files_in_dir(lopts.gguf_cache_dir) == 0);
        auto gen2 = eng2->generate(toks, sp);
        CHECK(gen2.token_ids == gen.token_ids);
    }

    // 2. Synthetic Ollama store with BOTH GGUF manifest + SafeTensors (nvfp4 + mxfp8) manifest
    std::string ol_root = tmp_dir + "/ollama_store";
    std::string ol_blobs = ol_root + "/blobs";
    std::string ol_mf_v1 = ol_root + "/manifests/registry.ollama.ai/qwen/toy-st";
    std::string ol_mf_v2_st = ol_root + "/manifests-v2/ollama.com/qwen/toy-st";
    std::string ol_mf_v2_gguf = ol_root + "/manifests-v2/ollama.com/yuu1ch13/musasabi";
    for (const auto& d : {ol_root, ol_blobs,
                          ol_root + "/manifests", ol_root + "/manifests/registry.ollama.ai",
                          ol_root + "/manifests/registry.ollama.ai/qwen", ol_mf_v1,
                          ol_root + "/manifests-v2", ol_root + "/manifests-v2/ollama.com",
                          ol_root + "/manifests-v2/ollama.com/qwen", ol_mf_v2_st,
                          ol_root + "/manifests-v2/ollama.com/yuu1ch13", ol_mf_v2_gguf}) {
        ::mkdir(d.c_str(), 0755);
    }

    // GGUF blob + manifest
    std::string gguf_blob_dig = "sha256:1111111111111111";
    create_toy_gguf_llama_model(ol_blobs + "/sha256-1111111111111111", 88);
    std::string gguf_cfg_dig = "sha256:2222222222222222";
    std::ofstream(ol_blobs + "/sha256-2222222222222222") << R"({"model_format":"gguf"})";
    {
        phollama::JsonObject mf;
        mf["schemaVersion"] = 2;
        mf["mediaType"] = "application/vnd.docker.distribution.manifest.v2+json";
        phollama::JsonObject cfg;
        cfg["digest"] = gguf_cfg_dig;
        mf["config"] = std::move(cfg);
        phollama::JsonArray layers;
        phollama::JsonObject l;
        l["mediaType"] = "application/vnd.ollama.image.model";
        l["digest"] = gguf_blob_dig;
        l["size"] = 1024;
        layers.emplace_back(std::move(l));
        mf["layers"] = std::move(layers);
        std::ofstream(ol_mf_v2_gguf + "/latest") << phollama::JsonValue(std::move(mf)).dump();
    }

    // SafeTensors Ollama manifest (nvfp4 with global_scale + mxfp8 + F32)
    auto write_json_blob = [&](const std::string& hex_id, const std::string& body) -> std::string {
        std::ofstream(ol_blobs + "/sha256-" + hex_id) << body;
        return "sha256:" + hex_id;
    };
    std::string st_cfg_dig = write_json_blob("300001", R"({"model_format":"safetensors","file_type":"nvfp4"})");
    std::string j_cfg_dig = write_json_blob("300002", cfg_json_str);
    std::string j_tok_dig = write_json_blob("300003", tok_json_str);
    std::string j_tcfg_dig = write_json_blob("300004", tcfg_json_str);

    phollama::JsonArray st_layers;
    auto add_json_layer = [&](const std::string& lname, const std::string& dig) {
        phollama::JsonObject l;
        l["mediaType"] = "application/vnd.ollama.image.json";
        l["digest"] = dig;
        l["name"] = lname;
        st_layers.emplace_back(std::move(l));
    };
    add_json_layer("config.json", j_cfg_dig);
    add_json_layer("tokenizer.json", j_tok_dig);
    add_json_layer("tokenizer_config.json", j_tcfg_dig);

    int blob_seq = 400001;
    auto add_st_blob = [&](const std::string& tname,
                           const std::string& qtype,
                           const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts) {
        std::string hex = std::to_string(blob_seq++);
        std::string bp = ol_blobs + "/sha256-" + hex;
        write_safetensors_single(bp, qtype, ts);
        struct stat bst {};
        ::stat(bp.c_str(), &bst);
        phollama::JsonObject l;
        l["mediaType"] = "application/vnd.ollama.image.tensor";
        l["digest"] = "sha256:" + hex;
        l["name"] = tname;
        l["size"] = static_cast<int64_t>(bst.st_size);
        st_layers.emplace_back(std::move(l));
    };

    auto make_f32_bytes = [](size_t n, float val) {
        std::vector<uint8_t> b(n * 4);
        std::vector<float> f(n, val);
        std::memcpy(b.data(), f.data(), b.size());
        return b;
    };
    auto add_nvfp4_blob = [&](const std::string& tname, int64_t rows, int64_t cols) {
        std::vector<uint8_t> pk(static_cast<size_t>(rows * cols / 2), 0x22);
        std::vector<uint8_t> sc(static_cast<size_t>(rows * cols / 16), 0x38);
        std::vector<uint8_t> gs(4);
        float g = 0.01f;
        std::memcpy(gs.data(), &g, 4);
        add_st_blob(tname, "nvfp4", {
            {tname, "U32", {rows, cols / 8}, pk},
            {tname + ".scale", "U8", {rows, cols / 16}, sc},
            {tname + ".global_scale", "F32", {}, gs},
        });
    };
    auto add_mxfp8_blob = [&](const std::string& tname, int64_t rows, int64_t cols) {
        std::vector<uint8_t> pk(static_cast<size_t>(rows * cols), 0x38);
        std::vector<uint8_t> sc(static_cast<size_t>(rows * cols / 32), 126);
        add_st_blob(tname, "mxfp8", {
            {tname, "U32", {rows, cols / 4}, pk},
            {tname + ".scale", "U8", {rows, cols / 32}, sc},
        });
    };

    add_nvfp4_blob("model.embed_tokens.weight", n_vocab, n_embd);
    add_st_blob("model.norm.weight", "", {{"model.norm.weight", "F32", {n_embd}, make_f32_bytes(n_embd, 1.0f)}});
    add_st_blob("lm_head.weight", "", {{"lm_head.weight", "F32", {n_vocab, n_embd}, make_f32_bytes(n_vocab * n_embd, 0.02f)}});
    add_st_blob("model.layers.0.input_layernorm.weight", "", {{"model.layers.0.input_layernorm.weight", "F32", {n_embd}, make_f32_bytes(n_embd, 1.0f)}});
    add_mxfp8_blob("model.layers.0.self_attn.q_proj.weight", n_embd, n_embd);
    add_mxfp8_blob("model.layers.0.self_attn.k_proj.weight", n_kv * head_dim, n_embd);
    add_mxfp8_blob("model.layers.0.self_attn.v_proj.weight", n_kv * head_dim, n_embd);
    add_mxfp8_blob("model.layers.0.self_attn.o_proj.weight", n_embd, n_embd);
    add_st_blob("model.layers.0.post_attention_layernorm.weight", "", {{"model.layers.0.post_attention_layernorm.weight", "F32", {n_embd}, make_f32_bytes(n_embd, 1.0f)}});
    add_nvfp4_blob("model.layers.0.mlp.gate_proj.weight", n_ff, n_embd);
    add_nvfp4_blob("model.layers.0.mlp.up_proj.weight", n_ff, n_embd);
    add_nvfp4_blob("model.layers.0.mlp.down_proj.weight", n_embd, n_ff);

    phollama::JsonObject st_mf;
    st_mf["schemaVersion"] = 2;
    st_mf["mediaType"] = "application/vnd.docker.distribution.manifest.v2+json";
    {
        phollama::JsonObject cfg;
        cfg["digest"] = st_cfg_dig;
        st_mf["config"] = std::move(cfg);
    }
    st_mf["layers"] = std::move(st_layers);
    std::string st_mf_str = phollama::JsonValue(std::move(st_mf)).dump();
    std::ofstream(ol_mf_v1 + "/4b") << st_mf_str;

    // Also place a v2 manifest list pointing to an unpulled GGUF + pulled SafeTensors (mirrors real Ollama 0.40!)
    std::string st_mf_dig = write_json_blob("300099", st_mf_str);
    {
        phollama::JsonObject v2list;
        v2list["schemaVersion"] = 2;
        v2list["mediaType"] = "application/vnd.ollama.manifest.list.v2+json";
        phollama::JsonArray ms;
        phollama::JsonObject g_item;
        g_item["digest"] = "sha256:deadbeefdeadbeef"; // not present locally
        g_item["format"] = "gguf";
        ms.emplace_back(std::move(g_item));
        phollama::JsonObject s_item;
        s_item["digest"] = st_mf_dig;
        s_item["format"] = "safetensors";
        ms.emplace_back(std::move(s_item));
        v2list["manifests"] = std::move(ms);
        std::ofstream(ol_mf_v2_st + "/4b") << phollama::JsonValue(std::move(v2list)).dump();
    }

    phollama::EngineLoadOptions ol_opts;
    ol_opts.n_gpu_layers = 0;
    ol_opts.n_parallel = 1;
    ol_opts.context_size = 128;
    ol_opts.gguf_cache_dir = tmp_dir + "/ol_cache";
    phollama::ModelRegistry reg(ol_opts, 2);
    size_t added = reg.scan_directory(ol_root, true);
    CHECK(added == 2);
    CHECK(reg.has_model("yuu1ch13/musasabi:latest"));
    CHECK(reg.has_model("qwen/toy-st:4b"));
    CHECK(reg.has_model("ollama/qwen/toy-st:4b"));

    auto st_eng = reg.acquire("ollama/qwen/toy-st:4b");
    CHECK(st_eng != nullptr);
    CHECK(st_eng->metadata().format == "safetensors");
    auto st_toks = st_eng->tokenize("Hi", true);
    phollama::SamplingParams sp;
    sp.max_tokens = 6;
    sp.temperature = 0.0f;
    auto st_res = st_eng->generate(st_toks, sp);
    CHECK(!st_res.token_ids.empty());

    // Compare native zero-copy load_mode=none vs load_mode=mmap + lazy + cpu_moe execution (zero GGUF cache files)
    {
        std::string st_mf_path = ol_mf_v2_st + "/4b";
        phollama::EngineLoadOptions vopts;
        vopts.n_gpu_layers = 0;
        vopts.n_parallel = 1;
        vopts.context_size = 128;
        vopts.load_mode = "none";
        vopts.lazy_mode = "off";
        auto veng = phollama::load_engine(st_mf_path, vopts);
        CHECK(veng->metadata().format == "safetensors");
        CHECK(veng->metadata().extra_details.at("load_mode").as_string() == "none");
        CHECK(!veng->metadata().extra_details.count("mmap_cache_path"));
        auto vres = veng->generate(st_toks, sp);
        CHECK(!vres.token_ids.empty());

        phollama::EngineLoadOptions copts;
        copts.n_gpu_layers = 0;
        copts.n_parallel = 1;
        copts.context_size = 128;
        copts.gguf_cache_dir = tmp_dir + "/st_gguf_cache";
        copts.load_mode = "mmap";
        copts.lazy_mode = "on";
        copts.cpu_moe = true;
        auto ceng1 = phollama::load_engine(st_mf_path, copts);
        CHECK(ceng1->metadata().format == "safetensors");
        CHECK(ceng1->metadata().extra_details.at("load_mode").as_string() == "mmap");
        CHECK(ceng1->metadata().extra_details.at("lazy_mode").as_string() == "on");
        CHECK(!ceng1->metadata().extra_details.count("mmap_cache_path"));
        CHECK(count_gguf_files_in_dir(copts.gguf_cache_dir) == 0);
        auto cres1 = ceng1->generate(st_toks, sp);
        CHECK(cres1.token_ids == vres.token_ids);
    }

    // Check /api/tags does not double-append :latest
    phollama::ServerConfig scfg;
    scfg.ollama_compat = true;
    phollama::HttpServer srv(reg, scfg);
    auto tags = phollama::JsonValue::parse(extract_http_body(
        http_request_socketpair(srv, "GET /api/tags HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")));
    const auto& mlist = tags.at_or_null("models").as_array();
    CHECK(mlist.size() == 2);
    bool saw_toy_st = false;
    for (const auto& m : mlist) {
        std::string nm = m.at_or_null("name").as_string();
        CHECK(nm.find(":4b:latest") == std::string::npos);
        CHECK(nm.find(":latest:latest") == std::string::npos);
        if (nm == "qwen/toy-st:4b") saw_toy_st = true;
    }
    CHECK(saw_toy_st);

    // Regression: mixed --models-dir containing BOTH Ollama store AND sibling HF SafeTensors directory discovers both
    {
        const std::string sib_hf = ol_root + "/hf_sibling_toy";
        std::filesystem::create_directories(sib_hf);
        std::filesystem::copy(hf_dir, sib_hf, std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);
        phollama::ModelRegistry mixed_reg({}, 2);
        mixed_reg.scan_directory(ol_root, true);
        CHECK(mixed_reg.model_count() == 3);
        bool saw_ol = false;
        bool saw_hf = false;
        for (const auto& info : mixed_reg.list_models()) {
            if (info.id == "qwen/toy-st:4b") saw_ol = true;
            if (info.id == "hf_sibling_toy") saw_hf = true;
        }
        CHECK(saw_ol && saw_hf);
    }
}

bool backend_dev_supports_mlx_ops(ggml_backend_dev_t dev) {
    if (!dev) return false;
    ggml_init_params gp = { ggml_tensor_overhead() * 12, nullptr, true };
    ggml_context* pctx = ggml_init(gp);
    if (!pctx) return false;
    ggml_tensor* w = ggml_new_tensor_2d(pctx, GGML_TYPE_MLX_NVFP4, 64, 12);
    ggml_tensor* ms = ggml_new_tensor_2d(pctx, GGML_TYPE_I8, 4, 12);
    w->mlx_scales = ms;
    ggml_tensor* s = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, 1);
    ggml_tensor* x = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, 64, 1);
    ggml_tensor* y = ggml_mul_mat_ext(pctx, w, x, s, nullptr);
    const bool ok = ggml_backend_dev_supports_op(dev, y);
    ggml_free(pctx);
    return ok;
}

void test_ggml_mlx_native_ops() {
    std::cout << "[23/23] Testing native ggml MLX_NVFP4 & MLX_MXFP8 ops (CPU + Metal GPU)...\n";

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr);
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);

    std::vector<ggml_backend_dev_t> devs = {cpu_dev};
    if (gpu_dev != nullptr) {
        devs.push_back(gpu_dev);
    }

    auto fill_nvfp4 = [](uint32_t seed, size_t n_rows, size_t n_cols,
                         std::vector<uint8_t>& pk, std::vector<uint8_t>& sc) {
        const size_t w_row = n_cols / 2;
        const size_t s_row = n_cols / 16;
        pk.resize(n_rows * w_row);
        sc.resize(n_rows * s_row);
        std::mt19937 rng(seed);
        for (size_t i = 0; i < pk.size(); ++i) {
            pk[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        // Keep UE4M3 scales well-behaved (exponents 5..8 -> 0.25..2.0, mantissa 0..7)
        for (size_t i = 0; i < sc.size(); ++i) {
            int e = 5 + static_cast<int>(rng() % 4);
            int m = static_cast<int>(rng() & 7);
            sc[i] = static_cast<uint8_t>((e << 3) | m);
        }
    };

    auto fill_mxfp8 = [](uint32_t seed, size_t n_rows, size_t n_cols,
                         std::vector<uint8_t>& pk, std::vector<uint8_t>& sc) {
        const size_t w_row = n_cols;
        const size_t s_row = n_cols / 32;
        pk.resize(n_rows * w_row);
        sc.resize(n_rows * s_row);
        std::mt19937 rng(seed);
        for (size_t i = 0; i < pk.size(); ++i) {
            uint8_t sign = (rng() & 1u) ? 0x80u : 0x00u;
            int e = 5 + static_cast<int>(rng() % 4);
            int m = static_cast<int>(rng() & 7);
            pk[i] = static_cast<uint8_t>(sign | (e << 3) | m);
        }
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = static_cast<uint8_t>(125 + (rng() % 5)); // 2^-2 .. 2^2
        }
    };

    for (ggml_backend_dev_t dev : devs) {
        const bool is_cpu = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!is_cpu && !backend_dev_supports_mlx_ops(dev)) {
            std::cout << "  (GPU backend '" << ggml_backend_dev_name(dev)
                      << "' does not support native MLX ops; skipping GPU MLX kernel checks)\n";
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!is_cpu && backend == nullptr) {
            std::cout << "  (Metal GPU backend unavailable in current environment; skipping GPU MLX kernel checks)\n";
            continue;
        }
        CHECK(backend != nullptr);

        // 1. MUL_MAT (n=1 and n=16) + ggml_view_2d slicing for MLX_NVFP4 and MLX_MXFP8
        for (ggml_type wtype : {GGML_TYPE_MLX_NVFP4, GGML_TYPE_MLX_MXFP8}) {
            const int64_t K = 64;
            const int64_t N = 12;
            const int ratio = ggml_type_is_mlx(wtype) ? ((wtype == GGML_TYPE_MLX_NVFP4) ? 16 : 32) : 1;
            const size_t w_row = ggml_row_size(wtype, K);
            const size_t s_row = K / ratio;

            std::vector<uint8_t> pk, sc;
            if (wtype == GGML_TYPE_MLX_NVFP4) fill_nvfp4(101, N, K, pk, sc);
            else fill_mxfp8(202, N, K, pk, sc);

            std::vector<float> ref_w(N * K);
            for (int64_t r = 0; r < N; ++r) {
                if (wtype == GGML_TYPE_MLX_NVFP4) {
                    phollama::dequant_mlx_nvfp4_row(pk.data() + r * w_row, sc.data() + r * s_row, 0.75f,
                                                    ref_w.data() + r * K, K);
                } else {
                    phollama::dequant_mlx_mxfp8_row(pk.data() + r * w_row, sc.data() + r * s_row,
                                                    ref_w.data() + r * K, K);
                }
            }

            for (int64_t M : {1, 16}) {
                std::vector<float> x_data(M * K);
                for (size_t i = 0; i < x_data.size(); ++i) {
                    x_data[i] = std::sin(static_cast<float>(i) * 0.13f);
                }

                ggml_init_params gp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
                ggml_context* wctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_2d(wctx, wtype, K, N);
                ggml_tensor* MS = ggml_new_tensor_2d(wctx, GGML_TYPE_I8, s_row, N);
                W->mlx_scales = MS;
                ggml_tensor* S = (wtype == GGML_TYPE_MLX_NVFP4) ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, 1) : nullptr;
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
                CHECK(wbuf != nullptr);
                ggml_backend_tensor_set(W, pk.data(), 0, pk.size());
                ggml_backend_tensor_set(MS, sc.data(), 0, sc.size());
                if (S) {
                    float gs = 0.75f;
                    ggml_backend_tensor_set(S, &gs, 0, sizeof(gs));
                }

                // Compute context
                ggml_context* cctx = ggml_init(gp);
                ggml_tensor* X = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, M);
                ggml_tensor* Y = S ? ggml_mul_mat_ext(cctx, W, X, S, nullptr) : ggml_mul_mat(cctx, W, X);
                // Sliced view starting at row 3
                ggml_tensor* Wv = ggml_view_2d(cctx, W, K, 4, W->nb[1], 3 * W->nb[1]);
                CHECK(Wv->mlx_scales != nullptr);
                ggml_tensor* Yv = S ? ggml_mul_mat_ext(cctx, Wv, X, S, nullptr) : ggml_mul_mat(cctx, Wv, X);

                ggml_cgraph* gf = ggml_new_graph_custom(cctx, 1024, false);
                ggml_build_forward_expand(gf, Y);
                ggml_build_forward_expand(gf, Yv);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, backend);
                CHECK(cbuf != nullptr);
                ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> y_out(M * N), yv_out(M * 4);
                ggml_backend_tensor_get(Y, y_out.data(), 0, ggml_nbytes(Y));
                ggml_backend_tensor_get(Yv, yv_out.data(), 0, ggml_nbytes(Yv));

                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < K; ++k) {
                            acc += static_cast<double>(ref_w[n * K + k]) * x_data[m * K + k];
                        }
                        CHECK(std::fabs(y_out[m * N + n] - static_cast<float>(acc)) < 5e-3f);
                        if (n >= 3 && n < 7) {
                            CHECK(std::fabs(yv_out[m * 4 + (n - 3)] - static_cast<float>(acc)) < 5e-3f);
                        }
                    }
                }

                ggml_backend_buffer_free(cbuf);
                ggml_free(cctx);
                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
            }

            // 2. GET_ROWS (contiguous)
            {
                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_2d(ctx, wtype, K, N);
                ggml_tensor* MS = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, s_row, N);
                W->mlx_scales = MS;
                if (wtype == GGML_TYPE_MLX_NVFP4) {
                    W->mlx_global_scale = 0.75f;
                }
                std::vector<int32_t> row_ids = {9, 0, 5, 2};
                ggml_tensor* IDS = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(row_ids.size()));
                ggml_tensor* OUT = ggml_get_rows(ctx, W, IDS);

                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
                ggml_build_forward_expand(gf, OUT);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, pk.data(), 0, pk.size());
                ggml_backend_tensor_set(MS, sc.data(), 0, sc.size());
                ggml_backend_tensor_set(IDS, row_ids.data(), 0, ggml_nbytes(IDS));
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> got(row_ids.size() * K);
                ggml_backend_tensor_get(OUT, got.data(), 0, ggml_nbytes(OUT));
                std::vector<float> row_ref(K);
                for (size_t ri = 0; ri < row_ids.size(); ++ri) {
                    int r = row_ids[ri];
                    if (wtype == GGML_TYPE_MLX_NVFP4) {
                        phollama::dequant_mlx_nvfp4_row(pk.data() + r * w_row, sc.data() + r * s_row, 0.75f,
                                                        row_ref.data(), K);
                    } else {
                        phollama::dequant_mlx_mxfp8_row(pk.data() + r * w_row, sc.data() + r * s_row,
                                                        row_ref.data(), K);
                    }
                    for (int64_t k = 0; k < K; ++k) {
                        CHECK(std::fabs(got[ri * K + k] - row_ref[k]) < 1e-4f);
                    }
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }

            // 3. MUL_MAT_ID (n_tokens = 1 and n_tokens = 8, including -1 skipped slot)
            for (int64_t n_tok : {1, 8}) {
                const int64_t n_exp = 4;
                const int64_t n_used = 2;
                const int64_t N_exp = 8;
                std::vector<uint8_t> pk3, sc3;
                if (wtype == GGML_TYPE_MLX_NVFP4) fill_nvfp4(303 + static_cast<uint32_t>(n_tok), n_exp * N_exp, K, pk3, sc3);
                else fill_mxfp8(404 + static_cast<uint32_t>(n_tok), n_exp * N_exp, K, pk3, sc3);

                std::vector<float> exp_gs = {0.5f, 1.25f, 0.75f, 2.0f};
                std::vector<float> ref3(n_exp * N_exp * K);
                for (int64_t e = 0; e < n_exp; ++e) {
                    for (int64_t r = 0; r < N_exp; ++r) {
                        size_t gr = static_cast<size_t>(e * N_exp + r);
                        if (wtype == GGML_TYPE_MLX_NVFP4) {
                            phollama::dequant_mlx_nvfp4_row(pk3.data() + gr * w_row, sc3.data() + gr * s_row, exp_gs[e],
                                                            ref3.data() + gr * K, K);
                        } else {
                            phollama::dequant_mlx_mxfp8_row(pk3.data() + gr * w_row, sc3.data() + gr * s_row,
                                                            ref3.data() + gr * K, K);
                        }
                    }
                }

                ggml_init_params gp = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_3d(ctx, wtype, K, N_exp, n_exp);
                ggml_tensor* MS = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, s_row, N_exp, n_exp);
                W->mlx_scales = MS;
                ggml_tensor* S = (wtype == GGML_TYPE_MLX_NVFP4) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp) : nullptr;
                ggml_tensor* B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
                ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor* OUT = S ? ggml_mul_mat_id_ext(ctx, W, B, IDS, S, nullptr) : ggml_mul_mat_id(ctx, W, B, IDS);

                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
                ggml_build_forward_expand(gf, OUT);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);

                ggml_backend_tensor_set(W, pk3.data(), 0, pk3.size());
                ggml_backend_tensor_set(MS, sc3.data(), 0, sc3.size());
                if (S) ggml_backend_tensor_set(S, exp_gs.data(), 0, exp_gs.size() * sizeof(float));

                std::vector<float> b_data(n_tok * n_used * K);
                for (size_t i = 0; i < b_data.size(); ++i) b_data[i] = std::cos(static_cast<float>(i) * 0.17f);
                ggml_backend_tensor_set(B, b_data.data(), 0, b_data.size() * sizeof(float));

                std::vector<int32_t> id_data(n_tok * n_used);
                for (int64_t t = 0; t < n_tok; ++t) {
                    id_data[t * n_used + 0] = static_cast<int32_t>(t % n_exp);
                    id_data[t * n_used + 1] = (t == 0) ? -1 : static_cast<int32_t>((t + 2) % n_exp);
                }
                ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> out_id(n_tok * n_used * N_exp);
                ggml_backend_tensor_get(OUT, out_id.data(), 0, ggml_nbytes(OUT));
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t u = 0; u < n_used; ++u) {
                        int32_t ex = id_data[t * n_used + u];
                        if (ex < 0) continue; // skipped slot is undefined or untouched
                        for (int64_t n = 0; n < N_exp; ++n) {
                            double acc = 0.0;
                            const float* wrow = ref3.data() + (ex * N_exp + n) * K;
                            const float* brow = b_data.data() + (t * n_used + u) * K;
                            for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * brow[k];
                            CHECK(std::fabs(out_id[(t * n_used + u) * N_exp + n] - static_cast<float>(acc)) < 5e-3f);
                        }
                    }
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }

        // 4. CPU sharded PLE table lookup (mixed MLX_NVFP4 + MLX_MXFP8 + BF16 shards with distinct global_scale)
        if (is_cpu) {
            const int64_t K = 64;
            const int64_t total_rows = 10;
            std::vector<uint8_t> pk0, sc0, pk1, sc1;
            fill_nvfp4(777, 4, K, pk0, sc0); // rows 0..3
            fill_mxfp8(888, 3, K, pk1, sc1); // rows 4..6
            std::vector<uint16_t> bf2(3 * K); // rows 7..9
            for (size_t i = 0; i < bf2.size(); ++i) {
                float v = std::sin(static_cast<float>(i) * 0.3f);
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                bf2[i] = static_cast<uint16_t>(bits >> 16);
            }

            ggml_mlx_shard_entry entries[3]{};
            entries[0] = { 0, 4, GGML_TYPE_MLX_NVFP4, pk0.data(), sc0.data(), 0.5f, -1, -1, 0, 0, 0 };
            entries[1] = { 4, 3, GGML_TYPE_MLX_MXFP8, pk1.data(), sc1.data(), 1.0f, -1, -1, 0, 0, 0 };
            entries[2] = { 7, 3, GGML_TYPE_BF16,      reinterpret_cast<const uint8_t*>(bf2.data()), nullptr, 1.0f, -1, -1, 0, 0, 0 };
            ggml_mlx_sharded_table tbl = { K, total_rows, 3, entries, nullptr, nullptr };

            ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
            ggml_context* ctx = ggml_init(gp);
            ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_MLX_NVFP4, K, total_rows);
            std::vector<int32_t> look_ids = {8, 1, 5, 0, 9};
            ggml_tensor* IDS = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(look_ids.size()));
            ggml_tensor* OUT = ggml_get_rows(ctx, W, IDS);

            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(gf, OUT);

            // Bind W to a sentinel host buffer and IDS/OUT via standard CPU allocator
            alignas(64) uint8_t sentinel[64]{};
            ggml_backend_buffer_t wbuf = ggml_backend_cpu_buffer_from_ptr(sentinel, sizeof(sentinel));
            W->buffer = wbuf;
            W->data = sentinel;
            W->mlx_shards = &tbl;

            std::vector<ggml_tensor*> dyn_tensors = {IDS, OUT};
            ggml_backend_buffer_t cbuf = ggml_backend_buft_alloc_buffer_n(
                ggml_backend_cpu_buffer_type(), dyn_tensors.data(), 2);
            CHECK(cbuf != nullptr);
            std::memcpy(IDS->data, look_ids.data(), look_ids.size() * sizeof(int32_t));
            ggml_backend_graph_compute(backend, gf);

            const float* got = static_cast<const float*>(OUT->data);
            std::vector<float> ref(K);
            for (size_t ri = 0; ri < look_ids.size(); ++ri) {
                int r = look_ids[ri];
                if (r < 4) {
                    phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref.data(), K);
                } else if (r < 7) {
                    phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref.data(), K);
                } else {
                    for (int64_t k = 0; k < K; ++k) {
                        uint32_t bits = static_cast<uint32_t>(bf2[(r - 7) * K + k]) << 16;
                        std::memcpy(&ref[k], &bits, 4);
                    }
                }
                for (int64_t k = 0; k < K; ++k) {
                    CHECK(std::fabs(got[ri * K + k] - ref[k]) < 1e-4f);
                }
            }

            ggml_backend_buffer_free(cbuf);
            ggml_backend_buffer_free(wbuf);
            ggml_free(ctx);

            // Direct-I/O (F_NOCACHE pread) + row-cache path (weight_data == nullptr)
            {
                std::string dio_path = "/tmp/phollama_ple_dio_test_" + std::to_string(::getpid()) + ".bin";
                std::vector<uint8_t> file_bytes;
                auto append_bytes = [&](const uint8_t* ptr, size_t len) -> uint64_t {
                    uint64_t off = file_bytes.size();
                    file_bytes.insert(file_bytes.end(), ptr, ptr + len);
                    return off;
                };
                uint64_t off_pk0 = append_bytes(pk0.data(), pk0.size());
                uint64_t off_sc0 = append_bytes(sc0.data(), sc0.size());
                uint64_t off_pk1 = append_bytes(pk1.data(), pk1.size());
                uint64_t off_sc1 = append_bytes(sc1.data(), sc1.size());
                uint64_t off_bf2 = append_bytes(reinterpret_cast<const uint8_t*>(bf2.data()), bf2.size() * sizeof(uint16_t));

                {
                    FILE* fp = std::fopen(dio_path.c_str(), "wb");
                    CHECK(fp != nullptr);
                    CHECK(std::fwrite(file_bytes.data(), 1, file_bytes.size(), fp) == file_bytes.size());
                    std::fclose(fp);
                }

                int fd = ::open(dio_path.c_str(), O_RDONLY);
                CHECK(fd >= 0);
#if defined(__APPLE__)
                ::fcntl(fd, F_NOCACHE, 1);
                ::fcntl(fd, F_RDAHEAD, 0);
#endif
                ggml_mlx_shard_entry dio_entries[3]{};
                dio_entries[0] = { 0, 4, GGML_TYPE_MLX_NVFP4, nullptr, nullptr, 0.5f, fd, fd, off_pk0, off_sc0, 1 };
                dio_entries[1] = { 4, 3, GGML_TYPE_MLX_MXFP8, nullptr, nullptr, 1.0f, fd, fd, off_pk1, off_sc1, 1 };
                dio_entries[2] = { 7, 3, GGML_TYPE_BF16,      nullptr, nullptr, 1.0f, fd, -1, off_bf2, 0,       1 };
                ggml_mlx_sharded_table dio_tbl = { K, total_rows, 3, dio_entries, nullptr, nullptr };

                ggml_init_params dgp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
                ggml_context* dctx = ggml_init(dgp);
                ggml_tensor* DW = ggml_new_tensor_2d(dctx, GGML_TYPE_MLX_NVFP4, K, total_rows);
                std::vector<int32_t> dlook_ids = {8, 1, 5, 0, 9, 1, 5, 0, 8};
                ggml_tensor* DIDS = ggml_new_tensor_1d(dctx, GGML_TYPE_I32, static_cast<int64_t>(dlook_ids.size()));
                ggml_tensor* DOUT = ggml_get_rows(dctx, DW, DIDS);
                ggml_cgraph* dgf = ggml_new_graph_custom(dctx, 128, false);
                ggml_build_forward_expand(dgf, DOUT);

                alignas(64) uint8_t dsentinel[64]{};
                ggml_backend_buffer_t dwbuf = ggml_backend_cpu_buffer_from_ptr(dsentinel, sizeof(dsentinel));
                DW->buffer = dwbuf;
                DW->data = dsentinel;
                DW->mlx_shards = &dio_tbl;

                std::vector<ggml_tensor*> ddyn = {DIDS, DOUT};
                ggml_backend_buffer_t dcbuf = ggml_backend_buft_alloc_buffer_n(
                    ggml_backend_cpu_buffer_type(), ddyn.data(), 2);
                CHECK(dcbuf != nullptr);
                std::memcpy(DIDS->data, dlook_ids.data(), dlook_ids.size() * sizeof(int32_t));

                // Pass 1: populates row_cache via F_NOCACHE pread
                ggml_backend_graph_compute(backend, dgf);
                CHECK(dio_tbl.row_cache != nullptr);
                CHECK(dio_tbl.row_cache_free != nullptr);

                // Overwrite backing file with zeros so Pass 2 proves row_cache hits without reading disk
                {
                    std::vector<uint8_t> zeros(file_bytes.size(), 0);
                    FILE* fp = std::fopen(dio_path.c_str(), "r+b");
                    CHECK(fp != nullptr);
                    CHECK(std::fwrite(zeros.data(), 1, zeros.size(), fp) == zeros.size());
                    std::fflush(fp);
                    std::fclose(fp);
                }
                ggml_backend_graph_compute(backend, dgf);

                const float* dgot = static_cast<const float*>(DOUT->data);
                for (size_t ri = 0; ri < dlook_ids.size(); ++ri) {
                    int r = dlook_ids[ri];
                    if (r < 4) {
                        phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref.data(), K);
                    } else if (r < 7) {
                        phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref.data(), K);
                    } else {
                        for (int64_t k = 0; k < K; ++k) {
                            uint32_t bits = static_cast<uint32_t>(bf2[(r - 7) * K + k]) << 16;
                            std::memcpy(&ref[k], &bits, 4);
                        }
                    }
                    for (int64_t k = 0; k < K; ++k) {
                        CHECK(std::fabs(dgot[ri * K + k] - ref[k]) < 1e-4f);
                    }
                }

                if (dio_tbl.row_cache && dio_tbl.row_cache_free) {
                    dio_tbl.row_cache_free(dio_tbl.row_cache);
                    dio_tbl.row_cache = nullptr;
                }
                ggml_backend_buffer_free(dcbuf);
                ggml_backend_buffer_free(dwbuf);
                ggml_free(dctx);
                ::close(fd);
                ::unlink(dio_path.c_str());
            }

            // Regression: slow_rotational_media_ zeroes Engram misses but MUST read Qwen4Exp PLE misses from disk
            {
                const char* prev_nb = std::getenv("PHOLLAMA_PLE_NONBLOCKING");
                std::string saved_nb = prev_nb ? prev_nb : "";
                ::setenv("PHOLLAMA_PLE_NONBLOCKING", "1", 1);

                std::string slow_path = "/tmp/phollama_ple_slow_test_" + std::to_string(::getpid()) + ".bin";
                {
                    FILE* fp = std::fopen(slow_path.c_str(), "wb");
                    CHECK(fp != nullptr);
                    CHECK(std::fwrite(bf2.data(), sizeof(uint16_t), bf2.size(), fp) == bf2.size());
                    std::fclose(fp);
                }
                int fd = ::open(slow_path.c_str(), O_RDONLY);
                CHECK(fd >= 0);
#if defined(__APPLE__)
                ::fcntl(fd, F_NOCACHE, 1);
                ::fcntl(fd, F_RDAHEAD, 0);
#endif
                ggml_mlx_shard_entry slow_ent = { 0, 3, GGML_TYPE_BF16, nullptr, nullptr, 1.0f, fd, -1, 0, 0, 1 };
                ggml_mlx_sharded_table slow_tbl = { K, 3, 1, &slow_ent, nullptr, nullptr };

                ggml_init_params sgp = { ggml_tensor_overhead() * 8, nullptr, true };
                ggml_context* sctx = ggml_init(sgp);
                ggml_tensor* SW = ggml_new_tensor_2d(sctx, GGML_TYPE_BF16, K, 3);
                alignas(64) uint8_t ssentinel[64]{};
                ggml_backend_buffer_t swbuf = ggml_backend_cpu_buffer_from_ptr(ssentinel, sizeof(ssentinel));
                SW->buffer = swbuf;
                SW->data = ssentinel;
                SW->mlx_shards = &slow_tbl;

                const int32_t test_ids[2] = {1, 2};
                std::vector<float> out_engram(static_cast<size_t>(2 * K), -99.0f);
                ggml_mlx_gather_engram_rows_f32(SW, test_ids, 2, out_engram.data(), 1.0f);
                for (float v : out_engram) {
                    CHECK(v == 0.0f);
                }

                std::vector<float> out_ple(static_cast<size_t>(2 * K), 0.0f);
                ggml_mlx_gather_sharded_rows_f32(SW, test_ids, 2, out_ple.data(), 1.0f);
                size_t nonzero = 0;
                for (size_t r = 0; r < 2; ++r) {
                    const int row = test_ids[r];
                    for (int64_t k = 0; k < K; ++k) {
                        uint32_t bits = static_cast<uint32_t>(bf2[static_cast<size_t>(row * K + k)]) << 16;
                        float expected = 0.0f;
                        std::memcpy(&expected, &bits, 4);
                        CHECK(std::fabs(out_ple[r * static_cast<size_t>(K) + static_cast<size_t>(k)] - expected) < 1e-4f);
                        if (std::fabs(expected) > 1e-4f) ++nonzero;
                    }
                }
                CHECK(nonzero > 0);

                if (slow_tbl.row_cache && slow_tbl.row_cache_free) {
                    slow_tbl.row_cache_free(slow_tbl.row_cache);
                    slow_tbl.row_cache = nullptr;
                }
                ggml_backend_buffer_free(swbuf);
                ggml_free(sctx);
                ::close(fd);
                ::unlink(slow_path.c_str());
                if (prev_nb) ::setenv("PHOLLAMA_PLE_NONBLOCKING", saved_nb.c_str(), 1);
                else ::unsetenv("PHOLLAMA_PLE_NONBLOCKING");
            }

            // Async PLE background prefetch (ggml_mlx_sharded_prefetch_rows) verification
            {
                std::string pre_path = "/tmp/phollama_ple_pre_test_" + std::to_string(::getpid()) + ".bin";
                std::vector<uint8_t> file_bytes;
                auto append_bytes = [&](const uint8_t* ptr, size_t len) -> uint64_t {
                    uint64_t off = file_bytes.size();
                    file_bytes.insert(file_bytes.end(), ptr, ptr + len);
                    return off;
                };
                uint64_t off_pk0 = append_bytes(pk0.data(), pk0.size());
                uint64_t off_sc0 = append_bytes(sc0.data(), sc0.size());
                uint64_t off_pk1 = append_bytes(pk1.data(), pk1.size());
                uint64_t off_sc1 = append_bytes(sc1.data(), sc1.size());
                uint64_t off_bf2 = append_bytes(reinterpret_cast<const uint8_t*>(bf2.data()), bf2.size() * sizeof(uint16_t));
                {
                    FILE* fp = std::fopen(pre_path.c_str(), "wb");
                    CHECK(fp != nullptr);
                    CHECK(std::fwrite(file_bytes.data(), 1, file_bytes.size(), fp) == file_bytes.size());
                    std::fclose(fp);
                }
                int fd = ::open(pre_path.c_str(), O_RDONLY);
                CHECK(fd >= 0);
#if defined(__APPLE__)
                ::fcntl(fd, F_NOCACHE, 1);
                ::fcntl(fd, F_RDAHEAD, 0);
#endif
                ggml_mlx_shard_entry pre_entries[3]{};
                pre_entries[0] = { 0, 4, GGML_TYPE_MLX_NVFP4, nullptr, nullptr, 0.5f, fd, fd, off_pk0, off_sc0, 1 };
                pre_entries[1] = { 4, 3, GGML_TYPE_MLX_MXFP8, nullptr, nullptr, 1.0f, fd, fd, off_pk1, off_sc1, 1 };
                pre_entries[2] = { 7, 3, GGML_TYPE_BF16,      nullptr, nullptr, 1.0f, fd, -1, off_bf2, 0,       1 };
                ggml_mlx_sharded_table pre_tbl = { K, total_rows, 3, pre_entries, nullptr, nullptr };

                ggml_init_params pgp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
                ggml_context* pctx = ggml_init(pgp);
                ggml_tensor* PW = ggml_new_tensor_2d(pctx, GGML_TYPE_MLX_NVFP4, K, total_rows);
                ggml_tensor* PIDS = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, 3);
                ggml_tensor* POUT = ggml_get_rows(pctx, PW, PIDS);
                ggml_cgraph* pgf = ggml_new_graph_custom(pctx, 128, false);
                ggml_build_forward_expand(pgf, POUT);

                alignas(64) uint8_t psentinel[64]{};
                ggml_backend_buffer_t pwbuf = ggml_backend_cpu_buffer_from_ptr(psentinel, sizeof(psentinel));
                PW->buffer = pwbuf;
                PW->data = psentinel;
                PW->mlx_shards = &pre_tbl;

                std::vector<ggml_tensor*> pdyn = {PIDS, POUT};
                ggml_backend_buffer_t pcbuf = ggml_backend_buft_alloc_buffer_n(
                    ggml_backend_cpu_buffer_type(), pdyn.data(), 2);
                CHECK(pcbuf != nullptr);

                // Prefetch rows {2, 6, 7} asynchronously before any ggml_get_rows compute
                const int32_t pre_ids[3] = {2, 6, 7};
                ggml_mlx_sharded_prefetch_rows(PW, pre_ids, 3);
                CHECK(pre_tbl.row_cache != nullptr);
                CHECK(pre_tbl.row_cache_free != nullptr);
                std::this_thread::sleep_for(std::chrono::milliseconds(60));

                // Zero out the backing file so compute MUST read from the prefetched cache
                {
                    std::vector<uint8_t> zeros(file_bytes.size(), 0);
                    FILE* fp = std::fopen(pre_path.c_str(), "r+b");
                    CHECK(fp != nullptr);
                    CHECK(std::fwrite(zeros.data(), 1, zeros.size(), fp) == zeros.size());
                    std::fflush(fp);
                    std::fclose(fp);
                }

                std::memcpy(PIDS->data, pre_ids, sizeof(pre_ids));
                ggml_backend_graph_compute(backend, pgf);

                const float* pgot = static_cast<const float*>(POUT->data);
                for (size_t ri = 0; ri < 3; ++ri) {
                    int r = pre_ids[ri];
                    if (r < 4) {
                        phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref.data(), K);
                    } else if (r < 7) {
                        phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref.data(), K);
                    } else {
                        for (int64_t k = 0; k < K; ++k) {
                            uint32_t bits = static_cast<uint32_t>(bf2[(r - 7) * K + k]) << 16;
                            std::memcpy(&ref[k], &bits, 4);
                        }
                    }
                    for (int64_t k = 0; k < K; ++k) {
                        CHECK(std::fabs(pgot[ri * K + k] - ref[k]) < 1e-4f);
                    }
                }

                // Zero-Split Host Gather (`ggml_mlx_gather_sharded_rows_f32`) with pre_tbl still zeroed on disk (proves cache hit + post_scale)
                for (float pscale : {1.0f, 0.5f}) {
                    std::vector<float> gathered(static_cast<size_t>(3 * K), 0.0f);
                    ggml_mlx_gather_sharded_rows_f32(PW, pre_ids, 3, gathered.data(), pscale);
                    for (size_t ri = 0; ri < 3; ++ri) {
                        int r = pre_ids[ri];
                        if (r < 4) {
                            phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref.data(), K);
                        } else if (r < 7) {
                            phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref.data(), K);
                        } else {
                            for (int64_t k = 0; k < K; ++k) {
                                uint32_t bits = static_cast<uint32_t>(bf2[(r - 7) * K + k]) << 16;
                                std::memcpy(&ref[k], &bits, 4);
                            }
                        }
                        for (int64_t k = 0; k < K; ++k) {
                            CHECK(std::fabs(gathered[ri * K + k] - ref[k] * pscale) < 1e-4f);
                        }
                    }
                }

                if (pre_tbl.row_cache && pre_tbl.row_cache_free) {
                    pre_tbl.row_cache_free(pre_tbl.row_cache);
                    pre_tbl.row_cache = nullptr;
                }
                ggml_backend_buffer_free(pcbuf);
                ggml_backend_buffer_free(pwbuf);
                ggml_free(pctx);
                ::close(fd);
                ::unlink(pre_path.c_str());
            }

            // Async mmap-mode PLE prefetch (`use_direct_io == 0`) + parallel GCD gather (`n_rows >= 8`) verification
            {
                ggml_mlx_shard_entry mm_entries[3]{};
                mm_entries[0] = { 0, 4, GGML_TYPE_MLX_NVFP4, pk0.data(), sc0.data(), 0.5f, -1, -1, 0, 0, 0 };
                mm_entries[1] = { 4, 3, GGML_TYPE_MLX_MXFP8, pk1.data(), sc1.data(), 1.0f, -1, -1, 0, 0, 0 };
                mm_entries[2] = { 7, 3, GGML_TYPE_BF16, reinterpret_cast<const uint8_t*>(bf2.data()), nullptr, 1.0f, -1, -1, 0, 0, 0 };
                ggml_mlx_sharded_table mm_tbl = { K, total_rows, 3, mm_entries, nullptr, nullptr };

                ggml_init_params mgp = { ggml_tensor_overhead() * 8, nullptr, true };
                ggml_context* mctx = ggml_init(mgp);
                ggml_tensor* MW = ggml_new_tensor_2d(mctx, GGML_TYPE_MLX_NVFP4, K, total_rows);
                alignas(64) uint8_t msentinel[64]{};
                ggml_backend_buffer_t mwbuf = ggml_backend_cpu_buffer_from_ptr(msentinel, sizeof(msentinel));
                MW->buffer = mwbuf;
                MW->data = msentinel;
                MW->mlx_shards = &mm_tbl;

                const int32_t mm_ids[10] = {1, 5, 8, 0, 4, 9, 2, 6, 7, 3};
                ggml_mlx_sharded_prefetch_rows(MW, mm_ids, 10);
                CHECK(mm_tbl.row_cache == nullptr);

                std::vector<float> mgathered(static_cast<size_t>(10 * K), 0.0f);
                ggml_mlx_gather_sharded_rows_f32(MW, mm_ids, 10, mgathered.data(), 0.75f);
                CHECK(mm_tbl.row_cache == nullptr);
                for (size_t ri = 0; ri < 10; ++ri) {
                    int r = mm_ids[ri];
                    if (r < 4) {
                        phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref.data(), K);
                    } else if (r < 7) {
                        phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref.data(), K);
                    } else {
                        for (int64_t k = 0; k < K; ++k) {
                            uint32_t bits = static_cast<uint32_t>(bf2[(r - 7) * K + k]) << 16;
                            std::memcpy(&ref[k], &bits, 4);
                        }
                    }
                    for (int64_t k = 0; k < K; ++k) {
                        CHECK(std::fabs(mgathered[ri * K + k] - ref[k] * 0.75f) < 1e-4f);
                    }
                }

                if (mm_tbl.row_cache && mm_tbl.row_cache_free) {
                    mm_tbl.row_cache_free(mm_tbl.row_cache);
                    mm_tbl.row_cache = nullptr;
                }
                ggml_backend_buffer_free(mwbuf);
                ggml_free(mctx);
            }
        }

        // 5. Metal MLX_MXFP8 MMA multi-batch sweep (M = 1..20, large K=2048, plus NaN/scale=255 guards)
        {
            struct ShapeCase { int64_t K; int64_t N; std::vector<int64_t> Ms; };
            const std::vector<ShapeCase> cases = {
                {256, 64, {1, 2, 3, 4, 5, 6, 9, 12, 16, 20}},
                {2048, 300, {1, 4, 6, 12, 20}},
            };
            for (const auto& scase : cases) {
                const int64_t K = scase.K;
                const int64_t N = scase.N;
                const size_t w_row = ggml_row_size(GGML_TYPE_MLX_MXFP8, K);
                const size_t s_row = K / 32;
                std::vector<uint8_t> pk, sc;
                fill_mxfp8(909 + static_cast<uint32_t>(K), static_cast<size_t>(N), static_cast<size_t>(K), pk, sc);
                // Exercise edge guards: row 0 block 0 has 0x7F (NaN->0) & 0xFF (-NaN->0); row 1 block 0 has scale 255 (->0)
                pk[0] = 0x7Fu;
                pk[1] = 0xFFu;
                sc[s_row] = 255u;

                std::vector<float> ref_w(static_cast<size_t>(N * K));
                for (int64_t r = 0; r < N; ++r) {
                    phollama::dequant_mlx_mxfp8_row(
                        pk.data() + r * w_row, sc.data() + r * s_row,
                        ref_w.data() + r * K, K);
                }

                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* wctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_2d(wctx, GGML_TYPE_MLX_MXFP8, K, N);
                ggml_tensor* MS = ggml_new_tensor_2d(wctx, GGML_TYPE_I8, s_row, N);
                W->mlx_scales = MS;
                ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
                CHECK(wbuf != nullptr);
                ggml_backend_tensor_set(W, pk.data(), 0, pk.size());
                ggml_backend_tensor_set(MS, sc.data(), 0, sc.size());

                for (int64_t M : scase.Ms) {
                    std::vector<float> x_data(static_cast<size_t>(M * K));
                    for (size_t i = 0; i < x_data.size(); ++i) {
                        x_data[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.1f;
                    }
                    ggml_context* cctx = ggml_init(gp);
                    ggml_tensor* X = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* Y = ggml_mul_mat(cctx, W, X);
                    ggml_cgraph* gf = ggml_new_graph_custom(cctx, 256, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, backend);
                    CHECK(cbuf != nullptr);
                    ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                    ggml_backend_graph_compute(backend, gf);

                    std::vector<float> y_out(static_cast<size_t>(M * N));
                    ggml_backend_tensor_get(Y, y_out.data(), 0, ggml_nbytes(Y));
                    for (int64_t m = 0; m < M; ++m) {
                        for (int64_t n = 0; n < N; ++n) {
                            double acc = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(ref_w[static_cast<size_t>(n * K + k)]) *
                                       x_data[static_cast<size_t>(m * K + k)];
                            }
                            CHECK(std::fabs(y_out[static_cast<size_t>(m * N + n)] - static_cast<float>(acc)) < 2e-2f);
                        }
                    }
                    ggml_backend_buffer_free(cbuf);
                    ggml_free(cctx);
                }

                ggml_backend_buffer_free(wbuf);
                ggml_free(wctx);
            }
        }

        // 6. Expert-Coalesced MUL_MAT_ID MMA sweep (MLX_NVFP4 & MLX_MXFP8, n_tokens = 2, 4, 8, 12)
        for (ggml_type wtype : {GGML_TYPE_MLX_NVFP4, GGML_TYPE_MLX_MXFP8}) {
            const int64_t K = 256;
            const int64_t N_exp = 64;
            const int64_t n_exp = 4;
            const int64_t n_used = 2;
            const size_t w_row = ggml_row_size(wtype, K);
            const size_t s_row = (wtype == GGML_TYPE_MLX_NVFP4) ? (K / 16) : (K / 32);
            std::vector<uint8_t> pk3, sc3;
            if (wtype == GGML_TYPE_MLX_NVFP4) fill_nvfp4(555, static_cast<size_t>(n_exp * N_exp), static_cast<size_t>(K), pk3, sc3);
            else fill_mxfp8(666, static_cast<size_t>(n_exp * N_exp), static_cast<size_t>(K), pk3, sc3);

            std::vector<float> exp_gs = {0.5f, 1.25f, 0.75f, 1.5f};
            std::vector<float> ref3(static_cast<size_t>(n_exp * N_exp * K));
            for (int64_t e = 0; e < n_exp; ++e) {
                for (int64_t r = 0; r < N_exp; ++r) {
                    const size_t gr = static_cast<size_t>(e * N_exp + r);
                    if (wtype == GGML_TYPE_MLX_NVFP4) {
                        phollama::dequant_mlx_nvfp4_row(pk3.data() + gr * w_row, sc3.data() + gr * s_row, exp_gs[static_cast<size_t>(e)],
                                                        ref3.data() + gr * K, K);
                    } else {
                        phollama::dequant_mlx_mxfp8_row(pk3.data() + gr * w_row, sc3.data() + gr * s_row,
                                                        ref3.data() + gr * K, K);
                    }
                }
            }

            ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
            ggml_context* wctx = ggml_init(gp);
            ggml_tensor* W = ggml_new_tensor_3d(wctx, wtype, K, N_exp, n_exp);
            ggml_tensor* MS = ggml_new_tensor_3d(wctx, GGML_TYPE_I8, s_row, N_exp, n_exp);
            W->mlx_scales = MS;
            ggml_tensor* S = (wtype == GGML_TYPE_MLX_NVFP4) ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, n_exp) : nullptr;
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
            CHECK(wbuf != nullptr);
            ggml_backend_tensor_set(W, pk3.data(), 0, pk3.size());
            ggml_backend_tensor_set(MS, sc3.data(), 0, sc3.size());
            if (S) {
                ggml_backend_tensor_set(S, exp_gs.data(), 0, exp_gs.size() * sizeof(float));
            }

            for (int64_t n_tok : {2, 4, 8, 12}) {
                ggml_context* cctx = ggml_init(gp);
                ggml_tensor* B = ggml_new_tensor_3d(cctx, GGML_TYPE_F32, K, n_used, n_tok);
                ggml_tensor* IDS = ggml_new_tensor_2d(cctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor* OUT = S ? ggml_mul_mat_id_ext(cctx, W, B, IDS, S, nullptr) : ggml_mul_mat_id(cctx, W, B, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(cctx, 256, false);
                ggml_build_forward_expand(gf, OUT);
                ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, backend);
                CHECK(cbuf != nullptr);

                std::vector<float> b_data(static_cast<size_t>(n_tok * n_used * K));
                for (size_t i = 0; i < b_data.size(); ++i) {
                    b_data[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.1f;
                }
                std::vector<int32_t> id_data(static_cast<size_t>(n_tok * n_used));
                for (int64_t t = 0; t < n_tok; ++t) {
                    id_data[static_cast<size_t>(t * n_used + 0)] = static_cast<int32_t>((t * 3 + 1) % n_exp);
                    id_data[static_cast<size_t>(t * n_used + 1)] = static_cast<int32_t>((t * 3 + 2) % n_exp);
                }
                ggml_backend_tensor_set(B, b_data.data(), 0, b_data.size() * sizeof(float));
                ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> out_data(static_cast<size_t>(n_tok * n_used * N_exp));
                ggml_backend_tensor_get(OUT, out_data.data(), 0, ggml_nbytes(OUT));
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t u = 0; u < n_used; ++u) {
                        const int64_t e = id_data[static_cast<size_t>(t * n_used + u)];
                        for (int64_t r = 0; r < N_exp; ++r) {
                            double acc = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(ref3[static_cast<size_t>((e * N_exp + r) * K + k)]) *
                                       b_data[static_cast<size_t>((t * n_used + u) * K + k)];
                            }
                            CHECK(std::fabs(out_data[static_cast<size_t>((t * n_used + u) * N_exp + r)] -
                                            static_cast<float>(acc)) < 2e-2f);
                        }
                    }
                }
                ggml_backend_buffer_free(cbuf);
                ggml_free(cctx);
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }

        ggml_backend_free(backend);
    }
}
#endif

void test_graceful_server_shutdown(const std::string& tmp_dir) {
    std::cout << "[24/24] Testing graceful HttpServer shutdown with in-flight request...\n";

    struct BlockingMockEngine final : public phollama::InferenceEngine {
        explicit BlockingMockEngine(std::atomic<bool>& started_flag,
                                      std::atomic<bool>& shutdown_flag,
                                      std::mutex& mtx,
                                      std::condition_variable& cv)
            : started_(started_flag), shutdown_(shutdown_flag), mtx_(mtx), cv_(cv) {
            meta_.model_name = "blocking-mock";
            meta_.architecture = "qwen2";
            meta_.format = "gguf";
            meta_.vocab_size = 1000;
            meta_.max_context_tokens = 2048;
            meta_.is_photon = false;
        }

        const phollama::ModelMetadata& metadata() const override { return meta_; }
        std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1, 2, 3}; }
        std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
        std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
            return "prompt";
        }
        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
            return phollama::parse_assistant_output_text(raw_text);
        }
        std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
        std::string inspect_report() const override { return "BlockingMockEngine\n"; }

        void request_shutdown() override {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                shutdown_.store(true, std::memory_order_release);
            }
            cv_.notify_all();
        }

        phollama::GenerationResult generate(
            const std::vector<uint32_t>& prompt_tokens,
            const phollama::SamplingParams&,
            const std::function<bool(uint32_t, std::string_view)>&) const override {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                started_.store(true, std::memory_order_release);
            }
            cv_.notify_all();

            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this]() { return shutdown_.load(std::memory_order_acquire); });

            throw std::runtime_error("BlockingMockEngine shutting down");
            phollama::GenerationResult unused;
            unused.stats.prompt_tokens = prompt_tokens.size();
            return unused;
        }

        phollama::ModelMetadata meta_;
        std::atomic<bool>& started_;
        std::atomic<bool>& shutdown_;
        std::mutex& mtx_;
        std::condition_variable& cv_;
    };

    std::atomic<bool> started{false};
    std::atomic<bool> shutdown_called{false};
    std::mutex mtx;
    std::condition_variable cv;

    auto reg = std::make_unique<phollama::ModelRegistry>();
    auto eng = std::make_shared<BlockingMockEngine>(started, shutdown_called, mtx, cv);
    std::weak_ptr<BlockingMockEngine> weak_eng = eng;
    reg->register_external_engine(eng);
    eng.reset();

    std::string sock_path = tmp_dir + "/graceful.sock";
    phollama::ServerConfig cfg;
    cfg.unix_socket_path = sock_path;
    auto srv = std::make_unique<phollama::HttpServer>(*reg, cfg);
    std::string body = R"({"model":"blocking-mock","messages":[{"role":"user","content":"Hi"}],"max_tokens":16})";
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;

    auto run_socketpair_graceful = [&]() {
        int sv[2] = {-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        std::thread worker([&]() {
            try {
                srv->serve_stream(sv[1], sv[1], false);
            } catch (...) {
            }
            ::close(sv[1]);
        });
        CHECK(::write(sv[0], req.data(), req.size()) == static_cast<ssize_t>(req.size()));
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&]() { return started.load(std::memory_order_acquire); });
        }
        reg->request_shutdown_all();
        ::shutdown(sv[0], SHUT_RDWR);
        worker.join();
        ::close(sv[0]);
    };

    bool bound_ok = false;
    try {
        srv->bind_listener();
        bound_ok = true;
    } catch (const std::exception&) {
        bound_ok = false;
    }

    if (!bound_ok) {
        run_socketpair_graceful();
    } else {
        std::thread srv_thread([&]() { srv->run(); });
        int cfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        CHECK(cfd >= 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        CHECK(sock_path.size() < sizeof(addr.sun_path));
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

        int conn_rc = ::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
        if (conn_rc == 0) {
            CHECK(::write(cfd, req.data(), req.size()) == static_cast<ssize_t>(req.size()));
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return started.load(std::memory_order_acquire); });
            }
            srv->request_stop_async_safe();
            srv_thread.join();
            ::close(cfd);
        } else if (errno == EPERM || errno == EACCES) {
            ::close(cfd);
            srv->request_stop_async_safe();
            srv_thread.join();
            run_socketpair_graceful();
        } else {
            ::close(cfd);
            srv->request_stop_async_safe();
            srv_thread.join();
            CHECK(conn_rc == 0);
        }
    }

    srv.reset();
    reg.reset();

    CHECK(shutdown_called.load(std::memory_order_acquire) == true);
    CHECK(weak_eng.expired());
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
void create_toy_qwen3moe_gguf_model(const std::string& out_path, uint32_t seed) {
    const uint32_t n_vocab = 261;
    const uint32_t n_layer = 2;
    const uint32_t n_embd = 64;
    const uint32_t n_head = 4;
    const uint32_t n_head_kv = 2;
    const uint32_t head_dim = n_embd / n_head;
    const uint32_t n_ff = 64;
    const uint32_t n_ff_exp = 32;
    const uint32_t n_expert = 4;
    const uint32_t n_expert_used = 2;
    const uint32_t n_ctx = 512;

    gguf_context* gf = gguf_init_empty();
    CHECK(gf != nullptr);

    gguf_set_val_str(gf, "general.architecture", "qwen3moe");
    gguf_set_val_str(gf, "general.name", "toy-qwen3moe-gguf");
    gguf_set_val_u32(gf, "general.file_type", 0);
    gguf_set_val_u32(gf, "qwen3moe.vocab_size", n_vocab);
    gguf_set_val_u32(gf, "qwen3moe.context_length", n_ctx);
    gguf_set_val_u32(gf, "qwen3moe.embedding_length", n_embd);
    gguf_set_val_u32(gf, "qwen3moe.block_count", n_layer);
    gguf_set_val_u32(gf, "qwen3moe.feed_forward_length", n_ff);
    gguf_set_val_u32(gf, "qwen3moe.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gf, "qwen3moe.attention.head_count", n_head);
    gguf_set_val_u32(gf, "qwen3moe.attention.head_count_kv", n_head_kv);
    gguf_set_val_f32(gf, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(gf, "qwen3moe.attention.key_length", head_dim);
    gguf_set_val_u32(gf, "qwen3moe.attention.value_length", head_dim);
    gguf_set_val_u32(gf, "qwen3moe.rope.dimension_count", head_dim);
    gguf_set_val_f32(gf, "qwen3moe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gf, "qwen3moe.expert_count", n_expert);
    gguf_set_val_u32(gf, "qwen3moe.expert_used_count", n_expert_used);

    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char*> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> tok_types(n_vocab, 6);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>"; tok_types[1] = 3;
    tok_strs[2] = "</s>"; tok_types[2] = 3;
    tok_strs[3] = "<|im_end|>"; tok_types[3] = 3;
    tok_strs[4] = "\xE2\x96\x81"; tok_types[4] = 1;
    for (uint32_t b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        tok_strs[5 + b] = buf;
        tok_types[5 + b] = 6;
    }
    for (uint32_t i = 0; i < n_vocab; ++i) tok_ptrs[i] = tok_strs[i].c_str();

    gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
    gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_bool(gf, "tokenizer.ggml.add_space_prefix", false);

    const size_t n_tensors = 3 + n_layer * 13;
    const size_t meta_mem = ggml_tensor_overhead() * (n_tensors + 8) + 8192;
    ggml_init_params gparams{meta_mem, nullptr, true};
    ggml_context* gctx = ggml_init(gparams);
    CHECK(gctx != nullptr);

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    std::vector<std::vector<float>> storage;
    storage.reserve(n_tensors);

    auto add_1d_ones = [&](const std::string& name, int64_t n0) {
        ggml_tensor* t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0), 1.0f);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };
    auto add_2d_rand = [&](const std::string& name, int64_t n0, int64_t n1) {
        ggml_tensor* t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1));
        for (float& v : storage.back()) v = dist(rng);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };
    auto add_3d_rand = [&](const std::string& name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor* t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1 * n2));
        for (float& v : storage.back()) v = dist(rng);
        gguf_add_tensor(gf, t);
        gguf_set_tensor_data(gf, name.c_str(), storage.back().data());
    };

    add_2d_rand("token_embd.weight", n_embd, n_vocab);
    add_1d_ones("output_norm.weight", n_embd);
    add_2d_rand("output.weight", n_embd, n_vocab);
    // Keep control/EOG rows (0..3) at 0 so random seed/stdlib differences never emit early EOS.
    std::fill(storage.back().begin(), storage.back().begin() + static_cast<size_t>(4 * n_embd), 0.0f);

    int64_t kv_dim = static_cast<int64_t>(n_head_kv * head_dim);
    for (uint32_t i = 0; i < n_layer; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        add_1d_ones(p + "attn_norm.weight", n_embd);
        add_2d_rand(p + "attn_q.weight", n_embd, n_embd);
        add_2d_rand(p + "attn_k.weight", n_embd, kv_dim);
        add_2d_rand(p + "attn_v.weight", n_embd, kv_dim);
        add_2d_rand(p + "attn_output.weight", n_embd, n_embd);
        add_1d_ones(p + "attn_q_norm.weight", head_dim);
        add_1d_ones(p + "attn_k_norm.weight", head_dim);
        add_1d_ones(p + "ffn_norm.weight", n_embd);
        add_2d_rand(p + "ffn_gate_inp.weight", n_embd, n_expert);
        add_3d_rand(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_expert);
        add_3d_rand(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_expert);
        add_3d_rand(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_expert);
    }

    CHECK(gguf_write_to_file(gf, out_path.c_str(), false));
    ggml_free(gctx);
    gguf_free(gf);
}

void test_kv_disk_cache_persistence(const std::string& tmp_dir) {
    std::cout << "[25/26] Testing KvDiskCache persistence, checksum verification, LRU eviction, and cross-restart KV hit...\n";
    std::string unit_dir = tmp_dir + "/kv_unit";
    const uint64_t fp = 0x123456789ABCDEF0ULL;
    std::vector<uint32_t> toks1(80, 10);
    for (size_t i = 0; i < toks1.size(); ++i) toks1[i] = static_cast<uint32_t>(10 + i);
    std::vector<uint8_t> payload1(1024, 0xA5);

    {
        phollama::KvDiskCache cache(unit_dir, fp, 64 * 1024);
        CHECK(cache.save_entry(toks1, payload1, false));
        CHECK(cache.has_exact_entry(toks1));
        CHECK(cache.entry_count() == 1);

        // Partial prefix match (allow_partial_trim = true) matches shared prefix even when prompt diverges later
        std::vector<uint32_t> query_diverge(toks1.begin(), toks1.begin() + 70);
        query_diverge.push_back(9999);
        query_diverge.push_back(8888);
        phollama::DiskKvEntryMeta meta;
        size_t lcp = 0;
        CHECK(cache.find_best_match(query_diverge, /*allow_partial_trim=*/true, 64, meta, lcp));
        CHECK(lcp == 70);

        // Strict hybrid prefix match (allow_partial_trim = false) rejects diverged entry, accepts true prefix
        CHECK(!cache.find_best_match(query_diverge, /*allow_partial_trim=*/false, 64, meta, lcp));
        std::vector<uint32_t> query_ext = toks1;
        query_ext.push_back(7777);
        CHECK(cache.find_best_match(query_ext, /*allow_partial_trim=*/false, 64, meta, lcp));
        CHECK(lcp == toks1.size());

        std::vector<uint32_t> out_t;
        std::vector<uint8_t> out_p;
        CHECK(cache.load_payload(meta.filename, out_t, out_p));
        CHECK(out_t == toks1);
        CHECK(out_p == payload1);

        // Corruption detection: flip 1 byte inside payload and verify load_payload rejects it
        std::string corrupt_path = unit_dir + "/" + meta.filename;
        std::fstream fs(corrupt_path, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(fs.good());
        fs.seekg(-10, std::ios::end);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x55;
        fs.seekp(-10, std::ios::end);
        fs.write(&b, 1);
        fs.close();
        CHECK(!cache.load_payload(meta.filename, out_t, out_p));
    }

    // LRU eviction under tight max_bytes
    {
        std::string lru_dir = tmp_dir + "/kv_lru";
        phollama::KvDiskCache lru_cache(lru_dir, fp, 1800);
        std::vector<uint32_t> tA(64, 1);
        std::vector<uint32_t> tB(64, 2);
        std::vector<uint8_t> big_p(1000, 0x11);
        CHECK(lru_cache.save_entry(tA, big_p, false));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(lru_cache.save_entry(tB, big_p, false));
        CHECK(lru_cache.entry_count() == 1);
        CHECK(!lru_cache.has_exact_entry(tA));
        CHECK(lru_cache.has_exact_entry(tB));
    }

    // E2E LlamaEngine restart test with real GGUF state serialization
    std::string gguf_path = tmp_dir + "/toy-kv-disk.gguf";
    create_toy_gguf_custom_model(gguf_path, 909, 64, 4, 2, 0, 0);
    std::string persist_dir = tmp_dir + "/kv_persist";
    std::string shared_text =
        "System prompt block for persistent KV verification across process restarts: "
        "always verify deterministic greedy decoding matches cold prefill output exactly. ";
    std::string q1 = "Question one: summarize.";
    std::string q2 = "Question two: verify answer.";

    phollama::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 8;

    // Reference baseline without persistence
    phollama::EngineLoadOptions nop_opts;
    nop_opts.context_size = 512;
    nop_opts.n_parallel = 1;
    nop_opts.persist_kv_cache = false;
    std::vector<uint32_t> expected_toks_q2;
    {
        phollama::LlamaEngine ref_eng(gguf_path, nop_opts);
        auto prompt2 = ref_eng.tokenize(shared_text + q2, true);
        auto res_ref = ref_eng.generate(prompt2, sp);
        CHECK(!res_ref.stats.disk_kv_cache_hit);
        expected_toks_q2 = res_ref.token_ids;
    }

    // Cold run with persistent disk KV cache
    {
        phollama::EngineLoadOptions p_opts;
        p_opts.context_size = 512;
        p_opts.n_parallel = 1;
        p_opts.persist_kv_cache = true;
        p_opts.kv_cache_dir = persist_dir;
        p_opts.kv_cache_max_mib = 64;
        phollama::LlamaEngine eng1(gguf_path, p_opts);
        auto prompt1 = eng1.tokenize(shared_text + q1, true);
        CHECK(prompt1.size() >= 100);
        auto r1 = eng1.generate(prompt1, sp);
        CHECK(!r1.stats.disk_kv_cache_hit);
        CHECK(r1.token_ids.size() == 8);
    }

    // Fresh engine pointing to same kv_cache_dir should hit disk KV for shared_text + q2!
    {
        phollama::EngineLoadOptions p_opts;
        p_opts.context_size = 512;
        p_opts.n_parallel = 1;
        p_opts.persist_kv_cache = true;
        p_opts.kv_cache_dir = persist_dir;
        p_opts.kv_cache_max_mib = 64;
        phollama::LlamaEngine eng2(gguf_path, p_opts);
        auto prompt2 = eng2.tokenize(shared_text + q2, true);
        auto r2 = eng2.generate(prompt2, sp);
        CHECK(r2.stats.disk_kv_cache_hit);
        CHECK(!r2.stats.radix_cache_hit);
        CHECK(r2.stats.cached_prompt_tokens >= 64);
        CHECK(r2.token_ids == expected_toks_q2);
        const auto dsnap = eng2.telemetry_snapshot();
        CHECK(dsnap.total_disk_kv_hits == 1);
        CHECK(dsnap.total_radix_hits == 0);
    }
}

void test_layer_major_prefill_equivalence(const std::string& tmp_dir) {
    std::cout << "[26/26] Testing weight-stationary layer-major prefill (PHOLLAMA_LAYER_MAJOR_PREFILL=0 vs 1) on qwen3moe...\n";
    std::string qwen3moe_path = tmp_dir + "/toy-qwen3moe.gguf";
    create_toy_qwen3moe_gguf_model(qwen3moe_path, 1234);

    phollama::EngineLoadOptions opts;
    opts.context_size = 256;
    opts.n_parallel = 1;
    opts.n_batch = 16; // Forces U >= 5 ubatches for ~80-token prompt
    opts.cpu_moe = true;
    opts.moe_cache_mib = 0;
    opts.persist_kv_cache = false;

    phollama::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 12;

    std::string long_prompt_str =
        "Weight-stationary single-pass prefill processes all micro-batches per layer "
        "so cold MoE weights are streamed from storage exactly once per prompt.";

    ::setenv("PHOLLAMA_LAYER_MAJOR_PREFILL", "0", 1);
    phollama::GenerationResult res_baseline;
    {
        phollama::LlamaEngine eng0(qwen3moe_path, opts);
        auto prompt = eng0.tokenize(long_prompt_str, true);
        CHECK(prompt.size() >= 48);
        res_baseline = eng0.generate(prompt, sp);
        CHECK(res_baseline.token_ids.size() == 12);
    }

    ::setenv("PHOLLAMA_LAYER_MAJOR_PREFILL", "1", 1);
    phollama::GenerationResult res_layer_major;
    {
        phollama::LlamaEngine eng1(qwen3moe_path, opts);
        auto prompt = eng1.tokenize(long_prompt_str, true);
        res_layer_major = eng1.generate(prompt, sp);
        CHECK(res_layer_major.token_ids.size() == 12);
    }
    ::unsetenv("PHOLLAMA_LAYER_MAJOR_PREFILL");

    CHECK(res_layer_major.token_ids == res_baseline.token_ids);
    CHECK(res_layer_major.text == res_baseline.text);
}

void test_mtp_helpers_and_engine_flag(const std::string& tmp_dir) {
    std::cout << "[28/28] Testing MTP BF16 concat/Q4_0 helpers, PHMT disk KV footer & enable_mtp flag...\n";

    // 1. concat_cols_bf16: 2 rows, A=[r, 2], B=[r, 3] -> Out=[r, 5]
    {
        auto f32_to_bf16_u16 = [](float f) -> uint16_t {
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        };
        std::vector<uint16_t> a = {f32_to_bf16_u16(1.0f), f32_to_bf16_u16(2.0f),
                                   f32_to_bf16_u16(3.0f), f32_to_bf16_u16(4.0f)};
        std::vector<uint16_t> b = {f32_to_bf16_u16(-1.0f), f32_to_bf16_u16(-2.0f), f32_to_bf16_u16(-3.0f),
                                   f32_to_bf16_u16(-4.0f), f32_to_bf16_u16(-5.0f), f32_to_bf16_u16(-6.0f)};
        std::vector<uint16_t> out(2 * 5, 0);
        phollama::concat_cols_bf16(
            reinterpret_cast<const uint8_t*>(a.data()), 2,
            reinterpret_cast<const uint8_t*>(b.data()), 3,
            reinterpret_cast<uint8_t*>(out.data()), 2);
        CHECK(out[0] == a[0] && out[1] == a[1] && out[2] == b[0] && out[3] == b[1] && out[4] == b[2]);
        CHECK(out[5] == a[2] && out[6] == a[3] && out[7] == b[3] && out[8] == b[4] && out[9] == b[5]);
    }

    // 2. quantize_bf16_rows_to_q4_0 accuracy: cosine similarity > 0.995
    {
        constexpr size_t n_rows = 4;
        constexpr size_t n_cols = 64;
        std::vector<float> orig(n_rows * n_cols);
        std::vector<uint16_t> bf16(n_rows * n_cols);
        for (size_t i = 0; i < orig.size(); ++i) {
            float v = std::sin(static_cast<float>(i) * 0.173f) * 1.5f;
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            uint16_t b = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            bf16[i] = b;
            uint32_t u2 = static_cast<uint32_t>(b) << 16;
            std::memcpy(&orig[i], &u2, 4);
        }
        std::vector<uint8_t> q4(n_rows * (n_cols / 32) * 18, 0);
        phollama::quantize_bf16_rows_to_q4_0(reinterpret_cast<const uint8_t*>(bf16.data()), q4.data(), n_rows, n_cols);

        const auto* traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
        CHECK(traits && traits->to_float != nullptr);
        std::vector<float> deq(n_rows * n_cols, 0.0f);
        traits->to_float(q4.data(), deq.data(), n_rows * n_cols);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < orig.size(); ++i) {
            dot += static_cast<double>(orig[i]) * static_cast<double>(deq[i]);
            na += static_cast<double>(orig[i]) * static_cast<double>(orig[i]);
            nb += static_cast<double>(deq[i]) * static_cast<double>(deq[i]);
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
        CHECK(cos_sim > 0.995);
    }

    // 3. encode_disk_kv_with_mtp / decode_disk_kv_with_mtp round-trip & passthrough
    {
        std::vector<uint8_t> ctx_b = {10, 20, 30, 40, 50};
        std::vector<float> pend_h = {1.25f, -2.5f, 3.75f, 4.0f};
        std::vector<uint8_t> mtp_b = {99, 88, 77};
        auto enc = phollama::encode_disk_kv_with_mtp(ctx_b, pend_h, mtp_b);

        std::vector<uint8_t> dec_ctx, dec_mtp;
        std::vector<float> dec_h;
        bool has_mtp = false;
        CHECK(phollama::decode_disk_kv_with_mtp(enc, dec_ctx, dec_h, dec_mtp, has_mtp));
        CHECK(has_mtp);
        CHECK(dec_ctx == ctx_b);
        CHECK(dec_h == pend_h);
        CHECK(dec_mtp == mtp_b);

        // Plain non-PHMT payload passthrough
        bool has_mtp2 = true;
        CHECK(phollama::decode_disk_kv_with_mtp(ctx_b, dec_ctx, dec_h, dec_mtp, has_mtp2));
        CHECK(!has_mtp2);
        CHECK(dec_ctx == ctx_b);
    }

    // 4. LlamaEngine enable_mtp true vs false equivalence on toy GGUF
    {
        std::string gguf_path = tmp_dir + "/mtp_flag_toy.gguf";
        create_toy_gguf_llama_model(gguf_path, 909);

        auto run_with_mtp = [&](bool en_mtp) {
            phollama::EngineLoadOptions lopts;
            lopts.context_size = 256;
            lopts.n_parallel = 1;
            lopts.persist_kv_cache = false;
            lopts.enable_mtp = en_mtp;
            phollama::LlamaEngine eng(gguf_path, lopts);
            phollama::SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = 12;
            return eng.generate(eng.tokenize("Hello world", true), sp);
        };
        auto r0 = run_with_mtp(false);
        auto r1 = run_with_mtp(true);
        CHECK(r0.token_ids == r1.token_ids);
        CHECK(r0.text == r1.text);

        // Also exercise stochastic Leviathan MTP drafting (temperature = 0.7)
        phollama::EngineLoadOptions lopts_s;
        lopts_s.context_size = 256;
        lopts_s.n_parallel = 1;
        lopts_s.persist_kv_cache = false;
        lopts_s.enable_mtp = true;
        phollama::LlamaEngine eng_s(gguf_path, lopts_s);
        phollama::SamplingParams sp_s;
        sp_s.temperature = 0.7f;
        sp_s.top_k = 16;
        sp_s.top_p = 0.95f;
        sp_s.max_tokens = 16;
        sp_s.seed = 4242;
        auto rs = eng_s.generate(eng_s.tokenize("Hello world", true), sp_s);
        CHECK(rs.token_ids.size() == 16);
    }
}
#endif

void test_version_telemetry_and_tui(const std::string& cli_bin, const std::string& tmp_dir) {
    std::cout << "[27/27] Testing version CLI, /v1/telemetry, control endpoints, KvDiskCache::list_entries, and TUI rendering...\n";

    // 1. CLI --version output check
    if (!cli_bin.empty()) {
        std::string cmd = "\"" + cli_bin + "\" --version";
        FILE* fp = ::popen(cmd.c_str(), "r");
        CHECK(fp != nullptr);
        char buf[256]{};
        std::string out;
        while (std::fgets(buf, sizeof(buf), fp) != nullptr) {
            out += buf;
        }
        int rc = ::pclose(fp);
        CHECK(rc == 0);
        std::string expected = std::string("Phollama v") + std::string(phollama::version_string());
        CHECK(out.find(expected) != std::string::npos);
    }

    // 2. KvDiskCache::list_entries ordering
    {
        std::string kv_dir = tmp_dir + "/kv_list_test";
        phollama::KvDiskCache cache(kv_dir, 0x123456789ABCDEF0ULL, 1024ULL * 1024ULL);
        CHECK(cache.save_entry({1, 2, 3}, {10, 20}, false));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(cache.save_entry({1, 2, 3, 4, 5}, {30, 40, 50}, true));
        auto entries = cache.list_entries(10);
        CHECK(entries.size() == 2);
        CHECK(entries[0].tokens.size() == 5);
        CHECK(entries[0].is_hybrid_recurrent == true);
        CHECK(entries[1].tokens.size() == 3);
    }

    // 3. /health, /v1/telemetry JSON round-trip, request history & auth on /v1/cache/clear and /v1/cancel
    {
        std::string phuf_path = tmp_dir + "/tui_test.phuf";
        phollama::create_toy_phuf_model(phuf_path, phollama::DType::F32, 77);
        phollama::ModelRegistry reg;
        reg.register_model(phuf_path, "tui-toy", true);

        phollama::ServerConfig cfg;
        cfg.api_key = "secret-tui-key";
        phollama::HttpServer srv(reg, cfg);

        // /health is unauthenticated and includes version + uptime_sec
        std::string health_raw = http_request_socketpair(srv,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        CHECK(health_raw.find("200 OK") != std::string::npos);
        size_t hbody_pos = health_raw.find("\r\n\r\n");
        CHECK(hbody_pos != std::string::npos);
        phollama::JsonValue health_json = phollama::JsonValue::parse(health_raw.substr(hbody_pos + 4));
        CHECK(health_json.at_or_null("version").as_string() == phollama::version_string());
        CHECK(health_json.at_or_null("uptime_sec").as_double(-1.0) >= 0.0);

        // Unauthorized /v1/telemetry, /v1/cache/clear, /v1/cancel return 401
        std::string unauth_tel = http_request_socketpair(srv,
            "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        CHECK(unauth_tel.find("401 Unauthorized") != std::string::npos);
        std::string unauth_clr = http_request_socketpair(srv,
            "POST /v1/cache/clear HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        CHECK(unauth_clr.find("401 Unauthorized") != std::string::npos);
        std::string unauth_can = http_request_socketpair(srv,
            "POST /v1/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        CHECK(unauth_can.find("401 Unauthorized") != std::string::npos);

        // Authorized POST /v1/cache/clear and POST /v1/cancel
        std::string auth_hdr = "Authorization: Bearer secret-tui-key\r\n";
        std::string ok_clr = http_request_socketpair(srv,
            "POST /v1/cache/clear HTTP/1.1\r\nHost: localhost\r\n" + auth_hdr + "Content-Length: 0\r\nConnection: close\r\n\r\n");
        CHECK(ok_clr.find("200 OK") != std::string::npos);
        std::string ok_can = http_request_socketpair(srv,
            "POST /v1/cancel HTTP/1.1\r\nHost: localhost\r\n" + auth_hdr + "Content-Length: 0\r\nConnection: close\r\n\r\n");
        CHECK(ok_can.find("200 OK") != std::string::npos);

        // Run a /v1/chat/completions and /v1/messages request and verify both appear in /v1/telemetry
        std::string chat_body = R"({"model":"tui-toy","messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0})";
        std::string chat_resp = http_request_socketpair(srv,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" + auth_hdr +
            "Content-Type: application/json\r\nContent-Length: " + std::to_string(chat_body.size()) +
            "\r\nConnection: close\r\n\r\n" + chat_body);
        CHECK(chat_resp.find("200 OK") != std::string::npos);

        std::string msg_body = R"({"model":"tui-toy","messages":[{"role":"user","content":"Hello"}],"max_tokens":4,"temperature":0})";
        std::string msg_resp = http_request_socketpair(srv,
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n" + auth_hdr +
            "Content-Type: application/json\r\nContent-Length: " + std::to_string(msg_body.size()) +
            "\r\nConnection: close\r\n\r\n" + msg_body);
        CHECK(msg_resp.find("200 OK") != std::string::npos);

        std::string tel_raw = http_request_socketpair(srv,
            "GET /v1/telemetry HTTP/1.1\r\nHost: localhost\r\n" + auth_hdr + "Connection: close\r\n\r\n");
        CHECK(tel_raw.find("200 OK") != std::string::npos);
        size_t tbody_pos = tel_raw.find("\r\n\r\n");
        CHECK(tbody_pos != std::string::npos);
        phollama::JsonValue tel_json = phollama::JsonValue::parse(tel_raw.substr(tbody_pos + 4));
        phollama::ServerTelemetrySnapshot snap = phollama::telemetry_from_json(tel_json);

        CHECK(snap.version == phollama::version_string());
        CHECK(snap.default_model == "tui-toy");
        CHECK(snap.models_registered == 1);
        CHECK(snap.models_loaded == 1);
        CHECK(snap.models.size() == 1);
        CHECK(snap.recent_requests.size() == 2);
        CHECK(snap.recent_requests[0].path == "/v1/messages");
        CHECK(snap.recent_requests[1].path == "/v1/chat/completions");
        CHECK(snap.system.sys_mem_total_bytes > 0 || snap.system.rss_bytes > 0);

        // JSON round-trip equivalence
        phollama::JsonValue rt_json = phollama::telemetry_to_json(snap);
        phollama::ServerTelemetrySnapshot snap2 = phollama::telemetry_from_json(rt_json);
        CHECK(snap2.version == snap.version);
        CHECK(snap2.recent_requests.size() == snap.recent_requests.size());
        CHECK(snap2.models.size() == snap.models.size());
    }

    // 4. ScreenBuffer UTF-8/CJK width & diff ANSI tests
    {
        CHECK(phollama::utf8_display_width("abc") == 3);
        CHECK(phollama::utf8_display_width("日本語") == 6);
        CHECK(phollama::utf8_display_width("┌─┐") == 3);

        phollama::ScreenBuffer b1(40, 10);
        phollama::ScreenBuffer b2(40, 10);
        b1.put_text(1, 1, 20, "日本語テストABC");
        b2.put_text(1, 1, 20, "日本語テストABC");
        CHECK(b1.diff_ansi(b2).empty());
        CHECK(b1.to_plain_text().find("日本語テストABC") != std::string::npos);

        b2.put_text(1, 2, 10, "CHANGED");
        std::string diff = b2.diff_ansi(b1);
        CHECK(!diff.empty());
        CHECK(diff.find("CHANGED") != std::string::npos);
    }

    // 5. Headless render_server_tui_frame across all 3 tabs and sizes (140x40, 80x24, 60x18)
    {
        phollama::ServerTelemetrySnapshot snap;
        snap.version = std::string(phollama::version_string());
        snap.endpoint = "http://127.0.0.1:11435";
        snap.default_model = "qwen4:35b-a3b";
        snap.uptime_sec = 3725.0;
        snap.models_registered = 1;
        snap.models_loaded = 1;
        snap.system.sys_mem_total_bytes = 32ULL * 1024 * 1024 * 1024;
        snap.system.sys_mem_used_bytes = 22ULL * 1024 * 1024 * 1024;
        snap.system.phys_footprint_bytes = 12ULL * 1024 * 1024 * 1024;
        snap.system.rss_bytes = 11ULL * 1024 * 1024 * 1024;
        snap.system.vm_swapouts_delta = 0;
        snap.system.disk_read_mb_per_sec = 1240.5;
        snap.engine.model_name = "qwen4:35b-a3b";
        snap.engine.architecture = "qwen4exp";
        snap.engine.backend = "Metal + llama.cpp";
        snap.engine.quantization = "NVFP4";
        snap.engine.n_slots = 1;
        snap.engine.active_slots = 1;
        snap.engine.n_ctx_per_slot = 32768;
        snap.engine.cache_type_k = "q8_0";
        snap.engine.cache_type_v = "q8_0";
        snap.engine.kv_bytes = 476ULL * 1024 * 1024;
        snap.engine.radix_entries = 2;
        snap.engine.radix_capacity = 16;
        snap.engine.disk_kv_enabled = true;
        snap.engine.disk_kv_dir = "/tmp/kv";
        snap.engine.disk_kv_entries = 1;
        snap.engine.disk_kv_bytes = 512ULL * 1024 * 1024;
        snap.engine.disk_kv_max_bytes = 4096ULL * 1024 * 1024;
        snap.engine.moe_offload_active = true;
        snap.engine.moe_cache_bytes = 4096ULL * 1024 * 1024;
        snap.engine.mtp_enabled = true;
        snap.engine.total_drafted_tokens = 100;
        snap.engine.total_accepted_draft_tokens = 88;
        snap.engine.last_prefill_tps = 74.3;
        snap.engine.last_prefill_ms = 312.5;
        snap.engine.last_decode_tps = 3.30;
        {
            const auto tjson = phollama::telemetry_to_json(snap);
            const auto parsed_snap = phollama::telemetry_from_json(tjson);
            CHECK(std::abs(parsed_snap.engine.last_prefill_ms - 312.5) < 1e-3);
        }
        snap.engine.slots.push_back({0, phollama::SlotPhase::Prefill, 4531, 4506, 4518, 4518, 32768, 0, 128, 0, true, true, 12000.0, 0.0, 74.3, 0, 0});
        snap.engine.disk_kv_list.push_back({"abcd_4506.kvcache", 4506, 512ULL * 1024 * 1024, true});
        snap.models.push_back({"qwen4:35b-a3b", "qwen4exp", "ollama", "NVFP4", 32768, 17ULL * 1024 * 1024 * 1024, true, "/Volumes/AI/models/qwen4"});
        snap.recent_requests.push_back({1, 1700000000000LL, "POST", "/v1/messages", "qwen4:35b-a3b", 200, 4531, 4506, 128, 42, true, true, 18380.0, 41540.0, 60260.0, 3.08, 78, 71, "tool_use", ""});
        snap.decode_tps_history = {2.8, 3.1, 3.3, 3.08};
        snap.recent_logs = {"10:02:14 [phollama] req: prompt=4531 tok (cached=4506 (disk))"};

        for (auto tab : {phollama::TuiTab::Overview, phollama::TuiTab::Requests, phollama::TuiTab::ModelsCache}) {
            for (auto sz : std::vector<std::pair<int, int>>{{140, 40}, {80, 24}, {60, 18}}) {
                phollama::ScreenBuffer sbuf(sz.first, sz.second);
                phollama::TuiState tst;
                tst.active_tab = tab;
                tst.toast_message = "OK";
                phollama::render_server_tui_frame(sbuf, snap, tst);
                std::string plain = sbuf.to_plain_text();
                CHECK(plain.find("Phollama v") != std::string::npos);
                CHECK(plain.find("[1]Overview") != std::string::npos);
                if (tab == phollama::TuiTab::Overview) {
                    CHECK(plain.find("PREFILL") != std::string::npos);
                    CHECK(plain.find("Swap +0") != std::string::npos);
                } else if (tab == phollama::TuiTab::Requests) {
                    CHECK(plain.find("/v1/messages") != std::string::npos);
                } else {
                    CHECK(plain.find("abcd_4506.kvcache") != std::string::npos);
                }
            }
        }

        // 6. Left/Right, h/l, Shift+Tab, SS3 arrows, and footer mouse tab clicks
        phollama::TuiState nav;
        CHECK(nav.active_tab == phollama::TuiTab::Overview);
        std::string seq = "\x1b[C"; // Right arrow -> Requests
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::Requests);
        seq = "\x1bOC"; // SS3 Right -> ModelsCache
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::ModelsCache);
        seq = "l"; // l -> wraps to Overview
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::Overview);
        seq = "\x1b[D"; // Left arrow -> wraps to ModelsCache
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::ModelsCache);
        seq = "\x1bOD"; // SS3 Left -> Requests
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::Requests);
        seq = "h"; // h -> Overview
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::Overview);
        seq = "\x1b[Z"; // Shift+Tab -> wraps to ModelsCache
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::ModelsCache);

        // SGR mouse click on footer row (row 24): [2]Requests (mx=15), [3]Models&Cache (mx=30), [1]Overview (mx=5)
        seq = "\x1b[<0;15;24M";
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::Requests);
        seq = "\x1b[<0;30;24M";
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::ModelsCache);
        seq = "\x1b[<0;5;24M";
        CHECK(phollama::tui_apply_key_sequence_for_test(seq, nav, snap, 24));
        CHECK(nav.active_tab == phollama::TuiTab::Overview);
    }
}

void test_self_updater(const std::string& tmp_dir) {
    std::cout << "[29/29] Testing SemVer parser, SHA-256 verifier, and offline file:// Phollama update...\n";

    // 1. SemVer parsing & comparison
    {
        phollama::SemVer a{}, b{}, c{}, pre{};
        CHECK(phollama::parse_semver("v0.3.1", a));
        CHECK(a.major == 0 && a.minor == 3 && a.patch == 1 && a.prerelease.empty());
        CHECK(phollama::parse_semver("0.3.10", b));
        CHECK(phollama::compare_semver(a, b) < 0);
        CHECK(phollama::compare_semver(b, a) > 0);
        CHECK(phollama::parse_semver("1.0.0", c));
        CHECK(phollama::parse_semver("v1.0.0-rc1", pre));
        CHECK(phollama::compare_semver(c, pre) > 0);
        CHECK(phollama::compare_semver(c, c) == 0);
        phollama::SemVer bad{};
        CHECK(!phollama::parse_semver("invalid", bad));
    }

    // 2. SHA-256 NIST vector ("abc") & SHA256SUMS.txt parsing
    {
        std::string abc_path = tmp_dir + "/sha256_abc.bin";
        {
            std::ofstream ofs(abc_path, std::ios::binary);
            ofs << "abc";
        }
        CHECK(phollama::sha256_file_hex(abc_path) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

        std::string sums =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  Phollama-v9.9.9-darwin-arm64.tar.gz\n"
            "0000000000000000000000000000000000000000000000000000000000000000 *other.tar.gz\n";
        CHECK(phollama::parse_sha256sums_for_file(sums, "Phollama-v9.9.9-darwin-arm64.tar.gz") ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        CHECK(phollama::parse_sha256sums_for_file(sums, "missing.tar.gz").empty());
    }

#if defined(PHOLLAMA_HAS_CURL)
    // 3. Full offline file:// E2E self-update test (check, tampered checksum rejection, valid atomic replace)
    {
        std::string upd_dir = tmp_dir + "/updater_e2e";
        std::string dl_dir = upd_dir + "/dl";
        std::string stage_dir = upd_dir + "/stage";
        std::filesystem::create_directories(dl_dir);
        std::filesystem::create_directories(stage_dir);

        const std::string new_payload = "#!/bin/sh\necho Phollama v9.9.9\n";
        {
            std::ofstream ofs(stage_dir + "/Phollama", std::ios::binary);
            ofs << new_payload;
        }
#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
        const std::string pkg_name = "Phollama-v9.9.9-linux-x86_64-cuda.tar.gz";
        const std::string sums_name = pkg_name + ".sha256";
        std::filesystem::create_directories(stage_dir + "/lib");
        const std::string fake_so_payload = "FAKE_CUDA_SO_V999";
        {
            std::ofstream ofs(stage_dir + "/lib/libcudart.so.12", std::ios::binary);
            ofs << fake_so_payload;
        }
        std::string tar_cmd = "tar -C \"" + stage_dir + "\" -czf \"" + dl_dir + "/" + pkg_name + "\" Phollama lib/libcudart.so.12";
#else
        const std::string pkg_name = "Phollama-v9.9.9-darwin-arm64.tar.gz";
        const std::string sums_name = "SHA256SUMS.txt";
        std::string tar_cmd = "tar -C \"" + stage_dir + "\" -czf \"" + dl_dir + "/" + pkg_name + "\" Phollama";
#endif
        const std::string pkg_path = dl_dir + "/" + pkg_name;
        CHECK(std::system(tar_cmd.c_str()) == 0);

        std::string pkg_sha = phollama::sha256_file_hex(pkg_path);
        std::string api_json_path = upd_dir + "/latest.json";
        {
            std::ofstream ofs(api_json_path, std::ios::binary);
            ofs << R"({"tag_name":"v9.9.9"})";
        }

        std::string target_bin = upd_dir + "/Phollama";
        {
            std::ofstream ofs(target_bin, std::ios::binary);
            ofs << "OLD_BINARY";
        }
        ::chmod(target_bin.c_str(), 0755);

        phollama::UpdateOptions opts;
        opts.api_base_url = "file://" + api_json_path;
        opts.download_base_url = "file://" + dl_dir;
        opts.target_path = target_bin;

        // 3a. Check only -> reports v9.9.9 available without altering target
        opts.check_only = true;
        auto chk = phollama::run_self_update(opts);
        CHECK(chk.latest_version == "v9.9.9");
        CHECK(chk.update_available);
        CHECK(!chk.updated);
        {
            std::ifstream ifs(target_bin, std::ios::binary);
            std::string cur((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            CHECK(cur == "OLD_BINARY");
        }

        // 3b. Tampered checksum file -> must reject and leave target untouched
        {
            std::ofstream ofs(dl_dir + "/" + sums_name, std::ios::binary);
            ofs << "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff  " << pkg_name << "\n";
        }
        opts.check_only = false;
        bool threw = false;
        try {
            (void)phollama::run_self_update(opts);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        {
            std::ifstream ifs(target_bin, std::ios::binary);
            std::string cur((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            CHECK(cur == "OLD_BINARY");
        }

        // 3c. Valid checksum file -> atomically replaces target with 0755 permissions
        {
            std::ofstream ofs(dl_dir + "/" + sums_name, std::ios::binary);
            ofs << pkg_sha << "  " << pkg_name << "\n";
        }
        auto upd = phollama::run_self_update(opts);
        CHECK(upd.updated);
        CHECK(upd.latest_version == "v9.9.9");
        {
            std::ifstream ifs(target_bin, std::ios::binary);
            std::string cur((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            CHECK(cur == new_payload);
        }
        struct stat st{};
        CHECK(::stat(target_bin.c_str(), &st) == 0);
        CHECK((st.st_mode & 0111) != 0);
#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
        {
            std::ifstream ifs(upd_dir + "/lib/libcudart.so.12", std::ios::binary);
            std::string cur((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            CHECK(cur == fake_so_payload);
        }
#endif

        // 4. check_for_update() (newer vs older) + HttpServer GET /v1/update + WebUI sidebar assertions
        std::string newer_json = upd_dir + "/release_newer.json";
        std::string older_json = upd_dir + "/release_older.json";
        {
            std::ofstream ofs(newer_json, std::ios::binary);
            ofs << R"({"tag_name":"v99.0.0","html_url":"https://github.com/yuuichieguchi/Phollama/releases/tag/v99.0.0"})";
        }
        {
            std::ofstream ofs(older_json, std::ios::binary);
            ofs << R"({"tag_name":"v0.0.1","html_url":"https://github.com/yuuichieguchi/Phollama/releases/tag/v0.0.1"})";
        }
        {
            phollama::UpdateOptions u_new;
            u_new.api_base_url = "file://" + newer_json;
            u_new.timeout_sec = 5;
            auto r_new = phollama::check_for_update(u_new);
            CHECK(r_new.update_available == true);
            CHECK(r_new.latest_version == "v99.0.0");
            CHECK(r_new.release_url == "https://github.com/yuuichieguchi/Phollama/releases/tag/v99.0.0");

            phollama::UpdateOptions u_old;
            u_old.api_base_url = "file://" + older_json;
            u_old.timeout_sec = 5;
            auto r_old = phollama::check_for_update(u_old);
            CHECK(r_old.update_available == false);
            CHECK(r_old.latest_version == "v0.0.1");
        }
        {
            phollama::ModelRegistry ureg;
            phollama::ServerConfig ucfg;
            ucfg.enable_update_check = true;
            ucfg.update_check_url = "file://" + newer_json;
            phollama::HttpServer usrv(ureg, ucfg);

            phollama::JsonValue uj;
            bool checked_done = false;
            for (int attempt = 0; attempt < 40; ++attempt) {
                std::string raw = http_request_socketpair(
                    usrv, "GET /v1/update HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                CHECK(raw.rfind("HTTP/1.1 200 OK", 0) == 0);
                uj = phollama::JsonValue::parse(extract_http_body(raw));
                if (uj.at_or_null("checked").as_bool(false)) {
                    checked_done = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            CHECK(checked_done);
            CHECK(uj.at_or_null("current_version").as_string() == ("v" + std::string(phollama::version_string())));
            CHECK(uj.at_or_null("update_available").as_bool(false) == true);
            CHECK(uj.at_or_null("latest_version").as_string() == "v99.0.0");
            CHECK(uj.at_or_null("release_url").as_string() == "https://github.com/yuuichieguchi/Phollama/releases/tag/v99.0.0");
            CHECK(!uj.at_or_null("update_command").as_string().empty());
        }
        {
            const std::string& html = phollama::webui_index_html();
            CHECK(html.find("sidebarFooter") != std::string::npos);
            CHECK(html.find("versionLabel") != std::string::npos);
            CHECK(html.find("updateNotice") != std::string::npos);
            CHECK(html.find("/v1/update") != std::string::npos);
        }
    }
#endif
}

void test_interactive_chat_repl(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[30/30] Testing interactive chat REPL (ThinkStreamSplitter, SseLineParser, local & remote chat)...\n";

    // 1. ThinkStreamSplitter boundary & tag-split tests
    {
        std::string reasoning, content;
        phollama::ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view sv) { reasoning.append(sv); };
        cb.on_content = [&](std::string_view sv) { content.append(sv); };

        phollama::ThinkStreamSplitter sp(false);
        const char* pieces[] = {"Hi ", "<th", "ink>", "deep ", "tho", "ught</t", "hink>\n\n", "Final ", "answer"};
        for (const char* p : pieces) {
            sp.feed(p, cb);
        }
        sp.finish(cb);
        CHECK(reasoning == "deep thought");
        CHECK(content == "Hi Final answer");
    }
    {
        std::string reasoning, content;
        phollama::ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view sv) { reasoning.append(sv); };
        cb.on_content = [&](std::string_view sv) { content.append(sv); };

        phollama::ThinkStreamSplitter sp(true);
        sp.feed("still ", cb);
        sp.feed("thinking", cb);
        sp.finish(cb);
        CHECK(reasoning == "still thinking");
        CHECK(content.empty());
    }
    {
        std::string reasoning, content;
        phollama::ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view sv) { reasoning.append(sv); };
        cb.on_content = [&](std::string_view sv) { content.append(sv); };

        phollama::ThinkStreamSplitter sp(false);
        const char* pieces[] = {
            "to=se", "lf<|mes", "sage|>Hello ", "user<|st",
            "art|>assistant ", "to=user<|message|>", "Hello! ", "How can I help?"
        };
        for (const char* p : pieces) {
            sp.feed(p, cb);
        }
        sp.finish(cb);
        CHECK(reasoning == "Hello user");
        CHECK(content == "Hello! How can I help?");
    }
    {
        std::string reasoning, content;
        phollama::ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view sv) { reasoning.append(sv); };
        cb.on_content = [&](std::string_view sv) { content.append(sv); };

        phollama::ThinkStreamSplitter sp(false);
        const char* pieces[] = {"<|chan", "nel>", "thought", "\n", "<chan", "nel|>", "Hello!"};
        for (const char* p : pieces) sp.feed(p, cb);
        sp.finish(cb);
        CHECK(reasoning.empty());
        CHECK(content == "Hello!");
    }
    {
        std::string reasoning, content;
        phollama::ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view sv) { reasoning.append(sv); };
        cb.on_content = [&](std::string_view sv) { content.append(sv); };

        phollama::ThinkStreamSplitter sp(false);
        sp.feed("<|channel>thought\nThink!\n<channel|>Answer", cb);
        sp.finish(cb);
        CHECK(reasoning == "Think!\n");
        CHECK(content == "Answer");
    }
    {
        std::string reasoning, content;
        phollama::ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view sv) { reasoning.append(sv); };
        cb.on_content = [&](std::string_view sv) { content.append(sv); };

        phollama::ThinkStreamSplitter sp(false);
        sp.feed("[THINK]Plan[/THINK]\nDone", cb);
        sp.finish(cb);
        CHECK(reasoning == "Plan");
        CHECK(content == "Done");
    }

    // 2. SseLineParser CRLF / LF / split chunks / keepalive / [DONE]
    {
        phollama::SseLineParser sse;
        std::vector<std::string> events;
        auto on_ev = [&](std::string_view d) { events.emplace_back(d); };
        sse.feed(": keepalive\r\n\r\ndata: {\"a\":1", on_ev);
        sse.feed("}\r\ndata:{\"b\":2}\n\n", on_ev);
        sse.feed("data: [DONE]\n", on_ev);
        sse.finish(on_ev);
        CHECK(events.size() == 3);
        CHECK(events[0] == "{\"a\":1}");
        CHECK(events[1] == "{\"b\":2}");
        CHECK(events[2] == "[DONE]");
    }

    // 3. format_chat_turn_stats formatting
    {
        phollama::ChatTurnStats st;
        st.architecture = "qwen4exp";
        st.backend = "Metal + llama.cpp";
        st.prefill_ms = 18.4;
        st.decode_ms = 1000.0;
        st.tokens_per_sec = 42.5;
        st.prompt_tokens = 1000;
        st.cached_prompt_tokens = 950;
        st.disk_kv_cache_hit = true;
        st.completion_tokens = 42;
        st.kv_cache_type_k = "q8_0";
        st.kv_cache_type_v = "q8_0";
        st.global_kv_bytes = 512ULL * 1024;
        st.drafted_tokens = 20;
        st.accepted_draft_tokens = 18;
        st.thinking_tokens = 12;
        st.cancelled = true;
        std::string s = phollama::format_chat_turn_stats(st);
        CHECK(s.find("qwen4exp / Metal + llama.cpp") != std::string::npos);
        CHECK(s.find("950/1000 tok (disk)") != std::string::npos);
        CHECK(s.find("42.50 tok/s") != std::string::npos);
        CHECK(s.find("KV(q8_0/q8_0)") != std::string::npos);
        CHECK(s.find("spec 18/20 (90.0%)") != std::string::npos);
        CHECK(s.find("think 12 tok") != std::string::npos);
        CHECK(s.find("cancelled") != std::string::npos);

        phollama::ChatTurnStats pst;
        pst.is_photon = true;
        pst.mode = phollama::InferenceMode::HierGen;
        pst.prefill_ms = 5.0;
        pst.tokens_per_sec = 99.0;
        pst.global_kv_bytes = 4096;
        pst.local_kv_bytes = 2048;
        pst.kv_reduction_ratio = 2.5;
        std::string ps = phollama::format_chat_turn_stats(pst);
        CHECK(ps.find("HierGen") != std::string::npos);
        CHECK(ps.find("2.5x vs Vanilla") != std::string::npos);
    }

    // 4. LocalEngineChatBackend + run_chat_repl on toy PHUF
    std::string toy_path = tmp_dir + "/chat_toy.phuf";
    phollama::create_toy_phuf_model(toy_path, phollama::DType::F32, 91);
    {
        auto eng = phollama::load_engine(toy_path);
        auto backend = phollama::make_local_chat_backend(*eng);

        phollama::ChatSessionOptions opts;
        opts.sampling.max_tokens = 6;
        opts.sampling.temperature = 0.0f;
        opts.show_stats = true;
        opts.interactive_tty = false;
        opts.use_color = false;

        std::istringstream in(
            "/help\n"
            "/system Be concise.\n"
            "/temp 0.2\n"
            "/max-tokens 6\n"
            "/think off\n"
            "/think on\n"
            "\"\"\"\nline one\nline two\n\"\"\"\n"
            "follow up question\n"
            "/stats\n"
            "/clear\n"
            "/exit\n");
        std::ostringstream out, err;
        int rc = phollama::run_chat_repl(*backend, opts, in, out, err);
        CHECK(rc == 0);
        CHECK(err.str().empty());
        std::string os = out.str();
        CHECK(os.find("Chat commands:") != std::string::npos);
        CHECK(os.find("Updated system prompt") != std::string::npos);
        CHECK(os.find("Session: turns=2") != std::string::npos);
        CHECK(os.find("Cleared conversation history") != std::string::npos);
        CHECK(os.find("RecGen") != std::string::npos);
    }

    // 5. RemoteChatBackend + HttpServer (TCP ephemeral port + Unix socket)
    if (can_loopback_tcp()) {
        phollama::ModelRegistry reg;
        reg.register_model(toy_path, "chat-toy", true);

        phollama::ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.sessions_dir = tmp_dir + "/chat_tcp_sessions";
        phollama::HttpServer srv(reg, cfg);
        srv.bind_listener();
        uint16_t port = srv.bound_port();
        CHECK(port > 0);
        std::thread srv_thread([&]() { srv.run(); });

        try {
            phollama::RemoteChatConfig rcfg;
            rcfg.host = "127.0.0.1";
            rcfg.port = port;
            auto backend = phollama::make_remote_chat_backend(rcfg);
            CHECK(backend->current_model() == "chat-toy");
            CHECK(backend->supports_model_switch());

            phollama::ChatSessionOptions opts;
            opts.sampling.max_tokens = 6;
            opts.sampling.temperature = 0.0f;
            opts.show_stats = true;
            opts.interactive_tty = false;
            opts.use_color = false;

            std::istringstream in(
                "/models\n"
                "first remote turn\n"
                "second remote turn\n"
                "/stats\n"
                "/clear\n"
                "/exit\n");
            std::ostringstream out, err;
            int rc = phollama::run_chat_repl(*backend, opts, in, out, err);
            CHECK(rc == 0);
            CHECK(err.str().empty());
            std::string os = out.str();
            CHECK(os.find("* chat-toy") != std::string::npos);
            CHECK(os.find("Session: turns=2") != std::string::npos);
            CHECK(os.find("Cleared conversation history") != std::string::npos);
            CHECK(os.find("RecGen") != std::string::npos);

            // 6a. Subprocess E2E: Phollama chat --url http://127.0.0.1:<port>
            if (!bin_path.empty()) {
                std::string chat_in_file = tmp_dir + "/chat_in.txt";
                std::string chat_out_file = tmp_dir + "/chat_out.txt";
                {
                    std::ofstream ofs(chat_in_file);
                    ofs << "hello server\n/stats\n/exit\n";
                }
                std::string cmd = "\"" + bin_path + "\" chat --url http://127.0.0.1:" +
                                  std::to_string(port) + " --max-tokens 6 < \"" +
                                  chat_in_file + "\" > \"" + chat_out_file + "\"";
                CHECK(std::system(cmd.c_str()) == 0);
                std::ifstream ifs(chat_out_file);
                std::string cli_out((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                CHECK(cli_out.find("chat-toy") != std::string::npos);
                CHECK(cli_out.find("Session: turns=1") != std::string::npos);
            }
        } catch (...) {
            srv.stop();
            srv_thread.join();
            throw;
        }
        srv.stop();
        srv_thread.join();
    }

    // RemoteChatBackend over Unix Domain Socket
    {
        std::string sock_path = tmp_dir + "/chat_uds.sock";
        phollama::ModelRegistry reg;
        reg.register_model(toy_path, "uds-toy", true);
        phollama::ServerConfig cfg;
        cfg.unix_socket_path = sock_path;
        cfg.sessions_dir = tmp_dir + "/chat_uds_sessions";
        phollama::HttpServer srv(reg, cfg);
        bool uds_bound = false;
        try {
            srv.bind_listener();
            uds_bound = true;
        } catch (const std::exception&) {
            uds_bound = false;
        }
        if (uds_bound) {
            std::thread srv_thread([&]() { srv.run(); });
            try {
                phollama::RemoteChatConfig rcfg;
                rcfg.socket_path = sock_path;
                auto backend = phollama::make_remote_chat_backend(rcfg);
                CHECK(backend->current_model() == "uds-toy");

                std::string cerr_msg;
                CHECK(backend->clear_cache(cerr_msg));

                std::vector<phollama::ChatMessage> hist = {{"user", "hi", "", {}}};
                phollama::SamplingParams sp;
                sp.max_tokens = 4;
                sp.temperature = 0.0f;
                auto cf = std::make_shared<std::atomic<bool>>(false);
                auto res = backend->generate_turn(hist, sp, {}, cf);
                CHECK(res.error.empty());
                CHECK(!res.cancelled);
                CHECK(res.stats.is_photon);
            } catch (...) {
                srv.stop();
                srv_thread.join();
                throw;
            }
            srv.stop();
            srv_thread.join();
        }
    }

    // 6b. Subprocess E2E: Phollama run <toy.phuf> --interactive
    if (!bin_path.empty()) {
        std::string run_in_file = tmp_dir + "/run_in.txt";
        std::string run_out_file = tmp_dir + "/run_out.txt";
        {
            std::ofstream ofs(run_in_file);
            ofs << "hello local repl\n/clear\n/exit\n";
        }
        std::string cmd = "\"" + bin_path + "\" run \"" + toy_path +
                          "\" --interactive --max-tokens 6 < \"" +
                          run_in_file + "\" > \"" + run_out_file + "\"";
        CHECK(std::system(cmd.c_str()) == 0);
        std::ifstream ifs(run_out_file);
        std::string cli_out((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(cli_out.find("Cleared conversation history") != std::string::npos);
        CHECK(cli_out.find("RecGen") != std::string::npos);
    }

    // 7. Raw-mode line editor unit tests (CR/LF/Kitty Enter, UTF-8 editing, Shift+Enter, paste, history, Ctrl-C/D)
    {
        auto feed_seq = [](phollama::ChatLineEditorState& st, std::string in,
                           phollama::ChatLineStatus& stat_out, bool allow_inc = false) -> bool {
            return phollama::chat_line_editor_apply_bytes(st, in, stat_out, allow_inc);
        };

        // 7a. CR (\r), LF (\n), Kitty CSI-u (\x1b[13u), SS3 numpad (\x1bOM)
        for (const char* enter_seq : {"\r", "\n", "\r\n", "\x1b[13u", "\x1bOM"}) {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, std::string("Hello") + enter_seq, ls));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "Hello");
        }

        // 7b. UTF-8 Japanese backspace & cursor insertion & Ctrl-A/E/K/U/W
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "こんにちは\x7f\r", ls));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "こんにち");
        }
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "ac\x1b[Db\r", ls));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "abc");
        }
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "hello world foo\x17\x01!\x05?\r", ls));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "!hello world ?");
        }
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "abcd\x1b[D\x1b[D\x0b" "12\r", ls));
            CHECK(st.buf == "ab12");
        }
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "abcd\x1b[D\x15xyz\r", ls));
            CHECK(st.buf == "xyz d" ? false : st.buf == "xyzd");
        }

        // 7c. Shift+Enter, Alt+Enter, and Bracketed Paste
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "line1\x1b[13;2uline2\x1b\rline3\r", ls));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "line1\nline2\nline3");
        }
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(feed_seq(st, "\x1b[200~a\r\nb\rc\x1b[201~\r", ls));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "a\nb\nc");
        }

        // 7d. Split escape sequence with allow_incomplete_esc=true
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            std::string chunk = "ac\x1b[";
            CHECK(!phollama::chat_line_editor_apply_bytes(st, chunk, ls, true));
            CHECK(chunk == "\x1b[");
            chunk += "Db\r";
            CHECK(phollama::chat_line_editor_apply_bytes(st, chunk, ls, true));
            CHECK(ls == phollama::ChatLineStatus::Submitted);
            CHECK(st.buf == "abc");
        }

        // 7e. Up/Down history navigation with draft backup
        {
            phollama::ChatLineEditorState st;
            st.history = {"first cmd", "second cmd"};
            st.history_idx = st.history.size();
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Eof;
            CHECK(!feed_seq(st, "draft", ls));
            CHECK(!feed_seq(st, "\x1b[A", ls));
            CHECK(st.buf == "second cmd");
            CHECK(!feed_seq(st, "\x1b[A", ls));
            CHECK(st.buf == "first cmd");
            CHECK(!feed_seq(st, "\x1b[B\x1b[B", ls));
            CHECK(st.buf == "draft");
        }

        // 7f. Ctrl-C (Interrupted) and Ctrl-D (Eof on empty buffer)
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Submitted;
            CHECK(feed_seq(st, "typed\x03", ls));
            CHECK(ls == phollama::ChatLineStatus::Interrupted);
            CHECK(st.buf.empty());
        }
        {
            phollama::ChatLineEditorState st;
            phollama::ChatLineStatus ls = phollama::ChatLineStatus::Submitted;
            CHECK(feed_seq(st, "\x04", ls));
            CHECK(ls == phollama::ChatLineStatus::Eof);
        }
    }
}

void test_moe_quant_streaming(const std::string& tmp_dir) {
    std::cout << "[28/28] Testing streaming MoE expert quantization & GPU-resident execution...\n";
    (void)tmp_dir;

    // 1. Mode normalization
    {
        std::string norm;
        CHECK(phollama::normalize_moe_quant_mode("", norm) && norm == "none");
        CHECK(phollama::normalize_moe_quant_mode("NONE", norm) && norm == "none");
        CHECK(phollama::normalize_moe_quant_mode("off", norm) && norm == "none");
        CHECK(phollama::normalize_moe_quant_mode("auto", norm) && norm == "auto");
        CHECK(phollama::normalize_moe_quant_mode("Mixed", norm) && norm == "mixed");
        CHECK(phollama::normalize_moe_quant_mode("q2_k", norm) && norm == "q2_k");
        CHECK(phollama::normalize_moe_quant_mode("Q3_K", norm) && norm == "q3_k");
        CHECK(phollama::normalize_moe_quant_mode("Q4_0", norm) && norm == "q4_0");
        CHECK(phollama::normalize_moe_quant_mode("IQ3_XXS", norm) && norm == "iq3_xxs");
        CHECK(phollama::normalize_moe_quant_mode("iq2_s", norm) && norm == "iq2_s");
        CHECK(phollama::normalize_moe_quant_mode("iq2_xs", norm) && norm == "iq2_xs");
        CHECK(phollama::normalize_moe_quant_mode("iq2_xxs", norm) && norm == "iq2_xxs");
        CHECK(phollama::normalize_moe_quant_mode("q2_0", norm) && norm == "q2_0");
        CHECK(!phollama::normalize_moe_quant_mode("bad_quant", norm));

        // 1a-dense. Dense quant mode normalization
        CHECK(phollama::normalize_dense_quant_mode("", norm) && norm == "none");
        CHECK(phollama::normalize_dense_quant_mode("NONE", norm) && norm == "none");
        CHECK(phollama::normalize_dense_quant_mode("off", norm) && norm == "none");
        CHECK(phollama::normalize_dense_quant_mode("Q4_0", norm) && norm == "q4_0");
        CHECK(phollama::normalize_dense_quant_mode("q4_k", norm) && norm == "q4_k");
        CHECK(phollama::normalize_dense_quant_mode("Q8_0", norm) && norm == "q8_0");
        CHECK(!phollama::normalize_dense_quant_mode("q2_k", norm));

        // 1b. Memory-aware --moe-quant auto mode selection
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        const uint64_t qwen4_moe_elems = 32212254720ULL;
        const uint64_t qwen4_dense = 5ULL * kGiB;
        CHECK(phollama::select_auto_moe_quant_mode(qwen4_moe_elems, qwen4_dense, 26ULL * kGiB, 32ULL * kGiB) == "q4_0");
        CHECK(phollama::select_auto_moe_quant_mode(qwen4_moe_elems, qwen4_dense, 20ULL * kGiB, 32ULL * kGiB) == "mixed");
        CHECK(phollama::select_auto_moe_quant_mode(qwen4_moe_elems, qwen4_dense, 14ULL * kGiB, 32ULL * kGiB) == "q2_k");
        CHECK(phollama::select_auto_moe_quant_mode(qwen4_moe_elems, qwen4_dense, 6ULL * kGiB, 16ULL * kGiB) == "q2_k");
        CHECK(phollama::select_auto_moe_quant_mode(qwen4_moe_elems, qwen4_dense, 0, 0) == "mixed");

        // 1c. Streaming progress bar formatting
        const std::string p50 = phollama::format_moe_quant_progress(
            "mixed", 40, 80, 8ULL * kGiB, 16ULL * kGiB, 5ULL * kGiB, 10ULL * kGiB, 32.0);
        CHECK(p50.find("40/80") != std::string::npos);
        CHECK(p50.find("50%") != std::string::npos);
        CHECK(p50.find("MB/s") != std::string::npos);
        CHECK(p50.find("ETA") != std::string::npos);
        const std::string p100 = phollama::format_moe_quant_progress(
            "mixed", 80, 80, 16ULL * kGiB, 16ULL * kGiB, 10ULL * kGiB, 10ULL * kGiB, 64.0);
        CHECK(p100.find("80/80") != std::string::npos);
        CHECK(p100.find("100%") != std::string::npos);

        // Width clamping guarantees zero TTY line wrap
        const std::string p_narrow = phollama::format_moe_quant_progress(
            "mixed", 40, 80, 8ULL * kGiB, 16ULL * kGiB, 5ULL * kGiB, 10ULL * kGiB, 32.0, 50);
        CHECK(p_narrow.size() <= 50);
        const std::string p_split = phollama::format_moe_quant_progress(
            "mixed", 40, 80, 8ULL * kGiB, 16ULL * kGiB, 5ULL * kGiB, 10ULL * kGiB, 32.0, 79);
        CHECK(p_split.size() <= 79);
        for (unsigned char c : p_split) {
            CHECK(c >= 0x20 && c <= 0x7E);
        }
    }

    // 2. Telemetry JSON serialization round-trip for moe_quant & dense_quant
    {
        phollama::ServerTelemetrySnapshot snap;
        snap.version = "0.4.0";
        snap.engine.moe_quant = "mixed";
        snap.engine.dense_quant = "q4_0";
        snap.engine.moe_offload_active = false;
        std::string js = phollama::telemetry_to_json(snap).dump();
        phollama::ServerTelemetrySnapshot parsed = phollama::telemetry_from_json(phollama::JsonValue::parse(js));
        CHECK(parsed.engine.moe_quant == "mixed");
        CHECK(parsed.engine.dense_quant == "q4_0");
        CHECK(!parsed.engine.moe_offload_active);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 3. Quantization math & Metal MUL_MAT_ID verification across all supported MoE target dtypes
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr);
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    std::vector<ggml_backend_dev_t> devs = {cpu_dev};
    if (gpu_dev != nullptr) devs.push_back(gpu_dev);

    const std::vector<ggml_type> qtypes = {
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_0
    };
    const int64_t K = 256;
    const int64_t N = 16;
    const int64_t n_experts = 4;
    const int64_t n_used = 2;

    std::vector<float> src_w(static_cast<size_t>(n_experts * N * K));
    std::mt19937 rng(42);
    std::normal_distribution<float> ndist(0.0f, 0.25f);
    for (float& v : src_w) v = ndist(rng);
    std::vector<float> x_vec(static_cast<size_t>(K));
    for (int64_t k = 0; k < K; ++k) x_vec[static_cast<size_t>(k)] = std::sin(static_cast<float>(k) * 0.07f);

    for (ggml_type qt : qtypes) {
        ggml_quantize_init(qt);
        std::vector<float> imat;
        const float* imat_ptr = nullptr;
        if (ggml_quantize_requires_imatrix(qt)) {
            imat.assign(static_cast<size_t>(K), 1.0f);
            imat_ptr = imat.data();
        }
        const size_t row_bytes = ggml_row_size(qt, K);
        std::vector<uint8_t> qbytes(static_cast<size_t>(n_experts * N) * row_bytes);
        const size_t written = ggml_quantize_chunk(qt, src_w.data(), qbytes.data(), 0, n_experts * N, K, imat_ptr);
        CHECK(written == qbytes.size());

        // Reference dequantized dot product for expert 1 and 3
        const auto* traits = ggml_get_type_traits(qt);
        CHECK(traits && traits->to_float != nullptr);
        std::vector<float> deq(static_cast<size_t>(n_experts * N * K));
        for (int64_t r = 0; r < n_experts * N; ++r) {
            traits->to_float(qbytes.data() + static_cast<size_t>(r) * row_bytes,
                             deq.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                             K);
        }
        // Check cosine similarity vs original float matrix (> 0.90 for all 2-bit/3-bit quants)
        double dot_orig = 0.0, n_orig = 0.0, n_deq = 0.0;
        for (size_t i = 0; i < src_w.size(); ++i) {
            dot_orig += static_cast<double>(src_w[i]) * deq[i];
            n_orig += static_cast<double>(src_w[i]) * src_w[i];
            n_deq += static_cast<double>(deq[i]) * deq[i];
        }
        double cos_sim = dot_orig / std::sqrt(n_orig * n_deq);
        const double min_cos = (qt == GGML_TYPE_Q2_0) ? 0.75 : 0.93;
        CHECK(cos_sim > min_cos);

        // Also verify fast analytical quantizers for Q2_K and Q3_K match layout & accuracy
        if (qt == GGML_TYPE_Q2_K || qt == GGML_TYPE_Q3_K) {
            std::vector<uint8_t> fast_q(qbytes.size());
            if (qt == GGML_TYPE_Q2_K) {
                phollama::quantize_rows_q2_K_fast(src_w.data(), fast_q.data(), static_cast<size_t>(n_experts * N), static_cast<size_t>(K));
            } else {
                phollama::quantize_rows_q3_K_fast(src_w.data(), fast_q.data(), static_cast<size_t>(n_experts * N), static_cast<size_t>(K));
            }
            std::vector<float> fast_deq(static_cast<size_t>(n_experts * N * K));
            for (int64_t r = 0; r < n_experts * N; ++r) {
                traits->to_float(fast_q.data() + static_cast<size_t>(r) * row_bytes,
                                 fast_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(K),
                                 K);
            }
            double fdot = 0.0, fnd = 0.0;
            for (size_t i = 0; i < src_w.size(); ++i) {
                fdot += static_cast<double>(src_w[i]) * fast_deq[i];
                fnd += static_cast<double>(fast_deq[i]) * fast_deq[i];
            }
            const double fast_cos = fdot / std::sqrt(n_orig * fnd);
            const double req_fast_cos = (qt == GGML_TYPE_Q2_K) ? 0.94 : 0.98;
            CHECK(fast_cos > req_fast_cos);

            // Verify fast-quantized buffers execute accurately on CPU & Metal GPU MUL_MAT_ID
            for (ggml_backend_dev_t dev : devs) {
                const bool is_cpu = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (!is_cpu && backend == nullptr) continue;
                CHECK(backend != nullptr);
                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_3d(ctx, qt, K, N, n_experts);
                ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
                ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor* Y = ggml_mul_mat_id(ctx, W, X, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, fast_q.data(), 0, fast_q.size());
                ggml_backend_tensor_set(X, x_vec.data(), 0, x_vec.size() * sizeof(float));
                int32_t ids[2] = {1, 3};
                ggml_backend_tensor_set(IDS, ids, 0, sizeof(ids));
                ggml_backend_graph_compute(backend, gf);
                std::vector<float> y_out(static_cast<size_t>(N * n_used));
                ggml_backend_tensor_get(Y, y_out.data(), 0, y_out.size() * sizeof(float));
                for (int64_t ui = 0; ui < n_used; ++ui) {
                    const int64_t e = ids[ui];
                    for (int64_t r = 0; r < N; ++r) {
                        double ref = 0.0;
                        for (int64_t k = 0; k < K; ++k) {
                            ref += static_cast<double>(fast_deq[static_cast<size_t>((e * N + r) * K + k)]) * x_vec[static_cast<size_t>(k)];
                        }
                        const double tol = is_cpu ? 0.05 : std::max(0.05, 0.025 * std::fabs(ref));
                        CHECK(std::fabs(y_out[static_cast<size_t>(ui * N + r)] - static_cast<float>(ref)) < tol);
                    }
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                ggml_backend_free(backend);
            }
        }

        for (ggml_backend_dev_t dev : devs) {
            const bool is_cpu = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
            if (!is_cpu && backend == nullptr) continue;
            CHECK(backend != nullptr);

            const std::vector<int64_t> n_toks_list =
                (qt == GGML_TYPE_Q2_K || qt == GGML_TYPE_Q4_0)
                    ? std::vector<int64_t>{1, 2, 4, 8, 12}
                    : std::vector<int64_t>{1};
            for (int64_t n_tok : n_toks_list) {
                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_3d(ctx, qt, K, N, n_experts);
                ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor* Y = ggml_mul_mat_id(ctx, W, X, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 256, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);

                ggml_backend_tensor_set(W, qbytes.data(), 0, qbytes.size());
                std::vector<float> x_batch(static_cast<size_t>(n_tok * K));
                std::vector<int32_t> id_batch(static_cast<size_t>(n_tok * n_used));
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t k = 0; k < K; ++k) {
                        x_batch[static_cast<size_t>(t * K + k)] =
                            x_vec[static_cast<size_t>(k)] * (1.0f + 0.05f * static_cast<float>(t));
                    }
                    id_batch[static_cast<size_t>(t * n_used + 0)] = static_cast<int32_t>((t + 1) % n_experts);
                    id_batch[static_cast<size_t>(t * n_used + 1)] = static_cast<int32_t>((t + 3) % n_experts);
                }
                ggml_backend_tensor_set(X, x_batch.data(), 0, x_batch.size() * sizeof(float));
                ggml_backend_tensor_set(IDS, id_batch.data(), 0, id_batch.size() * sizeof(int32_t));

                ggml_backend_graph_compute(backend, gf);
                std::vector<float> y_out(static_cast<size_t>(n_tok * n_used * N));
                ggml_backend_tensor_get(Y, y_out.data(), 0, y_out.size() * sizeof(float));
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t ui = 0; ui < n_used; ++ui) {
                        const int64_t e = id_batch[static_cast<size_t>(t * n_used + ui)];
                        for (int64_t r = 0; r < N; ++r) {
                            double ref = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                ref += static_cast<double>(deq[static_cast<size_t>((e * N + r) * K + k)]) *
                                       x_batch[static_cast<size_t>(t * K + k)];
                            }
                            const double diff = std::fabs(y_out[static_cast<size_t>((t * n_used + ui) * N + r)] - static_cast<float>(ref));
                            const double tol = is_cpu ? 0.05 : std::max(0.05, 0.025 * std::fabs(ref));
                            if (diff >= tol) {
                                std::fprintf(stderr, "MUL_MAT_ID mismatch qt=%s cpu=%d n_tok=%lld t=%lld ui=%lld r=%lld got=%g ref=%g diff=%g tol=%g\n",
                                             ggml_type_name(qt), is_cpu ? 1 : 0, (long long)n_tok, (long long)t, (long long)ui, (long long)r,
                                             y_out[static_cast<size_t>((t * n_used + ui) * N + r)], ref, diff, tol);
                            }
                            CHECK(diff < tol);
                        }
                    }
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
            ggml_backend_free(backend);
        }
    }

    // 4. End-to-end synthetic Qwen3.5-MoE NVFP4 SafeTensors load & inference with --moe-quant mixed and iq2_xxs
    std::string moe_dir = tmp_dir + "/hf_toy_qwen35moe";
    ::mkdir(moe_dir.c_str(), 0755);
    {
        const uint32_t n_vocab = 261;
        const uint32_t n_embd = 256;
        const uint32_t n_head = 4;
        const uint32_t n_kv = 2;
        const uint32_t head_dim = 64;
        const uint32_t n_exp = 4;
        const uint32_t n_ff_exp = 256;
        const uint32_t n_ff_sh = 256;

        phollama::JsonObject vocab_obj;
        vocab_obj["<unk>"] = 0;
        vocab_obj["<s>"] = 1;
        vocab_obj["</s>"] = 2;
        vocab_obj["<|im_end|>"] = 3;
        vocab_obj[" "] = 4;
        for (uint32_t b = 0; b < 256; ++b) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
            vocab_obj[std::string(buf)] = static_cast<int64_t>(5 + b);
        }
        phollama::JsonArray added_toks;
        {
            phollama::JsonObject a;
            a["id"] = 3;
            a["content"] = "<|im_end|>";
            a["special"] = true;
            added_toks.emplace_back(std::move(a));
        }
        phollama::JsonArray merges_arr;
        merges_arr.emplace_back(phollama::JsonArray{"<0x48>", "<0x69>"});
        phollama::JsonObject mod_obj;
        mod_obj["type"] = "BPE";
        mod_obj["vocab"] = std::move(vocab_obj);
        mod_obj["merges"] = std::move(merges_arr);
        phollama::JsonObject tok_root;
        tok_root["version"] = "1.0";
        tok_root["model"] = std::move(mod_obj);
        tok_root["added_tokens"] = std::move(added_toks);
        std::ofstream(moe_dir + "/tokenizer.json") << phollama::JsonValue(std::move(tok_root)).dump();

        std::ofstream(moe_dir + "/config.json") << R"({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "vocab_size": 261,
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 256,
                "shared_expert_intermediate_size": 256,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "full_attention_interval": 1,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                    "mrope_section": [8, 12, 12]
                },
                "layer_types": ["full_attention"]
            }
        })";
        std::ofstream(moe_dir + "/tokenizer_config.json") << R"({
            "bos_token": "<s>",
            "eos_token": "</s>",
            "chat_template": "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        })";

        auto make_f32_bytes = [](size_t n, float val) {
            std::vector<uint8_t> out(n * 4);
            std::vector<float> f(n, val);
            std::memcpy(out.data(), f.data(), out.size());
            return out;
        };
        auto add_nvfp4_2d = [&](std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
                                const std::string& name, int64_t rows, int64_t cols) {
            std::vector<uint8_t> pk(static_cast<size_t>(rows * cols / 2), 0x32);
            std::vector<uint8_t> sc(static_cast<size_t>(rows * cols / 16), 0x38);
            std::vector<uint8_t> gs(4);
            float g = 0.02f;
            std::memcpy(gs.data(), &g, 4);
            ts.emplace_back(name, "U32", std::vector<int64_t>{rows, cols / 8}, std::move(pk));
            ts.emplace_back(name + ".scale", "U8", std::vector<int64_t>{rows, cols / 16}, std::move(sc));
            ts.emplace_back(name + ".global_scale", "F32", std::vector<int64_t>{}, std::move(gs));
        };
        auto add_nvfp4_3d = [&](std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts,
                                const std::string& name, int64_t exps, int64_t rows, int64_t cols) {
            std::vector<uint8_t> pk(static_cast<size_t>(exps * rows * cols / 2), 0x41);
            std::vector<uint8_t> sc(static_cast<size_t>(exps * rows * cols / 16), 0x38);
            std::vector<uint8_t> gs(static_cast<size_t>(exps * 4));
            for (int64_t e = 0; e < exps; ++e) {
                float g = 0.01f * static_cast<float>(e + 1);
                std::memcpy(gs.data() + e * 4, &g, 4);
            }
            ts.emplace_back(name, "U32", std::vector<int64_t>{exps, rows, cols / 8}, std::move(pk));
            ts.emplace_back(name + ".scale", "U8", std::vector<int64_t>{exps, rows, cols / 16}, std::move(sc));
            ts.emplace_back(name + ".global_scale", "F32", std::vector<int64_t>{exps}, std::move(gs));
        };

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        add_nvfp4_2d(ts, "model.embed_tokens.weight", n_vocab, n_embd);
        ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32_bytes(n_vocab * n_embd, 0.01f));
        ts.emplace_back("model.layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        ts.emplace_back("model.layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        add_nvfp4_2d(ts, "model.layers.0.self_attn.q_proj.weight", n_head * head_dim * 2, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.self_attn.k_proj.weight", n_kv * head_dim, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.self_attn.v_proj.weight", n_kv * head_dim, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.self_attn.o_proj.weight", n_embd, n_head * head_dim);
        ts.emplace_back("model.layers.0.self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
        ts.emplace_back("model.layers.0.self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
        ts.emplace_back("model.layers.0.mlp.gate.weight", "F32", std::vector<int64_t>{n_exp, n_embd}, make_f32_bytes(n_exp * n_embd, 0.05f));
        add_nvfp4_3d(ts, "model.layers.0.mlp.experts.gate_up_proj.weight", n_exp, n_ff_exp * 2, n_embd);
        add_nvfp4_3d(ts, "model.layers.0.mlp.experts.down_proj.weight", n_exp, n_embd, n_ff_exp);
        ts.emplace_back("model.layers.0.mlp.shared_expert_gate.weight", "F32", std::vector<int64_t>{1, n_embd}, make_f32_bytes(n_embd, 0.1f));
        add_nvfp4_2d(ts, "model.layers.0.mlp.shared_expert.gate_proj.weight", n_ff_sh, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.mlp.shared_expert.up_proj.weight", n_ff_sh, n_embd);
        add_nvfp4_2d(ts, "model.layers.0.mlp.shared_expert.down_proj.weight", n_embd, n_ff_sh);
        write_safetensors_single(moe_dir + "/model.safetensors", "nvfp4", ts);

        // Invalid moe_quant must throw a clear error
        {
            phollama::EngineLoadOptions bad;
            bad.n_parallel = 1;
            bad.context_size = 64;
            bad.moe_quant = "bad_qtype";
            bool threw = false;
            try {
                (void)phollama::load_engine(moe_dir, bad);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw);
        }

        // Load and generate with auto, mixed, q4_0, and iq2_xxs on GPU (or CPU fallback)
        for (const std::string& mode_req : {std::string("auto"), std::string("mixed"), std::string("q4_0"), std::string("iq2_xxs")}) {
            phollama::EngineLoadOptions mo;
            mo.n_parallel = 1;
            mo.context_size = 64;
            mo.moe_quant = mode_req;
            mo.persist_kv_cache = false;
            auto eng = phollama::load_engine(moe_dir, mo);
            CHECK(eng != nullptr);
            const std::string actual_mode = eng->metadata().extra_details.at("moe_quant").as_string();
            if (mode_req == "auto") {
                CHECK(actual_mode == "q4_0" || actual_mode == "q3_k" ||
                      actual_mode == "mixed" || actual_mode == "q2_k");
            } else {
                CHECK(actual_mode == mode_req);
            }
            CHECK(eng->telemetry_snapshot().moe_quant == actual_mode);
            CHECK(eng->telemetry_snapshot().dense_quant == "none");
            auto toks = eng->tokenize("Hi", true);
            phollama::SamplingParams sp;
            sp.max_tokens = 4;
            sp.temperature = 0.0f;
            auto res = eng->generate(toks, sp);
            CHECK(!res.token_ids.empty());
        }

        // Dense quantization modes (q4_0, q4_k, q8_0) + invalid rejection
        {
            phollama::EngineLoadOptions bad;
            bad.n_parallel = 1;
            bad.context_size = 64;
            bad.dense_quant = "bad_dense";
            bool threw = false;
            try {
                (void)phollama::load_engine(moe_dir, bad);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            CHECK(threw);
        }
        for (const std::string& dq_req : {std::string("q4_0"), std::string("q4_k"), std::string("q8_0")}) {
            phollama::EngineLoadOptions mo;
            mo.n_parallel = 1;
            mo.context_size = 64;
            mo.moe_quant = "mixed";
            mo.dense_quant = dq_req;
            mo.persist_kv_cache = false;
            auto eng = phollama::load_engine(moe_dir, mo);
            CHECK(eng != nullptr);
            CHECK(eng->metadata().extra_details.at("dense_quant").as_string() == dq_req);
            CHECK(eng->telemetry_snapshot().dense_quant == dq_req);
            auto toks = eng->tokenize("Hi", true);
            phollama::SamplingParams sp;
            sp.max_tokens = 4;
            sp.temperature = 0.0f;
            auto res = eng->generate(toks, sp);
            CHECK(!res.token_ids.empty());
        }
    }
#endif
}

void test_smart_load_defaults() {
    std::cout << "[31/32] Testing RAM-aware smart load defaults and explicit flag overrides...\n";
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    {
        phollama::EngineLoadOptions lo;
        phollama::ExplicitEngineOptions eo;
        auto tr = phollama::apply_smart_load_defaults(
            lo, eo, phollama::ModelFormat::OllamaManifest, true, 33ULL * kGiB, 32ULL * kGiB);
        CHECK(tr.applied);
        CHECK(lo.moe_quant == "auto");
        CHECK(lo.lazy_mode == "on");
        CHECK(lo.cache_type_k == "q8_0");
        CHECK(lo.cache_type_v == "q8_0");
        CHECK(lo.n_parallel == 1);
        CHECK(lo.context_size == 4096);
    }
    {
        // 60-70% RAM SafeTensors selects ctx=8192 instead of 4096
        phollama::EngineLoadOptions lo;
        phollama::ExplicitEngineOptions eo;
        auto tr = phollama::apply_smart_load_defaults(
            lo, eo, phollama::ModelFormat::SafeTensors, true, 20ULL * kGiB, 32ULL * kGiB);
        CHECK(tr.applied);
        CHECK(lo.moe_quant == "auto");
        CHECK(lo.context_size == 8192);
    }
    {
        // Explicit --cpu-moe keeps moe_quant="none"
        phollama::EngineLoadOptions lo;
        lo.cpu_moe = true;
        phollama::ExplicitEngineOptions eo;
        eo.cpu_moe = true;
        auto tr = phollama::apply_smart_load_defaults(
            lo, eo, phollama::ModelFormat::OllamaManifest, true, 33ULL * kGiB, 32ULL * kGiB);
        CHECK(tr.applied);
        CHECK(lo.moe_quant == "none");
        CHECK(lo.lazy_mode == "on");
    }
    {
        // Explicit --moe-quant, --ctx-size, --cache-type-k preserved
        phollama::EngineLoadOptions lo;
        lo.moe_quant = "none";
        lo.context_size = 16384;
        lo.cache_type_k = "f16";
        phollama::ExplicitEngineOptions eo;
        eo.moe_quant = true;
        eo.context_size = true;
        eo.cache_type_k = true;
        auto tr = phollama::apply_smart_load_defaults(
            lo, eo, phollama::ModelFormat::SafeTensors, true, 33ULL * kGiB, 32ULL * kGiB);
        CHECK(tr.applied);
        CHECK(lo.moe_quant == "none");
        CHECK(lo.context_size == 16384);
        CHECK(lo.cache_type_k == "f16");
        CHECK(lo.cache_type_v == "q8_0");
    }
    {
        // Large GGUF (>= 70% RAM) sets q8_0 KV + parallel=1 + ctx=4096, keeps moe_quant="none"
        phollama::EngineLoadOptions lo;
        phollama::ExplicitEngineOptions eo;
        auto tr = phollama::apply_smart_load_defaults(
            lo, eo, phollama::ModelFormat::Gguf, false, 28ULL * kGiB, 32ULL * kGiB);
        CHECK(tr.applied);
        CHECK(lo.moe_quant == "none");
        CHECK(lo.cache_type_k == "q8_0");
        CHECK(lo.cache_type_v == "q8_0");
        CHECK(lo.n_parallel == 1);
        CHECK(lo.context_size == 4096);
    }
    {
        // Small model relative to RAM leaves options untouched
        phollama::EngineLoadOptions lo;
        phollama::ExplicitEngineOptions eo;
        auto tr = phollama::apply_smart_load_defaults(
            lo, eo, phollama::ModelFormat::SafeTensors, true, 2ULL * kGiB, 32ULL * kGiB);
        CHECK(!tr.applied);
        CHECK(lo.moe_quant == "none");
        CHECK(lo.context_size == 0);
    }
    {
        // 52 GiB 16-bit dense SafeTensors on 32 GiB RAM selects dense_quant="q4_0" (not moe_quant="auto")
        for (const char* arch : {"muse-glimmer", "gemma4"}) {
            phollama::EngineLoadOptions lo;
            phollama::ExplicitEngineOptions eo;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = false;
            hints.is_compact_quant = false;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 52ULL * kGiB, 32ULL * kGiB, arch, hints);
            CHECK(tr.applied);
            CHECK(lo.dense_quant == "q4_0");
            CHECK(lo.moe_quant == "none");
            CHECK(lo.cache_type_k == "q8_0");
            CHECK(lo.cache_type_v == "q8_0");
            CHECK(lo.n_parallel == 1);
            CHECK(lo.context_size == 4096);
        }
        // 52 GiB 16-bit dense SafeTensors on 64 GiB RAM fits Q8_0 on GPU
        {
            phollama::EngineLoadOptions lo;
            phollama::ExplicitEngineOptions eo;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = false;
            hints.is_compact_quant = false;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 52ULL * kGiB, 64ULL * kGiB, "muse-glimmer", hints);
            CHECK(tr.applied);
            CHECK(lo.dense_quant == "q8_0");
            CHECK(lo.moe_quant == "none");
        }
        // Explicit --dense-quant none is respected for large dense SafeTensors
        {
            phollama::EngineLoadOptions lo;
            lo.dense_quant = "none";
            phollama::ExplicitEngineOptions eo;
            eo.dense_quant = true;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = false;
            hints.is_compact_quant = false;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 52ULL * kGiB, 32ULL * kGiB, "muse-glimmer", hints);
            CHECK(tr.applied);
            CHECK(lo.dense_quant == "none");
            CHECK(lo.moe_quant == "none");
        }
        // Compact-quant dense SafeTensors (e.g. MLX 4-bit) is never double-quantized
        {
            phollama::EngineLoadOptions lo;
            phollama::ExplicitEngineOptions eo;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = false;
            hints.is_compact_quant = true;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 16ULL * kGiB, 24ULL * kGiB, "muse-glimmer", hints);
            CHECK(tr.applied);
            CHECK(lo.dense_quant == "none");
            CHECK(lo.moe_quant == "none");
        }
        // 20 GiB 16-bit dense SafeTensors fitting in 32 GiB UMA stays unquantized without moe_quant="auto"
        {
            phollama::EngineLoadOptions lo;
            phollama::ExplicitEngineOptions eo;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = false;
            hints.is_compact_quant = false;
            hints.avail_ram_bytes = 28ULL * kGiB;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 20ULL * kGiB, 32ULL * kGiB, "muse-glimmer", hints);
            CHECK(tr.applied);
            CHECK(lo.dense_quant == "none");
            CHECK(lo.moe_quant == "none");
        }
    }
}

void test_universal_10x_kernels_and_speculative(const std::string& tmp_dir) {
    std::cout << "[32/32] Testing Universal 10x kernels (Few-Row MMA, Coalesced MoE MMA, PLE Host Gather, O(1) Speculative, SIMD PHOTON)...\n";

    // 1. PHOTON precomputed RoPE + 4-row SIMD GEMV equivalence (F32, F16, Q8_0)
    {
        const size_t seq_len = 7, n_heads = 4, head_dim = 16;
        std::vector<float> a(seq_len * n_heads * head_dim), b(seq_len * n_heads * head_dim);
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = std::sin(static_cast<float>(i) * 0.19f);
            b[i] = a[i];
        }
        const size_t start_pos = 5;
        const float theta = 10000.0f, scale = 2.0f;
        phollama::rope_inplace(a.data(), seq_len, n_heads, head_dim, start_pos, theta, scale);

        const size_t half = head_dim / 2;
        std::vector<float> cos_t(seq_len * half), sin_t(seq_len * half);
        for (size_t s = 0; s < seq_len; ++s) {
            float pos = static_cast<float>(start_pos + s) / scale;
            for (size_t i = 0; i < half; ++i) {
                float freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                cos_t[s * half + i] = std::cos(pos * freq);
                sin_t[s * half + i] = std::sin(pos * freq);
            }
        }
        phollama::rope_inplace_precomputed(b.data(), seq_len, n_heads, head_dim, cos_t.data(), sin_t.data());
        for (size_t i = 0; i < a.size(); ++i) {
            CHECK(std::fabs(a[i] - b[i]) < 1e-5f);
        }

        // Verify 4-row + tail SIMD linear_forward across odd row counts (N=19, K=64, M=1..3)
        const size_t K = 64, N = 19, M = 3;
        std::vector<float> x(M * K), w_f32(N * K), bias(N);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(i) * 0.11f);
        for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.5f;
        for (size_t i = 0; i < N; ++i) bias[i] = 0.05f * static_cast<float>(i);

        std::vector<float> ref(M * N, 0.0f);
        for (size_t m = 0; m < M; ++m) {
            for (size_t n = 0; n < N; ++n) {
                double acc = bias[n];
                for (size_t k = 0; k < K; ++k) acc += static_cast<double>(x[m * K + k]) * w_f32[n * K + k];
                ref[m * N + n] = static_cast<float>(acc);
            }
        }
        for (phollama::DType dt : {phollama::DType::F32, phollama::DType::F16, phollama::DType::Q8_0}) {
            auto enc = phollama::encode_weights(w_f32.data(), N, K, dt);
            phollama::WeightView wv{enc.data(), N, K, dt};
            for (size_t m_sub : {size_t(1), size_t(3)}) {
                std::vector<float> got(m_sub * N, 0.0f);
                phollama::linear_forward(x.data(), m_sub, K, wv, bias.data(), got.data());
                const float tol = (dt == phollama::DType::Q8_0) ? 0.06f : ((dt == phollama::DType::F16) ? 5e-3f : 1e-4f);
                for (size_t i = 0; i < got.size(); ++i) {
                    CHECK(std::fabs(got[i] - ref[i]) < tol);
                }
            }
        }
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr);
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    std::vector<ggml_backend_dev_t> devs = {cpu_dev};
    if (gpu_dev != nullptr) devs.push_back(gpu_dev);

    // 2. Host sharded PLE batch gather (single-thread decode & multi-thread >=256-row prefill + post_scale)
    {
        const int64_t K = 64;
        std::vector<uint8_t> pk0(4 * (K / 2), 0x22), sc0(4 * (K / 16), 0x38);
        std::vector<uint8_t> pk1(4 * K, 0x38), sc1(4 * (K / 32), 127);
        ggml_mlx_shard_entry entries[2]{};
        entries[0] = {0, 4, GGML_TYPE_MLX_NVFP4, pk0.data(), sc0.data(), 0.5f, -1, -1, 0, 0, 0};
        entries[1] = {4, 4, GGML_TYPE_MLX_MXFP8, pk1.data(), sc1.data(), 1.0f, -1, -1, 0, 0, 0};
        ggml_mlx_sharded_table tbl = {K, 8, 2, entries, nullptr, nullptr};

        ggml_init_params gp = {ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context* ctx = ggml_init(gp);
        ggml_tensor* T = ggml_new_tensor_2d(ctx, GGML_TYPE_MLX_NVFP4, K, 8);
        T->mlx_shards = &tbl;

        for (int64_t n_rows : {int64_t(12), int64_t(300)}) {
            std::vector<int32_t> ids(static_cast<size_t>(n_rows));
            for (int64_t i = 0; i < n_rows; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 3) % 8);
            std::vector<float> out(static_cast<size_t>(n_rows * K), 0.0f);
            const float post_scale = 1.5f;
            ggml_mlx_gather_sharded_rows_f32(T, ids.data(), n_rows, out.data(), post_scale);

            std::vector<float> ref_row(static_cast<size_t>(K));
            for (int64_t i = 0; i < n_rows; ++i) {
                int32_t r = ids[static_cast<size_t>(i)];
                if (r < 4) {
                    phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref_row.data(), K);
                } else {
                    phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref_row.data(), K);
                }
                for (int64_t c = 0; c < K; ++c) {
                    CHECK(std::fabs(out[static_cast<size_t>(i * K + c)] - ref_row[static_cast<size_t>(c)] * post_scale) < 1e-4f);
                }
            }
        }
        // Verify zero-RAM mmap madvise prefetch + gather (no MlxShardedRowCache allocated for mmap)
        {
            CHECK(tbl.row_cache == nullptr);
            int32_t pf_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            ggml_mlx_sharded_prefetch_rows(T, pf_ids, 8);
            CHECK(tbl.row_cache == nullptr);
            std::vector<float> out_cached(static_cast<size_t>(8 * K), 0.0f);
            ggml_mlx_gather_sharded_rows_f32(T, pf_ids, 8, out_cached.data(), 1.5f);
            CHECK(tbl.row_cache == nullptr);
            std::vector<float> ref_row(static_cast<size_t>(K));
            for (int64_t i = 0; i < 8; ++i) {
                int32_t r = pf_ids[i];
                if (r < 4) {
                    phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref_row.data(), K);
                } else {
                    phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref_row.data(), K);
                }
                for (int64_t c = 0; c < K; ++c) {
                    CHECK(std::fabs(out_cached[static_cast<size_t>(i * K + c)] - ref_row[static_cast<size_t>(c)] * 1.5f) < 1e-4f);
                }
            }
        }
        // Also test Direct-I/O parallel uncached miss gather (n_rows = 16)
        {
            const std::string p_w0 = tmp_dir + "/ple_w0.bin";
            const std::string p_s0 = tmp_dir + "/ple_s0.bin";
            const std::string p_w1 = tmp_dir + "/ple_w1.bin";
            const std::string p_s1 = tmp_dir + "/ple_s1.bin";
            auto write_bin = [](const std::string& p, const std::vector<uint8_t>& v) {
                int fd = ::open(p.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
                CHECK(fd >= 0);
                ssize_t wr = ::write(fd, v.data(), v.size());
                CHECK(wr == static_cast<ssize_t>(v.size()));
                ::close(fd);
            };
            write_bin(p_w0, pk0);
            write_bin(p_s0, sc0);
            write_bin(p_w1, pk1);
            write_bin(p_s1, sc1);

            ggml_mlx_shard_entry dio_entries[2]{};
            dio_entries[0] = {0, 4, GGML_TYPE_MLX_NVFP4, nullptr, nullptr, 0.5f,
                              ::open(p_w0.c_str(), O_RDONLY), ::open(p_s0.c_str(), O_RDONLY), 0, 0, 1};
            dio_entries[1] = {4, 4, GGML_TYPE_MLX_MXFP8, nullptr, nullptr, 1.0f,
                              ::open(p_w1.c_str(), O_RDONLY), ::open(p_s1.c_str(), O_RDONLY), 0, 0, 1};
            CHECK(dio_entries[0].weight_fd >= 0 && dio_entries[0].scale_fd >= 0);
            CHECK(dio_entries[1].weight_fd >= 0 && dio_entries[1].scale_fd >= 0);

            ggml_mlx_sharded_table dio_tbl = {K, 8, 2, dio_entries, nullptr, nullptr};
            ggml_init_params gp2 = {ggml_tensor_overhead() * 8, nullptr, true};
            ggml_context* ctx2 = ggml_init(gp2);
            ggml_tensor* T2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_MLX_NVFP4, K, 8);
            T2->mlx_shards = &dio_tbl;

            const int64_t n_rows = 16;
            std::vector<int32_t> ids(static_cast<size_t>(n_rows));
            for (int64_t i = 0; i < n_rows; ++i) ids[static_cast<size_t>(i)] = static_cast<int32_t>(i % 8);
            std::vector<float> out(static_cast<size_t>(n_rows * K), 0.0f);
            const float post_scale = 1.25f;
            ggml_mlx_gather_sharded_rows_f32(T2, ids.data(), n_rows, out.data(), post_scale);

            std::vector<float> ref_row(static_cast<size_t>(K));
            for (int64_t i = 0; i < n_rows; ++i) {
                int32_t r = ids[static_cast<size_t>(i)];
                if (r < 4) {
                    phollama::dequant_mlx_nvfp4_row(pk0.data() + r * (K / 2), sc0.data() + r * (K / 16), 0.5f, ref_row.data(), K);
                } else {
                    phollama::dequant_mlx_mxfp8_row(pk1.data() + (r - 4) * K, sc1.data() + (r - 4) * (K / 32), ref_row.data(), K);
                }
                for (int64_t c = 0; c < K; ++c) {
                    CHECK(std::fabs(out[static_cast<size_t>(i * K + c)] - ref_row[static_cast<size_t>(c)] * post_scale) < 1e-4f);
                }
            }
            CHECK(dio_tbl.row_cache != nullptr);
            std::vector<float> out_hit(static_cast<size_t>(n_rows * K), 0.0f);
            ggml_mlx_gather_sharded_rows_f32(T2, ids.data(), n_rows, out_hit.data(), post_scale);
            for (int64_t i = 0; i < n_rows; ++i) {
                for (int64_t c = 0; c < K; ++c) {
                    CHECK(std::fabs(out_hit[static_cast<size_t>(i * K + c)] - out[static_cast<size_t>(i * K + c)]) < 1e-6f);
                }
            }
            if (dio_tbl.row_cache && dio_tbl.row_cache_free) dio_tbl.row_cache_free(dio_tbl.row_cache);
            ::close(dio_entries[0].weight_fd);
            ::close(dio_entries[0].scale_fd);
            ::close(dio_entries[1].weight_fd);
            ::close(dio_entries[1].scale_fd);
            ggml_free(ctx2);
        }
        if (tbl.row_cache && tbl.row_cache_free) tbl.row_cache_free(tbl.row_cache);
        ggml_free(ctx);
    }

    // 3. Few-Row MMA (ne11 = 1, 2, 5, 8, 12, 16, 32), K-Split (N=48, K=512, M=1), and Expert-Coalesced MUL_MAT_ID
    for (ggml_backend_dev_t dev : devs) {
        const bool is_cpu = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!is_cpu && !backend_dev_supports_mlx_ops(dev)) {
            std::cout << "  (GPU backend '" << ggml_backend_dev_name(dev)
                      << "' does not support native MLX ops; skipping GPU MLX kernel checks)\n";
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!is_cpu && backend == nullptr) continue;
        CHECK(backend != nullptr);

        for (ggml_type wtype : {GGML_TYPE_MLX_NVFP4, GGML_TYPE_MLX_MXFP8}) {
            // Test both K=512, N=48 (triggers ksplit on M=1 and Few-Row MMA RT=1/RT=2 on M=2..16)
            const int64_t K = 512;
            const int64_t N = 48;
            const int ratio = (wtype == GGML_TYPE_MLX_NVFP4) ? 16 : 32;
            const size_t w_row = ggml_row_size(wtype, K);
            const size_t s_row = static_cast<size_t>(K / ratio);
            std::vector<uint8_t> pk(static_cast<size_t>(N) * w_row), sc(static_cast<size_t>(N) * s_row);
            std::mt19937 rng(wtype == GGML_TYPE_MLX_NVFP4 ? 5151u : 6262u);
            for (size_t i = 0; i < pk.size(); ++i) {
                if (wtype == GGML_TYPE_MLX_NVFP4) pk[i] = static_cast<uint8_t>(rng() & 0xFFu);
                else pk[i] = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0u) | ((5 + (rng() % 4)) << 3) | (rng() & 7u));
            }
            for (size_t i = 0; i < sc.size(); ++i) {
                sc[i] = (wtype == GGML_TYPE_MLX_NVFP4)
                            ? static_cast<uint8_t>(((5 + (rng() % 4)) << 3) | (rng() & 7u))
                            : static_cast<uint8_t>(125 + (rng() % 4));
            }
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            for (int64_t r = 0; r < N; ++r) {
                if (wtype == GGML_TYPE_MLX_NVFP4)
                    phollama::dequant_mlx_nvfp4_row(pk.data() + r * w_row, sc.data() + r * s_row, 0.5f, ref_w.data() + r * K, K);
                else
                    phollama::dequant_mlx_mxfp8_row(pk.data() + r * w_row, sc.data() + r * s_row, ref_w.data() + r * K, K);
            }

            for (int64_t M : {int64_t(1), int64_t(2), int64_t(5), int64_t(8), int64_t(12), int64_t(16), int64_t(32)}) {
                ggml_init_params gp = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_2d(ctx, wtype, K, N);
                ggml_tensor* MS = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, static_cast<int64_t>(s_row), N);
                W->mlx_scales = MS;
                ggml_tensor* S = (wtype == GGML_TYPE_MLX_NVFP4) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
                ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                ggml_tensor* Y = S ? ggml_mul_mat_ext(ctx, W, X, S, nullptr) : ggml_mul_mat(ctx, W, X);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, pk.data(), 0, pk.size());
                ggml_backend_tensor_set(MS, sc.data(), 0, sc.size());
                if (S) { float gs = 0.5f; ggml_backend_tensor_set(S, &gs, 0, sizeof(gs)); }
                std::vector<float> x_data(static_cast<size_t>(M * K));
                for (size_t i = 0; i < x_data.size(); ++i) x_data[i] = std::sin(static_cast<float>(i) * 0.09f);
                ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                ggml_backend_graph_compute(backend, gf);
                std::vector<float> got(static_cast<size_t>(M * N));
                ggml_backend_tensor_get(Y, got.data(), 0, got.size() * sizeof(float));
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < K; ++k)
                            acc += static_cast<double>(ref_w[static_cast<size_t>(n * K + k)]) * x_data[static_cast<size_t>(m * K + k)];
                        CHECK(std::fabs(got[static_cast<size_t>(m * N + n)] - static_cast<float>(acc)) < 2e-2f);
                    }
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }

            // Coalesced MoE MUL_MAT_ID with n_tok = 14 (>8 tokens hitting expert 0 -> exercises cb += 8 barrier!)
            {
                const int64_t Km = 128, N_exp = 36, n_exp = 4, n_used = 2, n_tok = 14;
                const size_t wm_row = ggml_row_size(wtype, Km);
                const size_t sm_row = static_cast<size_t>(Km / ratio);
                std::vector<uint8_t> pkm(static_cast<size_t>(n_exp * N_exp) * wm_row), scm(static_cast<size_t>(n_exp * N_exp) * sm_row);
                for (size_t i = 0; i < pkm.size(); ++i)
                    pkm[i] = (wtype == GGML_TYPE_MLX_NVFP4) ? static_cast<uint8_t>(rng() & 0xFFu)
                                                            : static_cast<uint8_t>(((5 + (rng() % 3)) << 3) | (rng() & 7u));
                for (size_t i = 0; i < scm.size(); ++i)
                    scm[i] = (wtype == GGML_TYPE_MLX_NVFP4) ? static_cast<uint8_t>((6 << 3) | (rng() & 3u)) : uint8_t(126);
                std::vector<float> exp_gs = {0.5f, 1.0f, 0.75f, 1.25f};
                std::vector<float> ref_m(static_cast<size_t>(n_exp * N_exp * Km));
                for (int64_t e = 0; e < n_exp; ++e) {
                    for (int64_t r = 0; r < N_exp; ++r) {
                        size_t gr = static_cast<size_t>(e * N_exp + r);
                        if (wtype == GGML_TYPE_MLX_NVFP4)
                            phollama::dequant_mlx_nvfp4_row(pkm.data() + gr * wm_row, scm.data() + gr * sm_row, exp_gs[static_cast<size_t>(e)], ref_m.data() + gr * Km, Km);
                        else
                            phollama::dequant_mlx_mxfp8_row(pkm.data() + gr * wm_row, scm.data() + gr * sm_row, ref_m.data() + gr * Km, Km);
                    }
                }
                ggml_init_params gp = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_3d(ctx, wtype, Km, N_exp, n_exp);
                ggml_tensor* MS = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, static_cast<int64_t>(sm_row), N_exp, n_exp);
                W->mlx_scales = MS;
                ggml_tensor* S = (wtype == GGML_TYPE_MLX_NVFP4) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp) : nullptr;
                ggml_tensor* B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Km, n_used, n_tok);
                ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor* OUT = S ? ggml_mul_mat_id_ext(ctx, W, B, IDS, S, nullptr) : ggml_mul_mat_id(ctx, W, B, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                ggml_build_forward_expand(gf, OUT);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, pkm.data(), 0, pkm.size());
                ggml_backend_tensor_set(MS, scm.data(), 0, scm.size());
                if (S) ggml_backend_tensor_set(S, exp_gs.data(), 0, exp_gs.size() * sizeof(float));
                std::vector<float> b_data(static_cast<size_t>(n_tok * n_used * Km));
                for (size_t i = 0; i < b_data.size(); ++i) b_data[i] = std::cos(static_cast<float>(i) * 0.13f);
                ggml_backend_tensor_set(B, b_data.data(), 0, b_data.size() * sizeof(float));
                std::vector<int32_t> id_data(static_cast<size_t>(n_tok * n_used));
                for (int64_t t = 0; t < n_tok; ++t) {
                    id_data[static_cast<size_t>(t * n_used + 0)] = (t < 11) ? 0 : 1; // 11 tokens routed to expert 0 (>8)!
                    id_data[static_cast<size_t>(t * n_used + 1)] = (t == 0) ? 2 : 3; // 1 token routed to expert 2 (nr1==1 fast path)!
                }
                ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
                ggml_backend_graph_compute(backend, gf);
                std::vector<float> out_id(static_cast<size_t>(n_tok * n_used * N_exp));
                ggml_backend_tensor_get(OUT, out_id.data(), 0, out_id.size() * sizeof(float));
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t u = 0; u < n_used; ++u) {
                        int32_t ex = id_data[static_cast<size_t>(t * n_used + u)];
                        for (int64_t n = 0; n < N_exp; ++n) {
                            double acc = 0.0;
                            const float* wrow = ref_m.data() + (ex * N_exp + n) * Km;
                            const float* brow = b_data.data() + (t * n_used + u) * Km;
                            for (int64_t k = 0; k < Km; ++k) acc += static_cast<double>(wrow[k]) * brow[k];
                            CHECK(std::fabs(out_id[static_cast<size_t>((t * n_used + u) * N_exp + n)] - static_cast<float>(acc)) < 2e-2f);
                        }
                    }
                }
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
        }

        // Standard GGML Quant Coalesced MoE MUL_MAT_ID (Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, F16) with n_tok = 10
        for (ggml_type qtype : {GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
            const int64_t Km = 256, N_exp = 36, n_exp = 4, n_used = 2, n_tok = 10;
            std::vector<float> src_f32(static_cast<size_t>(n_exp * N_exp * Km));
            for (size_t i = 0; i < src_f32.size(); ++i) src_f32[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.5f;
            const size_t qrow_bytes = ggml_row_size(qtype, Km);
            std::vector<uint8_t> qbytes(static_cast<size_t>(n_exp * N_exp) * qrow_bytes);
            std::vector<float> ref_deq(src_f32.size());
            const auto* traits = ggml_get_type_traits(qtype);
            const auto* traits_cpu = ggml_get_type_traits_cpu(qtype);
            CHECK(traits != nullptr && traits_cpu != nullptr && traits_cpu->from_float != nullptr && traits->to_float != nullptr);
            for (int64_t r = 0; r < n_exp * N_exp; ++r) {
                traits_cpu->from_float(src_f32.data() + r * Km, qbytes.data() + static_cast<size_t>(r) * qrow_bytes, Km);
                traits->to_float(qbytes.data() + static_cast<size_t>(r) * qrow_bytes, ref_deq.data() + r * Km, Km);
            }

            ggml_init_params gp = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
            ggml_context* ctx = ggml_init(gp);
            ggml_tensor* W = ggml_new_tensor_3d(ctx, qtype, Km, N_exp, n_exp);
            ggml_tensor* B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Km, n_used, n_tok);
            ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor* OUT = ggml_mul_mat_id(ctx, W, B, IDS);
            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(gf, OUT);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            CHECK(buf != nullptr);
            ggml_backend_tensor_set(W, qbytes.data(), 0, qbytes.size());
            std::vector<float> b_data(static_cast<size_t>(n_tok * n_used * Km));
            for (size_t i = 0; i < b_data.size(); ++i) b_data[i] = std::cos(static_cast<float>(i) * 0.07f);
            ggml_backend_tensor_set(B, b_data.data(), 0, b_data.size() * sizeof(float));
            std::vector<int32_t> id_data(static_cast<size_t>(n_tok * n_used));
            for (int64_t t = 0; t < n_tok; ++t) {
                id_data[static_cast<size_t>(t * n_used + 0)] = (t < 9) ? 0 : 1; // 9 tokens on expert 0 (>8)!
                id_data[static_cast<size_t>(t * n_used + 1)] = (t == 0) ? 2 : 3;
            }
            ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
            ggml_backend_graph_compute(backend, gf);
            std::vector<float> got(static_cast<size_t>(n_tok * n_used * N_exp));
            ggml_backend_tensor_get(OUT, got.data(), 0, got.size() * sizeof(float));
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    int32_t ex = id_data[static_cast<size_t>(t * n_used + u)];
                    for (int64_t n = 0; n < N_exp; ++n) {
                        double acc = 0.0;
                        const float* wrow = ref_deq.data() + (ex * N_exp + n) * Km;
                        const float* brow = b_data.data() + (t * n_used + u) * Km;
                        for (int64_t k = 0; k < Km; ++k) acc += static_cast<double>(wrow[k]) * brow[k];
                        CHECK(std::fabs(got[static_cast<size_t>((t * n_used + u) * N_exp + n)] - static_cast<float>(acc)) < 5e-2f);
                    }
                }
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        ggml_backend_free(backend);
    }

    // 4. Default-ON O(1) Rolling-Hash N-gram Speculative Decoding bit-exactness vs --no-spec-ngram
    {
        std::string gpath = tmp_dir + "/default-spec.gguf";
        create_toy_gguf_llama_model(gpath, 717);
        phollama::EngineLoadOptions def_opts;
        CHECK(def_opts.spec_ngram == true);
        CHECK(def_opts.spec_draft_max == 12);
        def_opts.context_size = 512;
        def_opts.n_parallel = 1;
        auto def_eng = phollama::load_engine(gpath, def_opts);

        phollama::EngineLoadOptions off_opts = def_opts;
        off_opts.spec_ngram = false;
        auto off_eng = phollama::load_engine(gpath, off_opts);

        phollama::SamplingParams sp;
        sp.temperature = 0.0f;
        sp.max_tokens = 20;
        auto p0 = off_eng->tokenize("STRUCT_PATTERN:", true);
        auto r0 = off_eng->generate(p0, sp);
        std::vector<uint32_t> seeded = p0;
        seeded.insert(seeded.end(), r0.token_ids.begin(), r0.token_ids.end());
        auto tail = off_eng->tokenize("\nRepeat STRUCT_PATTERN:", false);
        seeded.insert(seeded.end(), tail.begin(), tail.end());

        auto ref_out = off_eng->generate(seeded, sp);
        auto spec_out = def_eng->generate(seeded, sp);
        CHECK(spec_out.stats.drafted_tokens > 0);
        CHECK(spec_out.token_ids == ref_out.token_ids);

        // 5. Stochastic speculative decoding (`temperature = 0.7f, top_k = 40, top_p = 0.9f`) with N-gram & companion draft
        phollama::SamplingParams stoch_sp;
        stoch_sp.temperature = 0.7f;
        stoch_sp.top_k = 40;
        stoch_sp.top_p = 0.9f;
        stoch_sp.max_tokens = 24;
        stoch_sp.seed = 42;
        auto stoch_ng_res = def_eng->generate(seeded, stoch_sp);
        CHECK(stoch_ng_res.token_ids.size() == 24);
        CHECK(!stoch_ng_res.text.empty());

        phollama::EngineLoadOptions draft_opts = off_opts;
        draft_opts.draft_model_path = gpath;
        draft_opts.spec_ngram = false;
        draft_opts.spec_draft_max = 4;
        auto stoch_draft_eng = phollama::load_engine(gpath, draft_opts);
        auto stoch_draft_res = stoch_draft_eng->generate(p0, stoch_sp);
        CHECK(stoch_draft_res.token_ids.size() == 24);
        CHECK(stoch_draft_res.stats.drafted_tokens > 0);
        CHECK(stoch_draft_res.stats.accepted_draft_tokens > 0);
    }

    // 6. Metal vs CPU Q2_K MUL_MAT & MUL_MAT_ID (nb == 2 specialized + nb == 8 paths)
    const char* metal_test_gpu_name = (gpu_dev != nullptr) ? ggml_backend_dev_name(gpu_dev) : nullptr;
    const bool metal_test_is_metal = metal_test_gpu_name != nullptr && std::strstr(metal_test_gpu_name, "MTL") != nullptr;
    if (gpu_dev != nullptr && !metal_test_is_metal) {
        std::printf("  (GPU backend '%s' is not Metal; skipping Metal-specific custom kernel checks)\n",
                    metal_test_gpu_name ? metal_test_gpu_name : "unknown");
    }
    if (metal_test_is_metal) {
        ggml_backend_t cpu_be = ggml_backend_dev_init(cpu_dev, nullptr);
        ggml_backend_t gpu_be = ggml_backend_dev_init(gpu_dev, nullptr);
        CHECK(cpu_be != nullptr && gpu_be != nullptr);
        ggml_quantize_init(GGML_TYPE_Q2_K);

        auto run_q2k_mm = [&](int64_t K, int64_t N) {
            const size_t q_row = ggml_row_size(GGML_TYPE_Q2_K, K);
            std::vector<float> wf(static_cast<size_t>(N * K));
            std::vector<float> xv(static_cast<size_t>(K));
            std::vector<float> imat(static_cast<size_t>(K), 1.0f);
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.4f;
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(static_cast<float>(i) * 0.051f) * 0.5f;
            std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
            const size_t written = ggml_quantize_chunk(GGML_TYPE_Q2_K, wf.data(), wq.data(), 0, N, K, imat.data());
            CHECK(written == wq.size());

            auto eval_be = [&](ggml_backend_t be) {
                ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_K, K, N);
                ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
                ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_graph_compute(be, gf);
                std::vector<float> out(static_cast<size_t>(N));
                ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto cpu_out = eval_be(cpu_be);
            auto gpu_out = eval_be(gpu_be);
            const auto* q2_traits = ggml_get_type_traits(GGML_TYPE_Q2_K);
            CHECK(q2_traits != nullptr && q2_traits->to_float != nullptr);
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            for (int64_t r = 0; r < N; ++r) {
                q2_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
            }
            for (int64_t i = 0; i < N; ++i) {
                double acc = 0.0;
                const float* wrow = ref_w.data() + static_cast<size_t>(i * K);
                for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * xv[static_cast<size_t>(k)];
                const float ref = static_cast<float>(acc);
                const float gdiff = std::fabs(gpu_out[static_cast<size_t>(i)] - ref);
                if (gdiff >= 2e-3f) {
                    std::fprintf(stderr, "Q2_K Metal mismatch K=%lld N=%lld i=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                 static_cast<long long>(K), static_cast<long long>(N), static_cast<long long>(i),
                                 ref, gpu_out[static_cast<size_t>(i)], cpu_out[static_cast<size_t>(i)], gdiff);
                }
                CHECK(gdiff < 2e-3f);
                CHECK(std::fabs(cpu_out[static_cast<size_t>(i)] - ref) < 3e-2f);
            }
        };
        run_q2k_mm(512, 257);
        run_q2k_mm(2048, 128);

        // MUL_MAT_ID Q2_K at K=512 (nb==2) and K=2048 (nb==8)
        for (int64_t K : {int64_t(512), int64_t(2048)}) {
            const int64_t N = 256, n_exp = 4, n_used = 2;
            const size_t q_row = ggml_row_size(GGML_TYPE_Q2_K, K);
            std::vector<float> wf(static_cast<size_t>(n_exp * N * K));
            std::vector<float> bv(static_cast<size_t>(n_used * K));
            std::vector<float> imat(static_cast<size_t>(K), 1.0f);
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.029f) * 0.35f;
            for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::cos(static_cast<float>(i) * 0.043f) * 0.5f;
            std::vector<uint8_t> wq(static_cast<size_t>(n_exp * N) * q_row);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q2_K, wf.data(), wq.data(), 0, n_exp * N, K, imat.data()) == wq.size());
            std::vector<int32_t> ids = {2, 1};

            auto eval_id = [&](ggml_backend_t be) {
                ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, n_exp);
                ggml_tensor* B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, 1);
                ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
                ggml_tensor* OUT = ggml_mul_mat_id(ctx, W, B, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
                ggml_build_forward_expand(gf, OUT);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                ggml_backend_tensor_set(B, bv.data(), 0, bv.size() * sizeof(float));
                ggml_backend_tensor_set(IDS, ids.data(), 0, ids.size() * sizeof(int32_t));
                ggml_backend_graph_compute(be, gf);
                std::vector<float> out(static_cast<size_t>(n_used * N));
                ggml_backend_tensor_get(OUT, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto cpu_out = eval_id(cpu_be);
            auto gpu_out = eval_id(gpu_be);
            const auto* q2_traits = ggml_get_type_traits(GGML_TYPE_Q2_K);
            CHECK(q2_traits != nullptr && q2_traits->to_float != nullptr);
            std::vector<float> ref_w(static_cast<size_t>(n_exp * N * K));
            for (int64_t r = 0; r < n_exp * N; ++r) {
                q2_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
            }
            for (int64_t u = 0; u < n_used; ++u) {
                const int32_t ex = ids[static_cast<size_t>(u)];
                for (int64_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    const float* wrow = ref_w.data() + static_cast<size_t>((ex * N + n) * K);
                    const float* brow = bv.data() + static_cast<size_t>(u * K);
                    for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * brow[k];
                    const float ref = static_cast<float>(acc);
                    const size_t idx = static_cast<size_t>(u * N + n);
                    CHECK(std::fabs(gpu_out[idx] - ref) < 1e-3f);
                    CHECK(std::fabs(cpu_out[idx] - ref) < 3e-2f);
                }
            }
        }

        // Zero-barrier L1-dedup MUL_MAT_ID Q2_K at (K=512, N=1024, nb==2), (K=2048, N=1024, nb==8), and (K=1024, N=64, nb==4) for ne20=8, ne21=1..4 with shared experts & -1 padding
        for (const auto& cfg : {std::pair<int64_t, int64_t>{512, 1024}, std::pair<int64_t, int64_t>{2048, 1024}, std::pair<int64_t, int64_t>{1024, 64}}) {
            const int64_t K = cfg.first, N = cfg.second, n_exp = 10, n_used = 8;
            const size_t q_row = ggml_row_size(GGML_TYPE_Q2_K, K);
            std::vector<float> wf(static_cast<size_t>(n_exp * N * K));
            std::vector<float> imat(static_cast<size_t>(K), 1.0f);
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.023f) * 0.35f;
            std::vector<uint8_t> wq(static_cast<size_t>(n_exp * N) * q_row);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q2_K, wf.data(), wq.data(), 0, n_exp * N, K, imat.data()) == wq.size());

            for (int64_t n_tok : {int64_t(1), int64_t(2), int64_t(3), int64_t(4)}) {
                std::vector<float> bv(static_cast<size_t>(n_tok * n_used * K));
                for (size_t i = 0; i < bv.size(); ++i) bv[i] = std::cos(static_cast<float>(i) * 0.041f) * 0.45f;
                std::vector<int32_t> ids(static_cast<size_t>(n_tok * n_used));
                for (int64_t t = 0; t < n_tok; ++t) {
                    ids[t * n_used + 0] = 2; // shared across all tokens
                    ids[t * n_used + 1] = (t % 2 == 0) ? 5 : 1;
                    ids[t * n_used + 2] = (t == 1) ? -1 : 3; // test -1 padding path
                    ids[t * n_used + 3] = 7;
                    ids[t * n_used + 4] = 0;
                    ids[t * n_used + 5] = (t == 3) ? 8 : 4;
                    ids[t * n_used + 6] = 6;
                    ids[t * n_used + 7] = (t == 2) ? -1 : ((t == 1) ? 2 : 9); // expert 2 appears 5 times (rank % 3 & rank % 4 chunking) + -1 padding
                }
                auto eval_grp = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, n_exp);
                    ggml_tensor* B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
                    ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                    ggml_tensor* OUT = ggml_mul_mat_id(ctx, W, B, IDS);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
                    ggml_build_forward_expand(gf, OUT);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(B, bv.data(), 0, bv.size() * sizeof(float));
                    ggml_backend_tensor_set(IDS, ids.data(), 0, ids.size() * sizeof(int32_t));
                    ggml_backend_graph_compute(be, gf);
                    std::vector<float> out(static_cast<size_t>(n_tok * n_used * N));
                    ggml_backend_tensor_get(OUT, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_grp(cpu_be);
                auto gpu_out = eval_grp(gpu_be);
                const auto* q2_traits = ggml_get_type_traits(GGML_TYPE_Q2_K);
                std::vector<float> ref_w(static_cast<size_t>(n_exp * N * K));
                for (int64_t r = 0; r < n_exp * N; ++r) {
                    q2_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
                }
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t u = 0; u < n_used; ++u) {
                        const int32_t ex = ids[static_cast<size_t>(t * n_used + u)];
                        for (int64_t n = 0; n < N; ++n) {
                            const size_t oidx = static_cast<size_t>((t * n_used + u) * N + n);
                            if (ex < 0) {
                                CHECK(gpu_out[oidx] == 0.0f);
                            } else {
                                double acc = 0.0;
                                const float* wrow = ref_w.data() + static_cast<size_t>((ex * N + n) * K);
                                const float* brow = bv.data() + static_cast<size_t>((t * n_used + u) * K);
                                for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * brow[k];
                                CHECK(std::fabs(gpu_out[oidx] - static_cast<float>(acc)) < 1e-3f);
                                CHECK(std::fabs(gpu_out[oidx] - cpu_out[oidx]) < 4e-2f);
                            }
                        }
                    }
                }
            }
        }

        // 7. Metal vs CPU Q4_0 MUL_MAT: nb==8 (256x513), ksplit odd-N (8192x259), ksplit (2048x512), standard (2048x1024)
        ggml_quantize_init(GGML_TYPE_Q4_0);
        auto run_q40_mm = [&](int64_t K, int64_t N, int64_t M) {
            const size_t q_row = ggml_row_size(GGML_TYPE_Q4_0, K);
            std::vector<float> wf(static_cast<size_t>(N * K));
            std::vector<float> xv(static_cast<size_t>(M * K));
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.35f;
            for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(static_cast<float>(i) * 0.047f) * 0.4f;
            std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq.data(), 0, N, K, nullptr) == wq.size());

            auto eval_be = [&](ggml_backend_t be) {
                ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
                ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_graph_compute(be, gf);
                std::vector<float> out(static_cast<size_t>(M * N));
                ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto cpu_out = eval_be(cpu_be);
            auto gpu_out = eval_be(gpu_be);
            const auto* q4_traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
            CHECK(q4_traits != nullptr && q4_traits->to_float != nullptr);
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            for (int64_t r = 0; r < N; ++r) {
                q4_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
            }
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t i = 0; i < N; ++i) {
                    double acc = 0.0;
                    const float* wrow = ref_w.data() + static_cast<size_t>(i * K);
                    const float* xrow = xv.data() + static_cast<size_t>(m * K);
                    for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * xrow[static_cast<size_t>(k)];
                    const float ref = static_cast<float>(acc);
                    const size_t idx = static_cast<size_t>(m * N + i);
                    const float gdiff = std::fabs(gpu_out[idx] - ref);
                    if (gdiff >= 2e-3f) {
                        std::fprintf(stderr, "Q4_0 Metal mismatch K=%lld N=%lld M=%lld i=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                     static_cast<long long>(K), static_cast<long long>(N), static_cast<long long>(M), static_cast<long long>(i),
                                     ref, gpu_out[idx], cpu_out[idx], gdiff);
                    }
                    CHECK(gdiff < 2e-3f);
                    CHECK(std::fabs(cpu_out[idx] - ref) < 1e-1f);
                }
            }
        };
        for (int64_t M : {int64_t(1), int64_t(2), int64_t(3), int64_t(4)}) {
            run_q40_mm(256, 1024, M);
            run_q40_mm(256, 2048, M);
            run_q40_mm(4096, 64, M);
            run_q40_mm(2048, 64, M);
            run_q40_mm(2048, 1024, M);
            run_q40_mm(8192, 260, M);
        }
        run_q40_mm(256, 513, 1);
        run_q40_mm(8192, 259, 1);
        run_q40_mm(2048, 512, 1);
        run_q40_mm(2048, 1024, 1);

        // 8. Metal vs CPU GGML_OP_DSV4_HC_POST gated mode (comb == nullptr and comb != nullptr)
        for (bool use_comb : {false, true}) {
            const int64_t n_embd = 67, hc = 4, n_tok = 3;
            std::vector<float> x_d(static_cast<size_t>(n_embd * n_tok));
            std::vector<float> r_d(static_cast<size_t>(n_embd * hc * n_tok));
            std::vector<float> p_d(static_cast<size_t>(hc * n_tok));
            std::vector<float> p_manual(static_cast<size_t>(hc * n_tok));
            std::vector<float> c_d(static_cast<size_t>(hc * hc * n_tok));
            for (size_t i = 0; i < x_d.size(); ++i) x_d[i] = std::sin(static_cast<float>(i) * 0.21f);
            for (size_t i = 0; i < r_d.size(); ++i) r_d[i] = std::cos(static_cast<float>(i) * 0.17f);
            for (size_t i = 0; i < p_d.size(); ++i) {
                p_d[i] = -1.5f + 0.35f * static_cast<float>(i);
                p_manual[i] = 2.0f / (1.0f + std::exp(-p_d[i]));
            }
            for (size_t i = 0; i < c_d.size(); ++i) c_d[i] = 0.2f * std::sin(static_cast<float>(i) * 0.3f);

            auto eval_hc = [&](ggml_backend_t be, bool gated, const std::vector<float>& post_vals) {
                ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tok);
                ggml_tensor* R = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tok);
                ggml_tensor* P = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tok);
                ggml_tensor* C = use_comb ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tok) : nullptr;
                ggml_tensor* Y = gated
                    ? ggml_dsv4_hc_post_gated(ctx, X, R, P, C)
                    : ggml_dsv4_hc_post(ctx, X, R, P, C);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(X, x_d.data(), 0, x_d.size() * sizeof(float));
                ggml_backend_tensor_set(R, r_d.data(), 0, r_d.size() * sizeof(float));
                ggml_backend_tensor_set(P, post_vals.data(), 0, post_vals.size() * sizeof(float));
                if (C) ggml_backend_tensor_set(C, c_d.data(), 0, c_d.size() * sizeof(float));
                ggml_backend_graph_compute(be, gf);
                std::vector<float> out(static_cast<size_t>(n_embd * hc * n_tok));
                ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto ref_out = eval_hc(cpu_be, false, p_manual);
            auto cpu_gated = eval_hc(cpu_be, true, p_d);
            auto gpu_gated = eval_hc(gpu_be, true, p_d);
            for (size_t i = 0; i < ref_out.size(); ++i) {
                CHECK(std::fabs(cpu_gated[i] - ref_out[i]) < 1e-4f);
                CHECK(std::fabs(gpu_gated[i] - ref_out[i]) < 1e-4f);
            }
        }

        // 8B. Metal vs CPU SSM_CONV packed (nc=4, ne01=256, ne1=1,2,4) with and without SiLU
        for (int64_t n_tok : {int64_t(1), int64_t(2), int64_t(4)}) {
            const int64_t nc = 4, d_conv = 256, ncols = nc - 1 + n_tok;
            std::vector<float> s_d(static_cast<size_t>(ncols * d_conv));
            std::vector<float> c_d(static_cast<size_t>(nc * d_conv));
            for (size_t i = 0; i < s_d.size(); ++i) s_d[i] = std::sin(static_cast<float>(i) * 0.13f);
            for (size_t i = 0; i < c_d.size(); ++i) c_d[i] = std::cos(static_cast<float>(i) * 0.19f) * 0.5f;

            for (bool with_silu : {false, true}) {
                auto eval_ssm = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* S = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ncols, d_conv, 1);
                    ggml_tensor* C = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, d_conv);
                    ggml_tensor* Y = ggml_ssm_conv(ctx, S, C);
                    if (with_silu) Y = ggml_silu(ctx, Y);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(S, s_d.data(), 0, s_d.size() * sizeof(float));
                    ggml_backend_tensor_set(C, c_d.data(), 0, c_d.size() * sizeof(float));
                    ggml_backend_graph_compute(be, gf);
                    std::vector<float> out(static_cast<size_t>(d_conv * n_tok));
                    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_ssm(cpu_be);
                auto gpu_out = eval_ssm(gpu_be);
                for (size_t i = 0; i < cpu_out.size(); ++i) {
                    CHECK(std::fabs(gpu_out[i] - cpu_out[i]) < 1e-3f);
                }
            }
        }

        // 8C. Metal vs CPU tiled small transpose (CONT 5x8192) & float4 copy (CPY 8192x5)
        {
            const int64_t ch = 8192, rows = 5;
            std::vector<float> src_d(static_cast<size_t>(ch * rows));
            for (size_t i = 0; i < src_d.size(); ++i) src_d[i] = std::sin(static_cast<float>(i) * 0.017f) * 2.5f;

            auto eval_cpy_cont = [&](ggml_backend_t be, bool transpose_cont) {
                ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* S = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, rows);
                ggml_tensor* D = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch, rows);
                ggml_tensor* Y = transpose_cont
                    ? ggml_cont(ctx, ggml_transpose(ctx, S))
                    : ggml_cpy(ctx, S, D);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(S, src_d.data(), 0, src_d.size() * sizeof(float));
                ggml_backend_graph_compute(be, gf);
                std::vector<float> out(static_cast<size_t>(ch * rows));
                ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            for (bool tcont : {false, true}) {
                auto cpu_out = eval_cpy_cont(cpu_be, tcont);
                auto gpu_out = eval_cpy_cont(gpu_be, tcont);
                for (size_t i = 0; i < cpu_out.size(); ++i) {
                    CHECK(gpu_out[i] == cpu_out[i]);
                }
            }
        }

        // 8D. Metal vs CPU SIGMOID_MUL fusion (same-shape both orders + broadcast [1, T])
        for (int64_t n_tok : {int64_t(1), int64_t(2), int64_t(4)}) {
            const int64_t D = 2048;
            std::vector<float> x_d(static_cast<size_t>(D * n_tok));
            for (size_t i = 0; i < x_d.size(); ++i) x_d[i] = std::sin(static_cast<float>(i) * 0.071f) * 1.5f;

            for (int mode = 0; mode < 3; ++mode) {
                const int64_t g0 = (mode == 2) ? 1 : D;
                std::vector<float> g_d(static_cast<size_t>(g0 * n_tok));
                for (size_t i = 0; i < g_d.size(); ++i) g_d[i] = std::cos(static_cast<float>(i) * 0.113f) * 2.0f;

                auto eval_sig_mul = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, n_tok);
                    ggml_tensor* G = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g0, n_tok);
                    ggml_tensor* S = ggml_sigmoid(ctx, G);
                    ggml_tensor* Y = (mode == 1) ? ggml_mul(ctx, S, X) : ggml_mul(ctx, X, S);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(X, x_d.data(), 0, x_d.size() * sizeof(float));
                    ggml_backend_tensor_set(G, g_d.data(), 0, g_d.size() * sizeof(float));
                    ggml_backend_graph_compute(be, gf);
                    std::vector<float> out(static_cast<size_t>(D * n_tok));
                    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_sig_mul(cpu_be);
                auto gpu_out = eval_sig_mul(gpu_be);
                for (size_t i = 0; i < cpu_out.size(); ++i) {
                    CHECK(std::fabs(gpu_out[i] - cpu_out[i]) < 2e-3f);
                }
            }
        }

        // 8E. Metal vs CPU MUL_MAT_SCALE fusion (Q4_0 8192x260 & 2048x256, M=1..4, scale=0.25f)
        for (const auto& shp : std::vector<std::pair<int64_t, int64_t>>{{8192, 260}, {2048, 256}}) {
            const int64_t K = shp.first;
            const int64_t N = shp.second;
            const size_t q_row = ggml_row_size(GGML_TYPE_Q4_0, K);
            std::vector<float> wf(static_cast<size_t>(N * K));
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.029f) * 0.35f;
            std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq.data(), 0, N, K, nullptr) == wq.size());

            for (int64_t M = 1; M <= 4; ++M) {
                std::vector<float> xv(static_cast<size_t>(M * K));
                for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(static_cast<float>(i) * 0.053f) * 0.4f;
                auto eval_mm_scale = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
                    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* Y = ggml_scale(ctx, ggml_mul_mat(ctx, W, X), 0.25f);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                    ggml_backend_graph_compute(be, gf);
                    std::vector<float> out(static_cast<size_t>(M * N));
                    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_mm_scale(cpu_be);
                auto gpu_out = eval_mm_scale(gpu_be);
                const auto* q4_traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
                std::vector<float> ref_w(static_cast<size_t>(N * K));
                for (int64_t r = 0; r < N; ++r) {
                    q4_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
                }
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t i = 0; i < N; ++i) {
                        double acc = 0.0;
                        const float* wrow = ref_w.data() + static_cast<size_t>(i * K);
                        const float* xrow = xv.data() + static_cast<size_t>(m * K);
                        for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(wrow[k]) * xrow[static_cast<size_t>(k)];
                        const float ref = static_cast<float>(acc * 0.25);
                        const size_t idx = static_cast<size_t>(m * N + i);
                        const float gdiff = std::fabs(gpu_out[idx] - ref);
                        if (gdiff >= 2e-3f) {
                            std::fprintf(stderr, "MUL_MAT_SCALE mismatch K=%lld N=%lld M=%lld i=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                         static_cast<long long>(K), static_cast<long long>(N), static_cast<long long>(M), static_cast<long long>(i),
                                         ref, gpu_out[idx], cpu_out[idx], gdiff);
                        }
                        CHECK(gdiff < 2e-3f);
                        CHECK(std::fabs(cpu_out[idx] - ref) < 1e-1f);
                    }
                }
            }
        }

        // 8F. Metal vs CPU MUL_MAT_HC_PRE & SILU_MUL_MAT_HC_PRE fusion (contiguous & strided [256, T] view inside [260, T])
        {
            const int64_t K = 256, n_embd = 2048, hc = 4, N = n_embd * hc, lo_stride = 260;
            const size_t q_row = ggml_row_size(GGML_TYPE_Q4_0, K);
            std::vector<float> wf(static_cast<size_t>(N * K));
            for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.35f;
            std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq.data(), 0, N, K, nullptr) == wq.size());
            const auto* q4_traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            for (int64_t r = 0; r < N; ++r) {
                q4_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
            }

            for (int64_t M = 1; M <= 4; ++M) {
                std::vector<float> xv(static_cast<size_t>(n_embd * hc * M));
                for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::sin(static_cast<float>(i) * 0.019f) * 0.7f;
                for (bool strided : {false, true}) {
                    for (bool with_silu : {false, true}) {
                        const int64_t lo_cols = strided ? lo_stride : K;
                        std::vector<float> lv(static_cast<size_t>(lo_cols * M));
                        for (size_t i = 0; i < lv.size(); ++i) lv[i] = std::cos(static_cast<float>(i) * 0.061f) * 0.9f;

                        auto eval_hc_fused = [&](ggml_backend_t be) {
                            ggml_init_params gp = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
                            ggml_context* ctx = ggml_init(gp);
                            ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
                            ggml_tensor* L_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, lo_cols, M);
                            ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, M);
                            ggml_tensor* L = strided ? ggml_view_2d(ctx, L_raw, K, M, L_raw->nb[1], 0) : L_raw;
                            ggml_tensor* S = with_silu ? ggml_silu(ctx, L) : L;
                            ggml_tensor* G = ggml_mul_mat(ctx, W, S);
                            ggml_tensor* G3 = ggml_reshape_3d(ctx, G, n_embd, hc, M);
                            ggml_tensor* Y = ggml_dsv4_hc_pre_gated(ctx, X, G3, 0.25f);
                            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                            ggml_build_forward_expand(gf, Y);
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                            CHECK(buf != nullptr);
                            ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                            ggml_backend_tensor_set(L_raw, lv.data(), 0, lv.size() * sizeof(float));
                            ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                            ggml_backend_graph_compute(be, gf);
                            std::vector<float> out(static_cast<size_t>(n_embd * M));
                            ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                            return out;
                        };
                        auto cpu_out = eval_hc_fused(cpu_be);
                        auto gpu_out = eval_hc_fused(gpu_be);
                        for (int64_t t = 0; t < M; ++t) {
                            for (int64_t r0 = 0; r0 < n_embd; ++r0) {
                                double hc_sum = 0.0;
                                for (int64_t ih = 0; ih < hc; ++ih) {
                                    double acc = 0.0;
                                    const float* wrow = ref_w.data() + static_cast<size_t>((ih * n_embd + r0) * K);
                                    for (int64_t k = 0; k < K; ++k) {
                                        double v = lv[static_cast<size_t>(t * lo_cols + k)];
                                        if (with_silu) v = v / (1.0 + std::exp(-v));
                                        acc += static_cast<double>(wrow[k]) * v;
                                    }
                                    double g = 1.0 / (1.0 + std::exp(-acc));
                                    double xval = xv[static_cast<size_t>((t * hc + ih) * n_embd + r0)];
                                    hc_sum += xval * g;
                                }
                                const float ref = static_cast<float>(hc_sum * 0.25);
                                const size_t idx = static_cast<size_t>(t * n_embd + r0);
                                const float gdiff = std::fabs(gpu_out[idx] - ref);
                                if (gdiff >= 2e-3f) {
                                    std::fprintf(stderr, "HC_PRE mismatch M=%lld strided=%d silu=%d t=%lld r0=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                                 static_cast<long long>(M), strided ? 1 : 0, with_silu ? 1 : 0,
                                                 static_cast<long long>(t), static_cast<long long>(r0),
                                                 ref, gpu_out[idx], cpu_out[idx], gdiff);
                                }
                                CHECK(gdiff < 2e-3f);
                                CHECK(std::fabs(cpu_out[idx] - ref) < 1e-1f);
                            }
                        }
                    }
                }
            }
        }

        // 8G. Metal vs CPU SHARED_EXPERT_GATE fusion (MUL_MAT [K, 1] x [K, M] -> SIGMOID -> MUL(shexp) -> ADD(moe))
        {
            const int64_t K = 2048;
            std::vector<float> wv(static_cast<size_t>(K));
            for (int64_t i = 0; i < K; ++i) wv[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.043f) * 0.25f;

            for (int64_t M = 1; M <= 4; ++M) {
                std::vector<float> xv(static_cast<size_t>(K * M));
                std::vector<float> sv(static_cast<size_t>(K * M));
                std::vector<float> mv(static_cast<size_t>(K * M));
                for (size_t i = 0; i < xv.size(); ++i) {
                    xv[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.8f;
                    sv[i] = std::sin(static_cast<float>(i) * 0.029f) * 1.1f;
                    mv[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.6f;
                }

                auto eval_sh_gate = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);
                    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* S = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* E = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* sg = ggml_sigmoid(ctx, ggml_mul_mat(ctx, W, X));
                    ggml_tensor* Y = ggml_add(ctx, E, ggml_mul(ctx, S, sg));
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, wv.data(), 0, wv.size() * sizeof(float));
                    ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                    ggml_backend_tensor_set(S, sv.data(), 0, sv.size() * sizeof(float));
                    ggml_backend_tensor_set(E, mv.data(), 0, mv.size() * sizeof(float));
                    ggml_backend_graph_compute(be, gf);
                    std::vector<float> out(static_cast<size_t>(K * M));
                    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_sh_gate(cpu_be);
                auto gpu_out = eval_sh_gate(gpu_be);
                for (int64_t t = 0; t < M; ++t) {
                    double dot = 0.0;
                    for (int64_t j = 0; j < K; ++j) {
                        dot += static_cast<double>(wv[static_cast<size_t>(j)]) * xv[static_cast<size_t>(t * K + j)];
                    }
                    const double g = 1.0 / (1.0 + std::exp(-dot));
                    for (int64_t j = 0; j < K; ++j) {
                        const size_t idx = static_cast<size_t>(t * K + j);
                        const float ref = static_cast<float>(static_cast<double>(sv[idx]) * g + static_cast<double>(mv[idx]));
                        const float gdiff = std::fabs(gpu_out[idx] - ref);
                        if (gdiff >= 1e-4f) {
                            std::fprintf(stderr, "SHARED_EXPERT_GATE mismatch M=%lld t=%lld j=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                         static_cast<long long>(M), static_cast<long long>(t), static_cast<long long>(j),
                                         ref, gpu_out[idx], cpu_out[idx], gdiff);
                        }
                        CHECK(gdiff < 1e-4f);
                        CHECK(std::fabs(cpu_out[idx] - ref) < 1e-4f);
                    }
                }
            }
        }

        // 8H. Metal vs CPU CPY_4 fusion (DeltaNet store_inputs shape + disjoint view offsets)
        {
            const int64_t M = 2;
            const int64_t n_pend = 15;
            auto make_vals = [](size_t n, float seed) {
                std::vector<float> v(n);
                for (size_t i = 0; i < n; ++i) {
                    v[i] = std::sin(static_cast<float>(i) * 0.037f + seed) * 2.5f;
                }
                return v;
            };
            auto k_vals  = make_vals(static_cast<size_t>(128 * 16 * M), 0.1f);
            auto v_vals  = make_vals(static_cast<size_t>(128 * 32 * M), 0.7f);
            auto g_vals  = make_vals(static_cast<size_t>(1   * 32 * M), 1.3f);
            auto b_vals  = make_vals(static_cast<size_t>(1   * 32 * M), 2.1f);

            struct Cpy4Res {
                std::vector<float> dk;
                std::vector<float> dv;
                std::vector<float> dgb;
            };
            auto eval_cpy4 = [&](ggml_backend_t be) {
                ggml_init_params gp = {ggml_tensor_overhead() * 48 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                // Non-contiguous interleaved k/v source tensor to exercise sb1/sb2 strides
                ggml_tensor* k_full = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 24, M + 1, 1);
                ggml_tensor* v_raw  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 32, M + 1, 1);
                ggml_tensor* g_raw  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   32, M + 1, 1);
                ggml_tensor* b_raw  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   32, M + 1, 1);

                ggml_tensor* dk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 16, n_pend, 1);
                ggml_tensor* dv  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 32, n_pend, 1);
                ggml_tensor* dgb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   32, 2 * n_pend, 1);

                ggml_tensor* k_st = ggml_view_4d(ctx, k_full, 128, 16, M, 1, k_full->nb[1], k_full->nb[2], k_full->nb[3], 0);
                ggml_tensor* v_st = ggml_view_4d(ctx, v_raw,  128, 32, M, 1, v_raw->nb[1],  v_raw->nb[2],  v_raw->nb[3],  0);
                ggml_tensor* g_st = ggml_view_4d(ctx, g_raw,  1,   32, M, 1, g_raw->nb[1],  g_raw->nb[2],  g_raw->nb[3],  0);
                ggml_tensor* b_st = ggml_view_4d(ctx, b_raw,  1,   32, M, 1, b_raw->nb[1],  b_raw->nb[2],  b_raw->nb[3],  0);

                ggml_tensor* dst_k = ggml_view_4d(ctx, dk,  128, 16, M, 1, dk->nb[1],  dk->nb[2],  dk->nb[3],  0);
                ggml_tensor* dst_v = ggml_view_4d(ctx, dv,  128, 32, M, 1, dv->nb[1],  dv->nb[2],  dv->nb[3],  0);
                ggml_tensor* dst_g = ggml_view_4d(ctx, dgb, 1,   32, M, 1, dgb->nb[1], dgb->nb[2], dgb->nb[3], 0);
                ggml_tensor* dst_b = ggml_view_4d(ctx, dgb, 1,   32, M, 1, dgb->nb[1], dgb->nb[2], dgb->nb[3], n_pend * dgb->nb[2]);

                ggml_tensor* ck = ggml_cpy(ctx, k_st, dst_k);
                ggml_tensor* cv = ggml_cpy(ctx, v_st, dst_v);
                ggml_tensor* cg = ggml_cpy(ctx, g_st, dst_g);
                ggml_tensor* cb = ggml_cpy(ctx, b_st, dst_b);

                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 48, false);
                ggml_build_forward_expand(gf, ck);
                ggml_build_forward_expand(gf, cv);
                ggml_build_forward_expand(gf, cg);
                ggml_build_forward_expand(gf, cb);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);

                std::vector<float> zero_dk(static_cast<size_t>(ggml_nelements(dk)), -9.0f);
                std::vector<float> zero_dv(static_cast<size_t>(ggml_nelements(dv)), -9.0f);
                std::vector<float> zero_dgb(static_cast<size_t>(ggml_nelements(dgb)), -9.0f);
                ggml_backend_tensor_set(dk, zero_dk.data(), 0, zero_dk.size() * sizeof(float));
                ggml_backend_tensor_set(dv, zero_dv.data(), 0, zero_dv.size() * sizeof(float));
                ggml_backend_tensor_set(dgb, zero_dgb.data(), 0, zero_dgb.size() * sizeof(float));

                std::vector<float> k_init(static_cast<size_t>(ggml_nelements(k_full)), 0.0f);
                for (int64_t t = 0; t < M; ++t) {
                    std::memcpy(&k_init[static_cast<size_t>(t * 128 * 24)],
                                &k_vals[static_cast<size_t>(t * 128 * 16)],
                                static_cast<size_t>(128 * 16) * sizeof(float));
                }
                ggml_backend_tensor_set(k_full, k_init.data(), 0, k_init.size() * sizeof(float));
                ggml_backend_tensor_set(v_raw, v_vals.data(), 0, v_vals.size() * sizeof(float));
                ggml_backend_tensor_set(g_raw, g_vals.data(), 0, g_vals.size() * sizeof(float));
                ggml_backend_tensor_set(b_raw, b_vals.data(), 0, b_vals.size() * sizeof(float));

                ggml_backend_graph_compute(be, gf);

                Cpy4Res res;
                res.dk.resize(static_cast<size_t>(ggml_nelements(dk)));
                res.dv.resize(static_cast<size_t>(ggml_nelements(dv)));
                res.dgb.resize(static_cast<size_t>(ggml_nelements(dgb)));
                ggml_backend_tensor_get(dk, res.dk.data(), 0, res.dk.size() * sizeof(float));
                ggml_backend_tensor_get(dv, res.dv.data(), 0, res.dv.size() * sizeof(float));
                ggml_backend_tensor_get(dgb, res.dgb.data(), 0, res.dgb.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            auto cpu_res = eval_cpy4(cpu_be);
            auto gpu_res = eval_cpy4(gpu_be);
            for (size_t i = 0; i < cpu_res.dk.size(); ++i)  CHECK(gpu_res.dk[i]  == cpu_res.dk[i]);
            for (size_t i = 0; i < cpu_res.dv.size(); ++i)  CHECK(gpu_res.dv[i]  == cpu_res.dv[i]);
            for (size_t i = 0; i < cpu_res.dgb.size(); ++i) CHECK(gpu_res.dgb[i] == cpu_res.dgb[i]);
        }

        // 8I. Metal vs CPU RMS_NORM_MUL_SIGMOID_MUL fusion (DeltaNet build_norm_gated with strided gate)
        {
            const int64_t S = 128;
            const int64_t H = 32;
            const int64_t M = 2;
            const int64_t n_qkv = 8192;
            const int64_t n_z   = S * H; // 4096
            std::vector<float> xv(static_cast<size_t>(S * H * M));
            std::vector<float> wv(static_cast<size_t>(S));
            std::vector<float> qkvz(static_cast<size_t>((n_qkv + n_z) * M), 0.0f);
            for (size_t i = 0; i < xv.size(); ++i) {
                xv[i] = std::sin(static_cast<float>(i) * 0.023f) * 1.4f;
            }
            for (size_t i = 0; i < wv.size(); ++i) {
                wv[i] = 0.5f + 0.3f * std::cos(static_cast<float>(i) * 0.051f);
            }
            for (int64_t t = 0; t < M; ++t) {
                for (int64_t h = 0; h < H; ++h) {
                    for (int64_t j = 0; j < S; ++j) {
                        const size_t qoff = static_cast<size_t>(t * (n_qkv + n_z) + n_qkv + h * S + j);
                        qkvz[qoff] = std::cos(static_cast<float>(qoff) * 0.019f) * 2.0f;
                    }
                }
            }

            auto eval_norm_gated = [&](ggml_backend_t be) {
                ggml_init_params gp = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true};
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* X    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, M, 1);
                ggml_tensor* W    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
                ggml_tensor* QKVZ = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_qkv + n_z, M);
                ggml_tensor* Z    = ggml_view_2d(ctx, QKVZ, n_z, M, QKVZ->nb[1], ggml_row_size(QKVZ->type, n_qkv));
                ggml_tensor* Z4   = ggml_view_4d(ctx, Z, S, H, M, 1, ggml_row_size(Z->type, S), Z->nb[1], Z->nb[1] * M, 0);

                ggml_tensor* norm = ggml_mul(ctx, ggml_rms_norm(ctx, X, 1e-6f), W);
                ggml_tensor* gate = ggml_sigmoid(ctx, Z4);
                ggml_tensor* Y    = ggml_mul(ctx, norm, gate);

                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                ggml_build_forward_expand(gf, Y);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                ggml_backend_tensor_set(W, wv.data(), 0, wv.size() * sizeof(float));
                ggml_backend_tensor_set(QKVZ, qkvz.data(), 0, qkvz.size() * sizeof(float));
                ggml_backend_graph_compute(be, gf);
                std::vector<float> out(static_cast<size_t>(S * H * M));
                ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto cpu_out = eval_norm_gated(cpu_be);
            auto gpu_out = eval_norm_gated(gpu_be);
            for (int64_t t = 0; t < M; ++t) {
                for (int64_t h = 0; h < H; ++h) {
                    double ss = 0.0;
                    for (int64_t j = 0; j < S; ++j) {
                        const double xval = xv[static_cast<size_t>((t * H + h) * S + j)];
                        ss += xval * xval;
                    }
                    const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(S) + 1e-6);
                    for (int64_t j = 0; j < S; ++j) {
                        const size_t idx  = static_cast<size_t>((t * H + h) * S + j);
                        const size_t qoff = static_cast<size_t>(t * (n_qkv + n_z) + n_qkv + h * S + j);
                        const double g    = 1.0 / (1.0 + std::exp(-static_cast<double>(qkvz[qoff])));
                        const float  ref  = static_cast<float>(static_cast<double>(xv[idx]) * inv_rms * static_cast<double>(wv[static_cast<size_t>(j)]) * g);
                        const float  gdiff = std::fabs(gpu_out[idx] - ref);
                        if (gdiff >= 1e-4f) {
                            std::fprintf(stderr, "RMS_NORM_MUL_SIGMOID_MUL mismatch t=%lld h=%lld j=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                         static_cast<long long>(t), static_cast<long long>(h), static_cast<long long>(j),
                                         ref, gpu_out[idx], cpu_out[idx], gdiff);
                        }
                        CHECK(gdiff < 1e-4f);
                        CHECK(std::fabs(cpu_out[idx] - ref) < 1e-4f);
                    }
                }
            }
        }

        // 8J. Metal vs CPU CONV_REPLAY_SILU fusion (DeltaNet 6-op conv replay: GET_ROWS + CONCAT + CPY(alias) + CONT(T) + SSM_CONV + SILU)
        {
            const int64_t ch     = 8192;
            const int64_t n_conv = 3;
            const int64_t n_hist = 18;
            const int64_t n_z    = 4096;
            const int32_t win_vals[3] = {4, 5, 6};

            for (int64_t M : {1LL, 2LL, 4LL}) {
                for (bool keep : {false, true}) {
                    const int64_t n_dst = keep ? (n_conv + M) : n_conv;
                    std::vector<float> h_init(static_cast<size_t>(ch * n_hist));
                    std::vector<float> qkvz(static_cast<size_t>((ch + n_z) * M));
                    std::vector<float> kw_v(static_cast<size_t>((n_conv + 1) * ch));
                    for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.7f;
                    for (size_t i = 0; i < qkvz.size(); ++i)   qkvz[i]   = std::cos(static_cast<float>(i) * 0.019f) * 1.1f;
                    for (size_t i = 0; i < kw_v.size(); ++i)   kw_v[i]   = std::sin(static_cast<float>(i) * 0.041f) * 0.5f;

                    struct ReplayRes {
                        std::vector<float> hist_after;
                        std::vector<float> silu_out;
                    };
                    auto eval_replay = [&](ggml_backend_t be, bool with_mm) {
                        ggml_init_params gp = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
                        ggml_context* ctx = ggml_init(gp);
                        ggml_tensor* conv_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch * n_hist, 2);
                        ggml_tensor* QKVZ_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ch + n_z, M);
                        ggml_tensor* W_eye    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
                        ggml_tensor* X_in     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, M);
                        ggml_tensor* QKVZ     = with_mm ? ggml_scale(ctx, QKVZ_raw, 1.0f) : QKVZ_raw;
                        ggml_tensor* win_cols = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, 1);
                        ggml_tensor* kw       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, ch);

                        ggml_tensor* hist_row = ggml_view_2d(ctx, conv_all, ch * n_hist, 1, conv_all->nb[1], 0);
                        ggml_tensor* hist     = ggml_reshape_3d(ctx, hist_row, ch, n_hist, 1);
                        ggml_tensor* x        = ggml_view_3d(ctx, QKVZ, ch, M, 1, QKVZ->nb[1], QKVZ->nb[1] * M, 0);

                        ggml_tensor* cols     = ggml_concat(ctx, ggml_get_rows(ctx, hist, win_cols), x, 1);
                        ggml_tensor* conv_in  = ggml_cont(ctx, ggml_transpose(ctx, cols));
                        ggml_tensor* tail     = ggml_view_3d(ctx, cols, ch, n_dst, 1, cols->nb[1], cols->nb[2],
                                                             static_cast<size_t>(n_conv + M - n_dst) * cols->nb[1]);
                        ggml_tensor* hist_3d  = ggml_reshape_3d(ctx, conv_all, ch, n_hist, 2);
                        ggml_tensor* hist_dst = ggml_view_3d(ctx, hist_3d, ch, n_dst, 1, hist_3d->nb[1], hist_3d->nb[2], 0);

                        ggml_tensor* conv_out = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, kw));

                        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
                        if (with_mm) {
                            ggml_build_forward_expand(gf, ggml_mul_mat(ctx, W_eye, X_in));
                        }
                        ggml_build_forward_expand(gf, x);
                        ggml_build_forward_expand(gf, hist_dst);
                        ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, hist_dst));
                        ggml_build_forward_expand(gf, conv_out);

                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                        CHECK(buf != nullptr);

                        std::vector<float> all_init(static_cast<size_t>(ggml_nelements(conv_all)), -3.0f);
                        std::memcpy(all_init.data(), h_init.data(), h_init.size() * sizeof(float));
                        std::vector<float> w_vals(16, 0.0f);
                        for (int i = 0; i < 4; ++i) w_vals[i * 5] = 1.0f;
                        std::vector<float> x_vals(static_cast<size_t>(4 * M), 1.0f);
                        ggml_backend_tensor_set(conv_all, all_init.data(), 0, all_init.size() * sizeof(float));
                        ggml_backend_tensor_set(QKVZ_raw, qkvz.data(), 0, qkvz.size() * sizeof(float));
                        ggml_backend_tensor_set(W_eye, w_vals.data(), 0, w_vals.size() * sizeof(float));
                        ggml_backend_tensor_set(X_in, x_vals.data(), 0, x_vals.size() * sizeof(float));
                        ggml_backend_tensor_set(win_cols, win_vals, 0, sizeof(win_vals));
                        ggml_backend_tensor_set(kw, kw_v.data(), 0, kw_v.size() * sizeof(float));

                        ggml_backend_graph_compute(be, gf);

                        ReplayRes r;
                        r.hist_after.resize(static_cast<size_t>(ggml_nelements(conv_all)));
                        r.silu_out.resize(static_cast<size_t>(ch * M));
                        ggml_backend_tensor_get(conv_all, r.hist_after.data(), 0, r.hist_after.size() * sizeof(float));
                        ggml_backend_tensor_get(conv_out, r.silu_out.data(), 0, r.silu_out.size() * sizeof(float));
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                        return r;
                    };
                    for (bool with_mm : {false, true}) {
                    auto cpu_r = eval_replay(cpu_be, with_mm);
                    auto gpu_r = eval_replay(gpu_be, with_mm);
                    for (size_t i = 0; i < cpu_r.hist_after.size(); ++i) {
                        CHECK(gpu_r.hist_after[i] == cpu_r.hist_after[i]);
                    }
                    for (int64_t t = 0; t < M; ++t) {
                        for (int64_t c = 0; c < ch; ++c) {
                            double seq_vals[7];
                            for (int64_t j = 0; j < n_conv; ++j) {
                                seq_vals[j] = static_cast<double>(h_init[static_cast<size_t>(win_vals[j] * ch + c)]);
                            }
                            for (int64_t tt = 0; tt < M; ++tt) {
                                seq_vals[n_conv + tt] = static_cast<double>(qkvz[static_cast<size_t>(tt * (ch + n_z) + c)]);
                            }
                            double conv_d = 0.0;
                            for (int64_t k = 0; k <= n_conv; ++k) {
                                conv_d += seq_vals[t + k] * static_cast<double>(kw_v[static_cast<size_t>(c * (n_conv + 1) + k)]);
                            }
                            const float ref = static_cast<float>(conv_d / (1.0 + std::exp(-conv_d)));
                            const size_t oidx = static_cast<size_t>(t * ch + c);
                            const float gdiff = std::fabs(gpu_r.silu_out[oidx] - ref);
                            if (gdiff >= 1e-4f) {
                                std::fprintf(stderr, "CONV_REPLAY_SILU mismatch M=%lld keep=%d t=%lld c=%lld ref=%.6f gpu=%.6f cpu=%.6f gdiff=%.6f\n",
                                             static_cast<long long>(M), keep ? 1 : 0, static_cast<long long>(t), static_cast<long long>(c),
                                             ref, gpu_r.silu_out[oidx], cpu_r.silu_out[oidx], gdiff);
                            }
                    CHECK(gdiff < 1e-4f);
                            CHECK(std::fabs(cpu_r.silu_out[oidx] - ref) < 1e-4f);
                        }
                    }
                    }
                }
            }
        }

        // 8K. Metal vs exact FP32 reference MUL_MAT_ID Q2_K M=2 coalesced kernels (nb2_m2 and nb8_m2)
        {
            struct Q2kIdCase {
                int64_t K;
                int64_t N;
                int64_t n_exp;
                int64_t n_used;
                int64_t ne11;
            };
            const Q2kIdCase cases[] = {
                {2048, 1024, 16, 8, 1},
                {512,  2048, 16, 8, 8},
            };
            const auto * q2k_cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q2_K);
            const auto * q2k_traits = ggml_get_type_traits(GGML_TYPE_Q2_K);
            GGML_ASSERT(q2k_cpu && q2k_cpu->from_float && q2k_traits && q2k_traits->to_float);

            for (const auto & tc : cases) {
                std::vector<float> w_f32(static_cast<size_t>(tc.K * tc.N * tc.n_exp));
                std::vector<float> b_f32(static_cast<size_t>(tc.K * tc.ne11 * 2));
                for (size_t i = 0; i < w_f32.size(); ++i) {
                    w_f32[i] = std::sin(static_cast<float>(i % 997) * 0.037f) * 0.4f;
                }
                for (size_t i = 0; i < b_f32.size(); ++i) {
                    b_f32[i] = std::cos(static_cast<float>(i) * 0.023f) * 0.9f;
                }
                const size_t row_bytes = ggml_row_size(GGML_TYPE_Q2_K, tc.K);
                std::vector<uint8_t> w_q2k(static_cast<size_t>(tc.N * tc.n_exp) * row_bytes);
                q2k_cpu->from_float(w_f32.data(), w_q2k.data(), tc.K * tc.N * tc.n_exp);
                std::vector<float> w_deq(static_cast<size_t>(tc.K * tc.N * tc.n_exp));
                q2k_traits->to_float(w_q2k.data(), w_deq.data(), tc.K * tc.N * tc.n_exp);

                // (a) 40% shared, (b) 100% shared, (c) 0% overlap, (d) duplicate IDs, (e) -1 masked IDs
                const std::vector<std::array<int32_t, 16>> patterns = {
                    {0, 1, 2, 3, 4, 5, 6, 7,   0, 1, 2, 8, 9, 10, 11, 12},
                    {3, 4, 5, 6, 7, 8, 9, 10,  10, 9, 8, 7, 6, 5, 4, 3},
                    {0, 1, 2, 3, 4, 5, 6, 7,   8, 9, 10, 11, 12, 13, 14, 15},
                    {2, 2, 5, 7, 2, 9, 11, 13, 2, 5, 5, 8, 12, 14, 15, 2},
                    {1, -1, 3, 4, -1, 6, 7, 8, -1, 1, 3, -1, 6, 9, 10, -1},
                };

                for (size_t pi = 0; pi < patterns.size(); ++pi) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, tc.K, tc.N, tc.n_exp);
                    ggml_tensor* B   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.K, tc.ne11, 2);
                    ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.n_used, 2);
                    ggml_tensor* OUT = ggml_mul_mat_id(ctx, W, B, IDS);
                    ggml_cgraph* gf  = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, OUT);

                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, w_q2k.data(), 0, w_q2k.size());
                    ggml_backend_tensor_set(B, b_f32.data(), 0, b_f32.size() * sizeof(float));
                    ggml_backend_tensor_set(IDS, patterns[pi].data(), 0, patterns[pi].size() * sizeof(int32_t));

                    ggml_backend_graph_compute(gpu_be, gf);

                    std::vector<float> gpu_res(static_cast<size_t>(ggml_nelements(OUT)));
                    ggml_backend_tensor_get(OUT, gpu_res.data(), 0, gpu_res.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);

                    float max_err = 0.0f;
                    for (int64_t tok = 0; tok < 2; ++tok) {
                        for (int64_t u = 0; u < tc.n_used; ++u) {
                            const int32_t exp_id = patterns[pi][static_cast<size_t>(tok * tc.n_used + u)];
                            const int64_t b_slot = u % tc.ne11;
                            const float * b_ptr = b_f32.data() + static_cast<size_t>((tok * tc.ne11 + b_slot) * tc.K);
                            for (int64_t row = 0; row < tc.N; ++row) {
                                float ref = 0.0f;
                                if (exp_id >= 0) {
                                    const float * w_ptr = w_deq.data() + static_cast<size_t>((exp_id * tc.N + row) * tc.K);
                                    double sum = 0.0;
                                    for (int64_t k = 0; k < tc.K; ++k) {
                                        sum += static_cast<double>(w_ptr[k]) * static_cast<double>(b_ptr[k]);
                                    }
                                    ref = static_cast<float>(sum);
                                }
                                const size_t out_idx = static_cast<size_t>((tok * tc.n_used + u) * tc.N + row);
                                max_err = std::max(max_err, std::fabs(gpu_res[out_idx] - ref));
                            }
                        }
                    }
                    if (max_err >= 1e-3f) {
                        std::fprintf(stderr, "Q2K_ID M2 mismatch K=%lld N=%lld pat=%zu max_err=%.6f\n",
                                     static_cast<long long>(tc.K), static_cast<long long>(tc.N), pi, max_err);
                    }
                    CHECK(max_err < 1e-3f);
                }

                // 8N. Additional Test 8N coverage: 50% overlap (4 shared) + asymmetric duplicates + -1 in token 0 only
                const std::vector<std::array<int32_t, 16>> extra_patterns = {
                    {0, 2, 4, 6, 8, 10, 12, 14,  14, 12, 10, 8, 1, 3, 5, 7},
                    {4, 4, 4, 1, 2, 3, 5, 6,     4, 7, 8, 9, 1, 1, 10, 11},
                    {-1, 5, -1, 7, 9, -1, 11, 13, 5, 1, 7, 2, 9, 3, 11, 4},
                };
                for (size_t pi = 0; pi < extra_patterns.size(); ++pi) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, tc.K, tc.N, tc.n_exp);
                    ggml_tensor* B   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.K, tc.ne11, 2);
                    ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.n_used, 2);
                    ggml_tensor* OUT = ggml_mul_mat_id(ctx, W, B, IDS);
                    ggml_cgraph* gf  = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, OUT);

                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, w_q2k.data(), 0, w_q2k.size());
                    ggml_backend_tensor_set(B, b_f32.data(), 0, b_f32.size() * sizeof(float));
                    ggml_backend_tensor_set(IDS, extra_patterns[pi].data(), 0, extra_patterns[pi].size() * sizeof(int32_t));

                    ggml_backend_graph_compute(gpu_be, gf);

                    std::vector<float> gpu_res(static_cast<size_t>(ggml_nelements(OUT)));
                    ggml_backend_tensor_get(OUT, gpu_res.data(), 0, gpu_res.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);

                    float max_err = 0.0f;
                    for (int64_t tok = 0; tok < 2; ++tok) {
                        for (int64_t u = 0; u < tc.n_used; ++u) {
                            const int32_t exp_id = extra_patterns[pi][static_cast<size_t>(tok * tc.n_used + u)];
                            const int64_t b_slot = u % tc.ne11;
                            const float * b_ptr = b_f32.data() + static_cast<size_t>((tok * tc.ne11 + b_slot) * tc.K);
                            for (int64_t row = 0; row < tc.N; ++row) {
                                float ref = 0.0f;
                                if (exp_id >= 0) {
                                    const float * w_ptr = w_deq.data() + static_cast<size_t>((exp_id * tc.N + row) * tc.K);
                                    double sum = 0.0;
                                    for (int64_t k = 0; k < tc.K; ++k) {
                                        sum += static_cast<double>(w_ptr[k]) * static_cast<double>(b_ptr[k]);
                                    }
                                    ref = static_cast<float>(sum);
                                }
                                const size_t out_idx = static_cast<size_t>((tok * tc.n_used + u) * tc.N + row);
                                max_err = std::max(max_err, std::fabs(gpu_res[out_idx] - ref));
                            }
                        }
                    }
                    CHECK(max_err < 1e-2f);
                }
            }
        }

        // 8L. Metal vs CPU ggml_gated_delta_net_ext (S_v=128 float4 path, M=2, replay n_rep=2, keep=false/true)
        {
            const int64_t sv = 128, hk = 16, hv = 32, M = 2, n_pend = 8;
            for (bool keep : {false, true}) {
                std::vector<float> q_v(static_cast<size_t>(sv * hk * M));
                std::vector<float> k_v(static_cast<size_t>(sv * hk * M));
                std::vector<float> v_v(static_cast<size_t>(sv * hv * M));
                std::vector<float> g_v(static_cast<size_t>(hv * M));
                std::vector<float> b_v(static_cast<size_t>(hv * M));
                std::vector<float> s_v(static_cast<size_t>(sv * sv * hv));
                std::vector<float> pk_v(static_cast<size_t>(sv * hk * n_pend));
                std::vector<float> pv_v(static_cast<size_t>(sv * hv * n_pend));
                std::vector<float> pgb_v(static_cast<size_t>(hv * 2 * n_pend));
                for (size_t i = 0; i < q_v.size(); ++i)  q_v[i]  = std::sin(static_cast<float>(i) * 0.017f) * 0.25f;
                for (size_t i = 0; i < k_v.size(); ++i)  k_v[i]  = std::cos(static_cast<float>(i) * 0.013f) * 0.20f;
                for (size_t i = 0; i < v_v.size(); ++i)  v_v[i]  = std::sin(static_cast<float>(i) * 0.011f) * 0.50f;
                for (size_t i = 0; i < g_v.size(); ++i)  g_v[i]  = -0.05f - 0.01f * static_cast<float>(i % 7);
                for (size_t i = 0; i < b_v.size(); ++i)  b_v[i]  = 0.1f + 0.02f * static_cast<float>(i % 5);
                for (size_t i = 0; i < s_v.size(); ++i)  s_v[i]  = std::sin(static_cast<float>(i % 1009) * 0.009f) * 0.1f;
                for (size_t i = 0; i < pk_v.size(); ++i) pk_v[i] = std::cos(static_cast<float>(i) * 0.021f) * 0.20f;
                for (size_t i = 0; i < pv_v.size(); ++i) pv_v[i] = std::sin(static_cast<float>(i) * 0.029f) * 0.40f;
                for (size_t i = 0; i < pgb_v.size(); ++i) {
                    pgb_v[i] = (i < static_cast<size_t>(hv * n_pend)) ? -0.04f : 0.15f;
                }
                const int32_t nr = 2;

                auto eval_gdn = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hk, M, 1);
                    ggml_tensor* k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hk, M, 1);
                    ggml_tensor* v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hv, M, 1);
                    ggml_tensor* g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, M, 1);
                    ggml_tensor* b    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, M, 1);
                    ggml_tensor* s    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, sv, hv, 1);
                    ggml_tensor* pk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hk, n_pend, 1);
                    ggml_tensor* pv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, sv, hv, n_pend, 1);
                    ggml_tensor* pgb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, hv, 2 * n_pend, 1);
                    ggml_tensor* nrep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
                    ggml_tensor* res  = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, pk, pv, pgb, nrep, keep);
                    ggml_cgraph* gf   = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, res);

                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(q, q_v.data(), 0, q_v.size() * sizeof(float));
                    ggml_backend_tensor_set(k, k_v.data(), 0, k_v.size() * sizeof(float));
                    ggml_backend_tensor_set(v, v_v.data(), 0, v_v.size() * sizeof(float));
                    ggml_backend_tensor_set(g, g_v.data(), 0, g_v.size() * sizeof(float));
                    ggml_backend_tensor_set(b, b_v.data(), 0, b_v.size() * sizeof(float));
                    ggml_backend_tensor_set(s, s_v.data(), 0, s_v.size() * sizeof(float));
                    ggml_backend_tensor_set(pk, pk_v.data(), 0, pk_v.size() * sizeof(float));
                    ggml_backend_tensor_set(pv, pv_v.data(), 0, pv_v.size() * sizeof(float));
                    ggml_backend_tensor_set(pgb, pgb_v.data(), 0, pgb_v.size() * sizeof(float));
                    ggml_backend_tensor_set(nrep, &nr, 0, sizeof(nr));

                    ggml_backend_graph_compute(be, gf);

                    std::vector<float> out(static_cast<size_t>(ggml_nelements(res)));
                    ggml_backend_tensor_get(res, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_gdn(cpu_be);
                auto gpu_out = eval_gdn(gpu_be);
                CHECK(cpu_out.size() == gpu_out.size());
                float max_err = 0.0f;
                for (size_t idx = 0; idx < cpu_out.size(); ++idx) {
                    max_err = std::max(max_err, std::fabs(gpu_out[idx] - cpu_out[idx]));
                }
                if (max_err >= 1e-4f) {
                    std::fprintf(stderr, "GDN float4 mismatch keep=%d max_err=%.6f\n", keep ? 1 : 0, max_err);
                }
                CHECK(max_err < 1e-4f);
            }
        }

        // 8M. Metal vs exact FP32 reference MUL_MAT Q4_0 M=3 batch & ksplit (with and without fused ggml_scale)
        for (const auto& shp : std::vector<std::pair<int64_t, int64_t>>{{2048, 1024}, {4096, 256}}) {
            const int64_t K = shp.first;
            const int64_t N = shp.second;
            const int64_t M = 3;
            const size_t q_row = ggml_row_size(GGML_TYPE_Q4_0, K);
            std::vector<float> wf(static_cast<size_t>(N * K));
            for (size_t i = 0; i < wf.size(); ++i) {
                wf[i] = std::sin(static_cast<float>(i) * 0.023f) * 0.35f;
            }
            std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq.data(), 0, N, K, nullptr) == wq.size());

            const auto* q4_traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
            std::vector<float> ref_w(static_cast<size_t>(N * K));
            for (int64_t r = 0; r < N; ++r) {
                q4_traits->to_float(wq.data() + static_cast<size_t>(r) * q_row, ref_w.data() + r * K, K);
            }

            std::vector<float> xv(static_cast<size_t>(K * M));
            for (size_t i = 0; i < xv.size(); ++i) {
                xv[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.75f;
            }

            for (bool with_scale : {false, true}) {
                auto eval_q4_m3 = [&](ggml_backend_t be) {
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, K, N);
                    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
                    if (with_scale) {
                        Y = ggml_scale(ctx, Y, 0.25f);
                    }
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                    ggml_backend_graph_compute(be, gf);
                    std::vector<float> out(static_cast<size_t>(N * M));
                    ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return out;
                };
                auto cpu_out = eval_q4_m3(cpu_be);
                auto gpu_out = eval_q4_m3(gpu_be);
                CHECK(cpu_out.size() == gpu_out.size());
                float max_err = 0.0f;
                const double s = with_scale ? 0.25 : 1.0;
                for (int64_t m = 0; m < M; ++m) {
                    const float* xrow = xv.data() + static_cast<size_t>(m * K);
                    for (int64_t i = 0; i < N; ++i) {
                        double acc = 0.0;
                        const float* wrow = ref_w.data() + static_cast<size_t>(i * K);
                        for (int64_t k = 0; k < K; ++k) {
                            acc += static_cast<double>(wrow[k]) * xrow[static_cast<size_t>(k)];
                        }
                        const float ref = static_cast<float>(acc * s);
                        const size_t idx = static_cast<size_t>(m * N + i);
                        max_err = std::max(max_err, std::fabs(gpu_out[idx] - ref));
                        CHECK(std::fabs(cpu_out[idx] - ref) < 1e-1f);
                    }
                }
                if (max_err >= 1e-3f) {
                    std::fprintf(stderr, "Q4_0 M=3 mismatch K=%lld N=%lld scale=%d max_err=%.6f\n",
                                 static_cast<long long>(K), static_cast<long long>(N),
                                 with_scale ? 1 : 0, max_err);
                }
                CHECK(max_err < 1e-3f);
            }
        }

        ggml_backend_free(cpu_be);
        ggml_backend_free(gpu_be);
    }

    // 9. Zero-RAM mmap madvise gather + pre-allocated 4-way set-associative MlxShardedRowCache (Direct I/O) test
    {
        const int64_t K = 64, N = 256;
        std::vector<uint8_t> pk(static_cast<size_t>(N) * (K / 2)), sc(static_cast<size_t>(N) * (K / 16));
        for (size_t i = 0; i < pk.size(); ++i) pk[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = static_cast<uint8_t>(0x34u + (i & 7u));
        ggml_mlx_shard_entry ent = {0, N, GGML_TYPE_MLX_NVFP4, pk.data(), sc.data(), 0.75f, -1, -1, 0, 0, 0};
        ggml_mlx_sharded_table tbl = {K, N, 1, &ent, nullptr, nullptr};

        ggml_init_params gp = {ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context* ctx = ggml_init(gp);
        ggml_tensor* T = ggml_new_tensor_2d(ctx, GGML_TYPE_MLX_NVFP4, K, N);
        T->mlx_shards = &tbl;

        // Gather all 256 rows twice on mmap (zero row_cache allocated) and verify bit-accurate output
        std::vector<float> ref_row(static_cast<size_t>(K));
        for (int round = 0; round < 2; ++round) {
            for (int64_t base = 0; base < N; base += 16) {
                int32_t ids[16];
                for (int i = 0; i < 16; ++i) ids[i] = static_cast<int32_t>(base + i);
                std::vector<float> out(16 * static_cast<size_t>(K), 0.0f);
                ggml_mlx_gather_sharded_rows_f32(T, ids, 16, out.data(), 1.25f);
                for (int i = 0; i < 16; ++i) {
                    const int64_t r = ids[i];
                    phollama::dequant_mlx_nvfp4_row(
                        pk.data() + r * (K / 2), sc.data() + r * (K / 16), 0.75f, ref_row.data(), K);
                    for (int64_t c = 0; c < K; ++c) {
                        CHECK(std::fabs(out[static_cast<size_t>(i * K + c)] - ref_row[static_cast<size_t>(c)] * 1.25f) < 1e-4f);
                    }
                }
            }
        }
        CHECK(tbl.row_cache == nullptr);
        ggml_free(ctx);

        // Exercise 4-way set-associative MlxShardedRowCache with use_direct_io == 1 across all 256 rows
        const std::string p_w = tmp_dir + "/ple_dio_4way_w.bin";
        const std::string p_s = tmp_dir + "/ple_dio_4way_s.bin";
        auto write_bin = [](const std::string& p, const std::vector<uint8_t>& v) {
            int fd = ::open(p.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            CHECK(fd >= 0);
            ssize_t wr = ::write(fd, v.data(), v.size());
            CHECK(wr == static_cast<ssize_t>(v.size()));
            ::close(fd);
        };
        write_bin(p_w, pk);
        write_bin(p_s, sc);
        ggml_mlx_shard_entry dio_ent = {0, N, GGML_TYPE_MLX_NVFP4, nullptr, nullptr, 0.75f,
                                        ::open(p_w.c_str(), O_RDONLY), ::open(p_s.c_str(), O_RDONLY), 0, 0, 1};
        CHECK(dio_ent.weight_fd >= 0 && dio_ent.scale_fd >= 0);
        ggml_mlx_sharded_table dio_tbl = {K, N, 1, &dio_ent, nullptr, nullptr};
        ggml_context* ctx2 = ggml_init({ggml_tensor_overhead() * 8, nullptr, true});
        ggml_tensor* T2 = ggml_new_tensor_2d(ctx2, GGML_TYPE_MLX_NVFP4, K, N);
        T2->mlx_shards = &dio_tbl;
        for (int round = 0; round < 2; ++round) {
            for (int64_t base = 0; base < N; base += 16) {
                int32_t ids[16];
                for (int i = 0; i < 16; ++i) ids[i] = static_cast<int32_t>(base + i);
                std::vector<float> out(16 * static_cast<size_t>(K), 0.0f);
                ggml_mlx_gather_sharded_rows_f32(T2, ids, 16, out.data(), 1.25f);
                for (int i = 0; i < 16; ++i) {
                    const int64_t r = ids[i];
                    phollama::dequant_mlx_nvfp4_row(
                        pk.data() + r * (K / 2), sc.data() + r * (K / 16), 0.75f, ref_row.data(), K);
                    for (int64_t c = 0; c < K; ++c) {
                        CHECK(std::fabs(out[static_cast<size_t>(i * K + c)] - ref_row[static_cast<size_t>(c)] * 1.25f) < 1e-4f);
                    }
                }
            }
        }
        CHECK(dio_tbl.row_cache != nullptr);
        if (dio_tbl.row_cache && dio_tbl.row_cache_free) dio_tbl.row_cache_free(dio_tbl.row_cache);
        ::close(dio_ent.weight_fd);
        ::close(dio_ent.scale_fd);
        ggml_free(ctx2);
    }
#endif
}

void test_strata_surpass_features(const std::string& tmp_dir) {
    std::cout << "[33/33] Testing WebUI, Security, Prometheus, Catalog & Connect...\n";

    const std::string k1 = phollama::generate_api_key();
    const std::string k2 = phollama::generate_api_key();
    CHECK(k1.rfind("phk_", 0) == 0);
    CHECK(k1.size() == 36);
    CHECK(k1 != k2);
    CHECK(phollama::constant_time_equals(k1, k1));
    CHECK(!phollama::constant_time_equals(k1, k2));
    CHECK(!phollama::constant_time_equals("abc", "abcd"));

    CHECK(phollama::is_loopback_host("127.0.0.1"));
    CHECK(phollama::is_loopback_host("localhost"));
    CHECK(phollama::is_loopback_host("::1"));
    CHECK(!phollama::is_loopback_host("0.0.0.0"));

    CHECK(phollama::is_allowed_host_header("127.0.0.1:11435", "127.0.0.1", 11435));
    CHECK(phollama::is_allowed_host_header("localhost:11435", "127.0.0.1", 11435));
    CHECK(phollama::is_allowed_host_header("[::1]:11435", "127.0.0.1", 11435));
    CHECK(!phollama::is_allowed_host_header("untrusted.invalid:11435", "127.0.0.1", 11435));
    CHECK(phollama::is_allowed_host_header("192.168.1.42:11435", "0.0.0.0", 11435));

    CHECK(phollama::sanitize_cors_origin("https://app.test", "").empty());
    CHECK(phollama::sanitize_cors_origin("https://app.test", "https://app.test") == "https://app.test");
    CHECK(phollama::sanitize_cors_origin("https://other.test", "https://app.test").empty());
    CHECK(phollama::sanitize_cors_origin("https://any.test", "*") == "*");

    phollama::ServerTelemetrySnapshot snap;
    snap.uptime_sec = 42.5;
    snap.engine.total_requests = 7;
    snap.engine.total_completion_tokens = 1234;
    snap.engine.last_decode_tps = 50.87;
    const std::string prom = phollama::format_prometheus_metrics(snap);
    CHECK(prom.find("phollama_uptime_seconds") != std::string::npos);
    CHECK(prom.find("phollama_requests_total 7") != std::string::npos);
    CHECK(prom.find("phollama_completion_tokens_total 1234") != std::string::npos);

    const auto hw = phollama::detect_hardware(tmp_dir);
    CHECK(!hw.os_name.empty());
    CHECK(!hw.arch.empty());
    CHECK(hw.cpu_cores >= 1);
    CHECK(hw.total_ram_bytes > 0);
    const auto& cat = phollama::curated_catalog();
    CHECK(cat.size() >= 8);
    CHECK(phollama::resolve_model_alias("Qwen4:35b-a3b") != "Qwen4:35b-a3b");
    CHECK(phollama::resolve_model_alias("custom/my-repo:Q4_K_M") == "custom/my-repo:Q4_K_M");
    const auto recs = phollama::recommend_models(hw);
    CHECK(recs.size() == cat.size());
    const std::string doc_json = phollama::format_doctor_report(hw, recs, {}, true);
    CHECK(doc_json.find("\"hardware\"") != std::string::npos);
    CHECK(doc_json.find("\"recommendations\"") != std::string::npos);

    phollama::ConnectOptions copts;
    copts.base_url = "http://127.0.0.1:11435";
    copts.model = "qwen4:35b-a3b";
    const auto tools = phollama::list_connect_tools(copts);
    CHECK(tools.size() >= 8);
    phollama::ConnectToolInfo claude_info;
    CHECK(phollama::get_connect_tool("claude-code", copts, claude_info));
    CHECK(claude_info.config_snippet.find("ANTHROPIC_BASE_URL") != std::string::npos);
    CHECK(phollama::format_connect_output("codex", copts).find("Codex") != std::string::npos);

    CHECK(phollama::webui_index_html().find("Phollama") != std::string::npos);
    CHECK(phollama::webui_index_html().find("function renderMarkdown(src)") != std::string::npos);
    CHECK(phollama::webui_index_html().find("span.innerHTML = renderMarkdown(") != std::string::npos);
    CHECK(phollama::webui_index_html().find("function parseFencedBlocks(") != std::string::npos);
    CHECK(phollama::webui_index_html().find("function highlightCode(") != std::string::npos);
    CHECK(phollama::webui_index_html().find("function copyTextToClipboard(") != std::string::npos);
    CHECK(phollama::webui_index_html().find("tok-kw") != std::string::npos);
    CHECK(phollama::webui_index_html().find("code-wrap") != std::string::npos);
    CHECK(phollama::webui_index_html().find("gpuBadge") != std::string::npos);
    {
        const auto& ui_html = phollama::webui_index_html();
        CHECK(ui_html.find("id=\"ctxHint\"") == std::string::npos);
        CHECK(ui_html.find("function updateCtxHint()") != std::string::npos);
        CHECK(ui_html.find("formatCtxTokens") != std::string::npos);
        CHECK(ui_html.find("input-warn") != std::string::npos);
        CHECK(ui_html.find("class=\"vkv-pill\"") != std::string::npos);
        CHECK(ui_html.find("class=\"vkv-clear-btn\"") != std::string::npos);
        CHECK(ui_html.find("class=\"vkv-metrics\"") != std::string::npos);
        CHECK(ui_html.find("id=\"vkvHudNvmeWrap\"") != std::string::npos);
        CHECK(ui_html.find("b.textContent = 'Clear';") != std::string::npos);
        const auto pos_vkv_row = ui_html.find("id=\"vkvHudRow\"");
        const auto pos_clear_kv = ui_html.find("id=\"clearKvBtn\"");
        const auto pos_controls_h3 = ui_html.find("<h3>Controls</h3>");
        CHECK(pos_vkv_row != std::string::npos);
        CHECK(pos_clear_kv != std::string::npos);
        CHECK(pos_controls_h3 != std::string::npos);
        CHECK(pos_vkv_row < pos_clear_kv && pos_clear_kv < pos_controls_h3);
        CHECK(ui_html.find("id=\"answerRoom\"") != std::string::npos);
        CHECK(ui_html.find("Auto (25% Reserve)") != std::string::npos);
    }
    CHECK(phollama::webui_index_html().find("hit_context_limit") != std::string::npos);
    CHECK(phollama::webui_index_html().find("pendingPostCompEnter") != std::string::npos);
    CHECK(phollama::webui_index_html().find("repPenInput") != std::string::npos);
    CHECK(phollama::webui_index_html().find("repPenUserEdited") != std::string::npos);
    CHECK(phollama::webui_index_html().find("presPenInput") != std::string::npos);
    CHECK(phollama::webui_index_html().find("presPenUserEdited") != std::string::npos);
    CHECK(phollama::webui_index_html().find("<strong><em>$1</em></strong>") != std::string::npos);
    CHECK(phollama::webui_index_html().find("syncModelSamplingDefaults") != std::string::npos);
    CHECK(phollama::webui_index_html().find("modelSamplingMap") != std::string::npos);
    CHECK(phollama::webui_index_html().find("<\\|channel>thought") != std::string::npos);
    CHECK(phollama::webui_index_html().find("include_usage: true") != std::string::npos);
    CHECK(phollama::webui_index_html().find("id=\"mPrefill\">0 ms</div>") != std::string::npos);
    CHECK(phollama::webui_index_html().find("last_prefill_ms") != std::string::npos);
    CHECK(phollama::webui_index_html().find("fmtPrefillMs") != std::string::npos);
    CHECK(phollama::webui_index_html().find("id=\"tempInput\" type=\"number\" min=\"0\" max=\"2\" step=\"0.1\" value=\"0.2\"") == std::string::npos);
    CHECK(phollama::webui_index_html().find(".thread-list{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:2px}") != std::string::npos);
    CHECK(phollama::webui_index_html().find(".thread-list.has-scroll{padding-right:2px}") != std::string::npos);
    CHECK(phollama::webui_index_html().find("function syncThreadListScroll()") != std::string::npos);
    CHECK(phollama::webui_index_html().find(".thread-list{flex:1;overflow-y:auto;scrollbar-gutter:stable;") == std::string::npos);
    CHECK(phollama::webui_favicon_svg().find("<svg") != std::string::npos);
}

void test_deepseek_v41_math_and_formats(const std::string& tmp_dir) {
    std::cout << "[34/35] Testing DeepSeek-V4.1 math (Engram primes/PCG64/token_map, MXFP4, FP8 block32), 32GB auto-tune, and split-GGUF discovery...\n";

    // 1. Engram primes: strictly unique across layers & ngrams
    {
        auto p = phollama::compute_dsv41_engram_primes(2, 3, 2, 16);
        CHECK(p.size() == 8);
        std::vector<uint64_t> expected = {17, 19, 17, 19, 23, 29, 23, 29};
        // Wait: seen is shared globally across all layers & ngrams in deepseek41.py!
        // So layer 0: (17, 19), (23, 29); layer 1: (31, 37), (41, 43).
        expected = {17, 19, 23, 29, 31, 37, 41, 43};
        CHECK(p == expected);
    }

    // 2. Engram multipliers: exact bit-for-bit NumPy SeedSequence + PCG64 + Lemire match
    {
        auto m = phollama::compute_dsv41_engram_multipliers({0, 1, 14, 15}, 4, 129280);
        CHECK(m.size() == 16);
        // Layer 0
        CHECK(m[0] == 45443491765071ULL);
        CHECK(m[1] == 19247704452697ULL);
        CHECK(m[2] == 2923221340691ULL);
        CHECK(m[3] == 1179150149823ULL);
        // Layer 1
        CHECK(m[4] == 58737837727525ULL);
        CHECK(m[5] == 3709723095905ULL);
        CHECK(m[6] == 27562777300965ULL);
        CHECK(m[7] == 56710653182447ULL);
        // Layer 14
        CHECK(m[8] == 51904348776103ULL);
        CHECK(m[9] == 39482587155911ULL);
        CHECK(m[10] == 23700944747927ULL);
        CHECK(m[11] == 63326921340579ULL);
        // Layer 15
        CHECK(m[12] == 22166238923025ULL);
        CHECK(m[13] == 42939128327945ULL);
        CHECK(m[14] == 41336139856257ULL);
        CHECK(m[15] == 25248353063959ULL);
        for (uint64_t v : m) CHECK((v & 1ULL) == 1ULL);
    }

    // 3. Engram token map normalization & partial UTF-8 handling
    {
        // "\xC3" encoded via ByteLevel: byte 0xC3 = 'Ã' (U+00C3), invalid UTF-8 by itself
        std::vector<std::string> toks = {
            "<｜User｜>",   // added special
            "Hello",        // -> "hello"
            "Ġhello",       // ByteLevel space + hello -> " hello" -> strip -> "hello" (merges!)
            "  Foo  ",      // -> "foo"
            "foo",          // merges with "  Foo  "
            " ",            // single space preserved distinct from ""
            "\xC3\x83",     // UTF-8 for U+00C3 (byte 0xC3 -> invalid lone lead byte -> \ufffd -> raw key!)
            "\xEF\xBB\xBFusing", // leading U+FEFF BOM must stay distinct from "using"
            "using"
        };
        std::vector<uint8_t> is_added = {1, 0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t cvocab = 0;
        auto tmap = phollama::compute_dsv41_engram_token_map(toks, is_added, true, &cvocab);
        CHECK(tmap.size() == toks.size());
        CHECK(tmap[1] == tmap[2]); // "Hello" and "Ġhello" merge
        CHECK(tmap[3] == tmap[4]); // "  Foo  " and "foo" merge
        CHECK(tmap[1] != tmap[3]);
        CHECK(tmap[5] != tmap[1]); // " " distinct
        CHECK(tmap[6] != tmap[1] && tmap[6] != tmap[5]); // invalid UTF-8 kept distinct
        CHECK(tmap[7] != tmap[8]); // "\ufeffusing" stays distinct from "using"
        CHECK(cvocab == 7);
    }

    // 4. MXFP4 repack & FP8 block32 E8M0 dequantization
    {
        // 32 elements: elem i = i & 0x0F (low nibble even, high nibble odd in packed[16])
        std::vector<uint8_t> pk(16);
        for (int i = 0; i < 16; ++i) {
            uint8_t even = static_cast<uint8_t>((2 * i) & 0x0F);
            uint8_t odd  = static_cast<uint8_t>((2 * i + 1) & 0x0F);
            pk[i] = static_cast<uint8_t>(even | (odd << 4));
        }
        uint8_t sc[1] = {127}; // exp2(127 - 127) = 1.0
        uint8_t blk[17]{};
        phollama::repack_dsv4_mxfp4_to_ggml(pk.data(), sc, blk, 1, 32);
        CHECK(blk[0] == 127);
        for (int j = 0; j < 16; ++j) {
            CHECK((blk[1 + j] & 0x0F) == static_cast<uint8_t>(j));
            CHECK(((blk[1 + j] >> 4) & 0x0F) == static_cast<uint8_t>((j + 16) & 0x0F));
        }

        // FP8 block32 on non-multiple shape 40 x 48 (scale grid 2 x 2)
        // F8_E4M3 0x38 = 1.0f, 0x30 = 0.5f; E8M0 128 = 2.0f, 126 = 0.5f
        std::vector<uint8_t> fp8(40 * 48, 0x38);
        fp8[35 * 48 + 40] = 0x30;
        std::vector<uint8_t> fp8_sc = {128, 126, 127, 129};
        std::vector<float> f32(40 * 48, 0.0f);
        phollama::dequant_fp8_block32_e8m0(fp8.data(), fp8_sc.data(), f32.data(), 40, 48, 32, 32);
        CHECK(std::fabs(f32[0] - 2.0f) < 1e-6f);
        CHECK(std::fabs(f32[40] - 0.5f) < 1e-6f);
        CHECK(std::fabs(f32[35 * 48 + 0] - 1.0f) < 1e-6f);
        CHECK(std::fabs(f32[35 * 48 + 40] - (0.5f * 4.0f)) < 1e-6f);
    }

    // 5. 32 GB auto-tuning for ultra-large SafeTensors (495 GiB) & split GGUF (246 GiB)
    {
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        {
            phollama::EngineLoadOptions lo;
            phollama::ExplicitEngineOptions eo;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 495ULL * kGiB, 32ULL * kGiB);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
            CHECK(lo.moe_quant == "none");
            CHECK(lo.dense_quant == "q4_k");
            CHECK(lo.moe_cache_mib == 10240);
            CHECK(lo.moe_cache_aware);
            CHECK(lo.lazy_mode == "on");
            CHECK(lo.cache_type_k == "q8_0");
            CHECK(lo.cache_type_v == "q8_0");
            CHECK(lo.n_parallel == 1);
            CHECK(lo.context_size == 4096);
            CHECK(lo.n_batch == 256);
        }
        {
            phollama::EngineLoadOptions lo;
            phollama::ExplicitEngineOptions eo;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::Gguf, false, 246ULL * kGiB, 32ULL * kGiB);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
            CHECK(lo.moe_quant == "none");
            CHECK(lo.moe_cache_mib == 8192);
            CHECK(lo.lazy_mode == "on");
            CHECK(lo.cache_type_k == "q8_0");
            CHECK(lo.moe_cache_aware);
            CHECK(lo.n_batch == 256);
        }
        {
            phollama::EngineLoadOptions lo;
            lo.dense_quant = "none";
            lo.moe_cache_mib = 4096;
            lo.n_batch = 64;
            phollama::ExplicitEngineOptions eo;
            eo.dense_quant = true;
            eo.moe_cache_mib = true;
            eo.n_batch = true;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::SafeTensors, true, 495ULL * kGiB, 32ULL * kGiB);
            CHECK(tr.applied);
            CHECK(lo.dense_quant == "none");
            CHECK(lo.moe_cache_mib == 4096);
            CHECK(lo.n_batch == 64);
            CHECK(lo.cpu_moe);
        }
    }

    // 6. Split-GGUF shard probing + local discovery collapsing + doctor catalog
    {
        const std::string disc_dir = tmp_dir + "/dsv41_discovery";
        std::filesystem::create_directories(disc_dir + "/MyModelST");
        auto write_minimal_split_gguf = [](const std::string& path, bool with_meta, uint64_t pad_bytes) {
            std::ofstream ofs(path, std::ios::binary);
            const uint32_t magic = 0x46554747u;
            const uint32_t ver = 3;
            uint64_t tcnt = with_meta ? 1ULL : 0ULL;
            uint64_t kvcnt = with_meta ? 3ULL : 0ULL;
            ofs.write(reinterpret_cast<const char*>(&magic), 4);
            ofs.write(reinterpret_cast<const char*>(&ver), 4);
            ofs.write(reinterpret_cast<const char*>(&tcnt), 8);
            ofs.write(reinterpret_cast<const char*>(&kvcnt), 8);
            auto wstr = [&](const std::string& s) {
                uint64_t l = s.size();
                ofs.write(reinterpret_cast<const char*>(&l), 8);
                ofs.write(s.data(), static_cast<std::streamsize>(l));
            };
            if (with_meta) {
                uint32_t t_str = 8, t_u32 = 4;
                wstr("general.architecture");
                ofs.write(reinterpret_cast<const char*>(&t_str), 4);
                wstr("deepseek41");
                wstr("deepseek41.expert_count");
                ofs.write(reinterpret_cast<const char*>(&t_u32), 4);
                uint32_t ecnt = 384;
                ofs.write(reinterpret_cast<const char*>(&ecnt), 4);
                wstr("deepseek41.block_count");
                ofs.write(reinterpret_cast<const char*>(&t_u32), 4);
                uint32_t bcnt = 40;
                ofs.write(reinterpret_cast<const char*>(&bcnt), 4);
                wstr("blk.0.ffn_gate_exps.weight");
                uint32_t nd = 3;
                ofs.write(reinterpret_cast<const char*>(&nd), 4);
                uint64_t dims[3] = {8, 8, 384};
                ofs.write(reinterpret_cast<const char*>(dims), 24);
                uint32_t gt = 39;
                uint64_t off = 0;
                ofs.write(reinterpret_cast<const char*>(&gt), 4);
                ofs.write(reinterpret_cast<const char*>(&off), 8);
            }
            std::vector<char> pad(pad_bytes, 0);
            ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        };
        const std::string s1 = disc_dir + "/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00003.gguf";
        const std::string s2 = disc_dir + "/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00003.gguf";
        const std::string s3 = disc_dir + "/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00003-of-00003.gguf";
        write_minimal_split_gguf(s1, true, 100);
        write_minimal_split_gguf(s2, false, 200);
        write_minimal_split_gguf(s3, false, 300);

        {
            std::ofstream ofs(disc_dir + "/MyModelST/config.json");
            ofs << "{\"architectures\":[\"DeepseekV41ForCausalLM\"]}";
        }
        write_safetensors_single(disc_dir + "/MyModelST/model-00001-of-00002.safetensors", "",
                                 {{"a", "F32", {4}, std::vector<uint8_t>(16, 0)}});
        write_safetensors_single(disc_dir + "/MyModelST/model-00002-of-00002.safetensors", "",
                                 {{"b", "F32", {4}, std::vector<uint8_t>(16, 0)}});

        auto meta = phollama::probe_model_metadata(s1);
        const uint64_t sz1 = std::filesystem::file_size(s1);
        const uint64_t sz2 = std::filesystem::file_size(s2);
        const uint64_t sz3 = std::filesystem::file_size(s3);
        CHECK(meta.architecture == "deepseek41");
        CHECK(meta.weight_bytes == sz1 + sz2 + sz3);
        CHECK(meta.extra_details.count("expert_count") && meta.extra_details.at("expert_count").as_int() == 384);
        CHECK(meta.extra_details.count("is_moe") && meta.extra_details.at("is_moe").as_bool());

        auto local = phollama::discover_local_models(disc_dir);
        CHECK(local.size() == 2); // 1 collapsed split GGUF + 1 collapsed SafeTensors dir

        CHECK(phollama::resolve_model_alias("deepseek-v4.1-flash") == "hf:deepseek-ai/DeepSeek-V4.1-Flash-1214:safetensors");
        CHECK(phollama::resolve_model_alias("deepseek-v4.1-flash:iq2_xxs") == "hf:unsloth/DeepSeek-V4.1-Flash-1214-GGUF:UD-IQ2_XXS");
        phollama::HardwareProfile hw32 = phollama::detect_hardware(disc_dir);
        hw32.total_ram_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
        auto doc = phollama::format_doctor_report(hw32, phollama::recommend_models(hw32), local, true);
        CHECK(doc.find("deepseek-v4.1-flash") != std::string::npos);
        CHECK(doc.find("--moe-cache-mib 10240") != std::string::npos);
        CHECK(doc.find("--moe-cache-aware") != std::string::npos);
        CHECK(doc.find("--dense-quant q4_k") != std::string::npos);
    }
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
void test_deepseek_v41_e2e_safetensors(const std::string& tmp_dir) {
    std::cout << "[35/35] Testing end-to-end miniature DeepseekV41ForCausalLM SafeTensors load, Engram, MXFP4 MoE, dense_quant, chat, & decode...\n";

    const std::string st_dir = tmp_dir + "/DeepSeek-V41-Mini";
    std::filesystem::create_directories(st_dir);

    const uint32_t vocab_size = 265;
    const uint32_t n_embd = 256;
    const uint32_t n_layers = 2;
    const uint32_t n_heads = 4;
    const uint32_t head_dim = 64;
    const uint32_t qk_rope_dim = 32;
    const uint32_t q_lora_rank = 64;
    const uint32_t o_groups = 2;
    const uint32_t o_lora_rank = 32;
    const uint32_t hc_mult = 4;
    const uint32_t hc_mix_dim = (2 + hc_mult) * hc_mult; // 24
    const uint32_t hc_dim = hc_mult * n_embd;           // 1024
    const uint32_t idx_heads = 2;
    const uint32_t idx_dim = 64;
    const uint32_t n_experts = 4;
    const uint32_t moe_ff = 64;
    const uint32_t engram_dim = 32;
    const uint32_t engram_rows = 88; // primes for (n_layers=1, max_ngram=3, n_heads=2, engram_vocab=16) = 17+19+23+29

    // Tokenizer with DeepSeek-V4 special tokens + ByteLevel ASCII/bytes
    phollama::JsonObject vocab_obj;
    phollama::JsonArray added_arr;
    auto add_spec = [&](int id, const std::string& tok, bool special) {
        vocab_obj[tok] = id;
        phollama::JsonObject ao;
        ao["id"] = id;
        ao["content"] = tok;
        ao["special"] = special;
        added_arr.emplace_back(std::move(ao));
    };
    add_spec(0, "<unk>", true);
    add_spec(1, "<｜begin▁of▁sentence｜>", true);
    add_spec(2, "<｜end▁of▁sentence｜>", true);
    add_spec(3, "<｜User｜>", true);
    add_spec(4, "<｜Assistant｜>", true);
    add_spec(5, "<think>", false);
    add_spec(6, "</think>", false);
    add_spec(7, "<｜SFT▁end▁of▁sentence｜>", true);
    add_spec(8, "Ġ", false);
    for (int i = 9; i < static_cast<int>(vocab_size); ++i) {
        char ch = static_cast<char>('a' + ((i - 9) % 26));
        std::string t(1 + ((i - 9) / 26), ch);
        vocab_obj[t] = i;
    }
    uint32_t cvocab_actual = 0;
    {
        std::vector<std::string> raw_t(vocab_size);
        std::vector<uint8_t> is_add(vocab_size, 0);
        for (const auto& [k, v] : vocab_obj) {
            int idx = static_cast<int>(v.as_int());
            raw_t[static_cast<size_t>(idx)] = k;
        }
        for (int i = 0; i <= 8; ++i) is_add[static_cast<size_t>(i)] = 1;
        (void)phollama::compute_dsv41_engram_token_map(raw_t, is_add, true, &cvocab_actual);
    }
    phollama::JsonObject tok_root;
    phollama::JsonObject tok_mod;
    tok_mod["type"] = "BPE";
    tok_mod["vocab"] = std::move(vocab_obj);
    phollama::JsonArray merges_arr;
    merges_arr.emplace_back("a a");
    tok_mod["merges"] = std::move(merges_arr);
    tok_root["model"] = std::move(tok_mod);
    tok_root["added_tokens"] = std::move(added_arr);
    phollama::JsonObject dec_obj;
    dec_obj["type"] = "ByteLevel";
    tok_root["decoder"] = std::move(dec_obj);
    {
        std::ofstream ofs(st_dir + "/tokenizer.json");
        ofs << phollama::JsonValue(std::move(tok_root)).dump();
    }
    {
        phollama::JsonObject tc;
        tc["bos_token"] = "<｜begin▁of▁sentence｜>";
        tc["eos_token"] = "<｜end▁of▁sentence｜>";
        // Intentionally omit chat_template to verify Phollama's built-in DeepSeek-V4.1 fallback
        std::ofstream ofs(st_dir + "/tokenizer_config.json");
        ofs << phollama::JsonValue(std::move(tc)).dump();
    }
    {
        phollama::JsonObject cfg;
        phollama::JsonArray archs;
        archs.emplace_back("DeepseekV41ForCausalLM");
        cfg["architectures"] = std::move(archs);
        cfg["model_type"] = "deepseek_v41";
        cfg["vocab_size"] = static_cast<int64_t>(vocab_size);
        cfg["hidden_size"] = static_cast<int64_t>(n_embd);
        cfg["num_hidden_layers"] = static_cast<int64_t>(n_layers);
        cfg["num_attention_heads"] = static_cast<int64_t>(n_heads);
        cfg["num_key_value_heads"] = 1;
        cfg["head_dim"] = static_cast<int64_t>(head_dim);
        cfg["qk_rope_head_dim"] = static_cast<int64_t>(qk_rope_dim);
        cfg["q_lora_rank"] = static_cast<int64_t>(q_lora_rank);
        cfg["o_groups"] = static_cast<int64_t>(o_groups);
        cfg["o_lora_rank"] = static_cast<int64_t>(o_lora_rank);
        cfg["hc_mult"] = static_cast<int64_t>(hc_mult);
        cfg["hc_sinkhorn_iters"] = 4;
        cfg["hc_eps"] = 1e-6;
        cfg["max_position_embeddings"] = 512;
        cfg["rms_norm_eps"] = 1e-6;
        cfg["sliding_window"] = 64;
        cfg["rope_theta"] = 10000.0;
        cfg["compress_rope_theta"] = 10000.0;
        phollama::JsonArray cr;
        cr.emplace_back(2);
        cr.emplace_back(2);
        cfg["compress_ratios"] = std::move(cr);
        phollama::JsonArray kvs;
        kvs.emplace_back(0);
        cfg["kv_source_layer_ids"] = std::move(kvs);
        phollama::JsonArray idxs;
        idxs.emplace_back(0);
        cfg["index_source_layer_ids"] = std::move(idxs);
        cfg["candidate_source_layer_id"] = -1;
        cfg["index_n_heads"] = static_cast<int64_t>(idx_heads);
        cfg["index_head_dim"] = static_cast<int64_t>(idx_dim);
        cfg["index_topk"] = 16;
        cfg["n_routed_experts"] = static_cast<int64_t>(n_experts);
        cfg["num_experts_per_tok"] = 2;
        cfg["moe_intermediate_size"] = static_cast<int64_t>(moe_ff);
        cfg["n_shared_experts"] = 1;
        cfg["routed_scaling_factor"] = 1.0;
        cfg["norm_topk_prob"] = true;
        cfg["swiglu_limit"] = 8.0;
        phollama::JsonArray el;
        el.emplace_back(1);
        cfg["engram_layer_ids"] = std::move(el);
        cfg["engram_max_ngram_size"] = 3;
        cfg["engram_n_heads"] = 2;
        cfg["engram_vocab_size"] = 16;
        cfg["engram_head_dim"] = static_cast<int64_t>(engram_dim);
        phollama::JsonArray ene;
        ene.emplace_back(static_cast<int64_t>(engram_rows));
        cfg["engram_num_embeddings"] = std::move(ene);
        cfg["engram_pad_token_id"] = 0;
        cfg["engram_compressed_vocab_size"] = static_cast<int64_t>(cvocab_actual);
        cfg["bos_token_id"] = 1;
        cfg["eos_token_id"] = 2;
        phollama::JsonObject qcfg;
        phollama::JsonArray wbs;
        wbs.emplace_back(32);
        wbs.emplace_back(32);
        qcfg["weight_block_size"] = std::move(wbs);
        qcfg["scale_fmt"] = "ue8m0";
        cfg["quantization_config"] = std::move(qcfg);
        std::ofstream ofs(st_dir + "/config.json");
        ofs << phollama::JsonValue(std::move(cfg)).dump();
    }

    auto make_f32_bytes = [](size_t count, float val) {
        std::vector<uint8_t> b(count * 4);
        for (size_t i = 0; i < count; ++i) {
            float v = val + static_cast<float>((i % 7)) * 0.01f;
            std::memcpy(b.data() + i * 4, &v, 4);
        }
        return b;
    };
    auto make_bf16_bytes = [](size_t count, uint16_t val) {
        std::vector<uint8_t> b(count * 2);
        for (size_t i = 0; i < count; ++i) {
            uint16_t v = static_cast<uint16_t>(val + (i & 3u));
            std::memcpy(b.data() + i * 2, &v, 2);
        }
        return b;
    };

    using StEntryTuple = std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>;
    std::vector<StEntryTuple> shard0;
    std::vector<StEntryTuple> shard1;

    auto add_fp8 = [&](std::vector<StEntryTuple>& dst, const std::string& wname, int64_t rows, int64_t cols) {
        std::vector<uint8_t> w(static_cast<size_t>(rows * cols), 0x30); // F8_E4M3 0.5
        int64_t sr = (rows + 31) / 32;
        int64_t sc = (cols + 31) / 32;
        std::vector<uint8_t> s(static_cast<size_t>(sr * sc), 125); // 2^-2 = 0.25 -> net ~0.125
        dst.emplace_back(wname, "F8_E4M3", std::vector<int64_t>{rows, cols}, std::move(w));
        std::string sname = wname.substr(0, wname.size() - 7) + ".scale";
        dst.emplace_back(sname, "U8", std::vector<int64_t>{sr, sc}, std::move(s));
    };

    // Root weights & dummy vision weight (must be skipped cleanly) in shard 0
    auto add_fp8_non_eog = [&](std::vector<StEntryTuple>& dst, const std::string& wname, int64_t rows, int64_t cols) {
        std::vector<uint8_t> w(static_cast<size_t>(rows * cols), 0x38); // F8_E4M3 1.0
        for (int64_t r = 0; r < std::min<int64_t>(9, rows); ++r) {
            std::fill_n(w.data() + r * cols, cols, static_cast<uint8_t>(0x00));
        }
        int64_t sr = (rows + 31) / 32;
        int64_t sc = (cols + 31) / 32;
        std::vector<uint8_t> s(static_cast<size_t>(sr * sc), 125);
        dst.emplace_back(wname, "F8_E4M3", std::vector<int64_t>{rows, cols}, std::move(w));
        std::string sname = wname.substr(0, wname.size() - 7) + ".scale";
        dst.emplace_back(sname, "U8", std::vector<int64_t>{sr, sc}, std::move(s));
    };

    shard0.emplace_back("embed.weight", "BF16", std::vector<int64_t>{vocab_size, n_embd}, make_bf16_bytes(vocab_size * n_embd, 0x3D80));
    shard0.emplace_back("norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
    add_fp8_non_eog(shard0, "head.weight", vocab_size, n_embd);
    shard0.emplace_back("vision.blocks.0.attn.wo.weight", "BF16", std::vector<int64_t>{64, 64}, make_bf16_bytes(64 * 64, 0x3C00));

    // Engram shard in shard 1
    shard1.emplace_back("layers.1.engram.embed.weight", "F8_E4M3",
                        std::vector<int64_t>{engram_rows, engram_dim},
                        std::vector<uint8_t>(engram_rows * engram_dim, 0x30));
    shard1.emplace_back("layers.1.engram.embed.scale", "U8",
                        std::vector<int64_t>{engram_rows, engram_dim / 32},
                        std::vector<uint8_t>(engram_rows * (engram_dim / 32), 125));

    for (uint32_t il = 0; il < n_layers; ++il) {
        auto& dst = (il == 0) ? shard0 : shard1;
        const std::string p = "layers." + std::to_string(il) + ".";
        dst.emplace_back(p + "attn_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        dst.emplace_back(p + "ffn_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        dst.emplace_back(p + "attn.attn_sink", "F32", std::vector<int64_t>{n_heads}, make_f32_bytes(n_heads, 0.0f));
        add_fp8(dst, p + "attn.wq_a.weight", q_lora_rank, n_embd);
        dst.emplace_back(p + "attn.q_norm.weight", "F32", std::vector<int64_t>{q_lora_rank}, make_f32_bytes(q_lora_rank, 1.0f));
        add_fp8(dst, p + "attn.wq_b.weight", n_heads * head_dim, q_lora_rank);
        add_fp8(dst, p + "attn.wkv.weight", head_dim, n_embd);
        dst.emplace_back(p + "attn.kv_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
        add_fp8(dst, p + "attn.wo_a.weight", o_groups * o_lora_rank, n_heads * head_dim / o_groups);
        add_fp8(dst, p + "attn.wo_b.weight", n_embd, o_groups * o_lora_rank);

        dst.emplace_back(p + "hc_attn_fn", "BF16", std::vector<int64_t>{hc_mix_dim, hc_dim}, make_bf16_bytes(hc_mix_dim * hc_dim, 0x3C00));
        dst.emplace_back(p + "hc_attn_base", "F32", std::vector<int64_t>{hc_mix_dim}, make_f32_bytes(hc_mix_dim, 0.1f));
        dst.emplace_back(p + "hc_attn_scale", "F32", std::vector<int64_t>{3}, make_f32_bytes(3, 0.5f));
        dst.emplace_back(p + "hc_ffn_fn", "BF16", std::vector<int64_t>{hc_mix_dim, hc_dim}, make_bf16_bytes(hc_mix_dim * hc_dim, 0x3C00));
        dst.emplace_back(p + "hc_ffn_base", "F32", std::vector<int64_t>{hc_mix_dim}, make_f32_bytes(hc_mix_dim, 0.1f));
        dst.emplace_back(p + "hc_ffn_scale", "F32", std::vector<int64_t>{3}, make_f32_bytes(3, 0.5f));

        if (il == 0) {
            add_fp8(dst, p + "attn.compressor.wkv.weight", head_dim, n_embd);
            dst.emplace_back(p + "attn.compressor.norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
            add_fp8(dst, p + "attn.compressor.wgate.weight", head_dim, n_embd);
            add_fp8(dst, p + "attn.indexer.wk.weight", idx_dim, head_dim);
            dst.emplace_back(p + "attn.indexer.k_norm.weight", "F32", std::vector<int64_t>{idx_dim}, make_f32_bytes(idx_dim, 1.0f));
            add_fp8(dst, p + "attn.indexer.wq_b.weight", idx_heads * idx_dim, q_lora_rank);
            dst.emplace_back(p + "attn.indexer.weights_proj.weight", "BF16", std::vector<int64_t>{idx_heads, n_embd}, make_bf16_bytes(idx_heads * n_embd, 0x3C80));
        }
        if (il == 1) {
            add_fp8(dst, p + "engram.wkv.weight", n_embd * (hc_mult + 1), 4 * engram_dim);
            dst.emplace_back(p + "engram.q_weight", "BF16", std::vector<int64_t>{hc_mult, n_embd}, make_bf16_bytes(hc_mult * n_embd, 0x3C80));
            dst.emplace_back(p + "engram.k_weight", "BF16", std::vector<int64_t>{hc_mult, n_embd}, make_bf16_bytes(hc_mult * n_embd, 0x3C80));
        }

        dst.emplace_back(p + "ffn.gate.weight", "F32", std::vector<int64_t>{n_experts, n_embd}, make_f32_bytes(n_experts * n_embd, 0.05f));
        dst.emplace_back(p + "ffn.gate.bias", "F32", std::vector<int64_t>{n_experts}, make_f32_bytes(n_experts, 0.0f));
        add_fp8(dst, p + "ffn.shared_experts.w1.weight", moe_ff, n_embd);
        add_fp8(dst, p + "ffn.shared_experts.w2.weight", n_embd, moe_ff);
        add_fp8(dst, p + "ffn.shared_experts.w3.weight", moe_ff, n_embd);

        for (uint32_t e = 0; e < n_experts; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            dst.emplace_back(ep + "w1.weight", "I8", std::vector<int64_t>{moe_ff, n_embd / 2}, std::vector<uint8_t>(moe_ff * (n_embd / 2), 0x11));
            dst.emplace_back(ep + "w1.scale", "F8_E8M0", std::vector<int64_t>{moe_ff, n_embd / 32}, std::vector<uint8_t>(moe_ff * (n_embd / 32), 125));
            dst.emplace_back(ep + "w2.weight", "I8", std::vector<int64_t>{n_embd, moe_ff / 2}, std::vector<uint8_t>(n_embd * (moe_ff / 2), 0x11));
            dst.emplace_back(ep + "w2.scale", "F8_E8M0", std::vector<int64_t>{n_embd, moe_ff / 32}, std::vector<uint8_t>(n_embd * (moe_ff / 32), 125));
            dst.emplace_back(ep + "w3.weight", "I8", std::vector<int64_t>{moe_ff, n_embd / 2}, std::vector<uint8_t>(moe_ff * (n_embd / 2), 0x11));
            dst.emplace_back(ep + "w3.scale", "F8_E8M0", std::vector<int64_t>{moe_ff, n_embd / 32}, std::vector<uint8_t>(moe_ff * (n_embd / 32), 125));
        }
    }

    write_safetensors_single(st_dir + "/model-00001-of-00002.safetensors", "", shard0);
    write_safetensors_single(st_dir + "/model-00002-of-00002.safetensors", "", shard1);
    {
        phollama::JsonObject wmap;
        for (const auto& t : shard0) wmap[std::get<0>(t)] = "model-00001-of-00002.safetensors";
        for (const auto& t : shard1) wmap[std::get<0>(t)] = "model-00002-of-00002.safetensors";
        phollama::JsonObject idx;
        idx["weight_map"] = std::move(wmap);
        std::ofstream ofs(st_dir + "/model.safetensors.index.json");
        ofs << phollama::JsonValue(std::move(idx)).dump();
    }

    // Exercise both dense_quant="none" (streaming BF16 FP8 block32) and dense_quant="q8_0", plus multi-ubatch n_batch=4 & n_batch=64
    for (const std::string& dquant : {std::string("none"), std::string("q8_0")}) {
        phollama::EngineLoadOptions lo;
        lo.context_size = 128;
        lo.n_batch = (dquant == "none") ? 4 : 64; // Test both multi-ubatch prefill (10 tokens / 4 = 3 ubatches) and single ubatch
        lo.n_parallel = 1;
        lo.n_gpu_layers = 999;
        lo.cpu_moe = true;
        lo.moe_cache_mib = 32;
        lo.moe_cache_cpu_share = 0.5f;
        lo.lazy_mode = "on";
        lo.cache_type_k = "q8_0";
        lo.cache_type_v = "q8_0";
        lo.dense_quant = dquant;
        lo.enable_mtp = true; // Must auto-disable cleanly for deepseek41
        lo.enable_prefix_cache = true;
        lo.kv_cache_dir = tmp_dir + "/kv_dsv41_" + dquant;

        auto eng = phollama::load_engine(st_dir, lo);
        const auto& meta = eng->metadata();
        CHECK(meta.architecture == "deepseek41");
        CHECK(meta.vocab_size == vocab_size);
        CHECK(meta.tool_call_format == phollama::ToolCallFormat::DeepSeekDsmlV41);
        CHECK(!meta.uses_xml_tool_calls);
        CHECK(!meta.extra_details.at("mtp_enabled").as_bool());
        CHECK(meta.extra_details.at("dense_quant").as_string() == dquant);

        const auto stops = eng->default_stop_sequences();
        CHECK(std::find(stops.begin(), stops.end(), "<｜end▁of▁sentence｜>") != stops.end());

        std::string prompt = eng->format_chat({{"user", "hello world"}}, {}, true);
        CHECK(prompt.find("<｜begin▁of▁sentence｜>") != std::string::npos);
        CHECK(prompt.find("<｜User｜>hello world") != std::string::npos);
        CHECK(prompt.find("<｜Assistant｜><think>") != std::string::npos);

        // Verify official DeepSeek-V4.1 DSML tool prompt, multi-call assistant history,
        // reasoning preservation (no double </think>), and <tool_result> merging.
        {
            auto tools = phollama::JsonValue::parse(R"([
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "days": {"type": "integer"}
                            },
                            "required": ["city"]
                        }
                    }
                }
            ])").as_array();
            phollama::ChatMessage m_sys{"system", "You are helpful.", "", {}};
            phollama::ChatMessage m_user{"user", "Tokyo weather?", "", {}};
            phollama::ChatMessage m_ass;
            m_ass.role = "assistant";
            m_ass.content = "<think>Need weather.</think>\n";
            phollama::JsonObject fn;
            fn["name"] = "get_weather";
            fn["arguments"] = R"({"city":"Tokyo","days":2})";
            phollama::JsonObject tc;
            tc["id"] = "call_0";
            tc["type"] = "function";
            tc["function"] = std::move(fn);
            m_ass.tool_calls.emplace_back(std::move(tc));
            phollama::ChatMessage m_tool{"tool", R"({"temp_c":21})", "call_0", {}};

            std::string tprompt = eng->format_chat({m_sys, m_user, m_ass, m_tool}, tools, true);
            CHECK(tprompt.find("<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nYou are helpful.\n\n## Tools\n\n") != std::string::npos);
            CHECK(tprompt.find("<｜DSML｜ calls>") != std::string::npos);
            CHECK(tprompt.find("<｜DSML｜ invoke name=\"get_weather\">") != std::string::npos);
            CHECK(tprompt.find("<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>") != std::string::npos);
            CHECK(tprompt.find("<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>") != std::string::npos);
            CHECK(tprompt.find("<｜Assistant｜><think>Need weather.</think>\n\n<｜DSML｜ calls>") != std::string::npos);
            CHECK(tprompt.find("<｜Assistant｜></think><think>") == std::string::npos);
            CHECK(tprompt.find("<｜User｜><tool_result>{\"temp_c\":21}</tool_result><｜Assistant｜><think>") != std::string::npos);
        }

        auto toks = eng->tokenize("aaabbbcccdddeeefff", true);
        CHECK(toks.size() >= 6);
        phollama::SamplingParams sp;
        sp.max_tokens = 4;
        sp.temperature = 0.0f;
        sp.seed = 42;
        auto res1 = eng->generate(toks, sp);
        CHECK(res1.token_ids.size() == 4);
        CHECK(!res1.text.empty() || !res1.token_ids.empty());

        // Second request sharing prefix exercises Engram + KV cache reuse + multi-turn
        std::vector<uint32_t> toks2 = toks;
        toks2.push_back(toks[0]);
        toks2.push_back(toks[1]);
        auto res2 = eng->generate(toks2, sp);
        CHECK(res2.token_ids.size() == 4);
    }
}

void test_dspark_v41_e2e_safetensors(const std::string& tmp_dir) {
    std::cout << "[36/36] Testing end-to-end miniature DSpark + DeepseekV41 SafeTensors (Q2_K MoE, markov_w2, SWA prefill, in-graph greedy/stochastic)...\n";

    const std::string st_dir = tmp_dir + "/DeepSeek-V41-DSpark-Mini";
    std::filesystem::create_directories(st_dir);

    const uint32_t vocab_size = 265;
    const uint32_t n_embd = 256;
    const uint32_t markov_rank = 256;
    const uint32_t n_layers = 2;
    const uint32_t n_heads = 4;
    const uint32_t head_dim = 64;
    const uint32_t qk_rope_dim = 32;
    const uint32_t q_lora_rank = 64;
    const uint32_t o_groups = 2;
    const uint32_t o_lora_rank = 32;
    const uint32_t hc_mult = 4;
    const uint32_t hc_mix_dim = (2 + hc_mult) * hc_mult;
    const uint32_t hc_dim = hc_mult * n_embd;
    const uint32_t idx_heads = 2;
    const uint32_t idx_dim = 64;
    const uint32_t n_experts = 4;
    const uint32_t moe_ff = 256; // cols >= 256 activates Q2_K DSpark MoE quantization
    const uint32_t engram_dim = 32;
    const uint32_t engram_rows = 88;

    phollama::JsonObject vocab_obj;
    phollama::JsonArray added_arr;
    auto add_spec = [&](int id, const std::string& tok, bool special) {
        vocab_obj[tok] = id;
        phollama::JsonObject ao;
        ao["id"] = id;
        ao["content"] = tok;
        ao["special"] = special;
        added_arr.emplace_back(std::move(ao));
    };
    add_spec(0, "<unk>", true);
    add_spec(1, "<｜begin▁of▁sentence｜>", true);
    add_spec(2, "<｜end▁of▁sentence｜>", true);
    add_spec(3, "<｜User｜>", true);
    add_spec(4, "<｜Assistant｜>", true);
    add_spec(5, "<think>", false);
    add_spec(6, "</think>", false);
    add_spec(7, "<｜SFT▁end▁of▁sentence｜>", true);
    add_spec(8, "<｜mask｜>", true);
    for (int i = 9; i < static_cast<int>(vocab_size); ++i) {
        char ch = static_cast<char>('a' + ((i - 9) % 26));
        std::string t(1 + ((i - 9) / 26), ch);
        vocab_obj[t] = i;
    }
    uint32_t cvocab_actual = 0;
    {
        std::vector<std::string> raw_t(vocab_size);
        std::vector<uint8_t> is_add(vocab_size, 0);
        for (const auto& [k, v] : vocab_obj) {
            int idx = static_cast<int>(v.as_int());
            raw_t[static_cast<size_t>(idx)] = k;
        }
        for (int i = 0; i <= 8; ++i) is_add[static_cast<size_t>(i)] = 1;
        (void)phollama::compute_dsv41_engram_token_map(raw_t, is_add, true, &cvocab_actual);
    }
    phollama::JsonObject tok_root;
    phollama::JsonObject tok_mod;
    tok_mod["type"] = "BPE";
    tok_mod["vocab"] = std::move(vocab_obj);
    phollama::JsonArray merges_arr;
    merges_arr.emplace_back("a a");
    tok_mod["merges"] = std::move(merges_arr);
    tok_root["model"] = std::move(tok_mod);
    tok_root["added_tokens"] = std::move(added_arr);
    phollama::JsonObject dec_obj;
    dec_obj["type"] = "ByteLevel";
    tok_root["decoder"] = std::move(dec_obj);
    {
        std::ofstream ofs(st_dir + "/tokenizer.json");
        ofs << phollama::JsonValue(std::move(tok_root)).dump();
    }
    {
        phollama::JsonObject tc;
        tc["bos_token"] = "<｜begin▁of▁sentence｜>";
        tc["eos_token"] = "<｜end▁of▁sentence｜>";
        std::ofstream ofs(st_dir + "/tokenizer_config.json");
        ofs << phollama::JsonValue(std::move(tc)).dump();
    }
    {
        phollama::JsonObject cfg;
        phollama::JsonArray archs;
        archs.emplace_back("DeepseekV41ForCausalLM");
        cfg["architectures"] = std::move(archs);
        cfg["model_type"] = "deepseek_v41";
        cfg["vocab_size"] = static_cast<int64_t>(vocab_size);
        cfg["hidden_size"] = static_cast<int64_t>(n_embd);
        cfg["num_hidden_layers"] = static_cast<int64_t>(n_layers);
        cfg["num_attention_heads"] = static_cast<int64_t>(n_heads);
        cfg["num_key_value_heads"] = 1;
        cfg["head_dim"] = static_cast<int64_t>(head_dim);
        cfg["qk_rope_head_dim"] = static_cast<int64_t>(qk_rope_dim);
        cfg["q_lora_rank"] = static_cast<int64_t>(q_lora_rank);
        cfg["o_groups"] = static_cast<int64_t>(o_groups);
        cfg["o_lora_rank"] = static_cast<int64_t>(o_lora_rank);
        cfg["hc_mult"] = static_cast<int64_t>(hc_mult);
        cfg["hc_sinkhorn_iters"] = 4;
        cfg["hc_eps"] = 1e-6;
        cfg["max_position_embeddings"] = 512;
        cfg["rms_norm_eps"] = 1e-6;
        cfg["sliding_window"] = 4;
        cfg["rope_theta"] = 10000.0;
        cfg["compress_rope_theta"] = 10000.0;
        phollama::JsonArray cr;
        cr.emplace_back(2);
        cr.emplace_back(2);
        cfg["compress_ratios"] = std::move(cr);
        phollama::JsonArray kvs;
        kvs.emplace_back(0);
        cfg["kv_source_layer_ids"] = std::move(kvs);
        phollama::JsonArray idxs;
        idxs.emplace_back(0);
        cfg["index_source_layer_ids"] = std::move(idxs);
        cfg["candidate_source_layer_id"] = -1;
        cfg["index_n_heads"] = static_cast<int64_t>(idx_heads);
        cfg["index_head_dim"] = static_cast<int64_t>(idx_dim);
        cfg["index_topk"] = 16;
        cfg["n_routed_experts"] = static_cast<int64_t>(n_experts);
        cfg["num_experts_per_tok"] = 2;
        cfg["moe_intermediate_size"] = static_cast<int64_t>(moe_ff);
        cfg["n_shared_experts"] = 1;
        cfg["routed_scaling_factor"] = 1.0;
        cfg["norm_topk_prob"] = true;
        cfg["swiglu_limit"] = 8.0;
        phollama::JsonArray el;
        el.emplace_back(1);
        cfg["engram_layer_ids"] = std::move(el);
        cfg["engram_max_ngram_size"] = 3;
        cfg["engram_n_heads"] = 2;
        cfg["engram_vocab_size"] = 16;
        cfg["engram_head_dim"] = static_cast<int64_t>(engram_dim);
        phollama::JsonArray ene;
        ene.emplace_back(static_cast<int64_t>(engram_rows));
        cfg["engram_num_embeddings"] = std::move(ene);
        cfg["engram_pad_token_id"] = 0;
        cfg["engram_compressed_vocab_size"] = static_cast<int64_t>(cvocab_actual);
        cfg["bos_token_id"] = 1;
        cfg["eos_token_id"] = 2;
        cfg["num_nextn_predict_layers"] = 1;
        cfg["dspark_block_size"] = 4;
        cfg["dspark_noise_token_id"] = 8;
        cfg["dspark_n_routed_experts"] = static_cast<int64_t>(n_experts);
        cfg["dspark_num_experts_per_tok"] = 2;
        phollama::JsonArray tlids;
        tlids.emplace_back(0);
        tlids.emplace_back(1);
        cfg["dspark_target_layer_ids"] = std::move(tlids);
        phollama::JsonObject qcfg;
        phollama::JsonArray wbs;
        wbs.emplace_back(32);
        wbs.emplace_back(32);
        qcfg["weight_block_size"] = std::move(wbs);
        qcfg["scale_fmt"] = "ue8m0";
        cfg["quantization_config"] = std::move(qcfg);
        std::ofstream ofs(st_dir + "/config.json");
        ofs << phollama::JsonValue(std::move(cfg)).dump();
    }

    auto make_f32_bytes = [](size_t count, float val) {
        std::vector<uint8_t> b(count * 4);
        for (size_t i = 0; i < count; ++i) {
            float v = val + static_cast<float>((i % 7)) * 0.01f;
            std::memcpy(b.data() + i * 4, &v, 4);
        }
        return b;
    };
    auto make_bf16_bytes = [](size_t count, uint16_t val) {
        std::vector<uint8_t> b(count * 2);
        for (size_t i = 0; i < count; ++i) {
            uint16_t v = static_cast<uint16_t>(val + (i & 3u));
            std::memcpy(b.data() + i * 2, &v, 2);
        }
        return b;
    };

    using StEntryTuple = std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>;
    std::vector<StEntryTuple> shard0;
    std::vector<StEntryTuple> shard1;
    std::vector<StEntryTuple> shard_mtp;

    auto add_fp8 = [&](std::vector<StEntryTuple>& dst, const std::string& wname, int64_t rows, int64_t cols) {
        std::vector<uint8_t> w(static_cast<size_t>(rows * cols), 0x30);
        int64_t sr = (rows + 31) / 32;
        int64_t sc = (cols + 31) / 32;
        std::vector<uint8_t> s(static_cast<size_t>(sr * sc), 125);
        dst.emplace_back(wname, "F8_E4M3", std::vector<int64_t>{rows, cols}, std::move(w));
        std::string sname = wname.substr(0, wname.size() - 7) + ".scale";
        dst.emplace_back(sname, "U8", std::vector<int64_t>{sr, sc}, std::move(s));
    };

    auto add_fp8_non_eog = [&](std::vector<StEntryTuple>& dst, const std::string& wname, int64_t rows, int64_t cols) {
        std::vector<uint8_t> w(static_cast<size_t>(rows * cols), 0x38); // F8_E4M3 1.0
        for (int64_t r = 0; r < std::min<int64_t>(9, rows); ++r) {
            std::fill_n(w.data() + r * cols, cols, static_cast<uint8_t>(0x00));
        }
        int64_t sr = (rows + 31) / 32;
        int64_t sc = (cols + 31) / 32;
        std::vector<uint8_t> s(static_cast<size_t>(sr * sc), 125);
        dst.emplace_back(wname, "F8_E4M3", std::vector<int64_t>{rows, cols}, std::move(w));
        std::string sname = wname.substr(0, wname.size() - 7) + ".scale";
        dst.emplace_back(sname, "U8", std::vector<int64_t>{sr, sc}, std::move(s));
    };

    shard0.emplace_back("embed.weight", "BF16", std::vector<int64_t>{vocab_size, n_embd}, make_bf16_bytes(vocab_size * n_embd, 0x3D80));
    shard0.emplace_back("norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
    add_fp8_non_eog(shard0, "head.weight", vocab_size, n_embd);

    shard1.emplace_back("layers.1.engram.embed.weight", "F8_E4M3",
                        std::vector<int64_t>{engram_rows, engram_dim},
                        std::vector<uint8_t>(engram_rows * engram_dim, 0x30));
    shard1.emplace_back("layers.1.engram.embed.scale", "U8",
                        std::vector<int64_t>{engram_rows, engram_dim / 32},
                        std::vector<uint8_t>(engram_rows * (engram_dim / 32), 125));

    auto add_layer = [&](std::vector<StEntryTuple>& dst, const std::string& p, bool has_comp, bool has_engram) {
        dst.emplace_back(p + "attn_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        dst.emplace_back(p + "ffn_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
        dst.emplace_back(p + "attn.attn_sink", "F32", std::vector<int64_t>{n_heads}, make_f32_bytes(n_heads, 0.0f));
        add_fp8(dst, p + "attn.wq_a.weight", q_lora_rank, n_embd);
        dst.emplace_back(p + "attn.q_norm.weight", "F32", std::vector<int64_t>{q_lora_rank}, make_f32_bytes(q_lora_rank, 1.0f));
        add_fp8(dst, p + "attn.wq_b.weight", n_heads * head_dim, q_lora_rank);
        add_fp8(dst, p + "attn.wkv.weight", head_dim, n_embd);
        dst.emplace_back(p + "attn.kv_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
        add_fp8(dst, p + "attn.wo_a.weight", o_groups * o_lora_rank, n_heads * head_dim / o_groups);
        add_fp8(dst, p + "attn.wo_b.weight", n_embd, o_groups * o_lora_rank);

        dst.emplace_back(p + "hc_attn_fn", "BF16", std::vector<int64_t>{hc_mix_dim, hc_dim}, make_bf16_bytes(hc_mix_dim * hc_dim, 0x3C00));
        dst.emplace_back(p + "hc_attn_base", "F32", std::vector<int64_t>{hc_mix_dim}, make_f32_bytes(hc_mix_dim, 0.1f));
        dst.emplace_back(p + "hc_attn_scale", "F32", std::vector<int64_t>{3}, make_f32_bytes(3, 0.5f));
        dst.emplace_back(p + "hc_ffn_fn", "BF16", std::vector<int64_t>{hc_mix_dim, hc_dim}, make_bf16_bytes(hc_mix_dim * hc_dim, 0x3C00));
        dst.emplace_back(p + "hc_ffn_base", "F32", std::vector<int64_t>{hc_mix_dim}, make_f32_bytes(hc_mix_dim, 0.1f));
        dst.emplace_back(p + "hc_ffn_scale", "F32", std::vector<int64_t>{3}, make_f32_bytes(3, 0.5f));

        if (has_comp) {
            add_fp8(dst, p + "attn.compressor.wkv.weight", head_dim, n_embd);
            dst.emplace_back(p + "attn.compressor.norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32_bytes(head_dim, 1.0f));
            add_fp8(dst, p + "attn.compressor.wgate.weight", head_dim, n_embd);
            add_fp8(dst, p + "attn.indexer.wk.weight", idx_dim, head_dim);
            dst.emplace_back(p + "attn.indexer.k_norm.weight", "F32", std::vector<int64_t>{idx_dim}, make_f32_bytes(idx_dim, 1.0f));
            add_fp8(dst, p + "attn.indexer.wq_b.weight", idx_heads * idx_dim, q_lora_rank);
            dst.emplace_back(p + "attn.indexer.weights_proj.weight", "BF16", std::vector<int64_t>{idx_heads, n_embd}, make_bf16_bytes(idx_heads * n_embd, 0x3C80));
        }
        if (has_engram) {
            add_fp8(dst, p + "engram.wkv.weight", n_embd * (hc_mult + 1), 4 * engram_dim);
            dst.emplace_back(p + "engram.q_weight", "BF16", std::vector<int64_t>{hc_mult, n_embd}, make_bf16_bytes(hc_mult * n_embd, 0x3C80));
            dst.emplace_back(p + "engram.k_weight", "BF16", std::vector<int64_t>{hc_mult, n_embd}, make_bf16_bytes(hc_mult * n_embd, 0x3C80));
        }

        dst.emplace_back(p + "ffn.gate.weight", "F32", std::vector<int64_t>{n_experts, n_embd}, make_f32_bytes(n_experts * n_embd, 0.05f));
        dst.emplace_back(p + "ffn.gate.bias", "F32", std::vector<int64_t>{n_experts}, make_f32_bytes(n_experts, 0.0f));
        add_fp8(dst, p + "ffn.shared_experts.w1.weight", moe_ff, n_embd);
        add_fp8(dst, p + "ffn.shared_experts.w2.weight", n_embd, moe_ff);
        add_fp8(dst, p + "ffn.shared_experts.w3.weight", moe_ff, n_embd);

        for (uint32_t e = 0; e < n_experts; ++e) {
            const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
            dst.emplace_back(ep + "w1.weight", "I8", std::vector<int64_t>{moe_ff, n_embd / 2}, std::vector<uint8_t>(moe_ff * (n_embd / 2), 0x11));
            dst.emplace_back(ep + "w1.scale", "F8_E8M0", std::vector<int64_t>{moe_ff, n_embd / 32}, std::vector<uint8_t>(moe_ff * (n_embd / 32), 125));
            dst.emplace_back(ep + "w2.weight", "I8", std::vector<int64_t>{n_embd, moe_ff / 2}, std::vector<uint8_t>(n_embd * (moe_ff / 2), 0x11));
            dst.emplace_back(ep + "w2.scale", "F8_E8M0", std::vector<int64_t>{n_embd, moe_ff / 32}, std::vector<uint8_t>(n_embd * (moe_ff / 32), 125));
            dst.emplace_back(ep + "w3.weight", "I8", std::vector<int64_t>{moe_ff, n_embd / 2}, std::vector<uint8_t>(moe_ff * (n_embd / 2), 0x11));
            dst.emplace_back(ep + "w3.scale", "F8_E8M0", std::vector<int64_t>{moe_ff, n_embd / 32}, std::vector<uint8_t>(moe_ff * (n_embd / 32), 125));
        }
    };

    add_layer(shard0, "layers.0.", true, false);
    add_layer(shard1, "layers.1.", false, true);

    // DSpark mtp.0 draft tensors (layer 0 + projection + markov/confidence heads)
    add_fp8(shard_mtp, "mtp.0.main_proj.weight", n_embd, n_embd * 2);
    shard_mtp.emplace_back("mtp.0.main_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
    shard_mtp.emplace_back("mtp.0.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_bytes(n_embd, 1.0f));
    shard_mtp.emplace_back("mtp.0.markov_head.embed.weight", "BF16", std::vector<int64_t>{vocab_size, markov_rank},
                           make_bf16_bytes(vocab_size * markov_rank, 0x3C00));
    add_fp8_non_eog(shard_mtp, "mtp.0.markov_head.head.weight", vocab_size, markov_rank);
    shard_mtp.emplace_back("mtp.0.confidence_head.proj.weight", "F32",
                           std::vector<int64_t>{1, n_embd + markov_rank}, make_f32_bytes(n_embd + markov_rank, 0.25f));
    add_layer(shard_mtp, "mtp.0.", false, false);

    write_safetensors_single(st_dir + "/model-00001-of-00003.safetensors", "", shard0);
    write_safetensors_single(st_dir + "/model-00002-of-00003.safetensors", "", shard1);
    write_safetensors_single(st_dir + "/model-00003-of-00003.safetensors", "", shard_mtp);
    {
        phollama::JsonObject wmap;
        for (const auto& t : shard0) wmap[std::get<0>(t)] = "model-00001-of-00003.safetensors";
        for (const auto& t : shard1) wmap[std::get<0>(t)] = "model-00002-of-00003.safetensors";
        for (const auto& t : shard_mtp) wmap[std::get<0>(t)] = "model-00003-of-00003.safetensors";
        phollama::JsonObject idx;
        idx["weight_map"] = std::move(wmap);
        std::ofstream ofs(st_dir + "/model.safetensors.index.json");
        ofs << phollama::JsonValue(std::move(idx)).dump();
    }

    phollama::EngineLoadOptions lo;
    lo.context_size = 128;
    lo.n_batch = 4; // Multi-ubatch prefill exercises SWA keep_from skip + suffix injection
    lo.n_parallel = 1;
    lo.n_gpu_layers = 999;
    lo.cpu_moe = true;
    lo.moe_cache_mib = 32;
    lo.moe_cache_cpu_share = 0.5f;
    lo.lazy_mode = "on";
    lo.cache_type_k = "q8_0";
    lo.cache_type_v = "q8_0";
    lo.dense_quant = "q8_0";
    lo.enable_mtp = true;
    lo.enable_prefix_cache = true;
    lo.kv_cache_dir = tmp_dir + "/kv_dspark_v41";

    auto eng = phollama::load_engine(st_dir, lo);
    const auto& meta = eng->metadata();
    CHECK(meta.architecture == "deepseek41");
    CHECK(meta.extra_details.at("mtp_enabled").as_bool());

    // Prompt >= 10 tokens so keep_from > 0 with sliding_window=4 & n_batch=4
    std::vector<uint32_t> toks = {1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};

    // Greedy decode exercises in-graph greedy draw + output_logits=false
    phollama::SamplingParams sp_greedy;
    sp_greedy.max_tokens = 6;
    sp_greedy.temperature = 0.0f;
    sp_greedy.seed = 42;
    auto res1 = eng->generate(toks, sp_greedy);
    CHECK(res1.token_ids.size() == 6);

    // Turn 2 with prefix reuse + stochastic temperature > 0 exercises SWA reuse & in-graph draw
    std::vector<uint32_t> toks2 = toks;
    toks2.insert(toks2.end(), res1.token_ids.begin(), res1.token_ids.end());
    toks2.push_back(20);
    toks2.push_back(21);
    phollama::SamplingParams sp_stoch;
    sp_stoch.max_tokens = 6;
    sp_stoch.temperature = 0.7f;
    sp_stoch.top_k = 16;
    sp_stoch.top_p = 0.95f;
    sp_stoch.seed = 99;
    auto res2 = eng->generate(toks2, sp_stoch);
    CHECK(res2.token_ids.size() == 6);
}
#endif

class MockDefaultSamplingEngine final : public phollama::InferenceEngine {
public:
    MockDefaultSamplingEngine() {
        meta_.model_name = "mock-sampling-defaults";
        meta_.architecture = "qwen4exp";
        meta_.format = "safetensors";
        meta_.quantization = "Q2_K";
        meta_.vocab_size = 1000;
        meta_.max_context_tokens = 4096;
        meta_.is_photon = false;
        meta_.supports_prefix_cache = true;
        meta_.default_sampling.has_temperature = true;
        meta_.default_sampling.temperature = 1.0f;
        meta_.default_sampling.has_top_p = true;
        meta_.default_sampling.top_p = 0.95f;
        meta_.default_sampling.has_top_k = true;
        meta_.default_sampling.top_k = 20;
        meta_.default_sampling.has_repeat_penalty = true;
        meta_.default_sampling.repeat_penalty = 1.12f;
        meta_.default_sampling.has_presence_penalty = true;
        meta_.default_sampling.presence_penalty = 0.3f;
    }

    const phollama::ModelMetadata& metadata() const override { return meta_; }
    void set_chat_template_has_think(bool v) { meta_.chat_template_has_think = v; }
    std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
        if (text == "<think></think>") {
            return {248068, 248069};
        }
        std::vector<uint32_t> ids;
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<uint32_t>(c));
        return ids;
    }
    std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
        std::string s;
        for (uint32_t id : ids) {
            if (id < 256) s.push_back(static_cast<char>(id));
        }
        return s;
    }
    std::string format_chat(const std::vector<phollama::ChatMessage>& msgs,
                            const phollama::JsonArray&,
                            bool add_gen) const override {
        std::string out;
        for (const auto& m : msgs) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        if (add_gen) out += "<|im_start|>assistant\n";
        return out;
    }
    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
        return phollama::parse_assistant_output_text(raw_text);
    }
    std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
    std::string inspect_report() const override { return "MockDefaultSamplingEngine\n"; }

    phollama::GenerationResult generate(
        const std::vector<uint32_t>& prompt_tokens,
        const phollama::SamplingParams& sp,
        const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
        last_sp = sp;
        last_prompt = detokenize(prompt_tokens, false);
        phollama::GenerationResult res;
        res.text = "ok";
        res.token_ids = {'o', 'k'};
        res.finish_reason = "stop";
        res.stats.prompt_tokens = prompt_tokens.size();
        res.stats.completion_tokens = 2;
        if (on_token) on_token('o', "ok");
        return res;
    }

    mutable phollama::SamplingParams last_sp;
    mutable std::string last_prompt;

private:
    phollama::ModelMetadata meta_;
};

void test_sampling_defaults_and_chatml_think(const std::string& tmp_dir) {
    std::cout << "[37/37] Testing ModelSamplingDefaults extraction, server inheritance, WebUI controls, and ChatML <think> handling...\n";

    // 1. SafeTensors generation_config.json extraction
    {
        std::string st_dir = tmp_dir + "/st_sampling_defaults";
        ::mkdir(st_dir.c_str(), 0755);
        std::ofstream(st_dir + "/config.json") << R"({"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","vocab_size":261,"hidden_size":64,"num_hidden_layers":1,"max_position_embeddings":512})";
        std::ofstream(st_dir + "/generation_config.json") << R"({"temperature":0.65,"top_p":0.92,"top_k":25,"repetition_penalty":1.05})";
        std::vector<uint8_t> dummy(64, 0);
        write_safetensors_single(st_dir + "/model.safetensors", "", {{"model.norm.weight", "F32", {16}, dummy}});

        auto meta = phollama::probe_model_metadata(st_dir);
        CHECK(meta.default_sampling.has_temperature);
        CHECK(std::abs(meta.default_sampling.temperature - 0.65f) < 1e-4f);
        CHECK(meta.default_sampling.has_top_p);
        CHECK(std::abs(meta.default_sampling.top_p - 0.92f) < 1e-4f);
        CHECK(meta.default_sampling.has_top_k);
        CHECK(meta.default_sampling.top_k == 25u);
        CHECK(meta.default_sampling.has_repeat_penalty);
        CHECK(std::abs(meta.default_sampling.repeat_penalty - 1.05f) < 1e-4f);
    }

    // 2. Ollama manifest with both generation_config.json and application/vnd.ollama.image.params (params overrides generation_config)
    {
        std::string ol_root = tmp_dir + "/ol_sampling_store";
        std::string ol_blobs = ol_root + "/blobs";
        std::string ol_mf = ol_root + "/manifests/registry.ollama.ai/library/qwen4";
        for (const auto& d : {ol_root, ol_blobs,
                              ol_root + "/manifests",
                              ol_root + "/manifests/registry.ollama.ai",
                              ol_root + "/manifests/registry.ollama.ai/library",
                              ol_mf}) {
            ::mkdir(d.c_str(), 0755);
        }
        auto put_blob = [&](const std::string& hex, const std::string& body) {
            std::ofstream(ol_blobs + "/sha256-" + hex) << body;
            return "sha256:" + hex;
        };
        std::string cfg_dig = put_blob("910001", R"({"model_format":"safetensors","file_type":"q4_k_m"})");
        std::string jcfg_dig = put_blob("910002", R"({"architectures":["Qwen4ForCausalLM"],"model_type":"qwen4_moe","vocab_size":261,"hidden_size":64,"num_hidden_layers":1,"max_position_embeddings":4096})");
        std::string gcfg_dig = put_blob("910003", R"({"temperature":0.6,"top_k":40,"top_p":0.9})");
        std::string params_dig = put_blob("910004", R"({"temperature":1.0,"top_k":20,"top_p":0.95,"repeat_penalty":1.15})");
        std::vector<uint8_t> dummy_t(64, 0);
        write_safetensors_single(ol_blobs + "/sha256-910005", "", {{"model.norm.weight", "F32", {16}, dummy_t}});

        phollama::JsonArray layers;
        auto add_l = [&](const std::string& mt, const std::string& dig, const std::string& name) {
            phollama::JsonObject l;
            l["mediaType"] = mt;
            l["digest"] = dig;
            if (!name.empty()) l["name"] = name;
            layers.emplace_back(std::move(l));
        };
        add_l("application/vnd.ollama.image.tensor", "sha256:910005", "model.norm.weight");
        add_l("application/vnd.ollama.image.json", jcfg_dig, "config.json");
        add_l("application/vnd.ollama.image.json", gcfg_dig, "generation_config.json");
        add_l("application/vnd.ollama.image.params", params_dig, "");

        phollama::JsonObject mf;
        mf["schemaVersion"] = 2;
        mf["mediaType"] = "application/vnd.docker.distribution.manifest.v2+json";
        phollama::JsonObject cfg_obj;
        cfg_obj["digest"] = cfg_dig;
        mf["config"] = std::move(cfg_obj);
        mf["layers"] = std::move(layers);
        std::string mf_path = ol_mf + "/35b-a3b";
        std::ofstream(mf_path) << phollama::JsonValue(std::move(mf)).dump();

        auto meta = phollama::probe_model_metadata(mf_path);
        CHECK(meta.default_sampling.has_temperature);
        CHECK(std::abs(meta.default_sampling.temperature - 1.0f) < 1e-4f);
        CHECK(meta.default_sampling.has_top_k);
        CHECK(meta.default_sampling.top_k == 20u);
        CHECK(meta.default_sampling.has_top_p);
        CHECK(std::abs(meta.default_sampling.top_p - 0.95f) < 1e-4f);
        CHECK(meta.default_sampling.has_repeat_penalty);
        CHECK(std::abs(meta.default_sampling.repeat_penalty - 1.15f) < 1e-4f);
    }

    // 3. Server /v1/models default_sampling exposure, inheritance, explicit override, and Thinking Budget = 0 on ChatML
    {
        auto meng = std::make_shared<MockDefaultSamplingEngine>();
        phollama::ModelRegistry reg;
        reg.register_external_engine(meng, "mock-sampling-defaults");
        phollama::ServerConfig scfg;
        phollama::HttpServer srv(reg, scfg);

        auto mj = phollama::JsonValue::parse(extract_http_body(
            http_request_socketpair(srv, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")));
        const auto& m0 = mj.at_or_null("data").as_array().at(0);
        CHECK(m0.contains("default_sampling"));
        const auto& ds = m0.at_or_null("default_sampling");
        CHECK(std::abs(ds.at_or_null("temperature").as_double() - 1.0) < 1e-4);
        CHECK(ds.at_or_null("top_k").as_int() == 20);
        CHECK(std::abs(ds.at_or_null("top_p").as_double() - 0.95) < 1e-4);
        CHECK(std::abs(ds.at_or_null("repeat_penalty").as_double() - 1.12) < 1e-4);
        CHECK(std::abs(ds.at_or_null("presence_penalty").as_double() - 0.3) < 1e-4);

        // Omitted sampling params inherit model defaults
        std::string b1 = R"({"model":"mock-sampling-defaults","messages":[{"role":"user","content":"Hi"}],"stream":false})";
        std::string r1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(b1.size()) + "\r\n\r\n" + b1;
        (void)http_request_socketpair(srv, r1);
        CHECK(std::abs(meng->last_sp.temperature - 1.0f) < 1e-4f);
        CHECK(meng->last_sp.top_k == 20u);
        CHECK(std::abs(meng->last_sp.top_p - 0.95f) < 1e-4f);
        CHECK(std::abs(meng->last_sp.repeat_penalty - 1.12f) < 1e-4f);
        CHECK(std::abs(meng->last_sp.presence_penalty - 0.3f) < 1e-4f);

        // Explicit overrides preserve non-overridden model defaults and bypass thinking on reasoning_budget_tokens=0
        std::string b2 = R"({"model":"mock-sampling-defaults","messages":[{"role":"user","content":"Hi"}],"temperature":0.3,"repeat_penalty":1.25,"reasoning_budget_tokens":0,"stream":false})";
        std::string r2 = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(b2.size()) + "\r\n\r\n" + b2;
        (void)http_request_socketpair(srv, r2);
        CHECK(std::abs(meng->last_sp.temperature - 0.3f) < 1e-4f);
        CHECK(std::abs(meng->last_sp.repeat_penalty - 1.25f) < 1e-4f);
        CHECK(meng->last_sp.top_k == 20u);
        CHECK(std::abs(meng->last_sp.top_p - 0.95f) < 1e-4f);
        CHECK(meng->last_sp.prompt_opens_think == false);
        CHECK(meng->last_prompt.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n") != std::string::npos);

        // Non-thinking Instruct templates (like Qwen3-4B-Instruct-2507) mention <think> when parsing history
        // but emit only <|im_start|>assistant\n in add_generation_prompt and have no enable_thinking switch.
        const std::string qwen3_instruct_tmpl =
            "{%- elif message.role == \"assistant\" %}\n"
            "  {%- if '</think>' in content %}\n"
            "    {%- set reasoning_content = ((content.split('</think>')|first).rstrip('\\n').split('<think>')|last).lstrip('\\n') %}\n"
            "  {%- endif %}\n"
            "{%- endif %}\n"
            "{%- if add_generation_prompt %}\n"
            "  {{- '<|im_start|>assistant\\n' }}\n"
            "{%- endif %}\n";
        const std::string qwen3_hybrid_tmpl =
            "{%- if add_generation_prompt %}\n"
            "  {{- '<|im_start|>assistant\\n' }}\n"
            "  {%- if enable_thinking is defined and enable_thinking is false %}\n"
            "    {{- '<think>\\n\\n</think>\\n\\n' }}\n"
            "  {%- endif %}\n"
            "{%- endif %}\n";
        const std::string qwen3_thinking_tmpl =
            "{%- if add_generation_prompt %}\n"
            "  {{- '<|im_start|>assistant\\n<think>\\n' }}\n"
            "{%- endif %}\n";
        CHECK(!phollama::chat_template_supports_thinking_prompt(qwen3_instruct_tmpl));
        CHECK(phollama::chat_template_supports_thinking_prompt(qwen3_hybrid_tmpl));
        CHECK(phollama::chat_template_supports_thinking_prompt(qwen3_thinking_tmpl));
        CHECK(phollama::chat_template_supports_thinking_prompt(""));

        // Server must NOT inject <think>\n\n</think>\n\n when chat_template_has_think is false even with budget=0
        meng->set_chat_template_has_think(false);
        std::string b3 = R"({"model":"mock-sampling-defaults","messages":[{"role":"user","content":"Hi"}],"reasoning_budget_tokens":0,"stream":false})";
        std::string r3 = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                         std::to_string(b3.size()) + "\r\n\r\n" + b3;
        (void)http_request_socketpair(srv, r3);
        CHECK(meng->last_sp.prompt_opens_think == false);
        CHECK(meng->last_prompt.rfind("<|im_start|>assistant\n<think>\n\n</think>\n\n") == std::string::npos);
        CHECK(meng->last_prompt.rfind("<|im_start|>assistant\n") == meng->last_prompt.size() - std::string("<|im_start|>assistant\n").size());
        meng->set_chat_template_has_think(true);
    }

    // 3b. Low-bit MoE anti-loop sampling guard
    {
        CHECK(phollama::is_low_bit_moe_quant("q2_k"));
        CHECK(phollama::is_low_bit_moe_quant(" Q2_0 "));
        CHECK(phollama::is_low_bit_moe_quant("iq2_xxs"));
        CHECK(phollama::is_low_bit_moe_quant("iq2_xs"));
        CHECK(phollama::is_low_bit_moe_quant("iq2_s"));
        CHECK(phollama::is_low_bit_moe_quant("iq1_s"));
        CHECK(!phollama::is_low_bit_moe_quant("q4_0"));
        CHECK(!phollama::is_low_bit_moe_quant("mixed"));
        CHECK(!phollama::is_low_bit_moe_quant("none"));

        phollama::ModelSamplingDefaults d_neutral;
        d_neutral.has_repeat_penalty = true;
        d_neutral.repeat_penalty = 1.0f;
        d_neutral.has_presence_penalty = true;
        d_neutral.presence_penalty = 0.0f;
        d_neutral.has_min_p = true;
        d_neutral.min_p = 0.0f;
        phollama::apply_low_bit_moe_sampling_guard(d_neutral, "q2_k");
        CHECK(d_neutral.has_repeat_penalty && std::abs(d_neutral.repeat_penalty - 1.05f) < 1e-4f);
        CHECK(d_neutral.has_presence_penalty && std::abs(d_neutral.presence_penalty - 0.6f) < 1e-4f);
        CHECK(d_neutral.has_min_p && std::abs(d_neutral.min_p - 0.05f) < 1e-4f);

        phollama::ModelSamplingDefaults d_custom;
        d_custom.has_presence_penalty = true;
        d_custom.presence_penalty = 0.3f;
        d_custom.has_min_p = true;
        d_custom.min_p = 0.02f;
        phollama::apply_low_bit_moe_sampling_guard(d_custom, "q2_k");
        CHECK(!d_custom.has_repeat_penalty);
        CHECK(std::abs(d_custom.presence_penalty - 0.3f) < 1e-4f);
        CHECK(std::abs(d_custom.min_p - 0.02f) < 1e-4f);

        phollama::ModelSamplingDefaults d_q4;
        d_q4.has_repeat_penalty = true;
        d_q4.repeat_penalty = 1.0f;
        phollama::apply_low_bit_moe_sampling_guard(d_q4, "q4_0");
        CHECK(std::abs(d_q4.repeat_penalty - 1.0f) < 1e-4f);
        CHECK(!d_q4.has_presence_penalty);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 4. LlamaEngine::format_chat <think>\n append + penalty sampling generation
    {
        std::string gguf_path = tmp_dir + "/toy-qwen-think-tmpl.gguf";
        const char* think_tmpl =
            "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<think>\n' }}{% endif %}";
        create_toy_gguf_llama_model(gguf_path, 321, think_tmpl);

        phollama::EngineLoadOptions lopts;
        lopts.n_gpu_layers = 0;
        lopts.n_parallel = 1;
        lopts.context_size = 256;
        auto eng = phollama::load_engine(gguf_path, lopts);

        std::string fmt = eng->format_chat({{"user", "hello"}}, {}, true);
        const std::string expected_suffix = "<|im_start|>assistant\n<think>\n";
        CHECK(fmt.size() >= expected_suffix.size() &&
              fmt.compare(fmt.size() - expected_suffix.size(), expected_suffix.size(), expected_suffix) == 0);

        auto toks = eng->tokenize(fmt, true);
        phollama::SamplingParams sp;
        sp.temperature = 0.7f;
        sp.repeat_penalty = 1.1f;
        sp.presence_penalty = 0.5f;
        sp.max_tokens = 8;
        auto res = eng->generate(toks, sp);
        CHECK(!res.token_ids.empty() && res.token_ids.size() <= 8);

        // Forced thinking-budget wrapup produces a closed </think> section and non-empty answer content.
        phollama::SamplingParams sp_wrap;
        sp_wrap.temperature = 0.0f;
        sp_wrap.max_tokens = 48;
        sp_wrap.reasoning_budget_tokens = 1;
        sp_wrap.prompt_opens_think = true;
        auto wrap_res = eng->generate(toks, sp_wrap);
        CHECK(wrap_res.stats.thinking_budget_forced_close == true);
        CHECK(wrap_res.text.find("</think>") != std::string::npos);
        auto parsed_wrap = eng->parse_assistant_output("<think>" + wrap_res.text);
        CHECK(!parsed_wrap.content.empty());
    }
#endif

    // 5. Precision-sensitive dense tensors stay protected from 4-bit quantization
    CHECK(phollama::is_precision_sensitive_dense_tensor("token_embd.weight", true));
    CHECK(phollama::is_precision_sensitive_dense_tensor("token_embd.weight", false));
    CHECK(phollama::is_precision_sensitive_dense_tensor("output.weight", false));
    CHECK(phollama::is_precision_sensitive_dense_tensor("blk.0.hc_attn_down_inject.weight", false));
    CHECK(phollama::is_precision_sensitive_dense_tensor("blk.0.hc_ffn_up.weight", false));
    CHECK(!phollama::is_precision_sensitive_dense_tensor("blk.0.attn_q.weight", false));
    CHECK(!phollama::is_precision_sensitive_dense_tensor("blk.0.ffn_gate.weight", false));
}

void test_qwen_xml_tools_and_disconnect_fixes(const std::string& tmp_dir) {
    std::cout << "[38/38] Testing Qwen XML tool calls, lazy grammar, half-close disconnect, and chunked HTTP...\n";

    // 1. Qwen3.5 / Qwen3-Coder XML & fenced JSON tool payload parsing
    {
        std::string xml_out =
            "<think>\nLet me inspect the file.\n</think>\n\n"
            "Checking now."
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\nsrc/main.cpp\n</parameter>\n"
            "<parameter=line>\n42\n</parameter>\n"
            "<parameter=id>\n0123\n</parameter>\n"
            "<parameter=code>\n    int x = 1;\n    return x;\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
            "<function=ping></function>";

        auto parsed = phollama::parse_assistant_output_text(xml_out);
        CHECK(parsed.reasoning_content == "Let me inspect the file.");
        CHECK(parsed.content == "Checking now.");
        CHECK(parsed.tool_calls.size() == 2);
        CHECK(parsed.tool_calls[0].at_or_null("function").at_or_null("name").as_string() == "read_file");
        auto args0 = phollama::JsonValue::parse(parsed.tool_calls[0].at_or_null("function").at_or_null("arguments").as_string());
        CHECK(args0.at_or_null("path").as_string() == "src/main.cpp");
        CHECK(args0.at_or_null("line").as_int() == 42);
        CHECK(args0.at_or_null("id").as_string() == "0123");
        CHECK(args0.at_or_null("code").as_string() == "    int x = 1;\n    return x;");

        CHECK(parsed.tool_calls[1].at_or_null("function").at_or_null("name").as_string() == "ping");
        CHECK(parsed.tool_calls[1].at_or_null("function").at_or_null("arguments").as_string() == "{}");

        std::string pname, pargs;
        CHECK(phollama::parse_tool_call_payload(
            "<function=get_weather><parameter name=\"city\">Tokyo</parameter><parameter name='days'>3</parameter></function>",
            pname, pargs));
        CHECK(pname == "get_weather");
        auto pj = phollama::JsonValue::parse(pargs);
        CHECK(pj.at_or_null("city").as_string() == "Tokyo");
        CHECK(pj.at_or_null("days").as_int() == 3);

        // Fenced JSON + `parameters` fallback
        std::string fname;
        std::string fargs;
        CHECK(phollama::parse_tool_call_payload(
            "```json\n{\"name\":\"ls\",\"parameters\":{\"dir\":\".\"}}\n```", fname, fargs));
        CHECK(fname == "ls");
        CHECK(phollama::JsonValue::parse(fargs).at_or_null("dir").as_string() == ".");
    }

    // 2. Grammar compiler: lazy JSON stays flexible (`object`), XML tool grammar builds cleanly
    {
        auto tools = phollama::JsonValue::parse(R"([{
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"}
                    },
                    "required": ["path", "content"]
                }
            }
        }])").as_array();

        auto lazy_json = phollama::tools_to_gbnf(tools, "", /*lazy=*/true, /*xml_format=*/false);
        CHECK(!lazy_json.grammar.empty());
        CHECK(lazy_json.trigger_patterns.size() == 1 && lazy_json.trigger_patterns[0] == "<tool_call>");
        CHECK(lazy_json.grammar.find("\"\\\"arguments\\\"\" ws \":\" ws object") != std::string::npos);

        auto strict_xml = phollama::tools_to_gbnf(tools, "write_file", /*lazy=*/false, /*xml_format=*/true);
        CHECK(strict_xml.trigger_patterns.empty());
        CHECK(strict_xml.grammar.find("<function=write_file>") != std::string::npos);
        CHECK(strict_xml.grammar.find("<parameter=path>") != std::string::npos);
    }

    // 3. Streaming XML tool calls across /v1/chat/completions, /v1/messages, /v1/responses, and /api/chat
    struct XmlMockEngine final : public phollama::InferenceEngine {
        XmlMockEngine() {
            meta_.model_name = "qwen35-xml-mock";
            meta_.architecture = "qwen35moe";
            meta_.format = "gguf";
            meta_.quantization = "Q4_K_M";
            meta_.vocab_size = 1000;
            meta_.max_context_tokens = 2048;
            meta_.uses_xml_tool_calls = true;
            meta_.uses_tool_response_tag = true;
        }
        const phollama::ModelMetadata& metadata() const override { return meta_; }
        std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
            return std::vector<uint32_t>(std::max<size_t>(1, text.size() / 4), 1);
        }
        std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
        std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
            return "prompt";
        }
        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
            return phollama::parse_assistant_output_text(raw_text);
        }
        std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
        std::string inspect_report() const override { return "XmlMockEngine\n"; }

        phollama::GenerationResult generate(
            const std::vector<uint32_t>& prompt_tokens,
            const phollama::SamplingParams& sp,
            const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
            last_max_tokens.store(sp.max_tokens, std::memory_order_relaxed);
            if (delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
            if (sp.cancel_flag && sp.cancel_flag->load(std::memory_order_acquire)) {
                phollama::GenerationResult cancelled;
                cancelled.finish_reason = "cancelled";
                return cancelled;
            }
            std::vector<std::string> pieces = {
                "<think>plan</th",
                "ink>\n\n",
                "Run:",
                "<tool_call>\n<funct",
                "ion=run_cmd>\n<parameter=cmd>\necho </div>\n</param",
                "eter>\n</function>\n</tool_call>"
            };
            phollama::GenerationResult res;
            res.stats.prompt_tokens = prompt_tokens.size();
            res.stats.completion_tokens = pieces.size();
            res.finish_reason = "stop";
            for (size_t i = 0; i < pieces.size(); ++i) {
                res.token_ids.push_back(static_cast<uint32_t>(20 + i));
                res.text += pieces[i];
                if (on_token && !on_token(static_cast<uint32_t>(20 + i), pieces[i])) break;
            }
            return res;
        }
        phollama::ModelMetadata meta_;
        int delay_ms = 0;
        mutable std::atomic<uint32_t> last_max_tokens{0};
    };

    auto reg = std::make_shared<phollama::ModelRegistry>();
    auto xml_eng = std::make_shared<XmlMockEngine>();
    reg->register_external_engine(xml_eng);

    phollama::ServerConfig cfg;
    cfg.ollama_compat = true;
    phollama::HttpServer srv(*reg, cfg);

    auto make_tool_req = [](const std::string& path, const std::string& body, bool chunked = false, bool expect_100 = false) {
        std::string hdr = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\n";
        if (expect_100) {
            hdr += "Expect: 100-continue\r\n";
        }
        if (chunked) {
            hdr += "Transfer-Encoding: chunked\r\n\r\n";
            size_t mid = body.size() / 2;
            auto hex_sz = [](size_t n) {
                char b[32];
                std::snprintf(b, sizeof(b), "%zx", n);
                return std::string(b);
            };
            return hdr + hex_sz(mid) + "\r\n" + body.substr(0, mid) + "\r\n" +
                   hex_sz(body.size() - mid) + "\r\n" + body.substr(mid) + "\r\n0\r\n\r\n";
        }
        hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
        return hdr + body;
    };

    // 3a. OpenAI /v1/chat/completions streaming XML tool call + chunked + Expect: 100-continue
    {
        std::string body = R"({
            "model": "qwen35-xml-mock",
            "stream": true,
            "messages": [{"role": "user", "content": "Run echo"}],
            "tools": [{"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_tool_req("/v1/chat/completions", body, true, true));
        CHECK(raw.find("HTTP/1.1 100 Continue\r\n\r\n") != std::string::npos);
        CHECK(raw.find("HTTP/1.1 200 OK") != std::string::npos);
        CHECK(raw.find("\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("\"name\":\"run_cmd\"") != std::string::npos);
        CHECK(raw.find("echo </div>") != std::string::npos);
        CHECK(raw.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("<tool_call>") == std::string::npos);
    }

    // 3b. Anthropic /v1/messages streaming XML tool call
    {
        std::string body = R"({
            "model": "qwen35-xml-mock",
            "stream": true,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Run echo"}],
            "tools": [{"name": "run_cmd", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_tool_req("/v1/messages", body));
        CHECK(raw.find("\"type\":\"tool_use\"") != std::string::npos);
        CHECK(raw.find("\"name\":\"run_cmd\"") != std::string::npos);
        CHECK(raw.find("echo </div>") != std::string::npos);
        CHECK(raw.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
    }

    // 3c. OpenAI /v1/responses streaming XML tool call
    {
        std::string body = R"({
            "model": "qwen35-xml-mock",
            "stream": true,
            "input": "Run echo",
            "tools": [{"type": "function", "name": "run_cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_tool_req("/v1/responses", body));
        CHECK(raw.find("response.function_call_arguments.done") != std::string::npos);
        CHECK(raw.find("\"name\":\"run_cmd\"") != std::string::npos);
        CHECK(raw.find("echo </div>") != std::string::npos);
    }

    // 3d. Ollama /api/chat non-streaming & streaming tool_calls + thinking
    {
        std::string body_ns = R"({
            "model": "qwen35-xml-mock",
            "stream": false,
            "messages": [{"role": "user", "content": "Run echo"}],
            "tools": [{"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]
        })";
        auto jns = phollama::JsonValue::parse(extract_http_body(
            http_request_socketpair(srv, make_tool_req("/api/chat", body_ns))));
        CHECK(jns.at_or_null("done").as_bool() == true);
        CHECK(jns.at_or_null("done_reason").as_string() == "tool_calls");
        const auto& mns = jns.at_or_null("message");
        CHECK(mns.at_or_null("thinking").as_string() == "plan");
        CHECK(mns.at_or_null("content").as_string() == "Run:");
        CHECK(mns.at_or_null("tool_calls").as_array().size() == 1);
        CHECK(mns.at_or_null("tool_calls").as_array()[0].at_or_null("function").at_or_null("name").as_string() == "run_cmd");

        std::string body_st = R"({
            "model": "qwen35-xml-mock",
            "stream": true,
            "messages": [{"role": "user", "content": "Run echo"}],
            "tools": [{"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]
        })";
        std::string raw_st = http_request_socketpair(srv, make_tool_req("/api/chat", body_st));
        CHECK(raw_st.find("\"tool_calls\"") != std::string::npos);
        CHECK(raw_st.find("\"done_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(raw_st.find("<tool_call>") == std::string::npos);
    }

    // 4. TCP half-close (shutdown(SHUT_WR)) on non-streaming request must NOT false-cancel with 499
    if (can_loopback_tcp()) {
        xml_eng->delay_ms = 250;
        phollama::ServerConfig tcp_cfg;
        tcp_cfg.host = "127.0.0.1";
        tcp_cfg.port = 0;
        phollama::HttpServer tcp_srv(*reg, tcp_cfg);
        tcp_srv.bind_listener();
        uint16_t port = tcp_srv.bound_port();
        std::thread tcp_thread([&]() { tcp_srv.run(); });

        int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(cfd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

        std::string body = R"({"model":"qwen35-xml-mock","stream":false,"messages":[{"role":"user","content":"Hi"}]})";
        std::string req = make_tool_req("/v1/chat/completions", body);
        CHECK(::write(cfd, req.data(), req.size()) == static_cast<ssize_t>(req.size()));
        ::shutdown(cfd, SHUT_WR);
        std::string tcp_resp = read_all_fd(cfd);
        ::close(cfd);

        tcp_srv.stop();
        tcp_thread.join();
        xml_eng->delay_ms = 0;

        CHECK(tcp_resp.find("HTTP/1.1 200 OK") != std::string::npos);
        auto jtcp = phollama::JsonValue::parse(extract_http_body(tcp_resp));
        CHECK(jtcp.at_or_null("choices").as_array().size() == 1);
        CHECK(xml_eng->last_max_tokens.load(std::memory_order_relaxed) >= 4096u);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    // 5. LlamaEngine::format_chat detects Qwen XML template + wraps tool responses in <tool_response>
    {
        std::string qwen_tmpl =
            "{% for message in messages %}{% if message['role'] == 'tool' %}<tool_response>{% endif %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
            "{% if tools %}<tool_call>\n<function=name>\n<parameter=k>v</parameter>\n</function>\n</tool_call>{% endif %}";
        std::string gguf_path = tmp_dir + "/toy-qwen-xml-chat.gguf";
        create_toy_gguf_llama_model(gguf_path, 909, qwen_tmpl.c_str());

        phollama::EngineLoadOptions lopts;
        lopts.context_size = 256;
        lopts.n_parallel = 1;
        auto eng = phollama::load_engine(gguf_path, lopts);
        CHECK(eng->metadata().uses_xml_tool_calls == true);
        CHECK(eng->metadata().uses_tool_response_tag == true);

        auto tools = phollama::JsonValue::parse(
            R"([{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}])").as_array();
        phollama::ChatMessage m_user{"user", "Check foo.cpp", "", {}};
        phollama::ChatMessage m_ass;
        m_ass.role = "assistant";
        phollama::JsonObject fn;
        fn["name"] = "read_file";
        fn["arguments"] = R"({"path":"foo.cpp"})";
        phollama::JsonObject tc;
        tc["id"] = "call_0";
        tc["type"] = "function";
        tc["function"] = std::move(fn);
        m_ass.tool_calls.emplace_back(std::move(tc));
        phollama::ChatMessage m_tool1{"tool", "line1", "call_0", {}};
        phollama::ChatMessage m_tool2{"tool", "line2", "call_1", {}};

        std::string prompt = eng->format_chat({m_user, m_ass, m_tool1, m_tool2}, tools, true);
        CHECK(prompt.find("<tools>\n{") != std::string::npos);
        CHECK(prompt.find("\"name\":\"read_file\"") != std::string::npos);
        CHECK(prompt.find("<function={function-name}>") != std::string::npos);
        CHECK(prompt.find("<function=read_file>") != std::string::npos);
        CHECK(prompt.find("<parameter=path>\nfoo.cpp\n</parameter>") != std::string::npos);
        CHECK(prompt.find("<|im_start|>user\n<tool_response>\nline1\n</tool_response>\n<tool_response>\nline2\n</tool_response><|im_end|>") != std::string::npos);
        CHECK(prompt.find("<|im_start|>tool\n") == std::string::npos);
    }
#endif
}

void test_deepseek_dsml_tools(const std::string& tmp_dir) {
    std::cout << "[39/39] Testing DeepSeek-V4.1/V4/V3.2 DSML tool calling (parser, GBNF, streaming, all APIs)...\n";

    // 1. Multi-call DSML V4.1 parser + string="true" vs string="false" type fidelity
    {
        const std::string raw =
            "<think>Checking two cities.\n</think>\n\n"
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"zip\" string=\"true\">0123</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"flag\" string=\"true\">true</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"tags\" string=\"false\">[\"a\", \"b\"]</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "<｜DSML｜ invoke name=\"ping\">\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>";

        auto parsed = phollama::parse_assistant_output_text(raw);
        CHECK(parsed.reasoning_content == "Checking two cities.");
        CHECK(parsed.content.empty());
        CHECK(parsed.tool_calls.size() == 2);
        CHECK(parsed.tool_calls[0].at_or_null("function").at_or_null("name").as_string() == "get_weather");
        auto args0 = phollama::JsonValue::parse(
            parsed.tool_calls[0].at_or_null("function").at_or_null("arguments").as_string());
        CHECK(args0.at_or_null("city").is_string() && args0.at_or_null("city").as_string() == "Tokyo");
        CHECK(args0.at_or_null("zip").is_string() && args0.at_or_null("zip").as_string() == "0123");
        CHECK(args0.at_or_null("flag").is_string() && args0.at_or_null("flag").as_string() == "true");
        CHECK(args0.at_or_null("days").is_number() && args0.at_or_null("days").as_int() == 3);
        CHECK(args0.at_or_null("tags").is_array() && args0.at_or_null("tags").as_array().size() == 2);

        CHECK(parsed.tool_calls[1].at_or_null("function").at_or_null("name").as_string() == "ping");
        CHECK(parsed.tool_calls[1].at_or_null("function").at_or_null("arguments").as_string() == "{}");
    }

    // 2. V4 (<｜DSML｜tool_calls>), V3.2 (<｜DSML｜function_calls>), and direct <think>-><｜DSML｜ transition
    {
        const std::string v4_raw =
            "Plan:\n\n<｜DSML｜tool_calls>\n"
            "<｜DSML｜invoke name=\"read_file\">\n"
            "<｜DSML｜parameter name=\"path\" string=\"true\">src/main.cpp</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜tool_calls>";
        auto p4 = phollama::parse_assistant_output_text(v4_raw);
        CHECK(p4.content == "Plan:");
        CHECK(p4.tool_calls.size() == 1);
        CHECK(p4.tool_calls[0].at_or_null("function").at_or_null("name").as_string() == "read_file");

        const std::string v32_direct =
            "<think>Need tool immediately"
            "<｜DSML｜function_calls>\n"
            "<｜DSML｜invoke name=\"search\">\n"
            "<｜DSML｜parameter name=\"q\" string=\"true\">phollama</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜function_calls>";
        auto p32 = phollama::parse_assistant_output_text(v32_direct);
        CHECK(p32.reasoning_content == "Need tool immediately");
        CHECK(p32.content.empty());
        CHECK(p32.tool_calls.size() == 1);
        CHECK(p32.tool_calls[0].at_or_null("function").at_or_null("name").as_string() == "search");
    }

    // 3. DSML GBNF grammar builder + real llama.cpp grammar compilation
    {
        auto tools = phollama::JsonValue::parse(R"([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    },
                    "required": ["city"]
                }
            }
        }])").as_array();

        auto dsml41_lazy = phollama::tools_to_gbnf(tools, "", /*lazy=*/true, phollama::ToolCallFormat::DeepSeekDsmlV41);
        CHECK(dsml41_lazy.trigger_patterns.size() == 3 &&
              dsml41_lazy.trigger_patterns[0] == "<｜DSML｜ calls>\\s*<｜DSML｜ invoke" &&
              dsml41_lazy.trigger_patterns[1] == "</think>\\s*(<)$" &&
              dsml41_lazy.trigger_patterns[2] == "</think>[^<]*\\n\\n(<)$");
        CHECK(dsml41_lazy.grammar.find("<｜DSML｜ invoke name=\\\"get_weather\\\">") != std::string::npos);
        CHECK(dsml41_lazy.grammar.find("name=\\\"city\\\" string=\" \"\\\"true\\\">\"") != std::string::npos);
        CHECK(dsml41_lazy.grammar.find("name=\\\"days\\\" string=\" \"\\\"false\\\">\"") != std::string::npos);

        auto dsml4_lazy = phollama::tools_to_gbnf(tools, "", /*lazy=*/true, phollama::ToolCallFormat::DeepSeekDsmlV4);
        CHECK(dsml4_lazy.trigger_patterns.size() == 3 &&
              dsml4_lazy.trigger_patterns[0] == "<｜DSML｜tool_calls>\\s*<｜DSML｜invoke" &&
              dsml4_lazy.trigger_patterns[1] == "</think>\\s*(<)$" &&
              dsml4_lazy.trigger_patterns[2] == "</think>[^<]*\\n\\n(<)$");

        auto dsml41_strict = phollama::tools_to_gbnf(tools, "get_weather", /*lazy=*/false, phollama::ToolCallFormat::DeepSeekDsmlV41);
        CHECK(dsml41_strict.trigger_patterns.empty());

#if defined(PHOLLAMA_HAS_LLAMACPP)
        std::string gguf_path = tmp_dir + "/toy-dsml-gbnf.gguf";
        create_toy_gguf_llama_model(gguf_path, 414);
        phollama::EngineLoadOptions lopts;
        lopts.context_size = 256;
        lopts.n_parallel = 1;
        auto eng = phollama::load_engine(gguf_path, lopts);
        phollama::SamplingParams gsp;
        gsp.max_tokens = 8;
        gsp.temperature = 0.0f;
        gsp.grammar = dsml41_strict.grammar;
        gsp.grammar_root = dsml41_strict.root;
        auto toks = eng->tokenize("weather", true);
        auto res = eng->generate(toks, gsp);
        CHECK(!res.text.empty());

        auto weather_tools = phollama::JsonValue::parse(R"([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        }])").as_array();
        auto weather_strict = phollama::tools_to_gbnf(
            weather_tools, "get_weather", /*lazy=*/false, phollama::ToolCallFormat::DeepSeekDsmlV41);

        llama_model_params mpar = llama_model_default_params();
        mpar.n_gpu_layers = 0;
        llama_model* raw_model = llama_model_load_from_file(gguf_path.c_str(), mpar);
        CHECK(raw_model != nullptr);
        const llama_vocab* raw_vocab = llama_model_get_vocab(raw_model);
        CHECK(raw_vocab != nullptr);

        auto grammar_accepts_full = [&](const std::string& gstr, const std::string& text) -> bool {
            llama_sampler* gsmpl = llama_sampler_init_grammar(raw_vocab, gstr.c_str(), "root");
            if (!gsmpl) return false;
            int32_t cap = static_cast<int32_t>(text.size()) + 16;
            std::vector<llama_token> vtoks(static_cast<size_t>(cap));
            int32_t n = llama_tokenize(raw_vocab, text.data(), static_cast<int32_t>(text.size()),
                                       vtoks.data(), cap, false, false);
            if (n < 0) {
                llama_sampler_free(gsmpl);
                return false;
            }
            vtoks.resize(static_cast<size_t>(n));
            const int32_t nv = llama_vocab_n_tokens(raw_vocab);
            std::vector<llama_token_data> cands(static_cast<size_t>(nv));
            auto is_allowed = [&](llama_token target) -> bool {
                for (int32_t i = 0; i < nv; ++i) {
                    cands[static_cast<size_t>(i)] = {i, 0.0f, 0.0f};
                }
                llama_token_data_array cur_p{cands.data(), cands.size(), -1, false};
                llama_sampler_apply(gsmpl, &cur_p);
                for (size_t i = 0; i < cur_p.size; ++i) {
                    if (cur_p.data[i].id == target) {
                        return std::isfinite(cur_p.data[i].logit);
                    }
                }
                return false;
            };
            for (llama_token tid : vtoks) {
                if (!is_allowed(tid)) {
                    llama_sampler_free(gsmpl);
                    return false;
                }
                llama_sampler_accept(gsmpl, tid);
            }
            llama_token eos = llama_vocab_eos(raw_vocab);
            bool eos_ok = (eos != LLAMA_TOKEN_NULL && is_allowed(eos));
            llama_sampler_free(gsmpl);
            return eos_ok;
        };

        // Missing required `city` must be REJECTED
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        // Required `city` present must be ACCEPTED
        CHECK(grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        // Optional `unit` before `city` must be ACCEPTED
        CHECK(grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"unit\" string=\"true\">celsius</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        // Optional `unit` after `city` must be ACCEPTED
        CHECK(grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"unit\" string=\"true\">celsius</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));

        // Lazy DSML grammar: mentioning `<｜DSML｜ calls>` inside prose must NOT trigger grammar,
        // while `<｜DSML｜ calls>\n<｜DSML｜ invoke` MUST trigger and enforce required `city`.
        auto weather_lazy = phollama::tools_to_gbnf(
            weather_tools, "", /*lazy=*/true, phollama::ToolCallFormat::DeepSeekDsmlV41);
        auto lazy_grammar_accepts_full = [&](const std::string& text) -> bool {
            std::vector<const char*> tptrs;
            for (const auto& p : weather_lazy.trigger_patterns) tptrs.push_back(p.c_str());
            llama_sampler* gsmpl = llama_sampler_init_grammar_lazy_patterns(
                raw_vocab, weather_lazy.grammar.c_str(), "root", tptrs.data(), tptrs.size(), nullptr, 0);
            if (!gsmpl) return false;
            int32_t cap = static_cast<int32_t>(text.size()) + 16;
            std::vector<llama_token> vtoks(static_cast<size_t>(cap));
            int32_t n = llama_tokenize(raw_vocab, text.data(), static_cast<int32_t>(text.size()),
                                       vtoks.data(), cap, false, false);
            if (n < 0) {
                llama_sampler_free(gsmpl);
                return false;
            }
            vtoks.resize(static_cast<size_t>(n));
            const int32_t nv = llama_vocab_n_tokens(raw_vocab);
            std::vector<llama_token_data> cands(static_cast<size_t>(nv));
            auto is_allowed = [&](llama_token target) -> bool {
                for (int32_t i = 0; i < nv; ++i) {
                    cands[static_cast<size_t>(i)] = {i, 0.0f, 0.0f};
                }
                llama_token_data_array cur_p{cands.data(), cands.size(), -1, false};
                llama_sampler_apply(gsmpl, &cur_p);
                for (size_t i = 0; i < cur_p.size; ++i) {
                    if (cur_p.data[i].id == target) {
                        return std::isfinite(cur_p.data[i].logit);
                    }
                }
                return false;
            };
            for (llama_token tid : vtoks) {
                if (!is_allowed(tid)) {
                    llama_sampler_free(gsmpl);
                    return false;
                }
                llama_sampler_accept(gsmpl, tid);
            }
            llama_token eos = llama_vocab_eos(raw_vocab);
            bool eos_ok = (eos != LLAMA_TOKEN_NULL && is_allowed(eos));
            llama_sampler_free(gsmpl);
            return eos_ok;
        };
        CHECK(lazy_grammar_accepts_full("I should write a <｜DSML｜ calls> block next. x"));
        CHECK(!lazy_grammar_accepts_full(
            "<think>Thinking</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(lazy_grammar_accepts_full(
            "<think>Thinking</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));

        // General `dsml-str-val` and string `enum` checks:
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</param></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo<｜DSML｜ calls></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\"><http://example.com></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">a < b</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"unit\" string=\"true\">kelvin</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        // Prose after </think> must be ACCEPTED, malformed XML <get_weather .../> after </think> must be REJECTED,
        // and duplicate optional `unit` must be REJECTED.
        CHECK(lazy_grammar_accepts_full("<think>I need weather.</think>\n\nIt is sunny in Tokyo."));
        CHECK(!lazy_grammar_accepts_full("<think>I need weather.</think>\n\n<get_weather city=\"Tokyo\"/>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"unit\" string=\"true\">celsius</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"unit\" string=\"true\">fahrenheit</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        // Reject </>, </ parameter>, </city>, </tool>, </invvoke>, and bogus closing-tag fallback inside `city`.
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</ parameter></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</city></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</city>\n<parameter name=\"unit\" string=\"true\">celsius</unit></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</tool></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!grammar_accepts_full(
            weather_strict.grammar,
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</invvoke></｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        CHECK(!lazy_grammar_accepts_full(
            "<think>Thinking</think>\n\nI'll check Tokyo.\n\n<function=\"get_weather\"></function>"));
        CHECK(lazy_grammar_accepts_full(
            "<think>Thinking</think>\n\nI'll check Tokyo.\n\n"
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"));
        {
            std::vector<phollama::ParsedToolCallItem> qitems;
            CHECK(phollama::parse_tool_calls_payload(
                "<function=\"get_weather\"><parameter=\"city\">Tokyo</parameter></function>", qitems));
            CHECK(qitems.size() == 1);
            CHECK(qitems[0].name == "get_weather");
            auto qargs = phollama::JsonValue::parse(qitems[0].arguments_json);
            CHECK(qargs.at_or_null("city").as_string() == "Tokyo");
        }

        llama_model_free(raw_model);
#endif
    }

    // 4. Streaming parallel DeepSeek-V4.1 DSML tool calls across all 4 endpoints,
    //    including mid-UTF-8 & mid-tag token splits.
    struct DsmlMockEngine final : public phollama::InferenceEngine {
        DsmlMockEngine() {
            meta_.model_name = "deepseek-v41-mock";
            meta_.architecture = "deepseek41";
            meta_.format = "safetensors";
            meta_.quantization = "MXFP4";
            meta_.vocab_size = 1000;
            meta_.max_context_tokens = 2048;
            meta_.uses_xml_tool_calls = false;
            meta_.uses_tool_response_tag = false;
            meta_.tool_call_format = phollama::ToolCallFormat::DeepSeekDsmlV41;
        }
        const phollama::ModelMetadata& metadata() const override { return meta_; }
        std::vector<uint32_t> tokenize(std::string_view text, bool) const override {
            return std::vector<uint32_t>(std::max<size_t>(1, text.size() / 4), 1);
        }
        std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
        std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
            return "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜><think>";
        }
        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw_text) const override {
            return phollama::parse_assistant_output_text(raw_text);
        }
        std::vector<std::string> default_stop_sequences() const override { return {"<｜end▁of▁sentence｜>"}; }
        std::string inspect_report() const override { return "DsmlMockEngine\n"; }

        phollama::GenerationResult generate(
            const std::vector<uint32_t>& prompt_tokens,
            const phollama::SamplingParams& sp,
            const std::function<bool(uint32_t, std::string_view)>& on_token) const override {
            // Confirm `auto` mode attaches lazy DSML grammar with trigger_patterns on DSML model
            last_had_grammar.store(!sp.grammar.empty(), std::memory_order_relaxed);
            last_had_lazy_trigger.store(
                sp.grammar_trigger_patterns.size() == 3 &&
                    sp.grammar_trigger_patterns[0] == "<｜DSML｜ calls>\\s*<｜DSML｜ invoke" &&
                    sp.grammar_trigger_patterns[1] == "</think>\\s*(<)$" &&
                    sp.grammar_trigger_patterns[2] == "</think>[^<]*\\n\\n(<)$",
                std::memory_order_relaxed);
            std::vector<std::string> pieces = {
                "Thinking step.</th",
                "ink>\n\n<｜DS",
                "ML｜ calls>\n",
                "<｜DSML｜ invoke name=\"get_weather\">\n",
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n",
                "<｜DSML｜ invoke name=\"get_weather\">\n",
                "<｜DSML｜ parameter name=\"city\" string=\"true\">Osaka</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n",
                "</｜DSML｜ calls>"
            };
            phollama::GenerationResult res;
            res.stats.prompt_tokens = prompt_tokens.size();
            res.stats.completion_tokens = pieces.size();
            res.finish_reason = "stop";
            for (size_t i = 0; i < pieces.size(); ++i) {
                res.token_ids.push_back(static_cast<uint32_t>(30 + i));
                res.text += pieces[i];
                if (on_token && !on_token(static_cast<uint32_t>(30 + i), pieces[i])) break;
            }
            return res;
        }
        phollama::ModelMetadata meta_;
        mutable std::atomic<bool> last_had_grammar{false};
        mutable std::atomic<bool> last_had_lazy_trigger{false};
    };

    auto reg = std::make_shared<phollama::ModelRegistry>();
    auto dsml_eng = std::make_shared<DsmlMockEngine>();
    reg->register_external_engine(dsml_eng);
    phollama::ServerConfig cfg;
    cfg.ollama_compat = true;
    phollama::HttpServer srv(*reg, cfg);

    auto make_req = [](const std::string& path, const std::string& body) {
        return "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body;
    };

    // 4a. /v1/chat/completions streaming 2 parallel DSML tool calls
    {
        std::string body = R"({
            "model": "deepseek-v41-mock",
            "stream": true,
            "messages": [{"role": "user", "content": "Weather in Tokyo and Osaka?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_req("/v1/chat/completions", body));
        CHECK(dsml_eng->last_had_grammar.load(std::memory_order_relaxed));
        CHECK(dsml_eng->last_had_lazy_trigger.load(std::memory_order_relaxed));
        CHECK(raw.find("\"reasoning_content\":\"Thinking step.\"") != std::string::npos);
        CHECK(raw.find("\"index\":0") != std::string::npos);
        CHECK(raw.find("\"index\":1") != std::string::npos);
        CHECK(raw.find("Tokyo") != std::string::npos);
        CHECK(raw.find("Osaka") != std::string::npos);
        CHECK(raw.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("｜DSML｜") == std::string::npos);
    }

    // 4b. /v1/messages streaming 2 parallel DSML tool_use blocks
    {
        std::string body = R"({
            "model": "deepseek-v41-mock",
            "stream": true,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Weather in Tokyo and Osaka?"}],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_req("/v1/messages", body));
        CHECK(raw.find("\"type\":\"tool_use\"") != std::string::npos);
        CHECK(raw.find("Tokyo") != std::string::npos);
        CHECK(raw.find("Osaka") != std::string::npos);
        CHECK(raw.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        CHECK(raw.find("｜DSML｜") == std::string::npos);
    }

    // 4c. /v1/responses streaming DSML tool calls
    {
        std::string body = R"({
            "model": "deepseek-v41-mock",
            "stream": true,
            "input": "Weather in Tokyo and Osaka?",
            "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_req("/v1/responses", body));
        CHECK(raw.find("response.function_call_arguments.done") != std::string::npos);
        CHECK(raw.find("Tokyo") != std::string::npos);
        CHECK(raw.find("Osaka") != std::string::npos);
        CHECK(raw.find("｜DSML｜") == std::string::npos);
    }

    // 4d. /api/chat streaming DSML tool calls
    {
        std::string body = R"({
            "model": "deepseek-v41-mock",
            "stream": true,
            "messages": [{"role": "user", "content": "Weather in Tokyo and Osaka?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        })";
        std::string raw = http_request_socketpair(srv, make_req("/api/chat", body));
        CHECK(raw.find("\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("Tokyo") != std::string::npos);
        CHECK(raw.find("Osaka") != std::string::npos);
        CHECK(raw.find("\"done_reason\":\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("｜DSML｜") == std::string::npos);
    }
}

void test_webui_tools_and_mcp(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[40/40] Testing WebUI tool calling, SSRF/workspace guards, shell timeout, and MCP (stdio & HTTP/SSE)...\n";

    // 1. SSRF IP & URL validation + HTML / DuckDuckGo parsing
    CHECK(phollama::is_ssrf_blocked_ip("127.0.0.1"));
    CHECK(phollama::is_ssrf_blocked_ip("10.0.0.1"));
    CHECK(phollama::is_ssrf_blocked_ip("172.16.0.1"));
    CHECK(phollama::is_ssrf_blocked_ip("192.168.1.1"));
    CHECK(phollama::is_ssrf_blocked_ip("169.254.169.254"));
    CHECK(phollama::is_ssrf_blocked_ip("100.64.0.1"));
    CHECK(phollama::is_ssrf_blocked_ip("::1"));
    CHECK(phollama::is_ssrf_blocked_ip("::ffff:127.0.0.1"));
    CHECK(!phollama::is_ssrf_blocked_ip("8.8.8.8"));

    {
        std::string err;
        CHECK(!phollama::validate_public_http_url("http://127.0.0.1:8080/", err));
        CHECK(!phollama::validate_public_http_url("http://localhost:11435/", err));
        CHECK(!phollama::validate_public_http_url("http://10.1.2.3/", err));
        CHECK(!phollama::validate_public_http_url("http://172.16.5.4/", err));
        CHECK(!phollama::validate_public_http_url("http://192.168.0.10/", err));
        CHECK(!phollama::validate_public_http_url("http://169.254.169.254/latest/meta-data/", err));
        CHECK(!phollama::validate_public_http_url("http://100.64.1.1/", err));
        CHECK(!phollama::validate_public_http_url("http://[::1]:8000/", err));
        CHECK(!phollama::validate_public_http_url("http://[::ffff:127.0.0.1]/", err));
        CHECK(!phollama::validate_public_http_url("file:///etc/passwd", err));
        CHECK(!phollama::validate_public_http_url("ftp://example.com/a", err));
    }

    {
        std::string title;
        std::string text = phollama::html_to_readable_text(
            "<html><head><title>Hello &amp; World</title><style>body{color:red}</style></head>"
            "<body><h1>Heading</h1><script>alert(1)</script><p>Line 1 &lt;ok&gt;</p><p>Line 2</p></body></html>",
            &title);
        CHECK(title == "Hello & World");
        CHECK(text.find("alert(1)") == std::string::npos);
        CHECK(text.find("color:red") == std::string::npos);
        CHECK(text.find("Heading") != std::string::npos);
        CHECK(text.find("Line 1 <ok>") != std::string::npos);
        CHECK(text.find("Line 2") != std::string::npos);
    }

    {
        std::string ddg_html =
            "<div class=\"result\"><a class=\"result__a\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fdocs%3Fq%3D1&rut=abc\">Example Docs</a>"
            "<a class=\"result__snippet\">Fast &amp; local LLM docs</a></div>";
        auto res = phollama::parse_duckduckgo_html_results(ddg_html, 5);
        CHECK(res.size() == 1);
        CHECK(res[0].at_or_null("title").as_string() == "Example Docs");
        CHECK(res[0].at_or_null("url").as_string() == "https://example.org/docs?q=1");
        CHECK(res[0].at_or_null("snippet").as_string() == "Fast & local LLM docs");
    }

    // 2. Default ServerConfig: local tools disabled (403)
    auto make_req = [](const std::string& method, const std::string& path, const std::string& body = "", const std::string& auth = "") {
        std::string r = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n";
        if (!auth.empty()) r += "Authorization: Bearer " + auth + "\r\n";
        if (!body.empty()) {
            r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        r += "\r\n" + body;
        return r;
    };

    {
        phollama::ModelRegistry reg;
        phollama::ServerConfig cfg;
        phollama::HttpServer srv(reg, cfg);

        std::string r_tools = http_request_socketpair(srv, make_req("GET", "/v1/tools"));
        CHECK(r_tools.find("200 OK") != std::string::npos);
        auto j_tools = phollama::JsonValue::parse(extract_http_body(r_tools));
        CHECK(j_tools.at_or_null("capabilities").at_or_null("local_tools").as_bool(true) == false);
        CHECK(j_tools.at_or_null("capabilities").at_or_null("web_tools").as_bool(false) == true);

        std::string r_exec_read = http_request_socketpair(
            srv, make_req("POST", "/v1/tools/execute", R"({"name":"read_file","arguments":{"path":"a.txt"}})"));
        CHECK(r_exec_read.find("403 Forbidden") != std::string::npos);

        std::string r_exec_sh = http_request_socketpair(
            srv, make_req("POST", "/v1/tools/execute", R"({"name":"run_shell","arguments":{"command":"echo hi"}})"));
        CHECK(r_exec_sh.find("403 Forbidden") != std::string::npos);

        // Stdio MCP rejected when enable_mcp_stdio=false
        std::string r_stdio_deny = http_request_socketpair(
            srv, make_req("POST", "/v1/mcp/servers", R"({"name":"s1","transport":"stdio","command":"python3"})"));
        CHECK(r_stdio_deny.find("403 Forbidden") != std::string::npos);
    }

    // 3. Enabled local tools, workspace jail, shell timeout, API key auth, and MCP stdio E2E
    const std::string workdir = tmp_dir + "/tool_workdir";
    const std::string outside_file = tmp_dir + "/outside_secret.txt";
    std::filesystem::create_directories(workdir);
    {
        std::ofstream ofs(outside_file);
        ofs << "TOP_SECRET_OUTSIDE\n";
    }
    std::filesystem::create_symlink(outside_file, workdir + "/escape_link.txt");

    {
        phollama::ModelRegistry reg;
        phollama::ServerConfig cfg;
        cfg.enable_local_tools = true;
        cfg.enable_shell_tool = true;
        cfg.enable_mcp_stdio = true;
        cfg.tools_workdir = workdir;
        cfg.api_key = "phk_test_tools_secret";
        cfg.tool_timeout_ms = 2000;
        phollama::HttpServer srv(reg, cfg);

        // Auth checks (401 without token)
        CHECK(http_request_socketpair(srv, make_req("GET", "/v1/tools")).find("401 Unauthorized") != std::string::npos);
        CHECK(http_request_socketpair(srv, make_req("POST", "/v1/tools/execute", R"({"name":"list_dir","arguments":{}})")).find("401 Unauthorized") != std::string::npos);
        CHECK(http_request_socketpair(srv, make_req("GET", "/v1/mcp/servers")).find("401 Unauthorized") != std::string::npos);

        const std::string key = cfg.api_key;
        auto exec_tool = [&](const std::string& body) {
            return http_request_socketpair(srv, make_req("POST", "/v1/tools/execute", body, key));
        };

        // write_file
        {
            std::string resp = exec_tool(R"({"name":"write_file","arguments":{"path":"sub/hello.txt","content":"alpha\nbeta\nalpha\n"}})");
            CHECK(resp.find("200 OK") != std::string::npos);
            auto j = phollama::JsonValue::parse(extract_http_body(resp));
            CHECK(j.at_or_null("ok").as_bool(false));
        }

        // read_file
        {
            std::string resp = exec_tool(R"({"name":"read_file","arguments":{"path":"sub/hello.txt","start_line":1,"end_line":2}})");
            CHECK(resp.find("200 OK") != std::string::npos);
            auto j = phollama::JsonValue::parse(extract_http_body(resp));
            CHECK(j.at_or_null("ok").as_bool(false));
            CHECK(j.at_or_null("content").as_string().find("1: alpha") != std::string::npos);
            CHECK(j.at_or_null("content").as_string().find("2: beta") != std::string::npos);
        }

        // edit_file: ambiguous error, missing error, and replace_all success
        {
            std::string r_multi = exec_tool(R"({"name":"edit_file","arguments":{"path":"sub/hello.txt","old_text":"alpha","new_text":"gamma"}})");
            auto j_multi = phollama::JsonValue::parse(extract_http_body(r_multi));
            CHECK(!j_multi.at_or_null("ok").as_bool(true));

            std::string r_miss = exec_tool(R"({"name":"edit_file","arguments":{"path":"sub/hello.txt","old_text":"nope","new_text":"gamma"}})");
            auto j_miss = phollama::JsonValue::parse(extract_http_body(r_miss));
            CHECK(!j_miss.at_or_null("ok").as_bool(true));

            std::string r_ok = exec_tool(R"({"name":"edit_file","arguments":{"path":"sub/hello.txt","old_text":"alpha","new_text":"gamma","replace_all":true}})");
            auto j_ok = phollama::JsonValue::parse(extract_http_body(r_ok));
            CHECK(j_ok.at_or_null("ok").as_bool(false));
        }

        // list_dir & search_files
        {
            std::string r_ld = exec_tool(R"({"name":"list_dir","arguments":{"path":"sub"}})");
            CHECK(extract_http_body(r_ld).find("hello.txt") != std::string::npos);

            std::string r_sf = exec_tool(R"({"name":"search_files","arguments":{"pattern":"gamma","path":"."}})");
            auto j_sf = phollama::JsonValue::parse(extract_http_body(r_sf));
            CHECK(j_sf.at_or_null("ok").as_bool(false));
            CHECK(j_sf.at_or_null("content").as_string().find("sub/hello.txt:1: gamma") != std::string::npos);
        }

        // Path jail rejections: .., absolute outside path, and symlink pointing outside
        CHECK(exec_tool(R"({"name":"read_file","arguments":{"path":"../outside_secret.txt"}})").find("403 Forbidden") != std::string::npos);
        {
            phollama::JsonObject a;
            a["path"] = outside_file;
            phollama::JsonObject req_obj;
            req_obj["name"] = "read_file";
            req_obj["arguments"] = std::move(a);
            CHECK(exec_tool(phollama::JsonValue(std::move(req_obj)).dump()).find("403 Forbidden") != std::string::npos);
        }
        CHECK(exec_tool(R"({"name":"read_file","arguments":{"path":"escape_link.txt"}})").find("403 Forbidden") != std::string::npos);
        CHECK(exec_tool(R"({"name":"write_file","arguments":{"path":"escape_link.txt","content":"pwn"}})").find("403 Forbidden") != std::string::npos);

        // run_shell normal + timeout kill
        {
            std::string r_sh = exec_tool(R"({"name":"run_shell","arguments":{"command":"pwd && cat sub/hello.txt | wc -l"}})");
            auto j_sh = phollama::JsonValue::parse(extract_http_body(r_sh));
            CHECK(j_sh.at_or_null("ok").as_bool(false));

            std::string r_tmo = exec_tool(R"({"name":"run_shell","arguments":{"command":"sleep 5","timeout_ms":300}})");
            auto j_tmo = phollama::JsonValue::parse(extract_http_body(r_tmo));
            CHECK(!j_tmo.at_or_null("ok").as_bool(true));
            CHECK(j_tmo.at_or_null("content").as_string().find("\"timed_out\": true") != std::string::npos);
        }

        // MCP stdio mock server E2E
        const std::string mcp_py = tmp_dir + "/mock_mcp_stdio.py";
        {
            std::ofstream ofs(mcp_py);
            ofs << R"(import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    m = msg.get("method")
    if m == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock-stdio", "version": "1.0"}}}
        print(json.dumps(resp), flush=True)
    elif m == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "echo_sum", "description": "Add two ints", "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}]}}
        print(json.dumps(resp), flush=True)
    elif m == "tools/call":
        args = msg.get("params", {}).get("arguments", {})
        total = int(args.get("a", 0)) + int(args.get("b", 0))
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"sum={total}"}], "isError": False}}
        print(json.dumps(resp), flush=True)
)";
        }

        {
            phollama::JsonArray args_arr;
            args_arr.emplace_back(mcp_py);
            phollama::JsonObject add_body;
            add_body["name"] = "py_stdio";
            add_body["transport"] = "stdio";
            add_body["command"] = "python3";
            add_body["args"] = std::move(args_arr);

            std::string r_add = http_request_socketpair(
                srv, make_req("POST", "/v1/mcp/servers", phollama::JsonValue(std::move(add_body)).dump(), key));
            CHECK(r_add.find("200 OK") != std::string::npos);
            auto j_add = phollama::JsonValue::parse(extract_http_body(r_add));
            std::string sid = j_add.at_or_null("server").at_or_null("id").as_string();
            CHECK(!sid.empty());
            std::string exposed = "mcp__" + sid + "__echo_sum";

            std::string r_list = http_request_socketpair(srv, make_req("GET", "/v1/tools", "", key));
            CHECK(extract_http_body(r_list).find(exposed) != std::string::npos);

            std::string r_call = exec_tool("{\"name\":\"" + exposed + "\",\"arguments\":{\"a\":19,\"b\":23}}");
            auto j_call = phollama::JsonValue::parse(extract_http_body(r_call));
            CHECK(j_call.at_or_null("ok").as_bool(false));
            CHECK(j_call.at_or_null("content").as_string() == "sum=42");

            std::string r_ref = http_request_socketpair(
                srv, make_req("POST", "/v1/mcp/servers/" + sid + "/refresh", "{}", key));
            CHECK(r_ref.find("200 OK") != std::string::npos);

            std::string r_del = http_request_socketpair(
                srv, make_req("DELETE", "/v1/mcp/servers/" + sid, "", key));
            CHECK(r_del.find("200 OK") != std::string::npos);

            std::string r_list2 = http_request_socketpair(srv, make_req("GET", "/v1/tools", "", key));
            CHECK(extract_http_body(r_list2).find(exposed) == std::string::npos);
        }
    }

    // 4. MCP SSE parser unit test + Loopback MCP HTTP (JSON + SSE + Mcp-Session-Id + secret redaction) E2E
    {
        auto sse_j = phollama::parse_mcp_http_response_body(
            "text/event-stream",
            "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"tools\":[{\"name\":\"ping\"}]}}\n\n",
            7);
        CHECK(sse_j.is_object());
        CHECK(sse_j.at_or_null("id").as_int(-1) == 7);
    }

#ifdef PHOLLAMA_HAS_CURL
    if (can_loopback_tcp()) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(lfd >= 0);
        int opt = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        CHECK(::listen(lfd, 8) == 0);
        socklen_t alen = sizeof(addr);
        CHECK(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
        uint16_t port = ntohs(addr.sin_port);

        std::atomic<bool> stop_mock{false};
        std::atomic<bool> saw_session_hdr{false};
        std::thread mock_http([&]() {
            while (!stop_mock.load()) {
                struct timeval tv{0, 50000};
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(lfd, &rfds);
                if (::select(lfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) continue;
                std::string raw;
                char buf[4096];
                size_t hdr_end = std::string::npos;
                size_t cl = 0;
                while (true) {
                    ssize_t n = ::read(cfd, buf, sizeof(buf));
                    if (n <= 0) break;
                    raw.append(buf, static_cast<size_t>(n));
                    if (hdr_end == std::string::npos) {
                        hdr_end = raw.find("\r\n\r\n");
                        if (hdr_end != std::string::npos) {
                            std::string hdrs = raw.substr(0, hdr_end);
                            for (auto& ch : hdrs) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                            size_t clp = hdrs.find("content-length:");
                            if (clp != std::string::npos) {
                                cl = static_cast<size_t>(std::strtoull(hdrs.c_str() + clp + 15, nullptr, 10));
                            }
                        }
                    }
                    if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + cl) break;
                }
                std::string hdrs = (hdr_end == std::string::npos) ? "" : raw.substr(0, hdr_end);
                std::string hdrs_low = hdrs;
                for (auto& ch : hdrs_low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                std::string body = (hdr_end == std::string::npos) ? "" : raw.substr(hdr_end + 4);
                auto j = phollama::JsonValue::parse(body);
                std::string method = j.at_or_null("method").as_string();
                int64_t mid = j.at_or_null("id").as_int(-1);

                std::string resp;
                if (method == "initialize") {
                    std::string jb = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(mid) +
                                     ",\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{\"tools\":{}}}}";
                    resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess_123\r\nContent-Length: " +
                           std::to_string(jb.size()) + "\r\nConnection: close\r\n\r\n" + jb;
                } else if (method == "notifications/initialized") {
                    resp = "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                } else if (method == "tools/list") {
                    std::string sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(mid) +
                                      ",\"result\":{\"tools\":[{\"name\":\"http_hello\",\"description\":\"Say hi\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"who\":{\"type\":\"string\"}}}}]}}\n\n";
                    resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
                           std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n" + sse;
                } else if (method == "tools/call") {
                    if (hdrs_low.find("mcp-session-id: sess_123") != std::string::npos) {
                        saw_session_hdr.store(true);
                    }
                    std::string who = j.at_or_null("params").at_or_null("arguments").at_or_null("who").as_string_or("world");
                    std::string jb = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(mid) +
                                     ",\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"hi " + who + "\"}],\"isError\":false}}";
                    resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                           std::to_string(jb.size()) + "\r\nConnection: close\r\n\r\n" + jb;
                } else {
                    resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                }
                (void)::write(cfd, resp.data(), resp.size());
                ::close(cfd);
            }
        });

        phollama::ModelRegistry reg;
        phollama::ServerConfig cfg;
        phollama::HttpServer srv(reg, cfg);

        std::string add_json = "{\"name\":\"http_mock\",\"transport\":\"http\",\"url\":\"http://127.0.0.1:" +
                               std::to_string(port) + "/mcp\",\"headers\":{\"Authorization\":\"Bearer secret_token\"}}";
        std::string r_add = http_request_socketpair(srv, make_req("POST", "/v1/mcp/servers", add_json));
        CHECK(r_add.find("200 OK") != std::string::npos);
        CHECK(r_add.find("secret_token") == std::string::npos);
        auto j_add = phollama::JsonValue::parse(extract_http_body(r_add));
        std::string sid = j_add.at_or_null("server").at_or_null("id").as_string();
        std::string exposed = "mcp__" + sid + "__http_hello";

        std::string r_exec = http_request_socketpair(
            srv, make_req("POST", "/v1/tools/execute", "{\"name\":\"" + exposed + "\",\"arguments\":{\"who\":\"phollama\"}}"));
        auto j_exec = phollama::JsonValue::parse(extract_http_body(r_exec));
        CHECK(j_exec.at_or_null("ok").as_bool(false));
        CHECK(j_exec.at_or_null("content").as_string() == "hi phollama");
        CHECK(saw_session_hdr.load());

        std::string r_srvs = http_request_socketpair(srv, make_req("GET", "/v1/mcp/servers"));
        CHECK(r_srvs.find("***") != std::string::npos);
        CHECK(r_srvs.find("secret_token") == std::string::npos);

        CHECK(http_request_socketpair(srv, make_req("DELETE", "/v1/mcp/servers/" + sid)).find("200 OK") != std::string::npos);

        stop_mock.store(true);
        mock_http.join();
        ::close(lfd);
    }
#endif

    // 5. Embedded WebUI markers for tool calling, approval UX, MCP, and sandboxed browser tools
    const auto& html = phollama::webui_index_html();
    CHECK(html.find("toolsBtn") != std::string::npos);
    CHECK(html.find("toolsModal") != std::string::npos);
    CHECK(html.find("delta.tool_calls") != std::string::npos);
    CHECK(html.find("pending_approval") != std::string::npos);
    CHECK(html.find("/v1/tools/execute") != std::string::npos);
    CHECK(html.find("/v1/mcp/servers") != std::string::npos);
    CHECK(html.find("search_attachments") != std::string::npos);
    CHECK(html.find("calcSandbox") != std::string::npos);
    CHECK(html.find("enabled: true, toolChoice: 'auto'") != std::string::npos);
    CHECK(html.find("Playground") == std::string::npos);
    CHECK(html.find("customToolMode") == std::string::npos);
    CHECK(html.find("toolsEnabledToggle") == std::string::npos);
    CHECK(html.find("<div>Tools: <code>/v1/tools</code></div>") == std::string::npos);
    CHECK(html.find("btn.classList.toggle('active-tab'") == std::string::npos);
    CHECK(html.find("thinkOpenState") != std::string::npos);
    CHECK(html.find("dataset.msgIdx") != std::string::npos);
    CHECK(html.find("s.phase === 'decode'") != std::string::npos);
    CHECK(html.find("'Generating…'") != std::string::npos);
    CHECK(html.find("function disableAllKnownToolPrefs()") != std::string::npos);
    CHECK(html.find("disableAllKnownToolPrefs();\n    toolPrefs.enabled = false;") != std::string::npos);
    CHECK(html.find("if (patch && patch.enabled === true && wasMasterDisabled)") != std::string::npos);
    CHECK(html.find("enabled: toolPrefs.enabled ?") != std::string::npos);
    CHECK(html.find("Concise Assistant") != std::string::npos);
    CHECK(html.find("簡潔な日本語") == std::string::npos);

    // 6. Real CLI binary `serve --stdio` enables local/shell/mcp_stdio by default without extra flags, and honors --no-local-tools
    if (!bin_path.empty()) {
        auto query_cli_tools = [&](bool pass_no_local) -> phollama::JsonValue {
            int in_pipe[2] = {-1, -1}, out_pipe[2] = {-1, -1};
            CHECK(::pipe(in_pipe) == 0 && ::pipe(out_pipe) == 0);
            pid_t pid = ::fork();
            CHECK(pid >= 0);
            if (pid == 0) {
                ::setenv("HOME", tmp_dir.c_str(), 1);
                ::dup2(in_pipe[0], STDIN_FILENO);
                ::dup2(out_pipe[1], STDOUT_FILENO);
                ::close(in_pipe[0]); ::close(in_pipe[1]);
                ::close(out_pipe[0]); ::close(out_pipe[1]);
                if (pass_no_local) {
                    ::execl(bin_path.c_str(), bin_path.c_str(), "serve", "--models-dir", tmp_dir.c_str(), "--no-local-tools", "--stdio", nullptr);
                } else {
                    ::execl(bin_path.c_str(), bin_path.c_str(), "serve", "--models-dir", tmp_dir.c_str(), "--stdio", nullptr);
                }
                std::_Exit(127);
            }
            ::close(in_pipe[0]);
            ::close(out_pipe[1]);
            std::string req = "GET /v1/tools HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
            CHECK(::write(in_pipe[1], req.data(), req.size()) == static_cast<ssize_t>(req.size()));
            ::close(in_pipe[1]);
            std::string resp = read_all_fd(out_pipe[0]);
            ::close(out_pipe[0]);
            int st = 0;
            ::waitpid(pid, &st, 0);
            CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
            CHECK(resp.rfind("HTTP/1.1 200 OK", 0) == 0);
            return phollama::JsonValue::parse(extract_http_body(resp));
        };
        auto j_def = query_cli_tools(false);
        CHECK(j_def.at_or_null("capabilities").at_or_null("local_tools").as_bool(false) == true);
        CHECK(j_def.at_or_null("capabilities").at_or_null("shell_tool").as_bool(false) == true);
        CHECK(j_def.at_or_null("capabilities").at_or_null("mcp_stdio").as_bool(false) == true);
        auto j_off = query_cli_tools(true);
        CHECK(j_off.at_or_null("capabilities").at_or_null("local_tools").as_bool(true) == false);
    }
}

void test_model_chat_profiles() {
    std::cout << "[41/41] Testing ModelChatProfile extraction & snapshots...\n";
    using namespace phollama;

    // 1. Sample tool schema with unordered object keys to verify DSML canonical key ordering
    JsonObject weather_props;
    {
        JsonObject loc;
        loc["description"] = "City name";
        loc["type"] = "string";
        weather_props["location"] = JsonValue(std::move(loc));
    }
    JsonObject params_obj;
    params_obj["required"] = JsonArray{JsonValue("location")};
    params_obj["properties"] = JsonValue(std::move(weather_props));
    params_obj["type"] = "object";

    JsonObject fn_obj;
    fn_obj["description"] = "Get weather";
    fn_obj["parameters"] = JsonValue(std::move(params_obj));
    fn_obj["name"] = "get_weather";

    JsonObject tool_wrap;
    tool_wrap["type"] = "function";
    tool_wrap["function"] = JsonValue(std::move(fn_obj));
    const JsonArray tools{JsonValue(std::move(tool_wrap))};

    // Assistant tool call fixture
    JsonObject tc_fn;
    tc_fn["name"] = "get_weather";
    tc_fn["arguments"] = "{\"location\":\"Tokyo\",\"days\":3}";
    JsonObject tc_item;
    tc_item["id"] = "call_1";
    tc_item["type"] = "function";
    tc_item["function"] = JsonValue(std::move(tc_fn));
    const JsonArray assistant_tcs{JsonValue(std::move(tc_item))};

    // DeepSeek-V4.1 & DeepSeek-V4
    {
        const auto& p41 = get_model_chat_profile("deepseek41");
        CHECK(p41.name() == "deepseek41");
        CHECK(p41.disables_builtin_mtp() == true);
        CHECK(p41.supports_native_dspark_draft() == true);
        CHECK(p41.wraps_tool_response_as_user() == false);
        CHECK(p41.default_system_prefix_for_tools() == "You are a helpful assistant.\n\n");

        const auto caps41 = p41.detect_tool_capabilities("");
        CHECK(caps41.tool_call_format == ToolCallFormat::DeepSeekDsmlV41);
        CHECK(caps41.uses_xml_tool_calls == false);
        CHECK(caps41.uses_tool_response_tag == false);

        const auto& p4 = get_model_chat_profile("deepseek4");
        CHECK(p4.name() == "deepseek4");
        CHECK(p4.disables_builtin_mtp() == false);
        CHECK(p4.supports_native_dspark_draft() == false);
        CHECK(p4.default_system_prefix_for_tools() == "");
        CHECK(p4.detect_tool_capabilities("").tool_call_format == ToolCallFormat::DeepSeekDsmlV4);
        CHECK(p4.detect_tool_capabilities("<｜DSML｜ calls>").tool_call_format == ToolCallFormat::DeepSeekDsmlV41);

        ChatMessage u1{"user", "Weather?", "", {}};
        ChatMessage a1{"assistant", "<think>Check weather</think>\n", "", assistant_tcs};
        ChatMessage t1{"tool", "{\"temp\":22}", "call_1", {}};
        const auto owned = prepare_chat_messages_for_profile(p41, caps41, {u1, a1, t1}, tools);
        CHECK(owned.size() == 4);
        CHECK(owned[0].role == "system");
        CHECK(owned[0].content.rfind("You are a helpful assistant.\n\n## Tools\n\n", 0) == 0);
        // Verify canonical key order ("name" before "description"/"parameters")
        const size_t pos_name = owned[0].content.find("\"name\": \"get_weather\"");
        const size_t pos_desc = owned[0].content.find("\"description\": \"Get weather\"");
        const size_t pos_params = owned[0].content.find("\"parameters\": {");
        CHECK(pos_name != std::string::npos);
        CHECK(pos_desc != std::string::npos);
        CHECK(pos_params != std::string::npos);
        CHECK(pos_name < pos_desc && pos_desc < pos_params);

        // Verify DSML invoke serialization & triple-newline dedup in fallback formatter
        CHECK(owned[2].role == "assistant");
        CHECK(owned[2].content.find("<｜DSML｜ calls>") != std::string::npos);
        CHECK(owned[2].content.find("<｜DSML｜ invoke name=\"get_weather\">") != std::string::npos);
        CHECK(owned[2].content.find("<｜DSML｜ parameter name=\"location\" string=\"true\">Tokyo</｜DSML｜ parameter>") != std::string::npos);
        CHECK(owned[2].content.find("<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>") != std::string::npos);

        const std::string prompt_no_bos = p41.format_fallback_chat(owned, "", true, false);
        CHECK(prompt_no_bos.rfind("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75", 0) == 0);
        CHECK(prompt_no_bos.find("<｜User｜>Weather?") != std::string::npos);
        CHECK(prompt_no_bos.find("</think>\n\n<｜DSML｜ calls>") != std::string::npos);
        CHECK(prompt_no_bos.find("</think>\n\n\n<｜DSML｜") == std::string::npos);
        CHECK(prompt_no_bos.find("<｜User｜><tool_result>{\"temp\":22}</tool_result>") != std::string::npos);
        CHECK(prompt_no_bos.rfind("<｜Assistant｜><think>") == prompt_no_bos.size() - std::string("<｜Assistant｜><think>").size());

        const std::string prompt_with_bos = p41.format_fallback_chat(owned, "", true, true);
        CHECK(prompt_with_bos.rfind("<｜begin▁of▁sentence｜>", 0) == std::string::npos);
        CHECK(prompt_with_bos.rfind("<｜System｜>Reasoning Effort: 75", 0) == 0);
    }

    // Qwen4Exp & Qwen3.5 / Qwen3.5-MoE
    {
        const auto& pq4 = get_model_chat_profile("qwen4exp");
        CHECK(pq4.name() == "qwen4exp");
        CHECK(pq4.always_opens_chatml_think() == false);
        const auto cq4_default = pq4.detect_tool_capabilities("");
        CHECK(cq4_default.tool_call_format == ToolCallFormat::QwenXml);
        CHECK(cq4_default.uses_xml_tool_calls == true);
        CHECK(cq4_default.uses_tool_response_tag == false);
        const auto cq4_json = pq4.detect_tool_capabilities("{\"name\": fn}");
        CHECK(cq4_json.tool_call_format == ToolCallFormat::Json);

        const auto& pq35 = get_model_chat_profile("qwen35");
        const auto& pq35m = get_model_chat_profile("qwen35moe");
        CHECK(&pq35 == &pq35m);
        CHECK(pq35.always_opens_chatml_think() == true);
        const auto cq35 = pq35.detect_tool_capabilities("");
        CHECK(cq35.tool_call_format == ToolCallFormat::QwenXml);
        CHECK(cq35.uses_xml_tool_calls == true);
        CHECK(cq35.uses_tool_response_tag == true);

        // Consecutive tool responses merge into a single user <tool_response> message
        ChatMessage u{"user", "Hi", "", {}};
        ChatMessage a{"assistant", "", "", assistant_tcs};
        ChatMessage t1{"tool", "res1", "c1", {}};
        ChatMessage t2{"tool", "res2", "c2", {}};
        const auto owned = prepare_chat_messages_for_profile(pq35, cq35, {u, a, t1, t2}, tools);
        CHECK(owned.size() == 4);
        CHECK(owned[0].content.find("without writing a complete final answer beforehand") != std::string::npos);
        CHECK(owned[2].content.find("<function=get_weather>") != std::string::npos);
        CHECK(owned[2].content.find("<parameter=location>\nTokyo\n</parameter>") != std::string::npos);
        CHECK(owned[3].role == "user");
        CHECK(owned[3].content == "<tool_response>\nres1\n</tool_response>\n<tool_response>\nres2\n</tool_response>");

        // Non-empty assistant prose before tool_calls must be separated by a newline
        ChatMessage a_prose{"assistant", "<think>\nNeed weather.\n</think>\nChecking now.", "", assistant_tcs};
        const auto owned_prose = prepare_chat_messages_for_profile(pq35, cq35, {u, a_prose, t1}, tools);
        CHECK(owned_prose[2].content.find("Checking now.\n<tool_call>") != std::string::npos);
        CHECK(owned_prose[2].content.find("Checking now.<tool_call>") == std::string::npos);

        const std::string q35_prompt = pq35.format_fallback_chat(owned, "", true, true);
        CHECK(q35_prompt.rfind("<|im_start|>assistant\n<think>\n") ==
              q35_prompt.size() - std::string("<|im_start|>assistant\n<think>\n").size());
    }

    // Gemma4
    {
        const auto& pg4 = get_model_chat_profile("gemma4");
        CHECK(pg4.name() == "gemma4");
        CHECK(pg4.close_think_tag() == "<channel|>");
        CHECK(pg4.wraps_tool_response_as_user() == false);
        const std::vector<OwnedChatMessage> g_msgs{
            {"user", "Hi"},
            {"assistant", "Calling"},
            {"tool", "42"},
        };
        const std::string g_prompt = pg4.format_fallback_chat(g_msgs, "", true, true);
        CHECK(g_prompt == "<|turn>user\nHi<turn|>\n<|turn>model\nCalling<turn|>\n<|turn>user\n42<turn|>\n<|turn>model\n");
    }

    // NemoChonk
    {
        const auto& pnc = get_model_chat_profile("nemochonk");
        CHECK(pnc.name() == "nemochonk");
        CHECK(pnc.close_think_tag() == "[/THINK]");
        CHECK(pnc.bypass_llama_chat_template() == true);
        CHECK(pnc.wraps_tool_response_as_user() == false);
        CHECK(get_model_chat_profile("qwen4exp").close_think_tag() == "</think>");
    }

    // Default (llama) + template-driven overrides
    {
        const auto& pllama = get_model_chat_profile("llama");
        CHECK(pllama.name() == "default");
        const auto cllama = pllama.detect_tool_capabilities("");
        CHECK(cllama.tool_call_format == ToolCallFormat::Json);
        CHECK(cllama.uses_xml_tool_calls == false);
        CHECK(cllama.uses_tool_response_tag == false);

        CHECK(pllama.post_think_close_suffix() == "\n\n");
        const auto& pmg = get_model_chat_profile("muse-glimmer");
        CHECK(pmg.close_think_tag() == "<|eom|>");
        CHECK(pmg.post_think_close_suffix() == "<|start|>assistant to=user<|message|>");
        auto mg_budget = phollama::parse_assistant_output_text(
            "to=self<|message|>Step 1\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n<|eom|><|start|>assistant to=user<|message|>Clean final answer.<|eot|>");
        CHECK(mg_budget.content == "Clean final answer.");
        CHECK(mg_budget.reasoning_content.find("Step 1") != std::string::npos);
        CHECK(pllama.detect_tool_capabilities("<｜DSML｜ calls>").tool_call_format == ToolCallFormat::DeepSeekDsmlV41);
        CHECK(pllama.detect_tool_capabilities("<｜DSML｜tool_calls>").tool_call_format == ToolCallFormat::DeepSeekDsmlV4);
        CHECK(pllama.detect_tool_capabilities("<function=foo><parameter=bar>").tool_call_format == ToolCallFormat::QwenXml);
        CHECK(pllama.detect_tool_capabilities("<tool_response>").uses_tool_response_tag == true);

        const auto owned = prepare_chat_messages_for_profile(
            pllama, cllama, {ChatMessage{"assistant", "", "", assistant_tcs}}, tools);
        CHECK(owned.size() == 2);
        CHECK(owned[0].content.find("Available tools:") != std::string::npos);
        CHECK(owned[1].content.find("<tool_call>{\"arguments\":") != std::string::npos);

        std::string chatml = pllama.format_fallback_chat(
            {{"user", "Hello"}}, "<|im_start|>assistant\n<think>", true, true);
        CHECK(chatml == "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n");
    }
}

void test_model_convert_profiles() {
    std::cout << "[42/42] Testing ModelConvertProfile extraction & snapshots...\n";
    using namespace phollama;

    struct RecordingKvSink final : public GgufKvSink {
        std::map<std::string, std::string> strs;
        std::map<std::string, uint32_t> u32s;
        std::map<std::string, int32_t> i32s;
        std::map<std::string, float> f32s;
        std::map<std::string, bool> bools;
        std::map<std::string, std::vector<int32_t>> arr_i32s;
        std::map<std::string, std::vector<uint32_t>> arr_u32s;
        std::map<std::string, std::vector<uint64_t>> arr_u64s;
        std::map<std::string, std::vector<uint8_t>> arr_bools;

        void add_kv_string(std::string_view k, std::string_view v) override { strs[std::string(k)] = std::string(v); }
        void add_kv_u32(std::string_view k, uint32_t v) override { u32s[std::string(k)] = v; }
        void add_kv_i32(std::string_view k, int32_t v) override { i32s[std::string(k)] = v; }
        void add_kv_f32(std::string_view k, float v) override { f32s[std::string(k)] = v; }
        void add_kv_bool(std::string_view k, bool v) override { bools[std::string(k)] = v; }
        void add_kv_array_str(std::string_view, const std::vector<std::string>&) override {}
        void add_kv_array_f32(std::string_view, const std::vector<float>&) override {}
        void add_kv_array_i32(std::string_view k, const std::vector<int32_t>& v) override { arr_i32s[std::string(k)] = v; }
        void add_kv_array_u32(std::string_view k, const std::vector<uint32_t>& v) override { arr_u32s[std::string(k)] = v; }
        void add_kv_array_u64(std::string_view k, const std::vector<uint64_t>& v) override { arr_u64s[std::string(k)] = v; }
        void add_kv_array_bool(std::string_view k, const std::vector<uint8_t>& v) override { arr_bools[std::string(k)] = v; }
    };

    // 1. resolve_convert_arch_name coverage
    {
        auto make_cfg = [](const char* arch_cls, const char* model_type) {
            JsonObject obj;
            if (arch_cls) obj["architectures"] = JsonArray{JsonValue(arch_cls)};
            if (model_type) obj["model_type"] = model_type;
            return JsonValue(std::move(obj));
        };
        const JsonValue empty_tcfg = JsonValue(JsonObject{});
        CHECK(resolve_convert_arch_name(make_cfg("DeepseekV41ForCausalLM", nullptr), empty_tcfg) == "deepseek41");
        CHECK(resolve_convert_arch_name(make_cfg("Qwen4MoeForCausalLM", nullptr), empty_tcfg) == "qwen4exp");
        CHECK(resolve_convert_arch_name(make_cfg("Qwen3_5MoeForConditionalGeneration", nullptr), empty_tcfg) == "qwen35moe");
        CHECK(resolve_convert_arch_name(make_cfg("Qwen3_5ForCausalLM", nullptr), empty_tcfg) == "qwen35");
        CHECK(resolve_convert_arch_name(make_cfg("Gemma4ForConditionalGeneration", nullptr), empty_tcfg) == "gemma4");
        CHECK(resolve_convert_arch_name(make_cfg("Gemma3ForCausalLM", nullptr), empty_tcfg) == "gemma3");
        CHECK(resolve_convert_arch_name(make_cfg("Gemma2ForCausalLM", nullptr), empty_tcfg) == "gemma2");
        CHECK(resolve_convert_arch_name(make_cfg("Qwen3MoeForCausalLM", nullptr), empty_tcfg) == "qwen3moe");
        CHECK(resolve_convert_arch_name(make_cfg("Qwen3ForCausalLM", nullptr), empty_tcfg) == "qwen3");
        CHECK(resolve_convert_arch_name(make_cfg("Qwen2ForCausalLM", nullptr), empty_tcfg) == "qwen2");
        CHECK(resolve_convert_arch_name(make_cfg("LlamaForCausalLM", nullptr), empty_tcfg) == "llama");
        CHECK(resolve_convert_arch_name(JsonValue(JsonObject{}), make_cfg(nullptr, "gemma4_unified_text")) == "gemma4");
    }

    // 2. DeepSeek-V4.1 convert profile
    {
        const auto& p = get_model_convert_profile("deepseek41");
        CHECK(p.name() == "deepseek41");
        CHECK(p.tokenizer_pre_name(false) == "deepseek-v3");
        CHECK(p.classify_control_token("<｜System｜>") == ConvertTokenClass::Control);
        CHECK(p.classify_control_token("｜DSML｜") == ConvertTokenClass::Default);
        CHECK(p.default_kv_heads(64) == 1);
        CHECK(p.supports_ple_sharded_table() == true);
        CHECK(p.non_native_ple_always_bf16() == true);
        CHECK(p.extra_embed_tensor_name() == "embed.weight");
        CHECK(p.extra_lm_head_tensor_name() == "head.weight");
        CHECK(p.uses_dsv41_layer_layout() == true);
        CHECK(p.supports_dspark_draft() == true);
        CHECK(p.auto_moe_quant_override() == "none");

        ConvertLayerTailMapping m;
        CHECK(p.lookup_custom_layer_tail("attn.wo_b.weight", m) == true);
        CHECK(std::string(m.gguf_suffix) == "attn_output_b.weight");
        CHECK(m.is_norm == false);
        CHECK(p.lookup_custom_layer_tail("ffn.gate.weight", m) == true);
        CHECK(m.is_gate == true);
        CHECK(p.lookup_custom_layer_tail("unknown.weight", m) == false);

        JsonObject cfg_obj;
        cfg_obj["qk_rope_head_dim"] = 64;
        cfg_obj["engram_layer_ids"] = JsonArray{JsonValue(1), JsonValue(5)};
        cfg_obj["compress_ratios"] = JsonArray{JsonValue(4), JsonValue(0)};
        JsonObject rs_obj;
        rs_obj["rope_type"] = "yarn";
        rs_obj["factor"] = 2.0;
        rs_obj["original_max_position_embeddings"] = 4096;
        const JsonValue cfg(std::move(cfg_obj));
        const JsonValue tcfg(JsonObject{});
        const JsonValue rp(std::move(rs_obj));

        ConvertMetadataInput in;
        in.arch = "deepseek41";
        in.config = &cfg;
        in.text_config = &tcfg;
        in.rope_params = &rp;
        in.n_layers = 2;
        in.n_heads = 16;
        in.n_kv_heads = 1;
        in.n_ff = 2048;
        in.head_dim = 128;

        RecordingKvSink sink;
        ConvertMetadataOutputs out;
        p.write_attention_and_rope_kv(sink, in);
        p.write_arch_extra_kv(sink, in, out);
        CHECK(sink.u32s["deepseek41.rope.dimension_count"] == 64u);
        CHECK(sink.strs["deepseek41.rope.scaling.type"] == "yarn");
        CHECK(sink.u32s["deepseek41.rope.scaling.original_context_length"] == 4096u);
        CHECK(out.engram_layers.size() == 2);
        p.write_post_tokenizer_kv(sink, in, out, {1, 2, 3});
        CHECK(sink.arr_i32s["deepseek41.engram.token_map"] == (std::vector<int32_t>{1, 2, 3}));
        CHECK(sink.arr_u64s["deepseek41.ple.head_vocab_sizes"].size() > 0);
    }

    // 3. Qwen4Exp, Qwen3.5 / Qwen3.5-MoE, Qwen3-MoE, Qwen2
    {
        const auto& pq4 = get_model_convert_profile("qwen4exp");
        CHECK(pq4.name() == "qwen4exp");
        CHECK(pq4.tokenizer_pre_name(true) == "qwen4");
        CHECK(pq4.tokenizer_pre_name(false) == "qwen35");
        CHECK(pq4.norm_plus_one_policy() == NormPlusOnePolicy::Always);
        CHECK(pq4.uses_post_attention_norm_name() == false);
        CHECK(pq4.supports_ple_sharded_table() == true);
        CHECK(pq4.non_native_ple_always_bf16() == false);
        CHECK(pq4.supports_mtp_global_tensors() == true);

        JsonObject q4_cfg;
        q4_cfg["mtp_num_hidden_layers"] = 2;
        q4_cfg["indexer_n_heads"] = 6;
        q4_cfg["indexer_head_dim"] = 96;
        JsonObject q4_tcfg;
        q4_tcfg["layer_types"] = JsonArray{JsonValue("linear_attention"), JsonValue("full_attention")};
        q4_tcfg["ple_layer_ids"] = JsonArray{JsonValue(2)};
        const JsonValue cfg_v(std::move(q4_cfg));
        const JsonValue tcfg_v(std::move(q4_tcfg));
        const JsonValue rope_v(JsonObject{});
        CHECK(pq4.detect_mtp_layers(cfg_v, tcfg_v, true, false) == 0u);
        CHECK(pq4.detect_mtp_layers(cfg_v, tcfg_v, true, true) == 2u);

        ConvertMetadataInput in;
        in.arch = "qwen4exp";
        in.config = &cfg_v;
        in.text_config = &tcfg_v;
        in.rope_params = &rope_v;
        in.n_layers = 2;
        in.n_mtp_layers = 1;
        in.ple_shard0_unpacked_cols = 256;
        RecordingKvSink sink;
        ConvertMetadataOutputs out;
        pq4.write_arch_extra_kv(sink, in, out);
        CHECK(out.indexer_n_head == 6u);
        CHECK(out.indexer_head_dim == 96u);
        CHECK(sink.u32s["qwen4exp.embedding_length_per_layer_input"] == 256u);
        CHECK(sink.arr_u32s["qwen4exp.ple.layers"] == (std::vector<uint32_t>{1u}));
        CHECK(sink.arr_u32s["qwen4exp.attention.compress_ratios"] == (std::vector<uint32_t>{0u, 4u, 4u}));

        const auto& pq35m = get_model_convert_profile("qwen35moe");
        const auto& pq35 = get_model_convert_profile("qwen35");
        CHECK(pq35m.norm_plus_one_policy() == NormPlusOnePolicy::AutoProbeLayer0);
        CHECK(pq35.uses_post_attention_norm_name() == true);
        CHECK(pq35.tokenizer_pre_name(false) == "qwen35");

        const auto& pq3m = get_model_convert_profile("qwen3moe");
        const auto& pq2 = get_model_convert_profile("qwen2");
        CHECK(pq3m.tokenizer_pre_name(false) == "qwen2");
        CHECK(pq2.tokenizer_pre_name(false) == "qwen2");
    }

    // 4. Gemma4 & Gemma2/3
    {
        const auto& pg4 = get_model_convert_profile("gemma4");
        CHECK(pg4.name() == "gemma4");
        CHECK(pg4.classify_visible_token("<|channel>") == ConvertTokenClass::UserDefined);
        CHECK(pg4.classify_visible_token("hello") == ConvertTokenClass::Default);
        CHECK(pg4.tokenizer_model_name("BPE") == "gemma4");
        CHECK(pg4.tokenizer_pre_name(false) == "gemma4");
        CHECK(pg4.norm_plus_one_policy() == NormPlusOnePolicy::Never);
        CHECK(pg4.uses_post_attention_norm_name() == true);
        CHECK(pg4.uses_gemma_ffw_norm_plus_one() == false);

        RecordingKvSink sink;
        pg4.write_extra_tokenizer_kv(sink, JsonValue(JsonObject{}), false);
        CHECK(sink.bools["tokenizer.ggml.add_space_prefix"] == false);
        CHECK(sink.bools["tokenizer.ggml.add_bos_token"] == true);

        JsonObject g4_cfg;
        g4_cfg["global_head_dim"] = 16;
        const JsonValue g4_cfg_v(std::move(g4_cfg));
        const JsonValue g4_tcfg_v(JsonObject{});
        const JsonValue g4_rope_v(JsonObject{});
        ConvertMetadataInput in;
        in.arch = "gemma4";
        in.config = &g4_cfg_v;
        in.text_config = &g4_tcfg_v;
        in.rope_params = &g4_rope_v;
        in.head_dim = 8;
        const auto freqs = pg4.build_synthetic_rope_freqs(in);
        CHECK(freqs.size() == 8);
        CHECK(freqs[0] == 1.0f);
        CHECK(freqs[7] > 1e20f);

        const auto& pg3 = get_model_convert_profile("gemma3");
        const auto& pg2 = get_model_convert_profile("gemma2");
        CHECK(&pg3 == &pg2);
        CHECK(pg3.norm_plus_one_policy() == NormPlusOnePolicy::Always);
        CHECK(pg3.uses_post_attention_norm_name() == true);
        CHECK(pg3.uses_gemma_ffw_norm_plus_one() == true);
    }

    // 5. Llama & Default
    {
        const auto& pllama = get_model_convert_profile("llama");
        const auto& pdef = get_model_convert_profile("phi3");
        CHECK(pllama.name() == "llama");
        CHECK(pllama.tokenizer_pre_name(false) == "llama-bpe");
        {
            uint32_t uh = 0;
            CHECK(pllama.unpermute_rope_for_tail("self_attn.q_proj.weight", 32, 8, uh) && uh == 32);
            CHECK(pllama.unpermute_rope_for_tail("self_attn.k_proj.weight", 32, 8, uh) && uh == 8);
            CHECK(!pllama.unpermute_rope_for_tail("self_attn.v_proj.weight", 32, 8, uh));
        }
        CHECK(pdef.name() == "default");
        CHECK(pdef.tokenizer_pre_name(false) == "default");
        CHECK(pdef.tokenizer_model_name("unigram") == "t5");
        CHECK(pdef.tokenizer_model_name("bpe") == "gpt2");
    }

    // 6. NemoChonk profile isolation & smart-load contract
    {
        CHECK(!is_precision_sensitive_dense_tensor("blk.0.ssm_alpha.weight", false));
        CHECK(!is_precision_sensitive_dense_tensor("blk.0.ffn_gate_inp.weight", false));

        const auto& pnc = get_model_convert_profile("nemochonk");
        const auto& pq4 = get_model_convert_profile("qwen4exp");
        CHECK(pnc.name() == "nemochonk");
        CHECK(pnc.extra_embed_tensor_name() == "tok_embeddings.weight");
        CHECK(pnc.extra_lm_head_tensor_name() == "output.weight");
        CHECK(!pnc.fallback_chat_template().empty());
        CHECK(pq4.fallback_chat_template().empty());
        CHECK(pnc.mtp_layer_prefix() == "mtp_layers.");
        CHECK(pq4.mtp_layer_prefix() == "mtp.layers.");
        CHECK(pnc.requires_external_moe_cache() == true);
        CHECK(!pq4.requires_external_moe_cache());
        CHECK(pnc.is_precision_sensitive_dense_tensor("blk.0.ssm_alpha.weight"));
        CHECK(pnc.is_precision_sensitive_dense_tensor("blk.0.ffn_gate_inp.weight"));
        CHECK(!pq4.is_precision_sensitive_dense_tensor("blk.0.ssm_alpha.weight"));
        CHECK(!pq4.is_precision_sensitive_dense_tensor("blk.0.ffn_gate_inp.weight"));

        const JsonValue nc_cfg = JsonValue::parse(R"({
            "hybrid_layer_pattern": "M-*E",
            "gdp": {"n_qk_heads": 24, "num_householder": 3},
            "residual": {"wide_residual": {"retention": {"max_forget": 0.25}}}
        })");
        const ConvertLayerLayout nc_layout = pnc.build_layer_layout(nc_cfg, nc_cfg, 1);
        CHECK(nc_layout.active);
        CHECK(nc_layout.n_trunk_blocks == 2);
        CHECK((nc_layout.raw_to_block_id == std::vector<int>{0, 0, 1, 1}));
        CHECK((nc_layout.block_is_recurrent == std::vector<uint8_t>{1, 0, 0}));
        CHECK(nc_layout.reorder_n_heads == 24);
        CHECK(nc_layout.reorder_group_size == 3);
        CHECK(std::abs(nc_layout.mix_max_forget - 0.25f) < 1e-5f);
        CHECK(!pq4.build_layer_layout(nc_cfg, nc_cfg, 1).active);

        CHECK(pnc.stacked_expert_projs().size() == 2);
        CHECK(pq4.stacked_expert_projs().empty());
        uint32_t eid = 999;
        size_t proj = 999;
        CHECK(pnc.parse_stacked_expert_tail("experts.7.w2.weight", eid, proj));
        CHECK(eid == 7 && proj == 1);

        std::string_view k_tail, v_tail, gguf_sfx;
        CHECK(pnc.lookup_conv1d_qkv_triplet("attention.q_conv1d.weight", k_tail, v_tail, gguf_sfx));
        CHECK(k_tail == "attention.k_conv1d.weight");
        CHECK(v_tail == "attention.v_conv1d.weight");
        CHECK(gguf_sfx == "ssm_conv1d.weight");
        CHECK(pnc.is_ignored_layer_tail("attention.k_conv1d.weight"));
        CHECK(pnc.is_ignored_layer_tail("attention.v_conv1d.weight"));
        CHECK(!pq4.is_ignored_layer_tail("attention.k_conv1d.weight"));

        ConvertLayerTailMapping tail_map;
        CHECK(pnc.lookup_custom_layer_tail("attention.wk.weight", tail_map));
        CHECK(std::string_view(tail_map.gguf_suffix) == "attn_k.weight");
        CHECK(tail_map.transform == ConvertTailTransform::InterleavedHeadReorderIfRecurrent);

        ConvertLayerTailMapping global_map;
        CHECK(pnc.lookup_custom_global_tensor("wide_residual_readout.read_logit", false, global_map));
        CHECK(std::string_view(global_map.gguf_suffix) == "hc_head_read.weight");
        CHECK(global_map.transform == ConvertTailTransform::SigmoidF32);

        const uint64_t giB = 1024ULL * 1024ULL * 1024ULL;
        const uint64_t ram_32g = 32ULL * giB;
        const uint64_t wt_58g = 58ULL * giB;
        const ExplicitEngineOptions no_exp{};

        EngineLoadOptions q4_opts;
        apply_smart_load_defaults(q4_opts, no_exp, ModelFormat::SafeTensors, true, wt_58g, ram_32g, "qwen4exp");
        CHECK(!q4_opts.cpu_moe);

        EngineLoadOptions nc_opts;
        apply_smart_load_defaults(nc_opts, no_exp, ModelFormat::SafeTensors, true, wt_58g, ram_32g, "nemochonk");
        CHECK(nc_opts.cpu_moe == true);
        CHECK(nc_opts.moe_cache_mib > 0);
    }
}

#if defined(PHOLLAMA_HAS_LLAMACPP)
void test_shared_runtime_cache_contracts(const std::string& tmp_dir) {
    std::cout << "[43/43] Testing shared runtime cache & Engram/PLE contract separation...\n";
    namespace fs = std::filesystem;

    const char* prev_nb = std::getenv("PHOLLAMA_PLE_NONBLOCKING");
    const std::string saved_nb = prev_nb ? prev_nb : "";
    const char* prev_home = std::getenv("HOME");
    const std::string saved_home = prev_home ? prev_home : "";
    ::setenv("PHOLLAMA_PLE_NONBLOCKING", "1", 1);
    ::setenv("HOME", tmp_dir.c_str(), 1);

    constexpr int64_t K = 32;
    constexpr int64_t n_rows = 64;
    std::vector<uint16_t> bf_data(static_cast<size_t>(n_rows * K), 0);
    auto expected_val = [&](int64_t row, int64_t col) -> float {
        const uint16_t bits16 = bf_data[static_cast<size_t>(row * K + col)];
        const uint32_t bits32 = static_cast<uint32_t>(bits16) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits32, sizeof(v));
        return v;
    };
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            const float f = 1.0f + 0.1f * static_cast<float>(r) + 0.01f * static_cast<float>(c);
            uint32_t u = 0;
            std::memcpy(&u, &f, sizeof(u));
            bf_data[static_cast<size_t>(r * K + c)] = static_cast<uint16_t>(u >> 16);
        }
    }

    const std::string bin_path = tmp_dir + "/sharded_contract.bin";
    {
        FILE* fp = std::fopen(bin_path.c_str(), "wb");
        CHECK(fp != nullptr);
        CHECK(std::fwrite(bf_data.data(), sizeof(uint16_t), bf_data.size(), fp) == bf_data.size());
        std::fclose(fp);
    }
    int fd = ::open(bin_path.c_str(), O_RDONLY);
    CHECK(fd >= 0);
#if defined(__APPLE__)
    ::fcntl(fd, F_NOCACHE, 1);
    ::fcntl(fd, F_RDAHEAD, 0);
#endif

    ggml_mlx_shard_entry ent = { 0, n_rows, GGML_TYPE_BF16, nullptr, nullptr, 1.0f, fd, -1, 0, 0, 1 };
    ggml_mlx_sharded_table tbl = { K, n_rows, 1, &ent, nullptr, nullptr };

    ggml_init_params gp = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context* ctx = ggml_init(gp);
    ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, n_rows);
    alignas(64) uint8_t sentinel[64]{};
    ggml_backend_buffer_t wbuf = ggml_backend_cpu_buffer_from_ptr(sentinel, sizeof(sentinel));
    W->buffer = wbuf;
    W->data = sentinel;
    W->mlx_shards = &tbl;

    // 1. Generic sharded PLE gather reads cold rows from disk and never touches Engram disk cache
    std::vector<int32_t> tok0_ids(24);
    for (int32_t i = 0; i < 24; ++i) tok0_ids[static_cast<size_t>(i)] = i;
    std::vector<float> ple_out(static_cast<size_t>(24 * K), 0.0f);
    ggml_mlx_gather_sharded_rows_f32(W, tok0_ids.data(), 24, ple_out.data(), 1.0f);
    for (int64_t r = 0; r < 24; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            CHECK(std::fabs(ple_out[static_cast<size_t>(r * K + c)] - expected_val(r, c)) < 1e-4f);
        }
    }
    CHECK(!fs::exists(tmp_dir + "/.cache/phollama/engram"));

    // 2. Warm 23 of 24 rows for Token 1 (rows 24..46); keep row 47 cold
    std::vector<int32_t> tok1_partial_ids(23);
    for (int32_t i = 0; i < 23; ++i) tok1_partial_ids[static_cast<size_t>(i)] = 24 + i;
    std::vector<float> tok1_partial_out(static_cast<size_t>(23 * K), 0.0f);
    ggml_mlx_gather_sharded_rows_f32(W, tok1_partial_ids.data(), 23, tok1_partial_out.data(), 1.0f);

    // 3. Engram 24-col gather: Token 0 (all 24 cached) -> exact; Token 1 (row 47 missing) -> all 24 zeroed
    std::vector<int32_t> batch_ids(48);
    for (int32_t i = 0; i < 48; ++i) batch_ids[static_cast<size_t>(i)] = i;
    std::vector<float> engram_out(static_cast<size_t>(48 * K), -77.0f);
    ggml_mlx_gather_engram_rows_f32(W, batch_ids.data(), 48, engram_out.data(), 1.0f);
    for (int64_t r = 0; r < 24; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            CHECK(std::fabs(engram_out[static_cast<size_t>(r * K + c)] - expected_val(r, c)) < 1e-4f);
        }
    }
    for (int64_t r = 24; r < 48; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            CHECK(engram_out[static_cast<size_t>(r * K + c)] == 0.0f);
        }
    }

    if (tbl.row_cache && tbl.row_cache_free) {
        tbl.row_cache_free(tbl.row_cache);
        tbl.row_cache = nullptr;
    }
    ggml_backend_buffer_free(wbuf);
    ggml_free(ctx);
    ::close(fd);
    ::unlink(bin_path.c_str());

    if (prev_nb) ::setenv("PHOLLAMA_PLE_NONBLOCKING", saved_nb.c_str(), 1);
    else ::unsetenv("PHOLLAMA_PLE_NONBLOCKING");
    if (prev_home) ::setenv("HOME", saved_home.c_str(), 1);
    else ::unsetenv("HOME");
}

void test_dflash_and_dflash2_e2e_safetensors(const std::string& tmp_dir) {
    std::cout << "[44/45] Testing standard DFlash & DFlash2 speculative decoding (Muse-Glimmer target + SafeTensors draft)...\n";

    constexpr uint32_t n_embd = 64;
    constexpr uint32_t n_ff = 128;
    constexpr uint32_t n_head = 2;
    constexpr uint32_t n_kv = 1;
    constexpr uint32_t head_dim = 32;
    constexpr uint32_t n_vocab = 264;
    constexpr uint32_t n_layers = 4;

    phollama::JsonObject vocab_obj;
    vocab_obj["<unk>"] = 0;
    vocab_obj["<|begin_of_text|>"] = 1;
    vocab_obj["<|end_of_text|>"] = 2;
    vocab_obj["<|eot|>"] = 3;
    vocab_obj["<|mask|>"] = 4;
    vocab_obj[" "] = 5;
    vocab_obj["Hello"] = 6;
    vocab_obj["world"] = 7;
    for (uint32_t b = 0; b < 256; ++b) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        vocab_obj[std::string(buf)] = static_cast<int64_t>(8 + b);
    }
    phollama::JsonArray added_toks;
    for (const auto& [id, txt] : std::vector<std::pair<int, const char*>>{
             {1, "<|begin_of_text|>"}, {2, "<|end_of_text|>"}, {3, "<|eot|>"}, {4, "<|mask|>"}}) {
        phollama::JsonObject a;
        a["id"] = id;
        a["content"] = txt;
        a["special"] = true;
        added_toks.emplace_back(std::move(a));
    }
    phollama::JsonArray merges_arr;
    merges_arr.emplace_back(phollama::JsonArray{"<0x48>", "<0x69>"});
    phollama::JsonObject mod_obj;
    mod_obj["type"] = "BPE";
    mod_obj["vocab"] = std::move(vocab_obj);
    mod_obj["merges"] = std::move(merges_arr);
    phollama::JsonObject tok_root;
    tok_root["version"] = "1.0";
    tok_root["model"] = std::move(mod_obj);
    tok_root["added_tokens"] = std::move(added_toks);
    const std::string tok_json_str = phollama::JsonValue(std::move(tok_root)).dump();

    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    auto make_f32 = [&](size_t n, float fixed_val, bool fixed) {
        std::vector<uint8_t> b(n * sizeof(float));
        std::vector<float> f(n, fixed_val);
        if (!fixed) {
            for (float& v : f) v = dist(rng);
        }
        std::memcpy(b.data(), f.data(), b.size());
        return b;
    };

    // 1. Synthetic Muse-Glimmer target SafeTensors directory
    const std::string tgt_dir = tmp_dir + "/muse_glimmer_toy_target";
    ::mkdir(tgt_dir.c_str(), 0755);
    {
        const std::string cfg = R"({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 264,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-5,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "sliding_window": 64,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.2,
                "final_logit_softcapping": 20.0,
                "tie_word_embeddings": false,
                "bos_token_id": 1,
                "eos_token_id": 2
            }
        })";
        std::ofstream(tgt_dir + "/config.json") << cfg;
        std::ofstream(tgt_dir + "/tokenizer.json") << tok_json_str;
        std::ofstream(tgt_dir + "/tokenizer_config.json") << R"({"bos_token":"<|begin_of_text|>","eos_token":"<|end_of_text|>"})";

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        ts.emplace_back("model.language_model.embed_tokens.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32(n_vocab * n_embd, 0.0f, false));
        ts.emplace_back("model.language_model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32(n_vocab * n_embd, 0.0f, false));
        for (uint32_t l = 0; l < n_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            ts.emplace_back(p + "input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 0.0f, true));
            ts.emplace_back(p + "post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 0.0f, true));
            ts.emplace_back(p + "pre_feedforward_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 0.0f, true));
            ts.emplace_back(p + "post_feedforward_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 0.0f, true));
            ts.emplace_back(p + "self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_head * head_dim, n_embd}, make_f32(n_head * head_dim * n_embd, 0.0f, false));
            ts.emplace_back(p + "self_attn.k_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
            ts.emplace_back(p + "self_attn.v_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
            ts.emplace_back(p + "self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_head * head_dim}, make_f32(n_embd * n_head * head_dim, 0.0f, false));
            ts.emplace_back(p + "self_attn.gate_proj.weight", "F32", std::vector<int64_t>{n_head * head_dim, n_embd}, make_f32(n_head * head_dim * n_embd, 0.0f, false));
            ts.emplace_back(p + "mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
            ts.emplace_back(p + "mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
            ts.emplace_back(p + "mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32(n_embd * n_ff, 0.0f, false));
        }
        write_safetensors_single(tgt_dir + "/model.safetensors", "", ts);
    }
    CHECK(!phollama::safetensors_is_dflash_draft(tgt_dir));

    // 2. Synthetic MuseGlimmerAssistantModel (DFlash v1) SafeTensors (no tokenizer.json, borrows tok_embd & lm_head via ctx_other)
    const std::string df1_dir = tmp_dir + "/muse_glimmer_dflash1_draft";
    ::mkdir(df1_dir.c_str(), 0755);
    {
        const std::string cfg = R"({
            "architectures": ["MuseGlimmerAssistantModel"],
            "model_type": "muse_glimmer_assistant",
            "vocab_size": 264,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "block_size": 6,
            "mask_token_id": 4,
            "target_layer_ids": [0, 2],
            "sliding_window": 64,
            "layer_types": ["sliding_attention"]
        })";
        std::ofstream(df1_dir + "/config.json") << cfg;

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        ts.emplace_back("encoder.fc.weight", "F32", std::vector<int64_t>{n_embd, 2 * n_embd}, make_f32(n_embd * 2 * n_embd, 0.0f, false));
        ts.emplace_back("encoder.output_norm_enc.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("model.layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("model.layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("model.layers.0.self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_head * head_dim, n_embd}, make_f32(n_head * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("model.layers.0.self_attn.k_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("model.layers.0.self_attn.v_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("model.layers.0.self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_head * head_dim}, make_f32(n_embd * n_head * head_dim, 0.0f, false));
        ts.emplace_back("model.layers.0.self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32(head_dim, 1.0f, true));
        ts.emplace_back("model.layers.0.self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32(head_dim, 1.0f, true));
        ts.emplace_back("model.layers.0.mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
        ts.emplace_back("model.layers.0.mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
        ts.emplace_back("model.layers.0.mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32(n_embd * n_ff, 0.0f, false));
        write_safetensors_single(df1_dir + "/model.safetensors", "", ts);
    }
    CHECK(phollama::safetensors_is_dflash_draft(df1_dir));

    // 3. Synthetic Muse-Glimmer-1.5-assistant (DFlash-2 mirroring real HF schema:
    //    DFlash2DraftModel + model_type qwen3 + bare tensor names + SWA + is_causal=false + eos_token_id array + padded vocab)
    const std::string df2_dir = tmp_dir + "/muse_glimmer_dflash2_draft";
    ::mkdir(df2_dir.c_str(), 0755);
    {
        constexpr uint32_t conv_k = 2;
        constexpr uint32_t conv_g = 16;
        constexpr uint32_t conv_proj = 2 * conv_k * (n_embd / conv_g); // 16
        constexpr uint32_t sel_rank = 16;
        constexpr uint32_t padded_vocab = n_vocab + 8; // verify automatic row slicing

        const std::string cfg = R"({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "vocab_size": 264,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "hidden_act": "silu",
            "is_causal": false,
            "num_target_layers": 4,
            "bos_token_id": 1,
            "eos_token_id": [2, 3],
            "sliding_window": 64,
            "use_sliding_window": true,
            "max_window_layers": 1,
            "layer_types": ["sliding_attention"],
            "dflash_config": {
                "block_size": 6,
                "mask_token_id": 4,
                "target_layer_ids": [0, 2],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 16,
                "selector_top_k": 4
            }
        })";
        std::ofstream(df2_dir + "/config.json") << cfg;

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        ts.emplace_back("fc.weight", "F32", std::vector<int64_t>{n_embd, 2 * n_embd}, make_f32(n_embd * 2 * n_embd, 0.0f, false));
        ts.emplace_back("hidden_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("candidate_selector.predecessor_codebook", "F32", std::vector<int64_t>{padded_vocab, sel_rank}, make_f32(padded_vocab * sel_rank, 0.0f, false));
        ts.emplace_back("candidate_selector.successor_codebook", "F32", std::vector<int64_t>{padded_vocab, sel_rank}, make_f32(padded_vocab * sel_rank, 0.0f, false));
        ts.emplace_back("candidate_selector.hidden_projection.weight", "F32", std::vector<int64_t>{sel_rank, n_embd}, make_f32(sel_rank * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("layers.0.self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_head * head_dim, n_embd}, make_f32(n_head * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.k_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.v_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_head * head_dim}, make_f32(n_embd * n_head * head_dim, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32(head_dim, 1.0f, true));
        ts.emplace_back("layers.0.self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32(head_dim, 1.0f, true));
        ts.emplace_back("layers.0.attention_conv.base_kernel", "F32", std::vector<int64_t>{2, conv_k, n_embd}, make_f32(2 * conv_k * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.attention_conv.kernel_projection.weight", "F32", std::vector<int64_t>{conv_proj, n_embd}, make_f32(conv_proj * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp_conv.base_kernel", "F32", std::vector<int64_t>{2, conv_k, n_embd}, make_f32(2 * conv_k * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp_conv.kernel_projection.weight", "F32", std::vector<int64_t>{conv_proj, n_embd}, make_f32(conv_proj * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32(n_embd * n_ff, 0.0f, false));
        write_safetensors_single(df2_dir + "/model.safetensors", "", ts);
    }
    CHECK(phollama::safetensors_is_dflash_draft(df2_dir));

    const std::vector<uint32_t> prompt_toks = {1, 6, 5, 7, 5, 6};

    // 4. Target-only baseline (greedy)
    std::vector<uint32_t> baseline_toks;
    {
        phollama::EngineLoadOptions lo;
        lo.context_size = 256;
        lo.n_batch = 64;
        lo.n_gpu_layers = 0;
        lo.spec_ngram = false;
        lo.enable_mtp = false;
        lo.enable_prefix_cache = false;
        phollama::LlamaEngine eng(tgt_dir, lo);
        phollama::SamplingParams sp;
        sp.max_tokens = 14;
        sp.temperature = 0.0f;
        sp.enable_speculative = false;
        auto res = eng.generate(prompt_toks, sp);
        CHECK(res.token_ids.size() == 14);
        baseline_toks = res.token_ids;
    }

    // 5. Target + DFlash v1 SafeTensors (greedy exact parity + stochastic + multi-turn)
    {
        phollama::EngineLoadOptions lo;
        lo.context_size = 256;
        lo.n_batch = 64;
        lo.n_gpu_layers = 0;
        lo.draft_gpu_layers = 0;
        lo.draft_model_path = df1_dir;
        lo.spec_ngram = false;
        lo.spec_draft_max = 5;
        lo.enable_prefix_cache = true;
        phollama::LlamaEngine eng(tgt_dir, lo);
        CHECK(eng.metadata().extra_details.count("dflash_variant") == 1);
        CHECK(eng.metadata().extra_details.at("dflash_variant").as_string() == "dflash");
        CHECK(eng.inspect_report().find("DFlash (6-token block") != std::string::npos);

        phollama::SamplingParams sp;
        sp.max_tokens = 14;
        sp.temperature = 0.0f;
        sp.enable_speculative = true;
        uint64_t max_inflight_drafted = 0;
        uint64_t max_inflight_accepted = 0;
        auto res_greedy = eng.generate(prompt_toks, sp, [&](uint32_t, std::string_view) {
            auto live_snap = eng.telemetry_snapshot();
            max_inflight_drafted = std::max(max_inflight_drafted, live_snap.total_drafted_tokens);
            max_inflight_accepted = std::max(max_inflight_accepted, live_snap.total_accepted_draft_tokens);
            return true;
        });
        CHECK(res_greedy.token_ids == baseline_toks);
        CHECK(res_greedy.stats.drafted_tokens > 0);
        CHECK(max_inflight_drafted > 0);
        CHECK(max_inflight_accepted <= max_inflight_drafted);
        CHECK(eng.telemetry_snapshot().total_drafted_tokens == res_greedy.stats.drafted_tokens);
        CHECK(eng.telemetry_snapshot().total_accepted_draft_tokens == res_greedy.stats.accepted_draft_tokens);
        CHECK(res_greedy.stats.prefill_ms > 0.0);
        CHECK(res_greedy.stats.decode_ms > 0.0);
        CHECK(eng.telemetry_snapshot().last_prefill_tps > 0.0);

        // Multi-turn continuation reusing prefix cache (full Turn 1 output tests final-step draft sync;
        // the very last emitted token has not been fed through the KV cache yet, so cached == len - 1).
        std::vector<uint32_t> turn2_prompt = prompt_toks;
        turn2_prompt.insert(turn2_prompt.end(), res_greedy.token_ids.begin(), res_greedy.token_ids.end());
        turn2_prompt.push_back(7);
        auto res_turn2 = eng.generate(turn2_prompt, sp);
        CHECK(res_turn2.token_ids.size() == 14);
        CHECK(res_turn2.stats.cached_prompt_tokens == prompt_toks.size() + res_greedy.token_ids.size() - 1);
        CHECK(res_turn2.stats.drafted_tokens > 0);
        CHECK(res_turn2.stats.prefill_ms > 0.0);
        CHECK(res_turn2.stats.decode_ms > 0.0);
        CHECK(eng.telemetry_snapshot().last_prefill_tps > 0.0);

        // Negative check: 4-layer/264-vocab synthetic muse-glimmer must not match Muse-Glimmer-1.5-30B target
        CHECK(!phollama::is_muse_glimmer_30b_target(tgt_dir));

        // Stochastic rejection sampling
        phollama::SamplingParams sp_stoch;
        sp_stoch.max_tokens = 10;
        sp_stoch.temperature = 0.7f;
        sp_stoch.top_k = 16;
        sp_stoch.seed = 777;
        sp_stoch.enable_speculative = true;
        auto res_stoch = eng.generate(prompt_toks, sp_stoch);
        CHECK(!res_stoch.token_ids.empty());
        CHECK(res_stoch.stats.drafted_tokens > 0);
    }

    // 6. Target + DFlash2 SafeTensors (greedy exact parity + stochastic + multi-turn)
    {
        phollama::EngineLoadOptions lo;
        lo.context_size = 256;
        lo.n_batch = 64;
        lo.n_gpu_layers = 0;
        lo.draft_gpu_layers = 0;
        lo.draft_model_path = df2_dir;
        lo.spec_ngram = false;
        lo.spec_draft_max = 5;
        lo.enable_prefix_cache = true;
        phollama::LlamaEngine eng(tgt_dir, lo);
        CHECK(eng.metadata().extra_details.count("dflash_variant") == 1);
        CHECK(eng.metadata().extra_details.at("dflash_variant").as_string() == "dflash2");
        CHECK(eng.inspect_report().find("DFlash2 (6-token block") != std::string::npos);

        phollama::SamplingParams sp;
        sp.max_tokens = 14;
        sp.temperature = 0.0f;
        sp.enable_speculative = true;
        uint64_t max_inflight_drafted = 0;
        uint64_t max_inflight_accepted = 0;
        auto res_greedy = eng.generate(prompt_toks, sp, [&](uint32_t, std::string_view) {
            auto live_snap = eng.telemetry_snapshot();
            max_inflight_drafted = std::max(max_inflight_drafted, live_snap.total_drafted_tokens);
            max_inflight_accepted = std::max(max_inflight_accepted, live_snap.total_accepted_draft_tokens);
            return true;
        });
        CHECK(res_greedy.token_ids == baseline_toks);
        CHECK(res_greedy.stats.drafted_tokens > 0);
        CHECK(max_inflight_drafted > 0);
        CHECK(max_inflight_accepted <= max_inflight_drafted);
        CHECK(eng.telemetry_snapshot().total_drafted_tokens == res_greedy.stats.drafted_tokens);
        CHECK(eng.telemetry_snapshot().total_accepted_draft_tokens == res_greedy.stats.accepted_draft_tokens);
        CHECK(res_greedy.stats.prefill_ms > 0.0);
        CHECK(res_greedy.stats.decode_ms > 0.0);
        CHECK(eng.telemetry_snapshot().last_prefill_tps > 0.0);

        // Multi-turn continuation reusing prefix cache (full Turn 1 output tests final-step draft sync;
        // the very last emitted token has not been fed through the KV cache yet, so cached == len - 1).
        std::vector<uint32_t> turn2_prompt = prompt_toks;
        turn2_prompt.insert(turn2_prompt.end(), res_greedy.token_ids.begin(), res_greedy.token_ids.end());
        turn2_prompt.push_back(7);
        auto res_turn2 = eng.generate(turn2_prompt, sp);
        CHECK(res_turn2.token_ids.size() == 14);
        CHECK(res_turn2.stats.cached_prompt_tokens == prompt_toks.size() + res_greedy.token_ids.size() - 1);
        CHECK(res_turn2.stats.drafted_tokens > 0);
        CHECK(res_turn2.stats.prefill_ms > 0.0);
        CHECK(res_turn2.stats.decode_ms > 0.0);
        CHECK(eng.telemetry_snapshot().last_prefill_tps > 0.0);

        // Negative check: 4-layer/264-vocab synthetic muse-glimmer must not match Muse-Glimmer-1.5-30B target
        CHECK(!phollama::is_muse_glimmer_30b_target(tgt_dir));

        // Stochastic rejection sampling with DFlash2 selector lattice q_probs
        phollama::SamplingParams sp_stoch;
        sp_stoch.max_tokens = 10;
        sp_stoch.temperature = 0.7f;
        sp_stoch.top_k = 16;
        sp_stoch.seed = 888;
        sp_stoch.enable_speculative = true;
        auto res_stoch = eng.generate(prompt_toks, sp_stoch);
        CHECK(!res_stoch.token_ids.empty());
        CHECK(res_stoch.stats.drafted_tokens > 0);
    }

    // 7. Metal/GPU offload path for DFlash2 (verifies device-buffer target features + GPU conv/selector kernels)
    if (llama_supports_gpu_offload()) {
        std::vector<uint32_t> gpu_baseline;
        {
            phollama::EngineLoadOptions lo;
            lo.context_size = 256;
            lo.n_batch = 64;
            lo.n_gpu_layers = 999;
            lo.spec_ngram = false;
            lo.enable_mtp = false;
            lo.enable_prefix_cache = false;
            phollama::LlamaEngine eng(tgt_dir, lo);
            phollama::SamplingParams sp;
            sp.max_tokens = 12;
            sp.temperature = 0.0f;
            sp.enable_speculative = false;
            auto res = eng.generate(prompt_toks, sp);
            CHECK(res.token_ids.size() == 12);
            gpu_baseline = res.token_ids;
        }
        {
            phollama::EngineLoadOptions lo;
            lo.context_size = 256;
            lo.n_batch = 64;
            lo.n_gpu_layers = 999;
            lo.draft_gpu_layers = 999;
            lo.draft_model_path = df2_dir;
            lo.spec_ngram = false;
            lo.spec_draft_max = 5;
            lo.enable_prefix_cache = true;
            phollama::LlamaEngine eng(tgt_dir, lo);
            CHECK(eng.metadata().extra_details.at("dflash_variant").as_string() == "dflash2");
            phollama::SamplingParams sp;
            sp.max_tokens = 12;
            sp.temperature = 0.0f;
            sp.enable_speculative = true;
            auto res = eng.generate(prompt_toks, sp);
            CHECK(res.token_ids == gpu_baseline);
            CHECK(res.stats.drafted_tokens > 0);
        }
    }

    // 8. SWA-bounded DFlash2 sync preservation across short Disk KV and New Chat prefixes
    {
        const std::string df2_swa_dir = tmp_dir + "/dflash2_swa_sync_st";
        std::filesystem::create_directories(df2_swa_dir);
        constexpr int64_t n_embd = 64;
        constexpr int64_t n_ff = 128;
        constexpr int64_t n_head = 2;
        constexpr int64_t n_kv = 1;
        constexpr int64_t head_dim = 32;
        constexpr int64_t padded_vocab = 264;
        constexpr int64_t conv_k = 2;
        constexpr int64_t conv_groups = n_embd / 16;
        constexpr int64_t conv_proj = 2 * conv_groups * conv_k;
        constexpr int64_t sel_rank = 16;
        const std::string cfg = R"({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "dflash2",
            "vocab_size": 264,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "hidden_act": "silu",
            "is_causal": false,
            "num_target_layers": 4,
            "bos_token_id": 1,
            "eos_token_id": [2, 3],
            "sliding_window": 128,
            "use_sliding_window": true,
            "max_window_layers": 1,
            "layer_types": ["sliding_attention"],
            "dflash_config": {
                "block_size": 6,
                "mask_token_id": 4,
                "target_layer_ids": [0, 2],
                "sliding_window": 128,
                "use_sliding_window": true,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 16,
                "selector_top_k": 4
            }
        })";
        std::ofstream(df2_swa_dir + "/config.json") << cfg;

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        ts.emplace_back("fc.weight", "F32", std::vector<int64_t>{n_embd, 2 * n_embd}, make_f32(n_embd * 2 * n_embd, 0.0f, false));
        ts.emplace_back("hidden_norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("candidate_selector.predecessor_codebook", "F32", std::vector<int64_t>{padded_vocab, sel_rank}, make_f32(padded_vocab * sel_rank, 0.0f, false));
        ts.emplace_back("candidate_selector.successor_codebook", "F32", std::vector<int64_t>{padded_vocab, sel_rank}, make_f32(padded_vocab * sel_rank, 0.0f, false));
        ts.emplace_back("candidate_selector.hidden_projection.weight", "F32", std::vector<int64_t>{sel_rank, n_embd}, make_f32(sel_rank * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("layers.0.post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, 1.0f, true));
        ts.emplace_back("layers.0.self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_head * head_dim, n_embd}, make_f32(n_head * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.k_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.v_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32(n_kv * head_dim * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_head * head_dim}, make_f32(n_embd * n_head * head_dim, 0.0f, false));
        ts.emplace_back("layers.0.self_attn.q_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32(head_dim, 1.0f, true));
        ts.emplace_back("layers.0.self_attn.k_norm.weight", "F32", std::vector<int64_t>{head_dim}, make_f32(head_dim, 1.0f, true));
        ts.emplace_back("layers.0.attention_conv.base_kernel", "F32", std::vector<int64_t>{2, conv_k, n_embd}, make_f32(2 * conv_k * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.attention_conv.kernel_projection.weight", "F32", std::vector<int64_t>{conv_proj, n_embd}, make_f32(conv_proj * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp_conv.base_kernel", "F32", std::vector<int64_t>{2, conv_k, n_embd}, make_f32(2 * conv_k * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp_conv.kernel_projection.weight", "F32", std::vector<int64_t>{conv_proj, n_embd}, make_f32(conv_proj * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, 0.0f, false));
        ts.emplace_back("layers.0.mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32(n_embd * n_ff, 0.0f, false));
        write_safetensors_single(df2_swa_dir + "/model.safetensors", "", ts);

        std::vector<uint32_t> sys_prefix;
        sys_prefix.reserve(80);
        sys_prefix.push_back(1);
        for (uint32_t i = 0; i < 79; ++i) {
            sys_prefix.push_back(static_cast<uint32_t>(5 + (i % 11)));
        }

        auto make_prompt = [&](size_t suffix_len, uint32_t seed_off) {
            std::vector<uint32_t> p = sys_prefix;
            for (size_t i = 0; i < suffix_len; ++i) {
                p.push_back(static_cast<uint32_t>(5 + ((i * 3 + seed_off) % 13)));
            }
            return p;
        };

        const std::vector<uint32_t> chat_a_t1 = make_prompt(10, 1);  // 90 tok (< swa_keep 129)
        const std::vector<uint32_t> chat_b = make_prompt(12, 4);     // 92 tok (< swa_keep 129)
        const std::vector<uint32_t> restart_short = make_prompt(14, 7); // 94 tok (< swa_keep 129)
        const std::vector<uint32_t> restart_long = make_prompt(140, 9); // 220 tok (>= 80 + 129)

        // Greedy target-only baselines for Chat B and restart_short
        std::vector<uint32_t> base_chat_b;
        std::vector<uint32_t> base_short;
        {
            phollama::EngineLoadOptions lo;
            lo.context_size = 512;
            lo.n_batch = 64;
            lo.n_gpu_layers = 0;
            lo.spec_ngram = false;
            lo.enable_mtp = false;
            lo.enable_prefix_cache = false;
            phollama::LlamaEngine base_eng(tgt_dir, lo);
            phollama::SamplingParams sp;
            sp.max_tokens = 10;
            sp.temperature = 0.0f;
            sp.enable_speculative = false;
            base_chat_b = base_eng.generate(chat_b, sp).token_ids;
            base_short = base_eng.generate(restart_short, sp).token_ids;
            CHECK(base_chat_b.size() == 10);
            CHECK(base_short.size() == 10);
        }

        const std::string kv_dir = tmp_dir + "/kv_dflash2_swa_sync";
        std::filesystem::remove_all(kv_dir);
        std::filesystem::create_directories(kv_dir);

        // Instance 1: populate Disk KV and exercise Chat A Turn 1 -> Turn 2 (dspark_kv_min_pos > 0) -> Chat B
        {
            phollama::EngineLoadOptions lo;
            lo.context_size = 512;
            lo.n_parallel = 1;
            lo.n_batch = 64;
            lo.n_gpu_layers = 0;
            lo.draft_gpu_layers = 0;
            lo.draft_model_path = df2_swa_dir;
            lo.spec_ngram = false;
            lo.spec_draft_max = 5;
            lo.enable_prefix_cache = true;
            lo.kv_cache_dir = kv_dir;
            phollama::LlamaEngine eng(tgt_dir, lo);
            CHECK(eng.metadata().extra_details.at("dflash_variant").as_string() == "dflash2");

            phollama::SamplingParams sp;
            sp.max_tokens = 10;
            sp.temperature = 0.0f;
            sp.enable_speculative = true;

            auto res_a1 = eng.generate(chat_a_t1, sp);
            CHECK(res_a1.token_ids.size() == 10);
            CHECK(res_a1.stats.drafted_tokens > 0);

            std::vector<uint32_t> chat_a_t2 = chat_a_t1;
            chat_a_t2.insert(chat_a_t2.end(), res_a1.token_ids.begin(), res_a1.token_ids.end());
            for (size_t i = 0; i < 140; ++i) {
                chat_a_t2.push_back(static_cast<uint32_t>(5 + ((i + 3) % 9)));
            }
            // 240 tok with swa_keep=129 sets keep_from=111 > cached=99, forcing dspark_kv_min_pos > 0.
            CHECK(chat_a_t2.size() == 240);
            auto res_a2 = eng.generate(chat_a_t2, sp);
            CHECK(res_a2.token_ids.size() == 10);
            CHECK(res_a2.stats.cached_prompt_tokens >= chat_a_t1.size() + res_a1.token_ids.size() - 1);
            CHECK(res_a2.stats.drafted_tokens > 0);

            // Chat B (+ New Chat) shares only 80-token sys_prefix (< swa_keep 129, < dspark_kv_min_pos + 128)
            auto res_b = eng.generate(chat_b, sp);
            CHECK(res_b.stats.cached_prompt_tokens == 0);
            CHECK(res_b.token_ids == base_chat_b);
            CHECK(res_b.stats.drafted_tokens > 0);
        }

        // Instance 2a: restart against persisted Disk KV with short prompt (94 tok < 129)
        {
            phollama::EngineLoadOptions lo;
            lo.context_size = 512;
            lo.n_parallel = 1;
            lo.n_batch = 64;
            lo.n_gpu_layers = 0;
            lo.draft_gpu_layers = 0;
            lo.draft_model_path = df2_swa_dir;
            lo.spec_ngram = false;
            lo.spec_draft_max = 5;
            lo.enable_prefix_cache = true;
            lo.kv_cache_dir = kv_dir;
            phollama::LlamaEngine eng(tgt_dir, lo);

            phollama::SamplingParams sp;
            sp.max_tokens = 10;
            sp.temperature = 0.0f;
            sp.enable_speculative = true;

            // Short prompt (94 tok < 129): must skip short Disk KV so DFlash-2 stays active
            auto res_short = eng.generate(restart_short, sp);
            CHECK(!res_short.stats.disk_kv_cache_hit);
            CHECK(res_short.stats.cached_prompt_tokens == 0);
            CHECK(res_short.token_ids == base_short);
            CHECK(res_short.stats.drafted_tokens > 0);
        }

        // Instance 2b: fresh restart against persisted Disk KV with long prompt (220 tok >= 80 + 129)
        // Snapshot kv_dir so target-only baseline verifies exact parity at the same cached=80 (disk) cut.
        const std::string kv_dir_nodraft = tmp_dir + "/kv_dflash2_swa_sync_nodraft";
        std::filesystem::remove_all(kv_dir_nodraft);
        std::filesystem::copy(kv_dir, kv_dir_nodraft, std::filesystem::copy_options::recursive);
        std::vector<uint32_t> base_long_disk;
        {
            phollama::EngineLoadOptions lo2;
            lo2.context_size = 512;
            lo2.n_parallel = 1;
            lo2.n_batch = 64;
            lo2.n_gpu_layers = 0;
            lo2.spec_ngram = false;
            lo2.enable_mtp = false;
            lo2.enable_prefix_cache = true;
            lo2.kv_cache_dir = kv_dir_nodraft;
            phollama::LlamaEngine eng2(tgt_dir, lo2);
            phollama::SamplingParams sp2;
            sp2.max_tokens = 10;
            sp2.temperature = 0.0f;
            sp2.enable_speculative = false;
            auto res_nd = eng2.generate(restart_long, sp2);
            CHECK(res_nd.stats.disk_kv_cache_hit);
            CHECK(res_nd.stats.cached_prompt_tokens == 80);
            base_long_disk = res_nd.token_ids;
        }
        {
            phollama::EngineLoadOptions lo;
            lo.context_size = 512;
            lo.n_parallel = 1;
            lo.n_batch = 64;
            lo.n_gpu_layers = 0;
            lo.draft_gpu_layers = 0;
            lo.draft_model_path = df2_swa_dir;
            lo.spec_ngram = false;
            lo.spec_draft_max = 5;
            lo.enable_prefix_cache = true;
            lo.kv_cache_dir = kv_dir;
            phollama::LlamaEngine eng(tgt_dir, lo);

            phollama::SamplingParams sp;
            sp.max_tokens = 10;
            sp.temperature = 0.0f;
            sp.enable_speculative = true;

            // Long prompt (220 tok >= 80 + 129): must reuse 80-token Disk KV and keep DFlash-2 active
            auto res_long = eng.generate(restart_long, sp);
            CHECK(res_long.stats.disk_kv_cache_hit);
            CHECK(res_long.stats.cached_prompt_tokens == 80);
            CHECK(res_long.token_ids == base_long_disk);
            CHECK(res_long.stats.drafted_tokens > 0);
        }
    }
}

void test_uma_dense_gpu_budget_exact(const std::string& tmp_dir) {
    std::cout << "[45/45] Testing exact Apple Silicon UMA Dense GPU layer & KV/compute budgeting...\n";
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

    // 1. Model fits completely -> uncapped (gpu_layers == 999)
    {
        phollama::UmaDenseBudgetInput in;
        in.gpu_working_set_bytes = 25ULL * kGiB;
        in.input_layer_bytes = 2ULL * kGiB;       // dev_input stays on CPU
        in.output_layer_gpu_bytes = 2ULL * kGiB;  // dev_output on GPU
        in.layer_bytes.assign(20, 800ULL * kMiB); // 16.0 GiB blocks + 2.0 GiB output = 18.0 GiB GPU-offloadable
        in.kv_cache_bytes = 1ULL * kGiB;
        in.compute_buffer_bytes = 1ULL * kGiB;
        auto r = phollama::compute_uma_dense_gpu_layers(in);
        CHECK(!r.capped);
        CHECK(r.gpu_layers == 999);
        CHECK(r.gpu_block_count == 20);
        CHECK(r.total_text_weight_bytes == 2ULL * kGiB + 2ULL * kGiB + 20ULL * 800ULL * kMiB);
        CHECK(r.gpu_offloadable_bytes == 2ULL * kGiB + 20ULL * 800ULL * kMiB);
        CHECK(r.gpu_weight_bytes == r.gpu_offloadable_bytes);
        CHECK(r.gpu_budget_bytes == 23ULL * kGiB);
    }

    // 2. Non-uniform layer sizes exceeding budget -> exact reverse-order packing (last layers first + dev_output slot)
    {
        phollama::UmaDenseBudgetInput in;
        in.gpu_working_set_bytes = 10ULL * kGiB;
        in.input_layer_bytes = 2ULL * kGiB;
        in.output_layer_gpu_bytes = 1500ULL * kMiB; // dev_output
        // Layers 0..5 from first to last:
        // Last layers (5, 4, 3) = 2 GiB + 1 GiB + 2 GiB = 5 GiB; + output 1.5 GiB = 6.5 GiB <= 7.0 GiB budget
        // Adding layer 2 (1.0 GiB) would be 7.5 GiB > 7.0 GiB budget -> stops at 3 blocks + output = gpu_layers 4!
        in.layer_bytes = {
            500ULL * kMiB,  // blk.0
            500ULL * kMiB,  // blk.1
            1024ULL * kMiB, // blk.2 (would push used to 7644 MiB > 7168 MiB)
            2048ULL * kMiB, // blk.3
            1024ULL * kMiB, // blk.4
            2048ULL * kMiB, // blk.5
        };
        in.kv_cache_bytes = 1ULL * kGiB;
        in.compute_buffer_bytes = 2ULL * kGiB; // budget = 7.0 GiB = 7168 MiB
        auto r = phollama::compute_uma_dense_gpu_layers(in);
        CHECK(r.capped);
        CHECK(r.gpu_budget_bytes == 7ULL * kGiB);
        CHECK(r.gpu_block_count == 3);
        CHECK(r.gpu_layers == 4); // 3 blocks + 1 dev_output slot (llama.cpp i_gpu_start = 6 + 1 - 4 = 3)
        CHECK(r.gpu_weight_bytes == (1500ULL + 2048ULL + 1024ULL + 2048ULL) * kMiB);
        CHECK(r.gpu_weight_bytes <= r.gpu_budget_bytes);
    }

    // 3. Even output_layer_gpu_bytes alone exceeds budget -> 0 GPU layers
    {
        phollama::UmaDenseBudgetInput in;
        in.gpu_working_set_bytes = 4ULL * kGiB;
        in.output_layer_gpu_bytes = 3ULL * kGiB;
        in.layer_bytes = {1ULL * kGiB, 1ULL * kGiB};
        in.kv_cache_bytes = 1ULL * kGiB;
        in.compute_buffer_bytes = 1ULL * kGiB; // budget = 2 GiB < 3 GiB output
        auto r = phollama::compute_uma_dense_gpu_layers(in);
        CHECK(r.capped);
        CHECK(r.gpu_block_count == 0);
        CHECK(r.gpu_layers == 0);
        CHECK(r.gpu_weight_bytes == 0);
    }

    // 3b. Partial offload respects avail_ram_bytes + OS/CPU streaming headroom (prevents swap/residency livelock),
    //     while full-fit models remain completely uncapped even when avail_ram_bytes is tight.
    {
        phollama::UmaDenseBudgetInput partial_in;
        partial_in.gpu_working_set_bytes = 25ULL * kGiB;
        partial_in.avail_ram_bytes = 18ULL * kGiB;
        partial_in.output_layer_gpu_bytes = 2ULL * kGiB;
        partial_in.layer_bytes.assign(40, 1ULL * kGiB); // 42 GiB GPU-offloadable > 23 GiB Metal budget -> partial
        partial_in.kv_cache_bytes = 1ULL * kGiB;
        partial_in.compute_buffer_bytes = 1ULL * kGiB;
        // ram_gpu_cap = 18 - (1 + 1 + 3 OS + 3 CPU stream) = 10 GiB -> output (2) + 8 blocks = 10 GiB, gpu_layers = 9
        auto rp = phollama::compute_uma_dense_gpu_layers(partial_in);
        CHECK(rp.capped);
        CHECK(rp.gpu_budget_bytes == 10ULL * kGiB);
        CHECK(rp.gpu_block_count == 8);
        CHECK(rp.gpu_layers == 9);
        CHECK(rp.gpu_weight_bytes == 10ULL * kGiB);

        // Full-fit model (e.g. --fast q4_0 = 16 GiB <= 23 GiB Metal budget) stays uncapped (999)
        phollama::UmaDenseBudgetInput fit_in = partial_in;
        fit_in.layer_bytes.assign(14, 1ULL * kGiB); // 16 GiB GPU-offloadable <= 23 GiB Metal budget
        auto rf = phollama::compute_uma_dense_gpu_layers(fit_in);
        CHECK(!rf.capped);
        CHECK(rf.gpu_layers == 999);
    }

    // 4. KV cache sensitivity: ctx_size, KV dtype (F16 vs Q8_0 vs Q4_0), SWA vs full, and recurrent (n_head_kv=0)
    {
        phollama::UmaKvComputeReserveInput kv_f16_4k;
        kv_f16_4k.n_ctx_total = 4096;
        kv_f16_4k.n_batch = 512;
        kv_f16_4k.n_parallel = 1;
        kv_f16_4k.type_k = GGML_TYPE_F16;
        kv_f16_4k.type_v = GGML_TYPE_F16;
        kv_f16_4k.n_embd = 6656;
        kv_f16_4k.n_ff = 26624;
        kv_f16_4k.n_head = 32;
        kv_f16_4k.head_dim_k = 128;
        kv_f16_4k.vocab_size = 202048;
        // 39 SWA layers (window 2048) + 13 full attention layers (Muse-Glimmer-1.5-30B layout)
        for (int il = 0; il < 52; ++il) {
            phollama::UmaKvLayerSpec sp;
            sp.n_head_kv = 8;
            sp.head_dim_k = 128;
            sp.head_dim_v = 128;
            sp.swa_window = ((il + 1) % 4 == 0) ? 0u : 2048u;
            kv_f16_4k.layers.push_back(sp);
        }
        auto r_f16_4k = phollama::estimate_uma_kv_and_compute_bytes(kv_f16_4k);

        auto kv_q8_4k = kv_f16_4k;
        kv_q8_4k.type_k = GGML_TYPE_Q8_0;
        kv_q8_4k.type_v = GGML_TYPE_Q8_0;
        auto r_q8_4k = phollama::estimate_uma_kv_and_compute_bytes(kv_q8_4k);

        auto kv_q4_4k = kv_f16_4k;
        kv_q4_4k.type_k = GGML_TYPE_Q4_0;
        kv_q4_4k.type_v = GGML_TYPE_Q4_0;
        auto r_q4_4k = phollama::estimate_uma_kv_and_compute_bytes(kv_q4_4k);

        auto kv_f16_32k = kv_f16_4k;
        kv_f16_32k.n_ctx_total = 32768;
        auto r_f16_32k = phollama::estimate_uma_kv_and_compute_bytes(kv_f16_32k);

        CHECK(r_f16_4k.kv_cache_bytes > r_q8_4k.kv_cache_bytes);
        CHECK(r_q8_4k.kv_cache_bytes > r_q4_4k.kv_cache_bytes);
        CHECK(r_f16_32k.kv_cache_bytes > r_f16_4k.kv_cache_bytes * 2);
        // Verify exact F16 4k KV math: 13 full * 4096 * (1024*2*2) + 39 SWA * (2048+512) * (1024*2*2)
        const uint64_t expected_f16_4k =
            13ULL * 4096ULL * 4096ULL + 39ULL * 2560ULL * 4096ULL;
        CHECK(r_f16_4k.kv_cache_bytes == expected_f16_4k);
        CHECK(r_f16_4k.compute_buffer_bytes > 512ULL * kMiB);

        // Verify recurrent layers (n_head_kv == 0) contribute 0 KV bytes
        auto kv_rec = kv_f16_4k;
        for (auto& sp : kv_rec.layers) sp.n_head_kv = 0;
        CHECK(phollama::estimate_uma_kv_and_compute_bytes(kv_rec).kv_cache_bytes == 0);
    }

    // 5. Real GGUF header inspection (Dense fits, Dense capped, MoE strictly uncapped)
    {
        // Dense GGUF
        const std::string dense_gguf = tmp_dir + "/uma_budget_dense.gguf";
        {
            struct gguf_context* gctx = gguf_init_empty();
            CHECK(gctx != nullptr);
            gguf_set_val_str(gctx, "general.architecture", "llama");
            gguf_set_val_u32(gctx, "llama.block_count", 4);
            gguf_set_val_u32(gctx, "llama.context_length", 4096);
            gguf_set_val_u32(gctx, "llama.embedding_length", 256);
            gguf_set_val_u32(gctx, "llama.feed_forward_length", 512);
            gguf_set_val_u32(gctx, "llama.attention.head_count", 4);
            gguf_set_val_u32(gctx, "llama.attention.head_count_kv", 2);
            gguf_set_val_u32(gctx, "llama.vocab_size", 1024);

            struct ggml_init_params gp = { ggml_tensor_overhead() * 16, nullptr, true };
            struct ggml_context* mctx = ggml_init(gp);
            auto add_t = [&](const char* name, int64_t n0, int64_t n1) {
                ggml_tensor* t = ggml_new_tensor_2d(mctx, GGML_TYPE_F16, n0, n1);
                ggml_set_name(t, name);
                gguf_add_tensor(gctx, t);
            };
            add_t("token_embd.weight", 256, 1024);
            add_t("output.weight", 256, 1024); // 512 KiB
            for (int il = 0; il < 4; ++il) {
                std::string p = "blk." + std::to_string(il) + ".ffn_gate.weight";
                add_t(p.c_str(), 1024, 512); // 1 MiB per block
            }
            gguf_write_to_file(gctx, dense_gguf.c_str(), /*only_meta=*/true);
            ggml_free(mctx);
            gguf_free(gctx);
        }

        // Large working set -> fits completely, uncapped
        {
            phollama::UmaDenseBudgetRequest req;
            req.enabled = true;
            req.gpu_working_set_bytes = 8ULL * kGiB;
            req.context_size = 512;
            req.n_parallel = 1;
            req.n_batch = 64;
            req.type_k = GGML_TYPE_F16;
            req.type_v = GGML_TYPE_F16;
            auto r = phollama::compute_uma_dense_gpu_layers_for_gguf_file(dense_gguf, req);
            CHECK(!r.capped);
            CHECK(r.gpu_layers == 999);
            CHECK(r.total_block_count == 4);
        }

        // Tight working set -> exact cap (reserve ~512 MiB + KV + acts; allow output 512 KiB + 2 blocks 2 MiB)
        {
            phollama::UmaDenseBudgetRequest probe_req;
            probe_req.enabled = true;
            probe_req.gpu_working_set_bytes = 8ULL * kGiB;
            probe_req.context_size = 512;
            probe_req.n_parallel = 1;
            probe_req.n_batch = 64;
            probe_req.type_k = GGML_TYPE_F16;
            probe_req.type_v = GGML_TYPE_F16;
            auto r_probe = phollama::compute_uma_dense_gpu_layers_for_gguf_file(dense_gguf, probe_req);

            phollama::UmaDenseBudgetRequest tight_req = probe_req;
            tight_req.gpu_working_set_bytes =
                r_probe.kv_cache_bytes + r_probe.compute_buffer_bytes + 512ULL * 1024ULL + 2ULL * kMiB;
            auto r_tight = phollama::compute_uma_dense_gpu_layers_for_gguf_file(dense_gguf, tight_req);
            CHECK(r_tight.capped);
            CHECK(r_tight.gpu_block_count == 2);
            CHECK(r_tight.gpu_layers == 3); // 2 blocks + dev_output

            // external_reserve_bytes reduces gpu_budget_bytes by the exact draft reserve amount
            phollama::UmaDenseBudgetRequest ext_req = tight_req;
            ext_req.external_reserve_bytes = 1ULL * kMiB;
            auto r_ext = phollama::compute_uma_dense_gpu_layers_for_gguf_file(dense_gguf, ext_req);
            CHECK(r_ext.capped);
            CHECK(r_ext.gpu_budget_bytes + 1ULL * kMiB == r_tight.gpu_budget_bytes);
            CHECK(r_ext.gpu_block_count == 1);
            CHECK(r_ext.gpu_layers == 2);
        }

        // hyper_fast smart defaults + Muse-Glimmer-1.5-30B companion draft resolver (offline)
        {
            phollama::EngineLoadOptions hf_opts;
            hf_opts.hyper_fast = true;
            phollama::ExplicitEngineOptions hf_exp;
            hf_exp.hyper_fast = true;
            auto tuned = phollama::apply_smart_load_defaults(
                hf_opts, hf_exp, phollama::ModelFormat::SafeTensors, true, 16ULL * kGiB, 32ULL * kGiB, "muse-glimmer");
            CHECK(tuned.applied);
            CHECK(hf_opts.dense_quant == "q4_0");
            CHECK(hf_opts.cache_type_k == "q8_0");
            CHECK(hf_opts.cache_type_v == "q8_0");
            CHECK(hf_opts.n_parallel == 1);
            CHECK(hf_opts.context_size == 4096);

            // Explicit overrides are respected even under --hyper-fast
            phollama::EngineLoadOptions hf_ovr;
            hf_ovr.hyper_fast = true;
            hf_ovr.dense_quant = "q8_0";
            hf_ovr.cache_type_k = "f16";
            hf_ovr.cache_type_v = "f16";
            hf_ovr.n_parallel = 2;
            hf_ovr.context_size = 8192;
            phollama::ExplicitEngineOptions ovr_exp;
            ovr_exp.hyper_fast = true;
            ovr_exp.dense_quant = true;
            ovr_exp.cache_type_k = true;
            ovr_exp.cache_type_v = true;
            ovr_exp.n_parallel = true;
            ovr_exp.context_size = true;
            (void)phollama::apply_smart_load_defaults(
                hf_ovr, ovr_exp, phollama::ModelFormat::SafeTensors, true, 16ULL * kGiB, 32ULL * kGiB, "muse-glimmer");
            CHECK(hf_ovr.dense_quant == "q8_0");
            CHECK(hf_ovr.cache_type_k == "f16");
            CHECK(hf_ovr.cache_type_v == "f16");
            CHECK(hf_ovr.n_parallel == 2);
            CHECK(hf_ovr.context_size == 8192);

            const std::string fake_glimmer_gguf = tmp_dir + "/fake_glimmer_30b.gguf";
            {
                struct gguf_context* gctx = gguf_init_empty();
                CHECK(gctx != nullptr);
                gguf_set_val_str(gctx, "general.architecture", "muse-glimmer");
                gguf_set_val_u32(gctx, "muse-glimmer.block_count", 52);
                gguf_set_val_u32(gctx, "muse-glimmer.embedding_length", 6656);
                gguf_set_val_u32(gctx, "muse-glimmer.vocab_size", 202048);
                gguf_write_to_file(gctx, fake_glimmer_gguf.c_str(), /*only_meta=*/true);
                gguf_free(gctx);
            }
            CHECK(phollama::is_muse_glimmer_30b_target(fake_glimmer_gguf));

            const std::string draft_dir = tmp_dir + "/drafts_offline";
            std::filesystem::create_directories(draft_dir);
            const std::string fake_draft = draft_dir + "/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
            {
                std::ofstream ofs(fake_draft, std::ios::binary);
                ofs.write("GGUF", 4);
                std::vector<char> pad(8192, 0);
                ofs.write(pad.data(), static_cast<std::streamsize>(pad.size()));
            }
            const char* prev_dd = std::getenv("PHOLLAMA_DRAFT_DIR");
            std::string saved_dd = prev_dd ? prev_dd : "";
            bool had_dd = (prev_dd != nullptr);
            ::setenv("PHOLLAMA_DRAFT_DIR", draft_dir.c_str(), 1);
            const std::string resolved = phollama::resolve_hyper_fast_companion_draft(
                fake_glimmer_gguf, /*allow_pull=*/false, /*verbose=*/false);
            CHECK(resolved == fake_draft);

            // SafeTensors target should prefer Muse-Glimmer-1.5-30B-assistant when both exist,
            // and fall back to the GGUF drafter when only the GGUF drafter exists.
            const std::string st_parent = tmp_dir + "/st_glimmer_parent";
            const std::string fake_st_target = st_parent + "/Muse-Glimmer-1.5-30B";
            const std::string fake_assistant = st_parent + "/Muse-Glimmer-1.5-30B-assistant";
            std::filesystem::create_directories(fake_st_target);
            {
                std::ofstream ofs(fake_st_target + "/config.json");
                ofs << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","text_config":{"num_hidden_layers":52,"hidden_size":6656,"vocab_size":202048}})";
                std::ofstream sf(fake_st_target + "/model.safetensors", std::ios::binary);
                sf << "stub";
            }
            CHECK(phollama::is_muse_glimmer_30b_target(fake_st_target));

            const std::string resolved_st_fallback = phollama::resolve_hyper_fast_companion_draft(
                fake_st_target, /*allow_pull=*/false, /*verbose=*/false);
            CHECK(resolved_st_fallback == fake_draft);

            std::filesystem::create_directories(fake_assistant);
            {
                std::ofstream ofs(fake_assistant + "/config.json");
                ofs << R"({"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dflash_config":{"block_size":16,"target_layer_ids":[1,13,25,37,49]}})";
                std::ofstream sf(fake_assistant + "/model.safetensors", std::ios::binary);
                sf << "stub";
            }
            const std::string resolved_st_pref = phollama::resolve_hyper_fast_companion_draft(
                fake_st_target, /*allow_pull=*/false, /*verbose=*/false);
            CHECK(resolved_st_pref == fake_assistant);

            // Auxiliary companion drafts (SafeTensors DFlash2 and GGUF dflash) must probe as "dflash"
            // and be excluded from ModelRegistry::scan_directory and discover_local_models.
            const std::string scan_dir = tmp_dir + "/scan_filter_aux";
            const std::string scan_tgt = scan_dir + "/Muse-Glimmer-1.5-30B";
            const std::string scan_aux_st = scan_dir + "/Muse-Glimmer-1.5-30B-assistant";
            const std::string scan_aux_gguf = scan_dir + "/companion-dflash2.gguf";
            std::filesystem::create_directories(scan_tgt);
            std::filesystem::create_directories(scan_aux_st);
            {
                std::ofstream ofs(scan_tgt + "/config.json");
                ofs << R"({"architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer","text_config":{"num_hidden_layers":52,"hidden_size":6656,"vocab_size":202048}})";
                std::ofstream sf(scan_tgt + "/model.safetensors", std::ios::binary);
                sf << "stub";
            }
            {
                std::ofstream ofs(scan_aux_st + "/config.json");
                ofs << R"({"architectures":["DFlash2DraftModel"],"model_type":"qwen3","dflash_config":{"block_size":16,"target_layer_ids":[1,13,25,37,49]}})";
                std::ofstream sf(scan_aux_st + "/model.safetensors", std::ios::binary);
                sf << "stub";
            }
            {
                struct gguf_context* gctx = gguf_init_empty();
                CHECK(gctx != nullptr);
                gguf_set_val_str(gctx, "general.architecture", "dflash");
                gguf_set_val_u32(gctx, "dflash.block_count", 5);
                gguf_write_to_file(gctx, scan_aux_gguf.c_str(), /*only_meta=*/true);
                gguf_free(gctx);
            }
            CHECK(phollama::probe_model_metadata(scan_aux_st).architecture == "dflash");
            CHECK(phollama::probe_model_metadata(scan_aux_gguf).architecture == "dflash");

            phollama::ModelRegistry scan_reg(phollama::EngineLoadOptions{}, 1);
            CHECK(scan_reg.scan_directory(scan_dir, true) == 1);
            auto reg_list = scan_reg.list_models();
            CHECK(reg_list.size() == 1);
            CHECK(reg_list[0].id == "Muse-Glimmer-1.5-30B");

            auto disc_list = phollama::discover_local_models(scan_dir);
            CHECK(disc_list.size() == 1);
            CHECK(disc_list[0].name == "Muse-Glimmer-1.5-30B");

            if (had_dd) ::setenv("PHOLLAMA_DRAFT_DIR", saved_dd.c_str(), 1);
            else ::unsetenv("PHOLLAMA_DRAFT_DIR");
        }

        // MoE GGUF -> strictly uncapped even on tight working set
        const std::string moe_gguf = tmp_dir + "/uma_budget_moe.gguf";
        {
            struct gguf_context* gctx = gguf_init_empty();
            CHECK(gctx != nullptr);
            gguf_set_val_str(gctx, "general.architecture", "qwen3moe");
            gguf_set_val_u32(gctx, "qwen3moe.block_count", 4);
            gguf_set_val_u32(gctx, "qwen3moe.expert_count", 16);
            gguf_set_val_u32(gctx, "qwen3moe.context_length", 4096);
            gguf_set_val_u32(gctx, "qwen3moe.embedding_length", 256);
            gguf_set_val_u32(gctx, "qwen3moe.feed_forward_length", 512);
            gguf_set_val_u32(gctx, "qwen3moe.attention.head_count", 4);
            gguf_set_val_u32(gctx, "qwen3moe.attention.head_count_kv", 2);
            struct ggml_init_params gp = { ggml_tensor_overhead() * 8, nullptr, true };
            struct ggml_context* mctx = ggml_init(gp);
            ggml_tensor* t = ggml_new_tensor_2d(mctx, GGML_TYPE_F16, 1024, 512);
            ggml_set_name(t, "blk.0.ffn_gate_exps.weight");
            gguf_add_tensor(gctx, t);
            gguf_write_to_file(gctx, moe_gguf.c_str(), /*only_meta=*/true);
            ggml_free(mctx);
            gguf_free(gctx);
        }
        {
            phollama::UmaDenseBudgetRequest req;
            req.enabled = true;
            req.gpu_working_set_bytes = 600ULL * kMiB;
            req.context_size = 512;
            req.n_parallel = 1;
            req.n_batch = 64;
            req.type_k = GGML_TYPE_F16;
            req.type_v = GGML_TYPE_F16;
            auto r = phollama::compute_uma_dense_gpu_layers_for_gguf_file(moe_gguf, req);
            CHECK(!r.capped);
            CHECK(r.gpu_layers == 999);
        }
    }
}
#endif

#include "test_f2_f3_f8.inc"
#include "test_f4_f5_f6_f7_f9.inc"
#include "test_cuda_moe_and_flags.inc"
#include "test_kv_streaming_grow_hadamard.inc"
#include "test_nvme_vkv.inc"
#include "test_imatrix_mixed_quant.inc"
#include "test_vision_scheduler_safetensors.inc"
#include "test_desktop_storage_dist.inc"

} // namespace

void test_disk_cache_guard_and_alerts(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[DiskCacheGuard] Testing user-configurable safety floor, [y/N] alerts, no-silent-delete, and CLI...\n";
    namespace fs = std::filesystem;

    struct ScopedEnv {
        std::string key;
        bool had = false;
        std::string old_val;
        explicit ScopedEnv(std::string k) : key(std::move(k)) {
            if (const char* v = std::getenv(key.c_str())) {
                had = true;
                old_val = v;
            }
        }
        ~ScopedEnv() {
            if (had) ::setenv(key.c_str(), old_val.c_str(), 1);
            else ::unsetenv(key.c_str());
        }
    };

    ScopedEnv env_cfg("PHOLLAMA_CACHE_CONFIG");
    ScopedEnv env_xdg("XDG_CACHE_HOME");
    ScopedEnv env_res("PHOLLAMA_DISK_RESERVE_GIB");
    ScopedEnv env_max("PHOLLAMA_CACHE_MAX_GIB");
    ScopedEnv env_moe("PHOLLAMA_MOE_CACHE_MAX_GIB");
    ScopedEnv env_prm("PHOLLAMA_CACHE_PROMPT");

    struct GuardReset {
        ~GuardReset() {
            phollama::set_disk_cache_confirm_handler(nullptr);
            phollama::clear_runtime_disk_cache_policy();
            phollama::set_disk_cache_prompts_suspended(false);
        }
    } guard_reset;

    const fs::path base = fs::path(tmp_dir) / "disk_cache_guard_test";
    const fs::path cfg_path = base / "config" / "cache.json";
    const fs::path xdg_cache = base / "xdg_cache";
    const fs::path cache_root = xdg_cache / "phollama";
    fs::create_directories(cache_root / "moe");
    fs::create_directories(cache_root / "dense");
    fs::create_directories(cache_root / "kv");

    ::setenv("PHOLLAMA_CACHE_CONFIG", cfg_path.c_str(), 1);
    ::setenv("XDG_CACHE_HOME", xdg_cache.c_str(), 1);
    ::unsetenv("PHOLLAMA_DISK_RESERVE_GIB");
    ::unsetenv("PHOLLAMA_CACHE_MAX_GIB");
    ::unsetenv("PHOLLAMA_MOE_CACHE_MAX_GIB");
    ::unsetenv("PHOLLAMA_CACHE_PROMPT");

    // 1. Persistence & precedence: config file -> env -> CLI runtime override
    {
        phollama::DiskCachePolicy custom;
        custom.system_reserve_bytes = 25ULL << 30;
        custom.external_reserve_bytes = 10ULL << 30;
        custom.total_cache_max_bytes = 48ULL << 30;
        custom.moe_file_max_bytes = 16ULL << 30;
        custom.prompt_policy = phollama::CachePromptPolicy::Ask;
        std::string err;
        CHECK(phollama::save_persisted_disk_cache_policy(custom, &err));

        bool found = false;
        const auto loaded = phollama::load_persisted_disk_cache_policy(&found);
        CHECK(found);
        CHECK(loaded.system_reserve_bytes == (25ULL << 30));
        CHECK(loaded.total_cache_max_bytes == (48ULL << 30));
        CHECK(loaded.moe_file_max_bytes == (16ULL << 30));

        ::setenv("PHOLLAMA_DISK_RESERVE_GIB", "30", 1);
        const auto with_env = phollama::effective_disk_cache_policy();
        CHECK(with_env.system_reserve_bytes == (30ULL << 30));

        phollama::DiskCachePolicy rt;
        rt.system_reserve_bytes = 40ULL << 30;
        rt.has_system_reserve_override = true;
        phollama::set_runtime_disk_cache_policy(rt);
        const auto with_rt = phollama::effective_disk_cache_policy();
        CHECK(with_rt.system_reserve_bytes == (40ULL << 30));

        phollama::clear_runtime_disk_cache_policy();
        ::unsetenv("PHOLLAMA_DISK_RESERVE_GIB");
    }

    uint64_t vol_free = 0, vol_cap = 0;
    CHECK(phollama::query_volume_space(cache_root.string(), vol_free, vol_cap));
    CHECK(vol_free > (4ULL << 30));

    // 2. Safety floor violation asks [y/N] and respects decline vs approve
    {
        phollama::DiskCachePolicy pol;
        pol.system_reserve_bytes = vol_free - (1ULL << 30);
        pol.external_reserve_bytes = vol_free - (1ULL << 30);
        pol.hard_min_free_bytes = 1ULL << 30;
        pol.total_cache_max_bytes = 0;
        pol.prompt_policy = phollama::CachePromptPolicy::Ask;

        phollama::CacheWriteRequest req;
        req.cache_kind = "MoE expert disk cache (.phmc)";
        req.target_dir = (cache_root / "moe").string();
        req.target_filename = "moe-test-new.phmc";
        req.estimated_bytes = 1536ULL << 20; // 1.5 GiB -> leaves > 1 GiB (above hard floor) but below reserve

        std::string captured_prompt;
        int prompt_count = 0;
        phollama::set_disk_cache_confirm_handler([&](const std::string& p) {
            captured_prompt = p;
            ++prompt_count;
            return false; // User chooses 'n'
        });
        auto dec_no = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(dec_no.verdict == phollama::CacheWriteVerdict::Declined);
        CHECK(prompt_count == 1);
        CHECK(captured_prompt.find("Safety floor") != std::string::npos);
        CHECK(captured_prompt.find("[y/N]") != std::string::npos);

        phollama::set_disk_cache_confirm_handler([&](const std::string&) {
            ++prompt_count;
            return true; // User chooses 'y'
        });
        auto dec_yes = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(dec_yes.verdict == phollama::CacheWriteVerdict::Allow);
        CHECK(prompt_count == 2);
    }

    // 3. Hard OS crash floor cannot be overridden even when user answers 'y'
    {
        phollama::DiskCachePolicy pol;
        pol.hard_min_free_bytes = 2ULL << 30;
        pol.total_cache_max_bytes = 0;
        pol.prompt_policy = phollama::CachePromptPolicy::Yes;
        phollama::set_disk_cache_confirm_handler([](const std::string&) { return true; });

        phollama::CacheWriteRequest req;
        req.cache_kind = "SafeTensors mmap GGUF cache (.gguf)";
        req.target_dir = (cache_root / "gguf").string();
        req.target_filename = "huge.gguf";
        req.estimated_bytes = vol_free; // Would leave 0 B free < 2 GiB hard floor

        auto dec_blk = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(dec_blk.verdict == phollama::CacheWriteVerdict::HardBlocked);
    }

    // 4. Auto-tiering / fallback to system drive always alerts and asks [y/N]
    if (phollama::is_system_volume_path(cache_root.string())) {
        phollama::DiskCachePolicy pol;
        pol.system_reserve_bytes = 2ULL << 30;
        pol.total_cache_max_bytes = 0;
        pol.prompt_policy = phollama::CachePromptPolicy::Ask;

        phollama::CacheWriteRequest req;
        req.cache_kind = "MoE expert disk cache (.phmc)";
        req.target_dir = (cache_root / "moe").string();
        req.target_filename = "moe-autotier.phmc";
        req.estimated_bytes = 64ULL << 20;
        req.is_auto_tier_or_fallback = true;

        int calls = 0;
        phollama::set_disk_cache_confirm_handler([&](const std::string& p) {
            ++calls;
            CHECK(p.find("system (boot) drive") != std::string::npos);
            return false;
        });
        auto dec_no = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(calls == 1);
        CHECK(dec_no.verdict == phollama::CacheWriteVerdict::Declined);

        phollama::set_disk_cache_confirm_handler([&](const std::string&) {
            ++calls;
            return true;
        });
        auto dec_yes = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(calls == 2);
        CHECK(dec_yes.verdict == phollama::CacheWriteVerdict::Allow);
    }

    // 5. Total cache cap: NEVER silently deletes old cache files; only deletes when user approves [y/N]
    {
        const fs::path old_moe = cache_root / "moe" / "moe-old-0001.phmc";
        const fs::path old_freq = cache_root / "moe" / "moe-old-0001.phmc.freq";
        {
            std::ofstream ofs(old_moe, std::ios::binary);
            std::string blob(4ULL << 20, 'A'); // 4 MiB
            ofs.write(blob.data(), static_cast<std::streamsize>(blob.size()));
            std::ofstream fofs(old_freq, std::ios::binary);
            fofs << "freq";
        }
        CHECK(fs::exists(old_moe));
        CHECK(fs::exists(old_freq));

        phollama::DiskCachePolicy pol;
        pol.system_reserve_bytes = 2ULL << 30;
        pol.external_reserve_bytes = 2ULL << 30;
        pol.total_cache_max_bytes = 5ULL << 20; // 5 MiB total cap (4 MiB existing + 3 MiB new > 5 MiB)
        pol.prompt_policy = phollama::CachePromptPolicy::Ask;

        phollama::CacheWriteRequest req;
        req.cache_kind = "Dense quantized weight cache (.phdc)";
        req.target_dir = (cache_root / "dense").string();
        req.target_filename = "dense-new.phdc";
        req.estimated_bytes = 3ULL << 20;

        // First: user says 'n' to both prune and cap-override -> old file MUST remain untouched!
        int deny_calls = 0;
        phollama::set_disk_cache_confirm_handler([&](const std::string&) {
            ++deny_calls;
            return false;
        });
        auto dec_deny = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(dec_deny.verdict == phollama::CacheWriteVerdict::Declined);
        CHECK(deny_calls >= 1);
        CHECK(fs::exists(old_moe));
        CHECK(fs::exists(old_freq));

        // Second: user says 'y' to deleting old cache -> old file & .freq sidecar are deleted and write allowed!
        int allow_calls = 0;
        phollama::set_disk_cache_confirm_handler([&](const std::string& p) {
            ++allow_calls;
            CHECK(p.find("moe-old-0001.phmc") != std::string::npos);
            return true;
        });
        auto dec_allow = phollama::evaluate_disk_cache_write(req, &pol);
        CHECK(dec_allow.verdict == phollama::CacheWriteVerdict::Allow);
        CHECK(dec_allow.deleted_old_caches);
        CHECK(dec_allow.reclaimed_bytes >= (4ULL << 20));
        CHECK(!fs::exists(old_moe));
        CHECK(!fs::exists(old_freq));
        CHECK(allow_calls == 1);
    }

    // 6. Runtime floor check blocks KvDiskCache writes when disk free space is below reserve floor
    {
        phollama::DiskCachePolicy rt;
        rt.system_reserve_bytes = vol_free + (10ULL << 30);
        rt.external_reserve_bytes = vol_free + (10ULL << 30);
        rt.has_system_reserve_override = true;
        rt.has_external_reserve_override = true;
        phollama::set_runtime_disk_cache_policy(rt);

        CHECK(!phollama::check_runtime_disk_floor((cache_root / "kv").string(), 4096));

        phollama::KvDiskCache kvc((cache_root / "kv").string(), 0x12345678ULL, 16ULL << 20);
        std::vector<uint32_t> toks = {1, 2, 3, 4};
        std::vector<uint8_t> payload(1024, 0x42);
        CHECK(!kvc.save_entry(toks, payload, false));
        CHECK(kvc.entry_count() == 0);

        phollama::clear_runtime_disk_cache_policy();
    }

    // 7. CLI `Phollama cache config` and `Phollama cache status` subprocess E2E
    if (!bin_path.empty()) {
        const fs::path out_file = base / "cache_cli_out.txt";
        std::string cmd = "PHOLLAMA_CACHE_CONFIG=\"" + cfg_path.string() + "\" XDG_CACHE_HOME=\"" +
                          xdg_cache.string() + "\" \"" + bin_path +
                          "\" cache config --disk-reserve-gib 28 --cache-max-gib 50 --moe-disk-cache-max-gib 20 > \"" +
                          out_file.string() + "\" 2>&1";
        CHECK(std::system(cmd.c_str()) == 0);

        std::string cmd_st = "PHOLLAMA_CACHE_CONFIG=\"" + cfg_path.string() + "\" XDG_CACHE_HOME=\"" +
                             xdg_cache.string() + "\" \"" + bin_path +
                             "\" cache status >> \"" + out_file.string() + "\" 2>&1";
        CHECK(std::system(cmd_st.c_str()) == 0);

        std::ifstream ifs(out_file);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string out = ss.str();
        CHECK(out.find("28.00 GiB") != std::string::npos);
        CHECK(out.find("50.00 GiB") != std::string::npos);
        CHECK(out.find("20.00 GiB") != std::string::npos);
        CHECK(out.find("Phollama Disk Cache Status") != std::string::npos);
    }
}

void test_decode_tps_excludes_prefill_first_token(const std::string& tmp_dir) {
    std::cout << "[DecodeTPS] Testing decode tok/s excludes prefill-sampled first token...\n";

    // 1. Telemetry JSON round-trip for decoded_tokens / decode_tokens
    {
        phollama::ServerTelemetrySnapshot snap;
        phollama::SlotTelemetry st;
        st.seq_id = 0;
        st.phase = phollama::SlotPhase::Decode;
        st.generated_tokens = 16;
        st.decoded_tokens = 15;
        st.decode_ms = 1000.0;
        st.current_tok_per_sec = 15.0;
        snap.engine.slots.push_back(st);

        phollama::RequestLogEntry req;
        req.id = 1;
        req.completion_tokens = 16;
        req.decode_tokens = 15;
        req.decode_ms = 1000.0;
        req.decode_tok_per_sec = 15.0;
        snap.recent_requests.push_back(req);

        auto roundtrip = phollama::telemetry_from_json(phollama::telemetry_to_json(snap));
        CHECK(roundtrip.engine.slots.size() == 1);
        CHECK(roundtrip.engine.slots[0].generated_tokens == 16);
        CHECK(roundtrip.engine.slots[0].decoded_tokens == 15);
        CHECK(roundtrip.recent_requests.size() == 1);
        CHECK(roundtrip.recent_requests[0].completion_tokens == 16);
        CHECK(roundtrip.recent_requests[0].decode_tokens == 15);
    }

    // 2. GenerationStats fallback compatibility vs explicit decode_tokens
    {
        phollama::GenerationStats s_legacy;
        s_legacy.completion_tokens = 10;
        s_legacy.decode_ms = 500.0;
        CHECK(s_legacy.effective_decode_tokens() == 10);
        CHECK(std::abs(s_legacy.tokens_per_sec() - 20.0) < 1e-6);

        phollama::GenerationStats s_zero;
        s_zero.completion_tokens = 1;
        s_zero.decode_tokens = 0;
        s_zero.has_decode_tokens = true;
        s_zero.decode_ms = 0.0;
        CHECK(s_zero.effective_decode_tokens() == 0);
        CHECK(s_zero.tokens_per_sec() == 0.0);

        phollama::GenerationStats s_expl;
        s_expl.completion_tokens = 16;
        s_expl.decode_tokens = 15;
        s_expl.has_decode_tokens = true;
        s_expl.decode_ms = 1000.0;
        CHECK(s_expl.effective_decode_tokens() == 15);
        CHECK(std::abs(s_expl.tokens_per_sec() - 15.0) < 1e-6);
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    std::string gguf_path = tmp_dir + "/toy-decode-tps.gguf";
    create_toy_gguf_llama_model(gguf_path, 4242);

    if (const char* dump_path = std::getenv("PHOLLAMA_WRITE_TEST_GGUF")) {
        if (*dump_path != '\0') {
            std::ifstream src(gguf_path, std::ios::binary);
            std::ofstream dst(dump_path, std::ios::binary | std::ios::trunc);
            CHECK(src.good() && dst.good());
            dst << src.rdbuf();
        }
    }

    // 3. LlamaEngine length-capped, EOG, stop-sequence, and speculative cases
    for (bool use_ngram : {false, true}) {
        phollama::EngineLoadOptions opts;
        opts.context_size = 256;
        opts.enable_prefix_cache = false;
        opts.spec_ngram = use_ngram;
        opts.spec_draft_max = use_ngram ? 3u : 0u;
        auto eng = phollama::load_engine(gguf_path, opts);
        auto prompt = eng->tokenize("Hello decode timing verification", true);

        if (!use_ngram) {
            // max_tokens = 1 -> 0 decode steps
            phollama::SamplingParams sp1;
            sp1.temperature = 0.0f;
            sp1.max_tokens = 1;
            auto r1 = eng->generate(prompt, sp1);
            CHECK(r1.finish_reason == "length");
            CHECK(r1.token_ids.size() == 1);
            CHECK(r1.stats.completion_tokens == 1);
            CHECK(r1.stats.has_decode_tokens);
            CHECK(r1.stats.decode_tokens == 0);
            CHECK(r1.stats.decode_ms == 0.0);
            CHECK(r1.stats.tokens_per_sec() == 0.0);
            CHECK(eng->telemetry_snapshot().last_decode_tps == 0.0);

            // max_tokens = 2 -> 1 decode step
            phollama::SamplingParams sp2;
            sp2.temperature = 0.0f;
            sp2.max_tokens = 2;
            auto r2 = eng->generate(prompt, sp2);
            CHECK(r2.finish_reason == "length");
            CHECK(r2.stats.completion_tokens == 2);
            CHECK(r2.stats.has_decode_tokens);
            CHECK(r2.stats.decode_tokens == 1);
            CHECK(r2.stats.decode_ms > 0.0);
            CHECK(std::abs(r2.stats.tokens_per_sec() - (1000.0 / r2.stats.decode_ms)) < 1e-5);
        }

        // max_tokens = 16 -> 15 decode steps (both non-spec and n-gram spec)
        phollama::SamplingParams sp16;
        sp16.temperature = 0.0f;
        sp16.max_tokens = 16;
        sp16.enable_speculative = use_ngram;
        auto r16 = eng->generate(prompt, sp16);
        CHECK(r16.finish_reason == "length");
        CHECK(r16.stats.completion_tokens == 16);
        CHECK(r16.stats.has_decode_tokens);
        CHECK(r16.stats.decode_tokens == 15);
        CHECK(r16.stats.decode_ms > 0.0);
        CHECK(std::abs(r16.stats.tokens_per_sec() - (15000.0 / r16.stats.decode_ms)) < 1e-5);

        if (!use_ngram) {
            // Immediate EOG on prefill token
            phollama::SamplingParams sp_eog0;
            sp_eog0.temperature = 0.0f;
            sp_eog0.max_tokens = 8;
            sp_eog0.grammar = "root ::= \"\"";
            auto re0 = eng->generate(prompt, sp_eog0);
            CHECK(re0.finish_reason == "stop");
            CHECK(re0.stats.completion_tokens == 0);
            CHECK(re0.stats.has_decode_tokens);
            CHECK(re0.stats.decode_tokens == 0);
            CHECK(re0.stats.decode_ms == 0.0);
            CHECK(re0.stats.tokens_per_sec() == 0.0);

            // "A" from prefill, EOG on decode step 1
            phollama::SamplingParams sp_eog1;
            sp_eog1.temperature = 0.0f;
            sp_eog1.max_tokens = 8;
            sp_eog1.grammar = "root ::= \"A\"";
            auto re1 = eng->generate(prompt, sp_eog1);
            CHECK(re1.finish_reason == "stop");
            CHECK(re1.stats.completion_tokens == 1);
            CHECK(re1.stats.has_decode_tokens);
            CHECK(re1.stats.decode_tokens == 1);
            CHECK(re1.stats.decode_ms > 0.0);
            CHECK(std::abs(re1.stats.tokens_per_sec() - (1000.0 / re1.stats.decode_ms)) < 1e-5);

            // "AB" stopped via EOG on decode step 2 vs length cap on decode step 1
            phollama::SamplingParams sp_ab_eog;
            sp_ab_eog.temperature = 0.0f;
            sp_ab_eog.max_tokens = 8;
            sp_ab_eog.grammar = "root ::= \"AB\"";
            auto rab_eog = eng->generate(prompt, sp_ab_eog);
            CHECK(rab_eog.finish_reason == "stop");
            CHECK(rab_eog.stats.completion_tokens == 2);
            CHECK(rab_eog.stats.decode_tokens == 2);
            CHECK(rab_eog.stats.decode_ms > 0.0);
            CHECK(std::abs(rab_eog.stats.tokens_per_sec() - (2000.0 / rab_eog.stats.decode_ms)) < 1e-5);

            phollama::SamplingParams sp_ab_len = sp_ab_eog;
            sp_ab_len.max_tokens = 2;
            auto rab_len = eng->generate(prompt, sp_ab_len);
            CHECK(rab_len.finish_reason == "length");
            CHECK(rab_len.stats.completion_tokens == 2);
            CHECK(rab_len.stats.decode_tokens == 1);
            CHECK(rab_len.stats.decode_ms > 0.0);
            CHECK(std::abs(rab_len.stats.tokens_per_sec() - (1000.0 / rab_len.stats.decode_ms)) < 1e-5);

            // Stop sequence matched on 1st prefill token
            phollama::SamplingParams sp_stop0;
            sp_stop0.temperature = 0.0f;
            sp_stop0.max_tokens = 8;
            sp_stop0.grammar = "root ::= \"AB\"";
            sp_stop0.stop_sequences = {"A"};
            auto rs0 = eng->generate(prompt, sp_stop0);
            CHECK(rs0.finish_reason == "stop");
            CHECK(rs0.stats.has_decode_tokens);
            CHECK(rs0.stats.decode_tokens == 0);
            CHECK(rs0.stats.decode_ms == 0.0);
            CHECK(rs0.stats.tokens_per_sec() == 0.0);

            // Stop sequence matched on 2nd token (decode step 1)
            phollama::SamplingParams sp_stop1;
            sp_stop1.temperature = 0.0f;
            sp_stop1.max_tokens = 8;
            sp_stop1.grammar = "root ::= \"ABC\"";
            sp_stop1.stop_sequences = {"B"};
            auto rs1 = eng->generate(prompt, sp_stop1);
            CHECK(rs1.finish_reason == "stop");
            CHECK(rs1.stats.has_decode_tokens);
            CHECK(rs1.stats.decode_tokens == 1);
            CHECK(rs1.stats.decode_ms > 0.0);
            CHECK(std::abs(rs1.stats.tokens_per_sec() - (1000.0 / rs1.stats.decode_ms)) < 1e-5);
        }
    }

    // 4. LogitFusionEngine excludes prefill step 0 token from decode_tokens
    {
        class MockFusionSeqEngine final : public phollama::InferenceEngine {
        public:
            phollama::ModelMetadata meta_;
            MockFusionSeqEngine() {
                meta_.model_name = "mock-fusion-tps";
                meta_.architecture = "llama";
                meta_.format = "gguf";
                meta_.is_photon = false;
                meta_.vocab_size = 8;
                meta_.max_context_tokens = 128;
            }
            const phollama::ModelMetadata& metadata() const override { return meta_; }
            std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {0u}; }
            std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                return std::string(ids.size(), 'x');
            }
            std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                return "p";
            }
            phollama::ParsedAssistantReply parse_assistant_output(std::string_view t) const override {
                phollama::ParsedAssistantReply r;
                r.content = std::string(t);
                return r;
            }
            std::vector<std::string> default_stop_sequences() const override { return {}; }
            bool is_eog_token(uint32_t) const override { return false; }
            bool eval_next_logits(const std::vector<uint32_t>&,
                                  std::vector<float>& out_logits,
                                  double*, size_t* cached_tokens,
                                  const std::atomic<bool>*) const override {
                if (cached_tokens) *cached_tokens = 0;
                out_logits.assign(8, -10.0f);
                out_logits[1] = 10.0f;
                return true;
            }
            phollama::GenerationResult generate(
                const std::vector<uint32_t>&,
                const phollama::SamplingParams&,
                const std::function<bool(uint32_t, std::string_view)>&) const override {
                return {};
            }
            std::string inspect_report() const override { return "mock"; }
            phollama::EngineTelemetry telemetry_snapshot() const override {
                phollama::EngineTelemetry t;
                t.model_name = meta_.model_name;
                t.n_slots = 1;
                t.n_ctx_per_slot = 128;
                return t;
            }
        };
        auto m1 = std::make_shared<MockFusionSeqEngine>();
        auto m2 = std::make_shared<MockFusionSeqEngine>();
        phollama::FusionConfig fcfg;
        fcfg.mode = phollama::FusionMode::LogitEnsemble;
        fcfg.models = {"m1", "m2"};
        fcfg.weights = {0.5f, 0.5f};
        phollama::LogitFusionEngine fe(fcfg, {m1, m2});

        phollama::SamplingParams sp1;
        sp1.temperature = 0.0f;
        sp1.max_tokens = 1;
        auto f1 = fe.generate({0u}, sp1);
        CHECK(f1.stats.completion_tokens == 1);
        CHECK(f1.stats.has_decode_tokens);
        CHECK(f1.stats.decode_tokens == 0);
        CHECK(f1.stats.decode_ms == 0.0);
        CHECK(f1.stats.tokens_per_sec() == 0.0);

        phollama::SamplingParams sp6;
        sp6.temperature = 0.0f;
        sp6.max_tokens = 6;
        auto f6 = fe.generate({0u}, sp6);
        CHECK(f6.stats.completion_tokens == 6);
        CHECK(f6.stats.has_decode_tokens);
        CHECK(f6.stats.decode_tokens == 5);
        CHECK(f6.stats.decode_ms > 0.0);
        CHECK(std::abs(f6.stats.tokens_per_sec() - (5000.0 / f6.stats.decode_ms)) < 1e-5);
    }

    // 5. HttpServer + RemoteChatBackend streaming SSE (with x_phollama_metrics)
    if (can_loopback_tcp()) {
        phollama::EngineLoadOptions lopts;
        lopts.context_size = 256;
        lopts.enable_prefix_cache = false;
        auto reg = std::make_shared<phollama::ModelRegistry>(lopts, 1);
        reg->register_model(gguf_path, "decode-tps-gguf", true);

        phollama::ServerConfig cfg;
        cfg.host = "127.0.0.1";
        cfg.port = 0;
        cfg.sessions_dir = tmp_dir + "/decode_tps_sessions";
        phollama::HttpServer srv(*reg, cfg);
        srv.bind_listener();
        uint16_t port = srv.bound_port();
        CHECK(port > 0);
        std::thread srv_thread([&]() { srv.run(); });

        try {
            phollama::RemoteChatConfig rcfg;
            rcfg.host = "127.0.0.1";
            rcfg.port = port;
            rcfg.model = "decode-tps-gguf";
            auto backend = phollama::make_remote_chat_backend(rcfg);

            std::vector<phollama::ChatMessage> hist = {{"user", "Hello", "", {}}};
            phollama::SamplingParams sp1;
            sp1.temperature = 0.0f;
            sp1.max_tokens = 1;
            auto turn1 = backend->generate_turn(hist, sp1, {}, nullptr);
            CHECK(turn1.error.empty());
            CHECK(turn1.stats.completion_tokens == 1);
            CHECK(turn1.stats.decode_ms == 0.0);
            CHECK(turn1.stats.tokens_per_sec == 0.0);
            auto snap1 = srv.telemetry_snapshot();
            CHECK(!snap1.recent_requests.empty());
            CHECK(snap1.recent_requests.front().decode_tokens == 0);
            CHECK(snap1.engine.last_decode_tps == 0.0);

            phollama::SamplingParams sp8;
            sp8.temperature = 0.0f;
            sp8.max_tokens = 8;
            auto turn8 = backend->generate_turn(hist, sp8, {}, nullptr);
            CHECK(turn8.error.empty());
            CHECK(turn8.stats.completion_tokens == 8);
            CHECK(turn8.stats.decode_ms > 0.0);
            CHECK(std::abs(turn8.stats.tokens_per_sec - (7000.0 / turn8.stats.decode_ms)) < 1e-3);
            auto snap8 = srv.telemetry_snapshot();
            CHECK(!snap8.recent_requests.empty());
            CHECK(snap8.recent_requests.front().decode_tokens == 7);
        } catch (...) {
            srv.stop();
            srv_thread.join();
            throw;
        }
        srv.stop();
        srv_thread.join();
    }

    // 6. RemoteChatBackend fallback against external OpenAI SSE server WITHOUT x_phollama_metrics
    if (can_loopback_tcp()) {
        auto run_raw_sse_case = [](size_t n_toks) -> phollama::ChatTurnResult {
            int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(lfd >= 0);
            int opt = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = 0;
            CHECK(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            CHECK(::listen(lfd, 1) == 0);
            socklen_t alen = sizeof(addr);
            CHECK(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
            uint16_t port = ntohs(addr.sin_port);

            std::thread server_thr([lfd, n_toks]() {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd >= 0) {
                    char reqbuf[4096];
                    (void)::recv(cfd, reqbuf, sizeof(reqbuf), 0);
                    const std::string hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Connection: close\r\n\r\n";
                    (void)::send(cfd, hdr.data(), hdr.size(), 0);
                    for (size_t i = 0; i < n_toks; ++i) {
                        if (i > 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        const std::string ev =
                            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";
                        (void)::send(cfd, ev.data(), ev.size(), 0);
                    }
                    const std::string final_ev =
                        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}],"
                        "\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":" +
                        std::to_string(n_toks) + "}}\n\n"
                        "data: [DONE]\n\n";
                    (void)::send(cfd, final_ev.data(), final_ev.size(), 0);
                    ::close(cfd);
                }
                ::close(lfd);
            });

            phollama::RemoteChatConfig rcfg;
            rcfg.host = "127.0.0.1";
            rcfg.port = port;
            rcfg.model = "external-mock";
            rcfg.prefer_detached_runs = false;
            auto backend = phollama::make_remote_chat_backend(rcfg);
            std::vector<phollama::ChatMessage> hist = {{"user", "Hello", "", {}}};
            phollama::SamplingParams sp;
            sp.max_tokens = static_cast<uint32_t>(n_toks);
            auto res = backend->generate_turn(hist, sp, {}, nullptr);
            server_thr.join();
            return res;
        };

        auto ext1 = run_raw_sse_case(1);
        CHECK(ext1.error.empty());
        CHECK(ext1.stats.completion_tokens == 1);
        CHECK(ext1.stats.decode_ms == 0.0);
        CHECK(ext1.stats.tokens_per_sec == 0.0);

        auto ext5 = run_raw_sse_case(5);
        CHECK(ext5.error.empty());
        CHECK(ext5.stats.completion_tokens == 5);
        CHECK(ext5.stats.decode_ms > 0.0);
        CHECK(std::abs(ext5.stats.tokens_per_sec - (4000.0 / ext5.stats.decode_ms)) < 1e-4);
    }
#else
    (void)tmp_dir;
#endif
    std::cout << "  [DecodeTPS] PASS\n";
}

int main(int argc, char** argv) {
    const std::string real_user_home = std::getenv("HOME") ? std::getenv("HOME") : "";
    char tmpl[] = "/tmp/phollama_test_XXXXXX";
    char* dir_ptr = ::mkdtemp(tmpl);
    CHECK(dir_ptr != nullptr);
    std::string tmp_dir(dir_ptr);
    const std::string test_home = tmp_dir + "/home";
    std::filesystem::create_directories(test_home);
    ::setenv("HOME", test_home.c_str(), 1);
    ::setenv("XDG_CONFIG_HOME", (tmp_dir + "/xdg_config").c_str(), 1);
    ::setenv("XDG_CACHE_HOME", (tmp_dir + "/xdg_cache").c_str(), 1);
    CHECK(phollama::default_sessions_dir() == test_home + "/.phollama/sessions");

    test_json();
    test_tensor_and_quantization();
    if (const char* f238 = std::getenv("PHOLLAMA_TEST_F238_ONLY"); f238 && f238[0] == '1') {
        test_f2_suffix_automaton_entity_grounding(tmp_dir);
        test_f3_speculative_tools_and_kv_preprefill(tmp_dir);
        test_f8_cacheblend_modular_kv_composition(tmp_dir);
        std::filesystem::remove_all(tmp_dir);
        std::cout << "\nF2/F3/F8 FAST SUITE PASSED!\n";
        return 0;
    }

    const char* q4_only_env = std::getenv("PHOLLAMA_TEST_QWEN4_ONLY");
    const bool qwen4_only = (q4_only_env && q4_only_env[0] == '1');
    if (!qwen4_only) {
    test_tokenizer();
    test_safetensors_converter(tmp_dir);
    test_theorem_a6_and_arbitrary_prompt_lengths(tmp_dir);
    test_http_server(tmp_dir);

    if (argc >= 2) {
        test_cli_binary_subprocess_e2e(argv[1], tmp_dir);
    }
    test_long_context_tail_and_needle_sensitivity(tmp_dir);

#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_gguf_llama_engine_and_prefix_cache(tmp_dir);
    test_hybrid_registry_and_http_server(tmp_dir);
    if (argc >= 2) {
        test_gguf_cli_subprocess_e2e(argv[1], tmp_dir);
    }
    test_gbnf_grammar_and_tool_enforcement(tmp_dir);
#else
    std::cout << "[9-12/20] Skipping GGUF llama.cpp tests (PHOLLAMA_HAS_LLAMACPP not enabled).\n";
#endif

    test_reasoning_content_separation();

#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_continuous_batching_multislot(tmp_dir);
#else
    std::cout << "[14/20] Skipping Continuous Batching test (PHOLLAMA_HAS_LLAMACPP not enabled).\n";
#endif

    test_native_pull_and_live_registration(argc >= 2 ? argv[1] : "", tmp_dir);

#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_cross_slot_radix_kv_and_quantized_kv(tmp_dir);
    test_speculative_decoding_ngram_and_draft_model(tmp_dir);
    test_strata_moe_gguf_offloading(tmp_dir);
#else
    std::cout << "[16-18/20] Skipping GGUF Radix/Speculative/MoE tests (PHOLLAMA_HAS_LLAMACPP not enabled).\n";
#endif

    test_thinking_budget_and_answer_room_enforcement(tmp_dir);
    test_anthropic_messages_and_openai_responses_apis(tmp_dir);
    test_safetensors_quant_repack_math();
#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_hf_safetensors_and_ollama_manifest_loading(tmp_dir);
    test_ggml_mlx_native_ops();
#else
    std::cout << "[22-23/23] Skipping HF SafeTensors & native MLX ggml tests (PHOLLAMA_HAS_LLAMACPP not enabled).\n";
#endif
    test_graceful_server_shutdown(tmp_dir);
#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_kv_disk_cache_persistence(tmp_dir);
    test_layer_major_prefill_equivalence(tmp_dir);
    test_mtp_helpers_and_engine_flag(tmp_dir);
#endif
    test_version_telemetry_and_tui(argc >= 2 ? argv[1] : "", tmp_dir);
    test_self_updater(tmp_dir);
    test_interactive_chat_repl(argc >= 2 ? argv[1] : "", tmp_dir);
    test_moe_quant_streaming(tmp_dir);
    test_smart_load_defaults();
    test_universal_10x_kernels_and_speculative(tmp_dir);
    test_strata_surpass_features(tmp_dir);
    test_deepseek_v41_math_and_formats(tmp_dir);
#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_deepseek_v41_e2e_safetensors(tmp_dir);
    test_dspark_v41_e2e_safetensors(tmp_dir);
#endif
    test_sampling_defaults_and_chatml_think(tmp_dir);
    test_qwen_xml_tools_and_disconnect_fixes(tmp_dir);
    test_deepseek_dsml_tools(tmp_dir);
    test_webui_tools_and_mcp(argc >= 2 ? argv[1] : "", tmp_dir);
    test_f2_suffix_automaton_entity_grounding(tmp_dir);
    test_f3_speculative_tools_and_kv_preprefill(tmp_dir);
    test_f8_cacheblend_modular_kv_composition(tmp_dir);
    test_model_chat_profiles();
    test_model_convert_profiles();
#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_shared_runtime_cache_contracts(tmp_dir);
    test_dflash_and_dflash2_e2e_safetensors(tmp_dir);
    test_uma_dense_gpu_budget_exact(tmp_dir);
#endif
    test_disk_cache_guard_and_alerts(argc >= 2 ? argv[1] : "", tmp_dir);

    // Multi-Model Fusion Engine Suite (Weight Merge, Logit/Proxy Tuning, Think Relay, MoA)
    {
        std::cout << "[Fusion] Testing multi-model fusion (math kernels, weight merge, logit/proxy tuning, think relay, MoA, HTTP API, Web UI)...\n";

        // 1. Linear & SLERP math kernels
        {
            const std::vector<float> a = {1.0f, 0.0f, 0.0f, 0.0f};
            const std::vector<float> b = {0.0f, 1.0f, 0.0f, 0.0f};
            const std::vector<float> c = {-1.0f, 2.0f, 3.0f, 4.0f};
            std::vector<float> out(4, 0.0f);
            const float* srcs3[3] = {a.data(), b.data(), c.data()};
            const float w3[3] = {1.0f, 2.0f, -0.5f};
            phollama::linear_merge_rows_f32(srcs3, w3, 3, 4, out.data());
            CHECK(std::fabs(out[0] - 1.5f) < 1e-5f);
            CHECK(std::fabs(out[1] - 1.0f) < 1e-5f);
            CHECK(std::fabs(out[2] - (-1.5f)) < 1e-5f);
            CHECK(std::fabs(out[3] - (-2.0f)) < 1e-5f);

            // SLERP endpoints, orthogonal midpoint norm preservation, degenerate vectors
            phollama::slerp_rows_f32(a.data(), b.data(), 0.0f, 1, 4, out.data());
            CHECK(out == a);
            phollama::slerp_rows_f32(a.data(), b.data(), 1.0f, 1, 4, out.data());
            CHECK(out == b);
            phollama::slerp_rows_f32(a.data(), b.data(), 0.5f, 1, 4, out.data());
            const float mid_norm = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
            CHECK(std::fabs(mid_norm - 1.0f) < 1e-5f);
            CHECK(std::fabs(out[0] - std::sqrt(0.5f)) < 1e-5f);
            CHECK(std::fabs(out[1] - std::sqrt(0.5f)) < 1e-5f);

            const std::vector<float> zero(4, 0.0f);
            const std::vector<float> neg_a = {-1.0f, 0.0f, 0.0f, 0.0f};
            phollama::slerp_rows_f32(zero.data(), b.data(), 0.5f, 1, 4, out.data());
            for (float v : out) CHECK(std::isfinite(v));
            phollama::slerp_rows_f32(a.data(), neg_a.data(), 0.5f, 1, 4, out.data());
            for (float v : out) CHECK(std::isfinite(v));
        }

        // 2. Logit fusion / Proxy Tuning kernel invariants
        {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            const std::vector<float> base = {1.0f, nan, -inf, inf};
            const std::vector<float> expm = {2.0f, -inf, -inf, inf};
            const std::vector<float> anti = {0.5f, -inf, -inf, -inf};
            std::vector<float> fused;
            phollama::fuse_logits_step(
                {base.data(), expm.data(), anti.data()},
                {4, 4, 4},
                {1.0f, 1.5f, -1.5f},
                true, fused);
            for (float v : fused) CHECK(std::isfinite(v));

            // Additive shift invariance
            const std::vector<float> m0 = {2.0f, -1.0f, 0.5f, 3.5f};
            const std::vector<float> m1 = {-0.5f, 3.0f, 1.0f, -2.0f};
            const std::vector<float> m0s = {52.0f, 49.0f, 50.5f, 53.5f};
            std::vector<float> ref, shifted;
            phollama::fuse_logits_step({m0.data(), m1.data()}, {4, 4}, {0.6f, 0.4f}, true, ref);
            phollama::fuse_logits_step({m0s.data(), m1.data()}, {4, 4}, {0.6f, 0.4f}, true, shifted);
            for (size_t i = 0; i < 4; ++i) CHECK(std::fabs(ref[i] - shifted[i]) < 1e-4f);

            // Tail masking when vocab sizes differ
            const std::vector<float> v_big = {1.0f, 2.0f, 99.0f, 100.0f};
            const std::vector<float> v_sm = {0.5f, 1.5f};
            std::vector<float> masked;
            phollama::fuse_logits_step({v_big.data(), v_sm.data()}, {4, 2}, {0.5f, 0.5f}, true, masked);
            CHECK(masked.size() == 4);
            CHECK(masked[2] < -1e8f && masked[3] < -1e8f);
        }

        // 3. Cross-architecture OrchestratedFusionEngine (PHUF + GGUF, different tokenizers!)
        const std::string phuf_path = tmp_dir + "/fusion_toy.phuf";
        phollama::create_toy_phuf_model(phuf_path, phollama::DType::F32, 77);
        const std::string phuf_path2 = tmp_dir + "/fusion_toy2.phuf";
        phollama::create_toy_phuf_model(phuf_path2, phollama::DType::F32, 99);

        // LogitFusionEngine on two PHUF models (identical tokenizer)
        {
            auto p1 = std::shared_ptr<phollama::InferenceEngine>(phollama::load_engine(phuf_path).release());
            auto p2 = std::shared_ptr<phollama::InferenceEngine>(phollama::load_engine(phuf_path2).release());
            phollama::FusionConfig cfg;
            cfg.mode = phollama::FusionMode::LogitEnsemble;
            cfg.models = {"phuf1", "phuf2"};
            cfg.weights = {0.5f, 0.5f};
            cfg.normalize_logprobs = true;
            phollama::LogitFusionEngine lf(cfg, {p1, p2});
            phollama::SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = 6;
            auto ids = lf.tokenize("Hi", true);
            auto res = lf.generate(ids, sp);
            CHECK(res.stats.completion_tokens == 6);
            CHECK(res.stats.backend == "fusion:logit_ensemble");
        }

#if defined(PHOLLAMA_HAS_LLAMACPP)
        const std::string gguf_a = tmp_dir + "/fusion_a.gguf";
        const std::string gguf_b = tmp_dir + "/fusion_b.gguf";
        const std::string gguf_c = tmp_dir + "/fusion_c.gguf";
        create_toy_gguf_llama_model(gguf_a, 101);
        create_toy_gguf_llama_model(gguf_b, 202);
        create_toy_gguf_llama_model(gguf_c, 303);

        // 4. On-the-fly Weight Merge (GGUF + GGUF, Linear & SLERP)
        {
            phollama::EngineLoadOptions mopts;
            mopts.n_gpu_layers = 0;
            mopts.n_parallel = 1;
            mopts.persist_kv_cache = false;
            mopts.weight_merge_sources = {gguf_a, gguf_b};
            mopts.weight_merge_method = "linear";
            mopts.weight_merge_weights = {0.6f, 0.4f};
            auto eng_lin = phollama::load_engine(gguf_a, mopts);
            CHECK(eng_lin->metadata().format == "merged");
            phollama::SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = 5;
            auto r_lin = eng_lin->generate(eng_lin->tokenize("Hello", true), sp);
            CHECK(r_lin.stats.completion_tokens == 5);

            mopts.weight_merge_method = "slerp";
            mopts.weight_merge_slerp_t = 0.5f;
            mopts.weight_merge_slerp_t_explicit = true;
            mopts.weight_merge_weights.clear();
            auto eng_sl = phollama::load_engine(gguf_a, mopts);
            CHECK(eng_sl->metadata().format == "merged");
            auto r_sl = eng_sl->generate(eng_sl->tokenize("Hello", true), sp);
            CHECK(r_sl.stats.completion_tokens == 5);
        }

        // 5. On-the-fly Weight Merge (SafeTensors + SafeTensors, Linear & SLERP, AND cross-format SafeTensors + GGUF)
        {
            auto make_st_dir = [&](const std::string& dir, uint32_t seed) {
                ::mkdir(dir.c_str(), 0755);
                const uint32_t n_embd = 64, n_ff = 128, n_kv = 2, head_dim = 32, n_vocab = 261;
                phollama::JsonObject vocab_obj;
                vocab_obj["<unk>"] = 0;
                vocab_obj["<s>"] = 1;
                vocab_obj["</s>"] = 2;
                vocab_obj["<|im_end|>"] = 3;
                vocab_obj[" "] = 4;
                for (uint32_t b = 0; b < 256; ++b) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                    vocab_obj[std::string(buf)] = static_cast<int64_t>(5 + b);
                }
                phollama::JsonArray added_toks;
                {
                    phollama::JsonObject a;
                    a["id"] = 3;
                    a["content"] = "<|im_end|>";
                    a["special"] = true;
                    added_toks.emplace_back(std::move(a));
                }
                phollama::JsonArray merges_arr;
                merges_arr.emplace_back(phollama::JsonArray{"<0x48>", "<0x69>"});
                phollama::JsonObject mod_obj;
                mod_obj["type"] = "BPE";
                mod_obj["vocab"] = std::move(vocab_obj);
                mod_obj["merges"] = std::move(merges_arr);
                phollama::JsonObject tok_root;
                tok_root["version"] = "1.0";
                tok_root["model"] = std::move(mod_obj);
                tok_root["added_tokens"] = std::move(added_toks);
                std::ofstream(dir + "/tokenizer.json") << phollama::JsonValue(std::move(tok_root)).dump();
                std::ofstream(dir + "/config.json") << R"({
                    "architectures": ["LlamaForCausalLM"],
                    "model_type": "llama",
                    "vocab_size": 261,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "max_position_embeddings": 1024,
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 10000.0,
                    "bos_token_id": 1,
                    "eos_token_id": 2
                })";
                std::ofstream(dir + "/tokenizer_config.json") << R"({"bos_token":"<s>","eos_token":"</s>"})";
                std::mt19937 rng(seed);
                std::normal_distribution<float> dist(0.0f, 0.04f);
                auto make_f32 = [&](size_t n, bool ones) {
                    std::vector<uint8_t> b(n * 4);
                    std::vector<float> f(n, 1.0f);
                    if (!ones) for (float& v : f) v = dist(rng);
                    std::memcpy(b.data(), f.data(), b.size());
                    return b;
                };
                std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
                ts.emplace_back("model.embed_tokens.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32(n_vocab * n_embd, false));
                ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, true));
                ts.emplace_back("lm_head.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32(n_vocab * n_embd, false));
                const uint32_t kv_dim = n_kv * 16;
                for (int l = 0; l < 2; ++l) {
                    const std::string p = "model.layers." + std::to_string(l) + ".";
                    ts.emplace_back(p + "input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, true));
                    ts.emplace_back(p + "self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd}, make_f32(n_embd * n_embd, false));
                    ts.emplace_back(p + "self_attn.k_proj.weight", "F32", std::vector<int64_t>{kv_dim, n_embd}, make_f32(kv_dim * n_embd, false));
                    ts.emplace_back(p + "self_attn.v_proj.weight", "F32", std::vector<int64_t>{kv_dim, n_embd}, make_f32(kv_dim * n_embd, false));
                    ts.emplace_back(p + "self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_embd}, make_f32(n_embd * n_embd, false));
                    ts.emplace_back(p + "post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32(n_embd, true));
                    ts.emplace_back(p + "mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, false));
                    ts.emplace_back(p + "mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32(n_ff * n_embd, false));
                    ts.emplace_back(p + "mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32(n_embd * n_ff, false));
                }
                (void)head_dim;
                write_safetensors_single(dir + "/model.safetensors", "", ts);
            };
            const std::string st_a = tmp_dir + "/fusion_st_a";
            const std::string st_b = tmp_dir + "/fusion_st_b";
            make_st_dir(st_a, 11);
            make_st_dir(st_b, 22);

            phollama::EngineLoadOptions mopts;
            mopts.n_gpu_layers = 0;
            mopts.n_parallel = 1;
            mopts.persist_kv_cache = false;
            mopts.weight_merge_sources = {st_a, st_b};
            mopts.weight_merge_method = "slerp";
            auto eng_st = phollama::load_engine(st_a, mopts);
            CHECK(eng_st->metadata().format == "merged");

            // Cross-format merge: SafeTensors + GGUF
            mopts.weight_merge_sources = {st_a, gguf_a};
            mopts.weight_merge_method = "linear";
            mopts.weight_merge_weights = {0.5f, 0.5f};
            auto eng_xf = phollama::load_engine(st_a, mopts);
            CHECK(eng_xf->metadata().format == "merged");
            phollama::SamplingParams sp;
            sp.temperature = 0.0f;
            sp.max_tokens = 4;
            CHECK(eng_xf->generate(eng_xf->tokenize("Hi", true), sp).stats.completion_tokens == 4);

            // Negative rejection test: incompatible PHUF cannot be weight-merged
            bool threw = false;
            try {
                mopts.weight_merge_sources = {gguf_a, phuf_path};
                (void)phollama::load_engine(gguf_a, mopts);
            } catch (const std::exception&) {
                threw = true;
            }
            CHECK(threw);
        }

        // 6. LogitFusionEngine (Proxy Tuning zero-alpha identity) + HTTP Server + Web UI
        {
            phollama::EngineLoadOptions lopts;
            lopts.n_gpu_layers = 0;
            lopts.n_parallel = 1;
            lopts.persist_kv_cache = false;
            phollama::ModelRegistry reg(lopts, 4);
            reg.register_model(gguf_a, "ga", true);
            reg.register_model(gguf_b, "gb", true);
            reg.register_model(gguf_c, "gc", true);
            reg.register_model(phuf_path, "ph1", true);

            // Proxy tuning alpha=0 matches base greedy output token-for-token
            {
                auto ea = reg.acquire("ga");
                auto eb = reg.acquire("gb");
                auto ec = reg.acquire("gc");
                phollama::FusionConfig pcfg;
                pcfg.mode = phollama::FusionMode::ProxyTuning;
                pcfg.models = {"ga", "gb", "gc"};
                pcfg.proxy_alpha = 0.0f;
                phollama::LogitFusionEngine pe(pcfg, {ea, eb, ec});
                phollama::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = 6;
                auto ids = ea->tokenize("Test prompt", true);
                auto r_base = ea->generate(ids, sp);
                auto r_proxy = pe.generate(ids, sp);
                CHECK(r_base.token_ids == r_proxy.token_ids);
            }

            // Cross-architecture OrchestratedFusionEngine: Think Relay (PHUF -> GGUF) and MoA
            {
                phollama::FusionConfig rcfg;
                rcfg.mode = phollama::FusionMode::ThinkRelay;
                rcfg.models = {"ph1", "ga"};
                auto relay = phollama::create_registry_fusion_engine(reg, rcfg, lopts);
                CHECK(relay->uses_chat_orchestration());
                phollama::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = 12;
                std::vector<phollama::ChatMessage> msgs = {{"user", "Hello", "", {}}};
                auto rr = relay->generate_chat(msgs, {}, sp);
                CHECK(rr.text.find("<think>") != std::string::npos);
                CHECK(rr.text.find("</think>") != std::string::npos);
                CHECK(rr.text.find("<think>") < rr.text.find("</think>"));

                // budget_zero suppresses all <think> tags
                sp.reasoning_budget_tokens = 0;
                auto rr0 = relay->generate_chat(msgs, {}, sp);
                CHECK(rr0.text.find("<think>") == std::string::npos);
                CHECK(rr0.text.find("</think>") == std::string::npos);

                // MoA with PHUF + GGUF -> GGUF
                phollama::FusionConfig mcfg;
                mcfg.mode = phollama::FusionMode::MoA;
                mcfg.models = {"ph1", "ga"};
                mcfg.aggregator_model = "gb";
                mcfg.moa_proposer_max_tokens = 4;
                auto moa = phollama::create_registry_fusion_engine(reg, mcfg, lopts);
                sp.reasoning_budget_tokens = -1;
                sp.max_tokens = 6;
                auto rm = moa->generate_chat(msgs, {}, sp);
                CHECK(rm.text.find("<think>") != std::string::npos);
                CHECK(rm.text.find("</think>") != std::string::npos);

                // Regression: LogitFusionEngine must flush stop-sequence holdback on EOG
                // (never drop trailing characters when stop_sequences has long entries).
                {
                    struct FakeLogitEogEngine final : public phollama::InferenceEngine {
                        phollama::ModelMetadata meta;
                        std::vector<std::string> pieces = {"He", "llo", " world", "!"};
                        mutable size_t calls = 0;
                        FakeLogitEogEngine() {
                            meta.model_name = "fake_logit";
                            meta.architecture = "fake";
                            meta.format = "fake";
                            meta.vocab_size = 16;
                            meta.max_context_tokens = 128;
                        }
                        const phollama::ModelMetadata& metadata() const override { return meta; }
                        std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1u, 2u}; }
                        std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                            std::string out;
                            for (uint32_t id : ids) {
                                if (id >= 1 && id <= pieces.size()) out += pieces[id - 1];
                            }
                            return out;
                        }
                        std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                            return "hi";
                        }
                        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                            return {std::string(raw), "", {}};
                        }
                        std::vector<std::string> default_stop_sequences() const override { return {"<|endoftext|>"}; }
                        phollama::GenerationResult generate(
                            const std::vector<uint32_t>&, const phollama::SamplingParams&,
                            const std::function<bool(uint32_t, std::string_view)>&) const override {
                            return {};
                        }
                        bool eval_next_logits(const std::vector<uint32_t>& ctx, std::vector<float>& logits,
                                              double*, size_t*, const std::atomic<bool>*) const override {
                            ++calls;
                            logits.assign(16, -10.0f);
                            const size_t step = ctx.size() >= 2 ? (ctx.size() - 2) : 0;
                            const uint32_t next = (step < pieces.size()) ? static_cast<uint32_t>(step + 1) : 15u;
                            logits[next] = 10.0f;
                            return true;
                        }
                        bool is_eog_token(uint32_t tid) const override { return tid == 15u; }
                        std::string inspect_report() const override { return "fake"; }
                    };
                    auto f0 = std::make_shared<FakeLogitEogEngine>();
                    auto f1 = std::make_shared<FakeLogitEogEngine>();
                    phollama::FusionConfig lfcfg;
                    lfcfg.mode = phollama::FusionMode::LogitEnsemble;
                    lfcfg.models = {"f0", "f1"};
                    phollama::LogitFusionEngine lf(lfcfg, {f0, f1});
                    phollama::SamplingParams lsp;
                    lsp.temperature = 0.0f;
                    lsp.max_tokens = 16;
                    lsp.stop_sequences = {"<|endoftext|>"}; // max_stop_len = 13 -> hold = 12 bytes
                    std::string streamed;
                    auto lres = lf.generate({1u, 2u}, lsp, [&](uint32_t, std::string_view sv) {
                        streamed.append(sv.data(), sv.size());
                        return true;
                    });
                    CHECK(lres.text == "Hello world!");
                    CHECK(streamed == "Hello world!");
                    CHECK(lres.finish_reason == "stop");
                }

                // Regression: MoA must strip <think>/</think> split across token pieces
                // so proposer output can never close the outer MoA <think> block early.
                {
                    struct SplitThinkProposerEngine final : public phollama::InferenceEngine {
                        phollama::ModelMetadata meta;
                        std::vector<std::string> pieces;
                        SplitThinkProposerEngine(std::string name, std::vector<std::string> p)
                            : pieces(std::move(p)) {
                            meta.model_name = std::move(name);
                            meta.architecture = "fake";
                            meta.format = "fake";
                            meta.vocab_size = 16;
                            meta.max_context_tokens = 128;
                        }
                        const phollama::ModelMetadata& metadata() const override { return meta; }
                        std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1u}; }
                        std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
                        std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                            return "prompt";
                        }
                        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                            return {std::string(raw), "", {}};
                        }
                        std::vector<std::string> default_stop_sequences() const override { return {}; }
                        phollama::GenerationResult generate(
                            const std::vector<uint32_t>&, const phollama::SamplingParams&,
                            const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
                            phollama::GenerationResult r;
                            for (const auto& pc : pieces) {
                                r.text += pc;
                                if (on_tok) on_tok(1u, pc);
                            }
                            r.stats.completion_tokens = pieces.size();
                            return r;
                        }
                        std::string inspect_report() const override { return "split"; }
                    };
                    auto p_split = std::make_shared<SplitThinkProposerEngine>(
                        "prop_split", std::vector<std::string>{"<", "thi", "nk>Plan", "</", "thi", "nk>", "Draft answer"});
                    auto p_agg = std::make_shared<SplitThinkProposerEngine>(
                        "agg_clean", std::vector<std::string>{"Final ", "</", "think>", "response."});
                    phollama::FusionConfig smcfg;
                    smcfg.mode = phollama::FusionMode::MoA;
                    smcfg.models = {"prop_split"};
                    smcfg.aggregator_model = "agg_clean";
                    smcfg.moa_proposer_max_tokens = 16;
                    phollama::OrchestratedFusionEngine smoa(
                        smcfg,
                        [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                            return (id == "agg_clean") ? std::static_pointer_cast<phollama::InferenceEngine>(p_agg)
                                                       : std::static_pointer_cast<phollama::InferenceEngine>(p_split);
                        },
                        p_split->metadata());
                    phollama::SamplingParams smp;
                    smp.reasoning_budget_tokens = 128;
                    smp.max_tokens = 64;
                    auto smr = smoa.generate_chat(msgs, {}, smp);
                    auto count_substr = [](const std::string& hay, const std::string& needle) {
                        size_t cnt = 0, pos = 0;
                        while ((pos = hay.find(needle, pos)) != std::string::npos) {
                            ++cnt;
                            pos += needle.size();
                        }
                        return cnt;
                    };
                    CHECK(count_substr(smr.text, "<think>") == 1);
                    CHECK(count_substr(smr.text, "</think>") == 1);
                    const size_t close_pos = smr.text.find("</think>");
                    CHECK(smr.text.find("Draft answer") < close_pos);
                    CHECK(smr.text.substr(close_pos + 8).find("Final response.") != std::string::npos);
                }

                // Regression: Multi-byte UTF-8 split across token pieces and truncated at max_tokens
                // must emit strictly valid UTF-8 across ThinkRelay (Stage 1 & 2), MoA (Proposer & Aggregator),
                // and LogitEnsemble (both streamed chunks and final text).
                {
                    auto is_valid_utf8_str = [](std::string_view s) {
                        size_t i = 0;
                        const size_t n = s.size();
                        while (i < n) {
                            const uint8_t b0 = static_cast<uint8_t>(s[i]);
                            if (b0 < 0x80) { ++i; continue; }
                            if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n) {
                                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                                if (b1 >= 0x80 && b1 <= 0xBF) { i += 2; continue; }
                            } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n) {
                                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                                const bool b1_ok = (b0 == 0xE0) ? (b1 >= 0xA0 && b1 <= 0xBF)
                                                 : (b0 == 0xED) ? (b1 >= 0x80 && b1 <= 0x9F)
                                                 : (b1 >= 0x80 && b1 <= 0xBF);
                                if (b1_ok && b2 >= 0x80 && b2 <= 0xBF) { i += 3; continue; }
                            } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n) {
                                const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                                const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                                const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
                                const bool b1_ok = (b0 == 0xF0) ? (b1 >= 0x90 && b1 <= 0xBF)
                                                 : (b0 == 0xF4) ? (b1 >= 0x80 && b1 <= 0x8F)
                                                 : (b1 >= 0x80 && b1 <= 0xBF);
                                if (b1_ok && b2 >= 0x80 && b2 <= 0xBF && b3 >= 0x80 && b3 <= 0xBF) { i += 4; continue; }
                            }
                            return false;
                        }
                        return true;
                    };

                    struct FakeUtf8SplitEngine final : public phollama::InferenceEngine {
                        phollama::ModelMetadata meta;
                        std::vector<std::string> pieces;
                        FakeUtf8SplitEngine(std::string name, std::vector<std::string> p)
                            : pieces(std::move(p)) {
                            meta.model_name = std::move(name);
                            meta.architecture = "fake";
                            meta.format = "fake";
                            meta.vocab_size = 16;
                            meta.max_context_tokens = 128;
                        }
                        const phollama::ModelMetadata& metadata() const override { return meta; }
                        std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1u}; }
                        std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                            std::string out;
                            for (uint32_t id : ids) {
                                if (id >= 1 && id <= pieces.size()) out += pieces[id - 1];
                            }
                            return out;
                        }
                        std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                            return "prompt";
                        }
                        phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                            return {std::string(raw), "", {}};
                        }
                        std::vector<std::string> default_stop_sequences() const override { return {}; }
                        phollama::GenerationResult generate(
                            const std::vector<uint32_t>&, const phollama::SamplingParams&,
                            const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
                            phollama::GenerationResult r;
                            for (const auto& pc : pieces) {
                                r.text += pc;
                                if (on_tok && !on_tok(1u, pc)) break;
                            }
                            r.stats.completion_tokens = pieces.size();
                            return r;
                        }
                        bool eval_next_logits(const std::vector<uint32_t>& ctx, std::vector<float>& logits,
                                              double*, size_t*, const std::atomic<bool>*) const override {
                            logits.assign(16, -10.0f);
                            const size_t step = ctx.size() >= 1 ? (ctx.size() - 1) : 0;
                            const uint32_t next = (step < pieces.size()) ? static_cast<uint32_t>(step + 1) : 15u;
                            logits[next] = 10.0f;
                            return true;
                        }
                        bool is_eog_token(uint32_t tid) const override { return tid == 15u; }
                        std::string inspect_report() const override { return "utf8split"; }
                    };

                    // "日本語" split across token boundaries + dangling truncated "\xe3\x80"
                    const std::vector<std::string> kSplitJa = {
                        std::string("\xe6\x97"),
                        std::string("\xa5\xe6"),
                        std::string("\x9c\xac\xe8\xaa\x9e"),
                        std::string("\xe3\x80"),
                    };
                    auto u_stage1 = std::make_shared<FakeUtf8SplitEngine>("u1", kSplitJa);
                    auto u_stage2 = std::make_shared<FakeUtf8SplitEngine>("u2", kSplitJa);

                    // 1) ThinkRelay: both Stage 1 reasoning and Stage 2 final answer
                    {
                        phollama::FusionConfig rcfg;
                        rcfg.mode = phollama::FusionMode::ThinkRelay;
                        rcfg.models = {"u1", "u2"};
                        phollama::OrchestratedFusionEngine relay(
                            rcfg,
                            [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                                return (id == "u1") ? u_stage1 : u_stage2;
                            },
                            u_stage1->metadata());
                        phollama::SamplingParams rsp;
                        rsp.reasoning_budget_tokens = 128;
                        rsp.max_tokens = 64;
                        std::string streamed;
                        auto rr = relay.generate_chat(msgs, {}, rsp, [&](uint32_t, std::string_view sv) {
                            CHECK(is_valid_utf8_str(sv));
                            streamed.append(sv.data(), sv.size());
                            return true;
                        });
                        CHECK(is_valid_utf8_str(rr.text));
                        CHECK(is_valid_utf8_str(streamed));
                        const size_t cp = rr.text.find("</think>");
                        CHECK(cp != std::string::npos);
                        CHECK(rr.text.substr(0, cp).find("日本語") != std::string::npos);
                        CHECK(rr.text.substr(cp + 8).find("日本語") != std::string::npos);
                        CHECK(rr.text.find("\xe3\x80") == std::string::npos);
                    }

                    // 2) MoA: both Proposer and Aggregator
                    {
                        phollama::FusionConfig mcfg;
                        mcfg.mode = phollama::FusionMode::MoA;
                        mcfg.models = {"u1"};
                        mcfg.aggregator_model = "u2";
                        mcfg.moa_proposer_max_tokens = 16;
                        phollama::OrchestratedFusionEngine moa(
                            mcfg,
                            [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                                return (id == "u1") ? u_stage1 : u_stage2;
                            },
                            u_stage1->metadata());
                        phollama::SamplingParams msp;
                        msp.reasoning_budget_tokens = 128;
                        msp.max_tokens = 64;
                        std::string streamed;
                        auto mr = moa.generate_chat(msgs, {}, msp, [&](uint32_t, std::string_view sv) {
                            CHECK(is_valid_utf8_str(sv));
                            streamed.append(sv.data(), sv.size());
                            return true;
                        });
                        CHECK(is_valid_utf8_str(mr.text));
                        CHECK(is_valid_utf8_str(streamed));
                        const size_t cp = mr.text.find("</think>");
                        CHECK(cp != std::string::npos);
                        CHECK(mr.text.substr(0, cp).find("日本語") != std::string::npos);
                        CHECK(mr.text.substr(cp + 8).find("日本語") != std::string::npos);
                        CHECK(mr.text.find("\xe3\x80") == std::string::npos);
                    }

                    // 3) LogitEnsemble: split pieces + truncated trailing bytes at EOG / max_tokens
                    {
                        phollama::FusionConfig lcfg;
                        lcfg.mode = phollama::FusionMode::LogitEnsemble;
                        lcfg.models = {"u1", "u2"};
                        phollama::LogitFusionEngine lf(lcfg, {u_stage1, u_stage2});
                        phollama::SamplingParams lsp;
                        lsp.temperature = 0.0f;
                        lsp.max_tokens = 4;
                        lsp.stop_sequences = {"<|endoftext|>"};
                        std::string streamed;
                        auto lr = lf.generate({1u}, lsp, [&](uint32_t, std::string_view sv) {
                            CHECK(is_valid_utf8_str(sv));
                            streamed.append(sv.data(), sv.size());
                            return true;
                        });
                        CHECK(is_valid_utf8_str(lr.text));
                        CHECK(is_valid_utf8_str(streamed));
                        CHECK(lr.text == "日本語");
                        CHECK(streamed == "日本語");
                    }
                    std::cout << "  [FusionUtf8Boundary] PASS\n";
                }
            }

            // HTTP Server endpoints: POST /v1/models/fusion, inline fusion, DELETE, Web UI markup
            const auto fusion_sess_dir =
                std::filesystem::temp_directory_path() /
                ("phollama_fusion_sess_" + std::to_string(static_cast<unsigned long long>(::getpid())));
            struct FusionSessDirGuard {
                std::filesystem::path p;
                ~FusionSessDirGuard() {
                    std::error_code ec;
                    std::filesystem::remove_all(p, ec);
                }
            } fusion_sess_guard{fusion_sess_dir};
            phollama::ServerConfig scfg;
            scfg.enable_update_check = false;
            scfg.sessions_dir = fusion_sess_dir.string();
            phollama::HttpServer srv(reg, scfg);

            auto post_json = [&](const std::string& path, const std::string& body) {
                std::ostringstream rq;
                rq << "POST " << path << " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                   << "Content-Type: application/json\r\nContent-Length: " << body.size()
                   << "\r\nConnection: close\r\n\r\n" << body;
                return http_request_socketpair(srv, rq.str());
            };

            // Create registered think_relay virtual model
            std::string create_resp = post_json(
                "/v1/models/fusion",
                R"({"mode":"think_relay","alias":"my-relay","models":["ph1","ga"]})");
            CHECK(create_resp.find("200 OK") != std::string::npos);
            CHECK(create_resp.find("my-relay") != std::string::npos);

            // List models includes fusion metadata
            std::string list_resp = http_request_socketpair(
                srv, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(list_resp.find("\"fusion\"") != std::string::npos);
            CHECK(list_resp.find("my-relay") != std::string::npos);

            // Non-stream chat completion using registered relay model
            std::string chat_resp = post_json(
                "/v1/chat/completions",
                R"({"model":"my-relay","messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"temperature":0})");
            CHECK(chat_resp.find("200 OK") != std::string::npos);

            // Regression: SSE think_relay stream must emit x_phollama_think_closed:true
            // after reasoning_content and before final content so Web UI exits Thinking state.
            {
                std::string sse_relay = post_json(
                    "/v1/chat/completions",
                    R"({"model":"my-relay","messages":[{"role":"user","content":"Hi"}],"max_tokens":12,"temperature":0,"stream":true})");
                CHECK(sse_relay.find("200 OK") != std::string::npos);
                const size_t rc_pos = sse_relay.find("\"reasoning_content\"");
                const size_t tc_pos = sse_relay.find("\"x_phollama_think_closed\":true");
                const size_t ct_pos = sse_relay.find("\"content\":\"", (tc_pos == std::string::npos ? 0 : tc_pos));
                CHECK(tc_pos != std::string::npos);
                CHECK(rc_pos == std::string::npos || rc_pos < tc_pos);
                CHECK(ct_pos == std::string::npos || tc_pos < ct_pos);
            }

            // Regression: OrchestratedFusionEngine delegates live GPU/slot/speed telemetry
            // without double-counting cumulative counters, and retains last_gpu_layers across swaps.
            {
                struct FakeTelemEngine final : public phollama::InferenceEngine {
                    phollama::ModelMetadata meta;
                    std::string out_piece;
                    FakeTelemEngine(std::string name, std::string piece) : out_piece(std::move(piece)) {
                        meta.model_name = std::move(name);
                        meta.architecture = "fake";
                        meta.format = "fake";
                        meta.vocab_size = 16;
                        meta.max_context_tokens = 2048;
                    }
                    const phollama::ModelMetadata& metadata() const override { return meta; }
                    std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1u}; }
                    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
                    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                        return "prompt";
                    }
                    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                        return {std::string(raw), "", {}};
                    }
                    std::vector<std::string> default_stop_sequences() const override { return {}; }
                    phollama::GenerationResult generate(
                        const std::vector<uint32_t>&, const phollama::SamplingParams&,
                        const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
                        phollama::GenerationResult r;
                        r.text = out_piece;
                        r.stats.prompt_tokens = 4;
                        r.stats.completion_tokens = 2;
                        r.stats.decode_tokens = 2;
                        r.stats.has_decode_tokens = true;
                        r.stats.prefill_ms = 20.0;
                        r.stats.decode_ms = 100.0;
                        if (on_tok) on_tok(1u, out_piece);
                        return r;
                    }
                    phollama::EngineTelemetry telemetry_snapshot() const override {
                        phollama::EngineTelemetry t;
                        t.model_name = meta.model_name;
                        t.n_gpu_layers = 999;
                        t.is_photon = false;
                        t.active_slots = 1;
                        t.last_decode_tps = 24.5;
                        t.total_requests = 3;
                        t.kv_bytes = 4096;
                        return t;
                    }
                    std::string inspect_report() const override { return "fake_telem"; }
                };
                auto tm1 = std::make_shared<FakeTelemEngine>("tm1", "reason");
                auto tm2 = std::make_shared<FakeTelemEngine>("tm2", "answer");
                phollama::FusionConfig tcfg;
                tcfg.mode = phollama::FusionMode::ThinkRelay;
                tcfg.models = {"tm1", "tm2"};
                phollama::OrchestratedFusionEngine trelay(
                    tcfg,
                    [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                        return (id == "tm1") ? tm1 : tm2;
                    },
                    tm1->metadata());
                bool checked_during = false;
                phollama::SamplingParams tsp;
                tsp.reasoning_budget_tokens = 16;
                tsp.max_tokens = 32;
                std::vector<phollama::ChatMessage> tmsgs = {{"user", "Hi", "", {}}};
                (void)trelay.generate_chat(tmsgs, {}, tsp, [&](uint32_t, std::string_view sv) {
                    if (sv == "answer") {
                        const auto mid = trelay.telemetry_snapshot();
                        CHECK(mid.n_gpu_layers == 999);
                        CHECK(mid.active_slots >= 1);
                        CHECK(mid.total_requests == 0);
                        CHECK(mid.kv_bytes == 0);
                        checked_during = true;
                    }
                    return true;
                });
                CHECK(checked_during);
                const auto after = trelay.telemetry_snapshot();
                CHECK(after.n_gpu_layers == 999);
                CHECK(after.active_slots == 0);

                // ThinkStreamSplitter emits on_think_end strictly between reasoning and content
                {
                    phollama::ThinkStreamSplitter sp(false);
                    phollama::ChatStreamCallbacks cb;
                    std::vector<std::string> order;
                    std::string r_acc, c_acc;
                    int end_count = 0;
                    cb.on_reasoning = [&](std::string_view sv) {
                        r_acc.append(sv.data(), sv.size());
                        order.push_back("r");
                    };
                    cb.on_think_end = [&]() {
                        ++end_count;
                        order.push_back("end");
                    };
                    cb.on_content = [&](std::string_view sv) {
                        c_acc.append(sv.data(), sv.size());
                        order.push_back("c");
                    };
                    sp.feed("<think>plan</think>\n\nanswer", cb);
                    sp.finish(cb);
                    CHECK(r_acc == "plan");
                    CHECK(c_acc == "answer");
                    CHECK(end_count == 1);
                    size_t first_end = order.size();
                    for (size_t i = 0; i < order.size(); ++i) {
                        if (order[i] == "end") { first_end = i; break; }
                    }
                    CHECK(first_end < order.size());
                    for (size_t i = 0; i < first_end; ++i) CHECK(order[i] == "r");
                    for (size_t i = first_end + 1; i < order.size(); ++i) CHECK(order[i] == "c");
                }

                // Detached session run SSE on my-relay emits think_closed before content_delta/run_finished
                {
                    std::string run_resp = post_json(
                        "/v1/sessions/relay_s1/runs",
                        R"({"model":"my-relay","messages":[{"role":"user","content":"Hi"}],"max_tokens":12,"temperature":0})");
                    CHECK(run_resp.find("200 OK") != std::string::npos);
                    const size_t body_pos = run_resp.find("\r\n\r\n");
                    CHECK(body_pos != std::string::npos);
                    const auto run_json = phollama::JsonValue::parse(run_resp.substr(body_pos + 4));
                    const std::string run_id = run_json.at_or_null("run_id").as_string();
                    CHECK(!run_id.empty());

                    std::ostringstream ev_req;
                    ev_req << "GET /v1/sessions/relay_s1/events?after_seq=1&run_id=" << run_id
                           << " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
                    std::string ev_resp = http_request_socketpair(srv, ev_req.str());
                    CHECK(ev_resp.find("200 OK") != std::string::npos);
                    const size_t r_pos = ev_resp.find("\"type\":\"reasoning_delta\"");
                    const size_t tc_pos = ev_resp.find("\"type\":\"think_closed\"");
                    const size_t c_pos = ev_resp.find("\"type\":\"content_delta\"");
                    const size_t fin_pos = ev_resp.find("\"type\":\"run_finished\"");
                    CHECK(tc_pos != std::string::npos);
                    CHECK(fin_pos != std::string::npos);
                    CHECK(r_pos == std::string::npos || r_pos < tc_pos);
                    CHECK(c_pos == std::string::npos || tc_pos < c_pos);
                    CHECK(tc_pos < fin_pos);
                }

                std::cout << "  [FusionTelemetryAndThinkClosed] PASS\n";
            }

            // Inline SSE chat completion with proxy_tuning
            std::string inline_resp = post_json(
                "/v1/chat/completions",
                R"({"model":"ga","fusion":{"mode":"proxy_tuning","models":["ga","gb","gc"],"proxy_alpha":0.5},"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"temperature":0,"stream":true})");
            CHECK(inline_resp.find("200 OK") != std::string::npos);
            CHECK(inline_resp.find("data: [DONE]") != std::string::npos);

            // Inline weight_merge rejected with 400
            std::string bad_inline = post_json(
                "/v1/chat/completions",
                R"({"model":"ga","fusion":{"mode":"weight_merge","models":["ga","gb"]},"messages":[{"role":"user","content":"Hi"}]})");
            CHECK(bad_inline.find("400 Bad Request") != std::string::npos);

            // Delete fused model
            std::string del_resp = post_json("/v1/models/fusion/delete", R"({"id":"my-relay"})");
            CHECK(del_resp.find("200 OK") != std::string::npos);

            // Web UI contains Fusion Studio elements
            std::string ui_resp = http_request_socketpair(
                srv, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(ui_resp.find("id=\"fusionBtn\"") != std::string::npos);
            CHECK(ui_resp.find("id=\"fusionModal\"") != std::string::npos);
            CHECK(ui_resp.find("id=\"fusionBar\"") != std::string::npos);
            CHECK(ui_resp.find("Weight Merge") != std::string::npos);
            CHECK(ui_resp.find("Mixture-of-Agents") != std::string::npos);
            CHECK(ui_resp.find("x_phollama_think_closed") != std::string::npos);
            CHECK(ui_resp.find("t === 'think_closed'") != std::string::npos);
            CHECK(ui_resp.find("showWaitIndicator") != std::string::npos);

            // Multi-model default registry uses single-slot 4096-token KV defaults
            {
                phollama::EngineLoadOptions def_opts;
                def_opts.n_gpu_layers = 0;
                def_opts.persist_kv_cache = false;
                phollama::ModelRegistry def_reg(def_opts, 2);
                def_reg.register_model(gguf_a, "def_a", false);
                def_reg.register_model(gguf_b, "def_b", false);
                auto da = def_reg.acquire("def_a");
                const auto dt = da->telemetry_snapshot();
                CHECK(dt.n_slots == 1);
                CHECK(dt.n_ctx_per_slot <= 4096u);
            }

            // Regression: preloading Stage 1 + registering non-evictable OrchestratedFusionEngine
            // with max_loaded_models=2 keeps both models resident without evicting Stage 1.
            {
                phollama::EngineLoadOptions f_opts;
                f_opts.n_gpu_layers = 0;
                f_opts.persist_kv_cache = false;
                phollama::ModelRegistry freg(f_opts, 2);
                const std::string id1 = freg.register_model(gguf_a, "stage1", /*preload=*/true);
                const std::string id2 = freg.register_model(gguf_b, "stage2", /*preload=*/false);
                auto e1_before = freg.acquire(id1);
                CHECK(e1_before != nullptr);
                phollama::FusionConfig fc;
                fc.mode = phollama::FusionMode::ThinkRelay;
                fc.models = {id1, id2};
                fc.alias = "relay-resident";
                auto fused = phollama::create_registry_fusion_engine(freg, fc, f_opts);
                freg.register_external_engine(fused, fc.alias, /*make_default=*/true);
                auto e2 = freg.acquire(id2);
                CHECK(e2 != nullptr);
                auto e1_after = freg.acquire(id1);
                CHECK(e1_after.get() == e1_before.get());
                std::cout << "  [FusionPreloadStage1Resident] PASS\n";
            }

            // Regression: OrchestratedFusionEngine accumulates cached_prompt_tokens / cache hit flags
            // and computes last_prefill_tps using ONLY uncached tokens in both ThinkRelay and MoA.
            {
                struct FakeCachedPrefillEngine final : public phollama::InferenceEngine {
                    phollama::ModelMetadata meta;
                    std::string out_piece;
                    size_t p_toks = 0;
                    size_t c_toks = 0;
                    double pf_ms = 0.0;
                    bool radix_hit = false;
                    bool disk_hit = false;
                    FakeCachedPrefillEngine(std::string name, std::string piece,
                                            size_t pt, size_t ct, double pms,
                                            bool rhit, bool dhit)
                        : out_piece(std::move(piece)),
                          p_toks(pt), c_toks(ct), pf_ms(pms),
                          radix_hit(rhit), disk_hit(dhit) {
                        meta.model_name = std::move(name);
                        meta.architecture = "fake";
                        meta.format = "fake";
                        meta.vocab_size = 16;
                        meta.max_context_tokens = 2048;
                    }
                    const phollama::ModelMetadata& metadata() const override { return meta; }
                    std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1u}; }
                    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
                    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                        return "prompt";
                    }
                    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                        return {std::string(raw), "", {}};
                    }
                    std::vector<std::string> default_stop_sequences() const override { return {}; }
                    phollama::GenerationResult generate(
                        const std::vector<uint32_t>&, const phollama::SamplingParams&,
                        const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
                        phollama::GenerationResult r;
                        r.text = out_piece;
                        r.stats.prompt_tokens = p_toks;
                        r.stats.cached_prompt_tokens = c_toks;
                        r.stats.radix_cache_hit = radix_hit;
                        r.stats.disk_kv_cache_hit = disk_hit;
                        r.stats.prefill_ms = pf_ms;
                        r.stats.completion_tokens = 2;
                        r.stats.decode_tokens = 2;
                        r.stats.has_decode_tokens = true;
                        r.stats.decode_ms = 50.0;
                        if (on_tok) on_tok(1u, out_piece);
                        return r;
                    }
                    std::string inspect_report() const override { return "fake_cached_prefill"; }
                };

                auto cm1 = std::make_shared<FakeCachedPrefillEngine>("cm1", "reason", 350, 300, 100.0, true, false);
                auto cm2 = std::make_shared<FakeCachedPrefillEngine>("cm2", "answer", 500, 450, 100.0, false, true);
                auto acq = [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                    return (id == "cm1") ? cm1 : cm2;
                };
                std::vector<phollama::ChatMessage> cmsgs = {{"user", "Hi", "", {}}};
                phollama::SamplingParams csp;
                csp.reasoning_budget_tokens = 16;
                csp.max_tokens = 32;

                // 1. ThinkRelay
                {
                    phollama::FusionConfig rcfg;
                    rcfg.mode = phollama::FusionMode::ThinkRelay;
                    rcfg.models = {"cm1", "cm2"};
                    phollama::OrchestratedFusionEngine relay(rcfg, acq, cm1->metadata());
                    auto res = relay.generate_chat(cmsgs, {}, csp);
                    CHECK(res.stats.prompt_tokens == 850);
                    CHECK(res.stats.cached_prompt_tokens == 750);
                    CHECK(res.stats.radix_cache_hit == true);
                    CHECK(res.stats.disk_kv_cache_hit == true);
                    const auto snap = relay.telemetry_snapshot();
                    CHECK(std::abs(snap.last_prefill_tps - 500.0) < 1e-3);
                    CHECK(std::abs(snap.last_prefill_ms - 200.0) < 1e-3);
                }

                // 2. MoA (2 proposers: cm1 + cm2, aggregator: cm2)
                {
                    phollama::FusionConfig mcfg;
                    mcfg.mode = phollama::FusionMode::MoA;
                    mcfg.models = {"cm1", "cm2"};
                    mcfg.aggregator_model = "cm2";
                    phollama::OrchestratedFusionEngine moa(mcfg, acq, cm1->metadata());
                    auto res = moa.generate_chat(cmsgs, {}, csp);
                    CHECK(res.stats.prompt_tokens == 1350);
                    CHECK(res.stats.cached_prompt_tokens == 1200);
                    CHECK(res.stats.radix_cache_hit == true);
                    CHECK(res.stats.disk_kv_cache_hit == true);
                    const auto snap = moa.telemetry_snapshot();
                    CHECK(std::abs(snap.last_prefill_tps - 500.0) < 1e-3);
                    CHECK(std::abs(snap.last_prefill_ms - 300.0) < 1e-3);
                }
                std::cout << "  [FusionCachedPrefillTelemetry] PASS\n";
            }

            // Regression: OrchestratedFusionEngine keeps last_prefill_ms cumulative and monotonic across
            // Stage 1 active -> Stage 2 acquire/loading handoff -> Stage 2 active -> DONE across turns,
            // and never drops last_decode_tps to 0.0 during Stage 2 loading handoff.
            {
                struct FakeStageTelemetryEngine final : public phollama::InferenceEngine {
                    phollama::ModelMetadata meta;
                    std::string out_piece;
                    std::function<void(size_t call_idx)> on_active;
                    mutable std::mutex mtx;
                    mutable bool in_gen = false;
                    mutable double active_pf_ms = 0.0;
                    mutable double active_dec_tps = 0.0;
                    mutable uint64_t total_reqs = 0;
                    mutable double last_pf_ms = 0.0;
                    mutable double last_dec_tps = 0.0;
                    mutable size_t calls = 0;
                    std::vector<double> pf_seq;
                    std::vector<double> dec_seq;
                    FakeStageTelemetryEngine(std::string name, std::string piece,
                                             std::vector<double> pfs, std::vector<double> decs)
                        : out_piece(std::move(piece)), pf_seq(std::move(pfs)), dec_seq(std::move(decs)) {
                        meta.model_name = std::move(name);
                        meta.architecture = "fake";
                        meta.format = "fake";
                        meta.vocab_size = 16;
                        meta.max_context_tokens = 2048;
                    }
                    const phollama::ModelMetadata& metadata() const override { return meta; }
                    std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1u}; }
                    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
                    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                        return "prompt";
                    }
                    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                        return {std::string(raw), "", {}};
                    }
                    std::vector<std::string> default_stop_sequences() const override { return {}; }
                    phollama::EngineTelemetry telemetry_snapshot() const override {
                        std::lock_guard<std::mutex> lk(mtx);
                        phollama::EngineTelemetry t;
                        t.model_name = meta.model_name;
                        t.backend = "llama.cpp";
                        t.n_gpu_layers = 999;
                        t.total_requests = total_reqs;
                        t.last_prefill_ms = last_pf_ms;
                        t.last_decode_tps = last_dec_tps;
                        if (in_gen) {
                            phollama::SlotTelemetry sl{};
                            sl.seq_id = 0;
                            sl.phase = phollama::SlotPhase::Decode;
                            sl.prefill_ms = active_pf_ms;
                            sl.current_tok_per_sec = active_dec_tps;
                            t.slots.push_back(sl);
                            t.active_slots = 1;
                        }
                        return t;
                    }
                    phollama::GenerationResult generate(
                        const std::vector<uint32_t>&, const phollama::SamplingParams&,
                        const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
                        size_t idx = 0;
                        double pf = 0.0;
                        double dtps = 0.0;
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            idx = calls++;
                            pf = pf_seq[std::min(idx, pf_seq.size() - 1)];
                            dtps = dec_seq[std::min(idx, dec_seq.size() - 1)];
                            in_gen = true;
                            active_pf_ms = pf;
                            active_dec_tps = dtps;
                        }
                        if (on_active) on_active(idx);
                        phollama::GenerationResult r;
                        r.text = out_piece;
                        r.stats.prompt_tokens = 100;
                        r.stats.cached_prompt_tokens = 0;
                        r.stats.prefill_ms = pf;
                        r.stats.completion_tokens = 4;
                        r.stats.decode_tokens = 4;
                        r.stats.has_decode_tokens = true;
                        r.stats.decode_ms = (dtps > 0.0) ? (4000.0 / dtps) : 100.0;
                        if (on_tok) on_tok(1u, out_piece);
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            in_gen = false;
                            ++total_reqs;
                            last_pf_ms = pf;
                            last_dec_tps = dtps;
                        }
                        return r;
                    }
                    std::string inspect_report() const override { return "fake_stage_telem"; }
                };

                auto s1 = std::make_shared<FakeStageTelemetryEngine>("s1", "reason", std::vector<double>{594.0, 83.0}, std::vector<double>{35.0, 33.0});
                auto s2 = std::make_shared<FakeStageTelemetryEngine>("s2", "answer", std::vector<double>{88.0, 37.0}, std::vector<double>{30.0, 29.0});
                phollama::OrchestratedFusionEngine* relay_ptr = nullptr;
                size_t turn_idx = 0;
                bool saw_handoff_t1 = false;
                bool saw_handoff_t2 = false;
                bool saw_s1_active_t1 = false;
                bool saw_s2_active_t1 = false;
                bool saw_s2_active_t2 = false;
                auto acq = [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                    if (id == "s2" && relay_ptr) {
                        const auto snap = relay_ptr->telemetry_snapshot();
                        if (turn_idx == 0) {
                            saw_handoff_t1 = true;
                            CHECK(std::abs(snap.last_prefill_ms - 594.0) < 1e-3);
                            CHECK(snap.last_decode_tps > 0.0);
                        } else if (turn_idx == 1) {
                            saw_handoff_t2 = true;
                            CHECK(std::abs(snap.last_prefill_ms - 83.0) < 1e-3);
                            CHECK(snap.last_decode_tps > 0.0);
                        }
                    }
                    return (id == "s1") ? s1 : s2;
                };
                phollama::FusionConfig rcfg;
                rcfg.mode = phollama::FusionMode::ThinkRelay;
                rcfg.models = {"s1", "s2"};
                phollama::OrchestratedFusionEngine relay(rcfg, acq, s1->metadata());
                relay_ptr = &relay;
                s1->on_active = [&](size_t idx) {
                    const auto snap = relay.telemetry_snapshot();
                    if (idx == 0) {
                        saw_s1_active_t1 = true;
                        CHECK(std::abs(snap.last_prefill_ms - 594.0) < 1e-3);
                    }
                };
                s2->on_active = [&](size_t idx) {
                    const auto snap = relay.telemetry_snapshot();
                    if (idx == 0) {
                        saw_s2_active_t1 = true;
                        CHECK(std::abs(snap.last_prefill_ms - 682.0) < 1e-3);
                    } else if (idx == 1) {
                        saw_s2_active_t2 = true;
                        CHECK(std::abs(snap.last_prefill_ms - 120.0) < 1e-3);
                    }
                };
                std::vector<phollama::ChatMessage> cmsgs = {{"user", "Hi", "", {}}};
                phollama::SamplingParams csp;
                csp.reasoning_budget_tokens = 16;
                csp.max_tokens = 32;

                (void)relay.generate_chat(cmsgs, {}, csp);
                CHECK(std::abs(relay.telemetry_snapshot().last_prefill_ms - 682.0) < 1e-3);

                turn_idx = 1;
                (void)relay.generate_chat(cmsgs, {}, csp);
                CHECK(std::abs(relay.telemetry_snapshot().last_prefill_ms - 120.0) < 1e-3);

                CHECK(saw_s1_active_t1 && saw_handoff_t1 && saw_s2_active_t1 && saw_handoff_t2 && saw_s2_active_t2);
                std::cout << "  [FusionMonotonicPrefillTelemetry] PASS\n";
            }

            // Streaming SSE mid-stream exception emits error chunk and [DONE]
            {
                struct ThrowingStreamEngine : phollama::InferenceEngine {
                    phollama::ModelMetadata meta_;
                    ThrowingStreamEngine() {
                        meta_.model_name = "throw-mock";
                        meta_.architecture = "mock";
                        meta_.format = "mock";
                        meta_.max_context_tokens = 256;
                    }
                    const phollama::ModelMetadata& metadata() const override { return meta_; }
                    std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {1, 2}; }
                    std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
                    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override { return "hi"; }
                    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                        phollama::ParsedAssistantReply r;
                        r.content = std::string(raw);
                        return r;
                    }
                    std::vector<std::string> default_stop_sequences() const override { return {}; }
                    phollama::GenerationResult generate(
                        const std::vector<uint32_t>&,
                        const phollama::SamplingParams&,
                        const std::function<bool(uint32_t, std::string_view)>&) const override {
                        throw std::runtime_error("boom_mid_stream");
                    }
                    std::string inspect_report() const override { return "mock"; }
                    phollama::EngineTelemetry telemetry_snapshot() const override {
                        phollama::EngineTelemetry t;
                        t.model_name = meta_.model_name;
                        t.n_slots = 1;
                        t.n_ctx_per_slot = 256;
                        return t;
                    }
                };
                phollama::ModelRegistry treg;
                treg.register_external_engine(std::make_shared<ThrowingStreamEngine>(), "throw-mock", true);
                phollama::ServerConfig tscfg;
                tscfg.enable_update_check = false;
                phollama::HttpServer tsrv(treg, tscfg);
                const std::string tbody = R"({"model":"throw-mock","messages":[{"role":"user","content":"Hi"}],"stream":true})";
                std::ostringstream trq;
                trq << "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    << "Content-Type: application/json\r\nContent-Length: " << tbody.size()
                    << "\r\nConnection: close\r\n\r\n" << tbody;
                std::string tresp = http_request_socketpair(tsrv, trq.str());
                CHECK(tresp.find("boom_mid_stream") != std::string::npos);
                CHECK(tresp.find("\"error\"") != std::string::npos);
                CHECK(tresp.find("data: [DONE]") != std::string::npos);
            }

            // Regression: Proxy Tuning mutes OOD non-thinking anti-expert while inside <think>,
            // then restores full 3-model logit steering immediately after </think>.
            {
                struct MockThinkProxyEngine : phollama::InferenceEngine {
                    phollama::ModelMetadata meta_;
                    bool opens_think_ = false;
                    int role_ = 0; // 0=base, 1=expert, 2=anti
                    mutable std::atomic<size_t> eval_calls{0};
                    // Tokens: 0="Hi", 1="</think>", 2="think_tok", 3="ans_a", 4="ans_b"
                    MockThinkProxyEngine(std::string name, bool opens_think, int role)
                        : opens_think_(opens_think), role_(role) {
                        meta_.model_name = std::move(name);
                        meta_.architecture = "mock";
                        meta_.format = "mock";
                        meta_.vocab_size = 8;
                        meta_.max_context_tokens = 128;
                    }
                    const phollama::ModelMetadata& metadata() const override { return meta_; }
                    std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {0u}; }
                    std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                        std::string out;
                        for (uint32_t id : ids) {
                            if (id == 0u) out += "Hi";
                            else if (id == 1u) out += "</think>";
                            else if (id == 2u) out += "think_tok";
                            else if (id == 3u) out += "ans_a";
                            else if (id == 4u) out += "ans_b";
                            else out += "?";
                        }
                        return out;
                    }
                    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                        return opens_think_ ? "<think>\n" : "plain";
                    }
                    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                        phollama::ParsedAssistantReply r;
                        r.content = std::string(raw);
                        return r;
                    }
                    std::vector<std::string> default_stop_sequences() const override { return {}; }
                    bool eval_next_logits(const std::vector<uint32_t>& ctx,
                                          std::vector<float>& out_logits,
                                          double*, size_t* cached_tokens,
                                          const std::atomic<bool>*) const override {
                        ++eval_calls;
                        if (cached_tokens) *cached_tokens = 0;
                        out_logits.assign(8, -10.0f);
                        const bool after_close = (ctx.size() >= 2 && ctx.back() == 1u);
                        if (!after_close) {
                            if (role_ == 2) {
                                // OOD non-thinking anti-expert strongly favors </think> (1) and hates think_tok (2)
                                out_logits[1] = 50.0f;
                                out_logits[2] = -50.0f;
                            } else {
                                // Both thinking models choose </think> (1) cleanly
                                out_logits[1] = 5.0f;
                                out_logits[2] = 0.0f;
                            }
                        } else {
                            // Visible answer phase: base & expert slightly prefer ans_a (3),
                            // while anti strongly prefers ans_a (3) so 1.0*base + 0.6*(expert-anti) picks ans_b (4)!
                            if (role_ == 0 || role_ == 1) {
                                out_logits[3] = 2.0f;
                                out_logits[4] = 1.5f;
                            } else {
                                out_logits[3] = 10.0f;
                                out_logits[4] = -5.0f;
                            }
                        }
                        return true;
                    }
                    phollama::GenerationResult generate(
                        const std::vector<uint32_t>&,
                        const phollama::SamplingParams&,
                        const std::function<bool(uint32_t, std::string_view)>&) const override {
                        return {};
                    }
                    std::string inspect_report() const override { return "mock"; }
                    phollama::EngineTelemetry telemetry_snapshot() const override {
                        phollama::EngineTelemetry t;
                        t.model_name = meta_.model_name;
                        t.n_slots = 1;
                        t.n_ctx_per_slot = 128;
                        return t;
                    }
                };
                auto m_base = std::make_shared<MockThinkProxyEngine>("mock_base", true, 0);
                auto m_exp = std::make_shared<MockThinkProxyEngine>("mock_exp", true, 1);
                auto m_anti = std::make_shared<MockThinkProxyEngine>("mock_anti", false, 2);
                phollama::FusionConfig pcfg;
                pcfg.mode = phollama::FusionMode::ProxyTuning;
                pcfg.models = {"mock_base", "mock_exp", "mock_anti"};
                pcfg.proxy_alpha = 0.6f;
                pcfg.normalize_logprobs = true;
                phollama::LogitFusionEngine pe(pcfg, {m_base, m_exp, m_anti});
                phollama::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = 2;
                sp.prompt_opens_think = true;
                auto res = pe.generate({0u}, sp);
                CHECK(res.token_ids.size() == 2);
                CHECK(res.token_ids[0] == 1u); // </think> NOT vetoed by OOD anti-expert
                CHECK(res.token_ids[1] == 4u); // anti-expert steered visible answer to ans_b
                CHECK(m_base->eval_calls.load() == 2);
                CHECK(m_exp->eval_calls.load() == 2);
                CHECK(m_anti->eval_calls.load() >= 1); // warmed asynchronously in <think>, applied after </think>
            }

            // Regression: prefix-based stop-sequence holdback emits normal text immediately
            // (0-byte lag) while still holding back and stripping split stop tokens.
            {
                struct MockSplitStopEngine final : phollama::InferenceEngine {
                    phollama::ModelMetadata meta_;
                    std::vector<std::string> pieces = {"Hello", " world", "<|im_", "end|>"};
                    mutable size_t step_idx = 0;
                    MockSplitStopEngine() {
                        meta_.model_name = "mock_split_stop";
                        meta_.architecture = "mock";
                        meta_.format = "mock";
                        meta_.vocab_size = 8;
                        meta_.max_context_tokens = 128;
                    }
                    const phollama::ModelMetadata& metadata() const override { return meta_; }
                    std::vector<uint32_t> tokenize(std::string_view, bool) const override { return {0u}; }
                    std::string detokenize(const std::vector<uint32_t>& ids, bool) const override {
                        std::string out;
                        for (uint32_t id : ids) {
                            if (id >= 1u && id <= pieces.size()) out += pieces[id - 1u];
                        }
                        return out;
                    }
                    std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                        return "plain";
                    }
                    phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                        phollama::ParsedAssistantReply r;
                        r.content = std::string(raw);
                        return r;
                    }
                    std::vector<std::string> default_stop_sequences() const override { return {"<|im_end|>"}; }
                    bool eval_next_logits(const std::vector<uint32_t>& ctx,
                                          std::vector<float>& out_logits,
                                          double*, size_t* cached_tokens,
                                          const std::atomic<bool>*) const override {
                        if (cached_tokens) *cached_tokens = 0;
                        out_logits.assign(8, -10.0f);
                        const uint32_t next_id = static_cast<uint32_t>(std::min<size_t>(ctx.size(), pieces.size()));
                        out_logits[next_id] = 10.0f;
                        return true;
                    }
                    phollama::GenerationResult generate(
                        const std::vector<uint32_t>&,
                        const phollama::SamplingParams&,
                        const std::function<bool(uint32_t, std::string_view)>&) const override {
                        return {};
                    }
                    std::string inspect_report() const override { return "mock"; }
                    phollama::EngineTelemetry telemetry_snapshot() const override {
                        phollama::EngineTelemetry t;
                        t.model_name = meta_.model_name;
                        t.n_slots = 1;
                        t.n_ctx_per_slot = 128;
                        return t;
                    }
                };
                auto ms1 = std::make_shared<MockSplitStopEngine>();
                auto ms2 = std::make_shared<MockSplitStopEngine>();
                phollama::FusionConfig scfg;
                scfg.mode = phollama::FusionMode::LogitEnsemble;
                scfg.models = {"ms1", "ms2"};
                scfg.weights = {0.5f, 0.5f};
                phollama::LogitFusionEngine se(scfg, {ms1, ms2});
                phollama::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = 8;
                sp.stop_sequences = {"<|im_end|>", "<|this_is_a_25_byte_stop|>"};
                std::vector<std::string> chunks;
                auto res = se.generate({0u}, sp, [&](uint32_t, std::string_view sv) {
                    chunks.emplace_back(sv);
                    return true;
                });
                CHECK(res.text == "Hello world");
                CHECK(chunks.size() == 2);
                CHECK(chunks[0] == "Hello");
                CHECK(chunks[1] == " world");
            }
        }
#endif
        std::cout << "  [Fusion] PASS\n";
    }

    test_decode_tps_excludes_prefill_first_token(tmp_dir);
    run_all_f4_f5_f6_f7_f9_tests(tmp_dir);
    run_all_cuda_moe_and_flags_tests(tmp_dir, argc >= 2 ? argv[1] : "");
    run_all_kv_streaming_grow_hadamard_tests(tmp_dir, argc >= 2 ? argv[1] : "");
    run_all_nvme_vkv_tests(tmp_dir);
    run_all_imatrix_mixed_quant_tests(tmp_dir, argc >= 2 ? argv[1] : "");
    run_all_vision_scheduler_safetensors_tests(tmp_dir, argc >= 2 ? argv[1] : "");
    run_all_desktop_storage_dist_tests(tmp_dir, argc >= 2 ? argv[1] : "");

    // Comprehensive verification of the new clean-room feature suite
    {
        std::cout << "[FeatureSuite] Testing multi-GPU split, tiers, sessions, compaction, skills, safety gate, MCP server, spill, coactivation, planner, profiles, image gen, daemon...\n";

        // 1. parse_layer_split_spec
        {
            std::vector<float> fracs;
            std::string err;
            CHECK(phollama::parse_layer_split_spec("auto", 40, 2, fracs, err));
            CHECK(fracs.size() == 2 && std::abs(fracs[0] - 0.5f) < 1e-4f && std::abs(fracs[1] - 0.5f) < 1e-4f);
            CHECK(phollama::parse_layer_split_spec("10,30", 40, 3, fracs, err));
            CHECK(fracs.size() == 3 && std::abs(fracs[0] - 0.25f) < 1e-4f &&
                  std::abs(fracs[1] - 0.50f) < 1e-4f && std::abs(fracs[2] - 0.25f) < 1e-4f);
            CHECK(!phollama::parse_layer_split_spec("30,10", 40, 3, fracs, err));
            CHECK(!phollama::parse_layer_split_spec("12", 40, 3, fracs, err));
        }

        // 2. Tier presets & provider-aware alias resolution
        {
            phollama::EngineLoadOptions o;
            std::string err;
            CHECK(phollama::apply_tier_preset("compact", o, false, false, false, false, false, err));
            CHECK(o.moe_quant == "auto" && o.dense_quant == "q4_0" && o.cache_type_k == "q8_0" &&
                  o.cache_type_v == "q4_0" && o.moe_cache_aware);
            phollama::EngineLoadOptions o2;
            CHECK(phollama::apply_tier_preset("ultra", o2, false, false, false, false, false, err));
            CHECK(o2.moe_quant == "none" && o2.dense_quant == "none" && o2.cache_type_k == "f16");
            CHECK(!phollama::apply_tier_preset("invalid-tier", o2, false, false, false, false, false, err));

            std::string spec = phollama::resolve_model_alias_for_provider("qwen3.8-flash-next", "official");
            CHECK(spec.find("Qwen3.8-Flash-Next") != std::string::npos);
            CHECK(phollama::resolve_model_alias("qwen3.6:35b-a3b").find("Qwen3.6") != std::string::npos);
            CHECK(phollama::resolve_model_alias("ornith-1.5:35b-a3b").find("Ornith") != std::string::npos);
            CHECK(phollama::resolve_model_alias("hy4-flash").find("Hy4-Flash") != std::string::npos);
            CHECK(phollama::resolve_model_alias("inkling-2-mini").find("Inkling-2-Mini") != std::string::npos);
            CHECK(phollama::resolve_model_alias("ling-3.2-air").find("Ling-3.2-Air") != std::string::npos);
        }

        // 3. New model conversion profiles
        {
            auto check_arch = [](const char* arch_str, const char* expected) {
                phollama::JsonObject c;
                phollama::JsonArray arr;
                arr.emplace_back(std::string(arch_str));
                c["architectures"] = std::move(arr);
                CHECK(phollama::resolve_convert_arch_name(phollama::JsonValue(std::move(c)), phollama::JsonValue(phollama::JsonObject{})) == expected);
            };
            check_arch("Qwen3NextForCausalLM", "qwen3next");
            check_arch("Qwen3_6MoeForCausalLM", "qwen35moe");
            check_arch("OrnithForCausalLM", "qwen35moe");
            check_arch("HunYuanMoEForCausalLM", "hunyuan-moe");
            check_arch("Inkling2ForCausalLM", "inkling2");
            check_arch("BailingMoeV3ForCausalLM", "bailingmoe3");
            check_arch("BailingMoeV2ForCausalLM", "bailingmoe2");
        }

        // 4. Base64 & image size parser + mock subprocess image generator
        {
            const std::string raw = "Phollama-PNG-test";
            std::string b64 = phollama::base64_encode(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
            std::vector<uint8_t> dec;
            CHECK(phollama::base64_decode(b64, dec));
            CHECK(std::string(dec.begin(), dec.end()) == raw);
            uint32_t w = 0, h = 0;
            CHECK(phollama::parse_image_size("512x768", w, h) && w == 512 && h == 768);
            CHECK(!phollama::parse_image_size("bad", w, h));
            CHECK(phollama::is_valid_artifact_filename("img_123_0.png"));
            CHECK(!phollama::is_valid_artifact_filename("../evil.png"));

            std::string mock_bin = tmp_dir + "/mock_sd.sh";
            {
                std::ofstream ofs(mock_bin, std::ios::trunc);
                ofs << "#!/bin/sh\n"
                    << "OUT=\"\"\n"
                    << "while [ $# -gt 0 ]; do\n"
                    << "  if [ \"$1\" = \"-o\" ]; then OUT=\"$2\"; shift 2; else shift; fi\n"
                    << "done\n"
                    << "printf '\\211PNG\\r\\n\\032\\nFAKE' > \"$OUT\"\n";
            }
            ::chmod(mock_bin.c_str(), 0755);
            phollama::ImageGenConfig igc;
            igc.bin_path = mock_bin;
            igc.model_path = "/tmp/dummy.gguf";
            igc.output_dir = tmp_dir + "/img_out";
            phollama::ImageGenRequest ireq;
            ireq.prompt = "test sloth";
            ireq.width = 256;
            ireq.height = 256;
            ireq.n = 1;
            auto ires = phollama::generate_images_via_subprocess(igc, ireq);
            CHECK(ires.ok && ires.data.size() == 1 && !ires.data[0].b64_json.empty());
        }

        // 5. SessionStore CRUD & branching
        {
            phollama::SessionStore store(tmp_dir + "/sessions");
            phollama::SessionRecord rec;
            rec.title = "Main Thread";
            phollama::JsonObject m1; m1["role"] = "user"; m1["content"] = "hi";
            phollama::JsonObject m2; m2["role"] = "assistant"; m2["content"] = "hello";
            phollama::JsonObject m3; m3["role"] = "user"; m3["content"] = "next";
            rec.messages.emplace_back(std::move(m1));
            rec.messages.emplace_back(std::move(m2));
            rec.messages.emplace_back(std::move(m3));
            phollama::SessionRecord saved;
            std::string err;
            CHECK(store.save_session(rec, saved, err));
            phollama::SessionRecord loaded;
            CHECK(store.get_session(saved.id, loaded) && loaded.messages.size() == 3);
            phollama::SessionRecord branched;
            CHECK(store.branch_session(saved.id, 1, "", branched, err));
            CHECK(branched.title == "Branch of Main Thread");
            CHECK(branched.messages.size() == 2);
            CHECK(branched.parent_id == saved.id);
            CHECK(store.list_sessions().size() == 2);
            CHECK(store.delete_session(branched.id));
            CHECK(!phollama::is_valid_session_id("../escape"));
        }

        // 6. SkillCatalog parsing & matching
        {
            std::string skdir = tmp_dir + "/skills/cpp-review";
            std::filesystem::create_directories(skdir);
            {
                std::ofstream ofs(skdir + "/SKILL.md", std::ios::trunc);
                ofs << "---\n"
                    << "name: cpp-reviewer\n"
                    << "description: Review C++20 code for memory safety and UB.\n"
                    << "triggers: [cpp, memory safety, ub]\n"
                    << "tools: [read_file, search_files]\n"
                    << "---\n"
                    << "Check RAII, bounds, and signed overflow.\n";
            }
            phollama::SkillCatalog cat;
            CHECK(cat.load_from_directories({tmp_dir + "/skills"}) == 1);
            auto matches = cat.match("please review cpp memory safety", 3);
            CHECK(!matches.empty() && matches[0].skill.name == "cpp-reviewer");
            CHECK(cat.format_system_injection(matches).find("RAII") != std::string::npos);
        }

        // 7. Safety gate allow / require_approval / deny / fail-closed
        {
            std::string gate_ok = tmp_dir + "/gate_ok.sh";
            std::string gate_bad = tmp_dir + "/gate_bad.sh";
            {
                std::ofstream ofs(gate_ok, std::ios::trunc);
                ofs << "#!/bin/sh\n"
                    << "IN=$(cat)\n"
                    << "case \"$IN\" in\n"
                    << "  *BLOCK*) echo '{\"decision\":\"deny\",\"reason\":\"blocked\"}' ;;\n"
                    << "  *ASK*) echo '{\"decision\":\"require_approval\",\"reason\":\"ask\"}' ;;\n"
                    << "  *) echo '{\"decision\":\"readonly\",\"reason\":\"safe\"}' ;;\n"
                    << "esac\n";
            }
            {
                std::ofstream ofs(gate_bad, std::ios::trunc);
                ofs << "#!/bin/sh\necho NOT_JSON\n";
            }
            ::chmod(gate_ok.c_str(), 0755);
            ::chmod(gate_bad.c_str(), 0755);
            phollama::JsonObject args;
            args["command"] = "ls";
            auto v1 = phollama::run_safety_gate_process(gate_ok, "run_shell", args, tmp_dir, "local_exec", 3000);
            CHECK(v1.ok && v1.decision == "readonly");
            args["command"] = "BLOCK";
            auto v2 = phollama::run_safety_gate_process(gate_ok, "run_shell", args, tmp_dir, "local_exec", 3000);
            CHECK(v2.ok && v2.decision == "deny");
            args["command"] = "ASK";
            auto v3 = phollama::run_safety_gate_process(gate_ok, "run_shell", args, tmp_dir, "local_exec", 3000);
            CHECK(v3.ok && v3.decision == "require_approval");
            auto v4 = phollama::run_safety_gate_process(gate_bad, "run_shell", args, tmp_dir, "local_exec", 3000);
            CHECK(!v4.ok && v4.decision == "deny");
        }

        // 8. KvSpillStore save / match / load / LRU evict
        {
            phollama::KvSpillStore spill(tmp_dir + "/kv_spill", 0xABCD1234ULL, 1024);
            std::vector<uint32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
            std::vector<uint8_t> b1(200, 0x5A);
            CHECK(spill.save_session(t1, b1, false));
            phollama::KvSpillStore::SpillMeta meta;
            size_t lcp = 0;
            CHECK(spill.find_best_match({1, 2, 3, 4, 5, 6, 9}, 4, meta, lcp));
            CHECK(lcp == 6);
            std::vector<uint32_t> lt;
            std::vector<uint8_t> lb;
            bool lhyb = false;
            CHECK(spill.load_session(meta.filename, lt, lb, lhyb));
            CHECK(lt == t1 && lb == b1 && !lhyb);
            spill.clear();
            CHECK(spill.entry_count() == 0);
        }

        // 9. MoeCoactivationTracker recording, prediction, .phca persistence
        {
            phollama::MoeCoactivationTracker tr;
            for (int i = 0; i < 10; ++i) {
                tr.record_layer_selection(0, {2, 7, 11});
                tr.record_layer_selection(1, {4, 9});
            }
            tr.record_layer_selection(0, {2, 3});
            auto pred = tr.predict_coactivated(0, {2}, 2);
            CHECK(!pred.empty() && (pred[0] == 7 || pred[0] == 11));
            std::string phca = tmp_dir + "/test.phca";
            CHECK(tr.save_to_file(phca));
            phollama::MoeCoactivationTracker tr2;
            CHECK(tr2.load_from_file(phca));
            CHECK(tr2.total_observations() == tr.total_observations());
            auto hot = tr2.seed_hot_experts(0, 1);
            CHECK(!hot.empty() && hot[0] == 2);
        }

        // 10. MCP server JSON-RPC dispatcher
        {
            phollama::McpServerCliConfig mcfg;
            phollama::JsonValue resp;
            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}})"),
                mcfg, resp));
            CHECK(resp.at_or_null("result").at_or_null("serverInfo").at_or_null("name").as_string() == "phollama");
            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})"),
                mcfg, resp));
            CHECK(resp.at_or_null("result").at_or_null("tools").as_array().size() == 8);
            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"phollama_plan","arguments":{"model":"qwen3.6:35b-a3b","tier":"compact"}}})"),
                mcfg, resp));
            CHECK(!resp.at_or_null("result").at_or_null("isError").as_bool(true));
        }

        // 11. Launch planner & profiles
        {
            auto hw = phollama::detect_hardware();
            phollama::EngineLoadOptions lo;
            lo.tier = "compact";
            std::string err;
            phollama::apply_tier_preset("compact", lo, false, false, false, false, false, err);
            auto plan = phollama::compute_launch_plan("qwen3.6:35b-a3b", lo, hw);
            CHECK(plan.is_moe && plan.needs_download && plan.tier == "compact");
            CHECK(phollama::format_launch_plan_text(plan).find("Launch Plan") != std::string::npos);

            phollama::ModelProfile prof;
            prof.name = "test-suite-prof";
            prof.model = "qwen3.6:35b-a3b";
            prof.tier = "balanced";
            prof.engine_opts.context_size = 4096;
            std::string kverr;
            CHECK(phollama::parse_and_apply_set_kv("cache_type_k=q8_0", prof.engine_opts, &prof, kverr));
            CHECK(prof.engine_opts.cache_type_k == "q8_0");
            std::string spath;
            CHECK(phollama::save_model_profile(prof, spath, kverr));
            phollama::ModelProfile loaded;
            CHECK(phollama::load_model_profile("test-suite-prof", loaded, kverr));
            CHECK(loaded.model == "qwen3.6:35b-a3b" && loaded.engine_opts.context_size == 4096);
            std::filesystem::remove(spath);
        }

        // 12. Web UI markup contains all new controls (SVG mic, HUD voiceLang/autoCompact, rewind, branch, streaming compact, workspace, skills)
        {
            const std::string& html = phollama::webui_index_html();
            size_t mic_pos = html.find("id=\"micBtn\"");
            CHECK(mic_pos != std::string::npos);
            CHECK(html.find("<svg", mic_pos) < html.find("</button>", mic_pos));
            CHECK(html.find(">Mic</button>") == std::string::npos);
            size_t send_pos = html.find("id=\"sendBtn\"");
            size_t vlang_pos = html.find("id=\"voiceLang\"");
            CHECK(send_pos != std::string::npos && vlang_pos != std::string::npos && vlang_pos > send_pos);
            CHECK(html.find("SpeechRecognition") != std::string::npos);
            CHECK(html.find("voice-banner") != std::string::npos);
            CHECK(html.find("top:62px") != std::string::npos);
            CHECK(html.find("bottom:84px") == std::string::npos);
            CHECK(html.find(".msg-act-btn") != std::string::npos);
            CHECK(html.find(".msg.streaming .msg-actions{display:none}") != std::string::npos);
            CHECK(html.find("ACT_REWIND_SVG") != std::string::npos);
            CHECK(html.find("ACT_BRANCH_SVG") != std::string::npos);
            CHECK(html.find("undoRewindBar") != std::string::npos);
            CHECK(html.find("Branch of ") != std::string::npos);
            CHECK(html.find("compactBtn") != std::string::npos);
            CHECK(html.find("compact-progress-card") != std::string::npos);
            CHECK(html.find("system-summary") != std::string::npos);
            CHECK(html.find("stream: true") != std::string::npos);
            CHECK(html.find("x_auto_compact") != std::string::npos);
            CHECK(html.find("x_compaction_reasoning_effort") != std::string::npos);
            CHECK(html.find("workspaceSidebar") != std::string::npos);
            CHECK(html.find("has-workspace") != std::string::npos);
            CHECK(html.find("out.reasoning_content = m.reasoning") != std::string::npos);
            CHECK(html.find("out.tool_calls = m.tool_calls") != std::string::npos);
            CHECK(html.find("out.tool_call_id = m.tool_call_id") != std::string::npos);
            CHECK(html.find("/v1/sessions") != std::string::npos);
            CHECK(html.find("/v1/skills") != std::string::npos);
        }

        // 13. Connect output includes mcp-server
        {
            phollama::ConnectOptions copts;
            auto tools = phollama::list_connect_tools(copts);
            bool found_mcp = false;
            for (const auto& t : tools) if (t.id == "mcp-server") found_mcp = true;
            CHECK(found_mcp);
        }

        // 14. End-to-end HTTP server checks for /v1/sessions, /v1/skills, /v1/compact, /v1/workspace/files, /v1/images/generations
        {
            const std::string bin_path = (argc > 1) ? std::string(argv[1]) : "./build/Phollama";
            auto fs_http = [](uint16_t port, const std::string& method, const std::string& path, const std::string& body = "") {
                std::string raw = method + " " + path + " HTTP/1.1\r\n"
                                + "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                                + "Content-Type: application/json\r\n"
                                + "Content-Length: " + std::to_string(body.size()) + "\r\n"
                                + "Connection: close\r\n\r\n" + body;
                return http_request_tcp(port, raw);
            };
            std::string toy_phuf = tmp_dir + "/fs-toy.phuf";
            std::string init_cmd = "\"" + bin_path + "\" init-toy --out \"" + toy_phuf + "\" --quant f32 >/dev/null 2>&1";
            CHECK(std::system(init_cmd.c_str()) == 0);
            auto pf = std::make_unique<phollama::PhufFile>();
            pf->open(toy_phuf);
            phollama::PhotonEngine peng(std::move(pf), 128, "fs-toy");

            std::string ws_dir = tmp_dir + "/fs_ws";
            std::filesystem::create_directories(ws_dir);
            { std::ofstream ofs(ws_dir + "/hello.txt"); ofs << "workspace hello content"; }

            phollama::ServerConfig scfg;
            scfg.host = "127.0.0.1";
            scfg.port = 0;
            scfg.enable_local_tools = true;
            scfg.tools_workdir = ws_dir;
            scfg.sessions_dir = tmp_dir + "/http_sessions";
            scfg.skills_dir = tmp_dir + "/skills";
            scfg.enable_skills = true;
            scfg.enable_update_check = false;
            phollama::HttpServer srv(peng, scfg);
            srv.bind_listener();
            std::thread st([&]() { srv.run(); });
            const uint16_t port = srv.bound_port();

            std::string r_sk = fs_http(port, "GET", "/v1/skills");
            CHECK(r_sk.find("200 OK") != std::string::npos && r_sk.find("cpp-reviewer") != std::string::npos);

            std::string r_ws = fs_http(port, "GET", "/v1/workspace/files");
            CHECK(r_ws.find("200 OK") != std::string::npos && r_ws.find("hello.txt") != std::string::npos);

            std::string r_wf = fs_http(port, "GET", "/v1/workspace/file?path=hello.txt");
            CHECK(r_wf.find("200 OK") != std::string::npos && r_wf.find("workspace hello content") != std::string::npos);

            std::string r_sess = fs_http(port, "POST", "/v1/sessions",
                                          R"({"id":"s1","title":"Demo","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b","reasoning":"thought-1","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_current_time","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_1","name":"get_current_time","arguments":"{}","status":"done","content":"{\"iso\":\"2026-01-01T00:00:00Z\"}"}]})");
            CHECK(r_sess.find("200 OK") != std::string::npos && r_sess.find("\"s1\"") != std::string::npos);
            std::string r_sess_get = fs_http(port, "GET", "/v1/sessions/s1");
            CHECK(r_sess_get.find("200 OK") != std::string::npos &&
                  r_sess_get.find("thought-1") != std::string::npos &&
                  r_sess_get.find("get_current_time") != std::string::npos &&
                  r_sess_get.find("call_1") != std::string::npos &&
                  r_sess_get.find("\"status\":\"done\"") != std::string::npos);

            std::string r_br = fs_http(port, "POST", "/v1/sessions/s1/branch", R"({"at_index":0})");
            CHECK(r_br.find("200 OK") != std::string::npos && r_br.find("Branch of Demo") != std::string::npos);

            std::string r_comp = fs_http(port, "POST", "/v1/compact",
                                          R"({"messages":[{"role":"user","content":"old 1"},{"role":"assistant","content":"old 2"},{"role":"user","content":"recent"}],"keep_recent":1,"reasoning_effort":"off"})");
            CHECK(r_comp.find("200 OK") != std::string::npos && r_comp.find("summary") != std::string::npos &&
                  r_comp.find("\"did_compact\":true") != std::string::npos &&
                  r_comp.find("elapsed_ms") != std::string::npos);

            std::string r_comp_sse = fs_http(port, "POST", "/v1/compact",
                                              R"({"messages":[{"role":"user","content":"old 1"},{"role":"assistant","content":"old 2"},{"role":"user","content":"recent"}],"keep_recent":1,"reasoning_effort":"off","stream":true})");
            CHECK(r_comp_sse.find("200 OK") != std::string::npos &&
                  r_comp_sse.find("text/event-stream") != std::string::npos &&
                  r_comp_sse.find("\"type\":\"progress\"") != std::string::npos &&
                  r_comp_sse.find("\"type\":\"done\"") != std::string::npos &&
                  r_comp_sse.find("\"did_compact\":true") != std::string::npos);

            // Repeated compaction must consolidate prior summary into exactly one summary message (never stack duplicates).
            std::string r_comp2 = fs_http(port, "POST", "/v1/compact",
                                          R"({"messages":[{"role":"system","content":"You are helpful."},{"role":"system","content":"[Compacted conversation summary]\nFirst summary"},{"role":"user","content":"turn 2"},{"role":"assistant","content":"reply 2"},{"role":"user","content":"latest"}],"keep_recent":1,"reasoning_effort":"off"})");
            CHECK(r_comp2.find("200 OK") != std::string::npos &&
                  r_comp2.find("\"did_compact\":true") != std::string::npos &&
                  r_comp2.find("You are helpful.") != std::string::npos);
            size_t sum_count = 0, pos = 0;
            const std::string marker = "[Compacted conversation summary]";
            while ((pos = r_comp2.find(marker, pos)) != std::string::npos) {
                ++sum_count;
                pos += marker.size();
            }
            CHECK(sum_count == 1);

            std::string r_img = fs_http(port, "POST", "/v1/images/generations", R"({"prompt":"test"})");
            CHECK(r_img.find("501") != std::string::npos); // unconfigured returns clean 501

            srv.stop();
            st.join();
        }

        std::cout << "  [FeatureSuite] PASS\n";
    }

    // UMA budget-aware MoE auto-streaming, split-GGUF PLE probe, NemotronH profile, and MLX affine-4 -> Q4_1
    {
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        const phollama::ExplicitEngineOptions no_exp{};

        // 1. 17.1 GiB MoE GGUF on 16 GiB RAM -> auto-streams
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h{true, true, true, 0ULL, 12ULL * kGiB};
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, 17ULL * kGiB, 16ULL * kGiB, "nemotron_h_moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
            CHECK(lo.moe_cache_aware);
            CHECK(lo.lazy_mode == "on");
            CHECK(lo.n_batch == 256);
            CHECK(lo.moe_cache_mib == 4096);
        }

        // 1b. Dense-aware moe_cache_mib scales up safely on 16 GiB RAM when moe_weight_bytes is known
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h{true, true, true, 0ULL, 13ULL * kGiB, 15ULL * kGiB};
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, 17ULL * kGiB, 16ULL * kGiB, "nemotron_h_moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
            CHECK(lo.moe_cache_mib > 4096);
            CHECK(lo.moe_cache_mib <= 9472);
        }

        // 2. 17.8 GiB 4-bit MLX SafeTensors MoE on 16 GiB RAM -> auto-streams; on 32 GiB RAM -> stays GPU-resident
        {
            phollama::EngineLoadOptions lo16;
            phollama::SmartLoadModelHints h16{true, true, true, 0ULL, 12ULL * kGiB};
            auto tr16 = phollama::apply_smart_load_defaults(
                lo16, no_exp, phollama::ModelFormat::SafeTensors, true, 18ULL * kGiB, 16ULL * kGiB, "nemotron_h_moe", h16);
            CHECK(tr16.applied);
            CHECK(lo16.cpu_moe);
            CHECK(lo16.dense_quant == "none");

            phollama::EngineLoadOptions lo32;
            phollama::SmartLoadModelHints h32{true, true, true, 0ULL, 24ULL * kGiB};
            (void)phollama::apply_smart_load_defaults(
                lo32, no_exp, phollama::ModelFormat::SafeTensors, true, 18ULL * kGiB, 32ULL * kGiB, "nemotron_h_moe", h32);
            CHECK(!lo32.cpu_moe);
        }

        // 3. 43.9 GiB split Qwen4 (21.8 GiB PLE) on 16 GiB vs 32 GiB RAM
        {
            phollama::EngineLoadOptions lo16;
            phollama::SmartLoadModelHints h16{true, true, true, 22ULL * kGiB, 12ULL * kGiB};
            (void)phollama::apply_smart_load_defaults(
                lo16, no_exp, phollama::ModelFormat::Gguf, false, 44ULL * kGiB, 16ULL * kGiB, "qwen4exp", h16);
            CHECK(lo16.cpu_moe);
            CHECK(lo16.lazy_mode == "on");

            phollama::EngineLoadOptions lo32;
            phollama::SmartLoadModelHints h32{true, true, true, 22ULL * kGiB, 25ULL * kGiB};
            (void)phollama::apply_smart_load_defaults(
                lo32, no_exp, phollama::ModelFormat::Gguf, false, 44ULL * kGiB, 32ULL * kGiB, "qwen4exp", h32);
            CHECK(!lo32.cpu_moe);
            CHECK(lo32.lazy_mode == "on");
        }

        // 4. Split-GGUF 2-shard synthetic probe detects Shard 2 per_layer_token_embd.weight
        {
            const std::string sdir = tmp_dir + "/split_ple_probe";
            std::filesystem::create_directories(sdir);
            auto wstr = [](std::ofstream& o, const std::string& s) {
                uint64_t l = s.size();
                o.write(reinterpret_cast<const char*>(&l), 8);
                o.write(s.data(), static_cast<std::streamsize>(l));
            };
            auto write_shard = [&](const std::string& p, const std::string& tname, uint64_t d0, uint64_t d1, uint32_t gtype) {
                std::ofstream o(p, std::ios::binary);
                const uint32_t magic = 0x46554747u, ver = 3;
                const uint64_t tc = 1, kc = 1;
                o.write(reinterpret_cast<const char*>(&magic), 4);
                o.write(reinterpret_cast<const char*>(&ver), 4);
                o.write(reinterpret_cast<const char*>(&tc), 8);
                o.write(reinterpret_cast<const char*>(&kc), 8);
                wstr(o, "general.architecture");
                const uint32_t vt = 8;
                o.write(reinterpret_cast<const char*>(&vt), 4);
                wstr(o, "qwen4exp");
                wstr(o, tname);
                const uint32_t nd = 2;
                o.write(reinterpret_cast<const char*>(&nd), 4);
                o.write(reinterpret_cast<const char*>(&d0), 8);
                o.write(reinterpret_cast<const char*>(&d1), 8);
                o.write(reinterpret_cast<const char*>(&gtype), 4);
                const uint64_t off = 0;
                o.write(reinterpret_cast<const char*>(&off), 8);
            };
            const std::string s1 = sdir + "/model-00001-of-00002.gguf";
            const std::string s2 = sdir + "/model-00002-of-00002.gguf";
            write_shard(s1, "blk.0.ffn_up_exps.weight", 64, 64, 40);
            write_shard(s2, "per_layer_token_embd.weight", 256, 1024, 30); // BF16: 524288 bytes
            const auto pm = phollama::probe_model_metadata(s1);
            auto it_moe = pm.extra_details.find("is_moe");
            CHECK(it_moe != pm.extra_details.end() && it_moe->second.as_bool(false));
            auto it_ple = pm.extra_details.find("ple_weight_bytes");
            CHECK(it_ple != pm.extra_details.end() && it_ple->second.as_int(0) == 524288);
        }

        // 5. repack_mlx_affine4_to_q4_1 bit-exact round-trip
        {
            const size_t n_rows = 2, n_cols = 64, gs = 64;
            std::vector<uint32_t> pk(n_rows * (n_cols / 8));
            for (size_t i = 0; i < pk.size(); ++i) {
                pk[i] = static_cast<uint32_t>((i * 0x13579BDFu) ^ 0xA5A55A5Au);
            }
            // Exact F16 values stored directly (is_bf16 = false)
            std::vector<uint16_t> sc = {0x3C00u, 0x3800u}; // 1.0, 0.5
            std::vector<uint16_t> bi = {0xC000u, 0x3400u}; // -2.0, 0.25
            std::vector<uint8_t> out(n_rows * (n_cols / 32) * 20, 0);
            phollama::repack_mlx_affine4_to_q4_1(
                reinterpret_cast<const uint8_t*>(pk.data()),
                reinterpret_cast<const uint8_t*>(sc.data()),
                reinterpret_cast<const uint8_t*>(bi.data()),
                out.data(), n_rows, n_cols, gs, false);
            for (size_t r = 0; r < n_rows; ++r) {
                for (size_t b = 0; b < n_cols / 32; ++b) {
                    const uint8_t* blk = out.data() + (r * (n_cols / 32) + b) * 20;
                    uint16_t d = 0, m = 0;
                    std::memcpy(&d, blk, 2);
                    std::memcpy(&m, blk + 2, 2);
                    CHECK(d == sc[r]);
                    CHECK(m == bi[r]);
                    const uint8_t* qs = blk + 4;
                    for (size_t i = 0; i < 32; ++i) {
                        const size_t col = b * 32 + i;
                        const uint32_t orig = (pk[r * (n_cols / 8) + col / 8] >> ((col % 8) * 4)) & 0xFu;
                        const uint32_t got = (i < 16) ? (qs[i] & 0xFu) : ((qs[i - 16] >> 4) & 0xFu);
                        CHECK(got == orig);
                    }
                }
            }
        }

        // 6. NemotronHConvertProfile detection and KV generation
        {
            const auto cfg = phollama::JsonValue::parse(R"({
                "architectures": ["NemotronHForCausalLM"],
                "model_type": "nemotron_h",
                "hidden_size": 2688,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "intermediate_size": 1856,
                "moe_intermediate_size": 1856,
                "moe_shared_expert_intermediate_size": 3712,
                "n_routed_experts": 128,
                "num_experts_per_tok": 6,
                "n_group": 1,
                "topk_group": 1,
                "n_groups": 8,
                "mamba_num_heads": 64,
                "mamba_head_dim": 64,
                "ssm_state_size": 128,
                "conv_kernel": 4,
                "hybrid_override_pattern": "ME*E"
            })");
            CHECK(phollama::resolve_convert_arch_name(cfg, phollama::JsonValue::parse("{}")) == "nemotron_h_moe");
            const auto& prof = phollama::get_model_convert_profile("nemotron_h_moe");
            CHECK(prof.tokenizer_pre_name(false) == "tekken");
            CHECK(prof.norm_plus_one_policy() == phollama::NormPlusOnePolicy::Never);
            CHECK(prof.extra_embed_tensor_name() == "embeddings.weight");
            phollama::ConvertLayerTailMapping gm;
            CHECK(prof.lookup_custom_global_tensor("norm_f.weight", false, gm));
            CHECK(std::string_view(gm.gguf_suffix) == "output_norm.weight");
        }

        std::cout << "  [UmaMoeNemotronH] PASS\n";
    }

    // Dinkelbach fractional-programming depth selection & right-censored Kaplan-Meier update invariants
    {
        auto solve_dinkelbach = [](const std::array<double, 16>& acc, double td, double t0, double c_rel, uint32_t k_lim) {
            double best_rate = 1.0 / t0;
            double best_spec = -1.0;
            uint32_t k_star = 1u;
            double surv = 1.0;
            double exp_toks = 1.0;
            for (uint32_t k = 1u; k <= k_lim; ++k) {
                surv *= std::clamp(acc[k - 1u], 0.02, 0.98);
                exp_toks += surv;
                const double rate_k = exp_toks / (td + t0 * (1.0 + c_rel * static_cast<double>(k)));
                if (rate_k > best_spec) {
                    best_spec = rate_k;
                    k_star = k;
                }
                if (rate_k > best_rate) {
                    best_rate = rate_k;
                }
            }
            return std::pair<uint32_t, double>{k_star, std::clamp(best_rate * (c_rel * t0), 0.12, 0.65)};
        };

        std::array<double, 16> high_acc;
        high_acc.fill(0.88);
        const auto [k_hi, tau_hi] = solve_dinkelbach(high_acc, 2.0, 25.0, 0.13, 7u);
        CHECK(k_hi >= 5u);
        CHECK(tau_hi >= 0.12 && tau_hi <= 0.65);

        std::array<double, 16> low_acc;
        low_acc.fill(0.20);
        const auto [k_lo, tau_lo] = solve_dinkelbach(low_acc, 2.0, 40.0, 0.34, 5u);
        CHECK(k_lo == 1u);
        CHECK(tau_lo >= 0.12 && tau_lo <= 0.65);

        // Right-censored KM update must leave untested depths j > accepted_in_step untouched
        std::array<double, 16> km = {0.68, 0.54, 0.44, 0.36, 0.30, 0.25, 0.22, 0.20,
                                     0.18, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10};
        const auto km_before = km;
        const size_t m = 5u;
        const size_t accepted = 1u;
        for (size_t j = 0; j < m; ++j) {
            if (j < accepted) {
                km[j] = std::clamp(0.85 * km[j] + 0.15 * 1.0, 0.02, 0.98);
            } else {
                km[j] = std::clamp(0.85 * km[j] + 0.15 * 0.0, 0.02, 0.98);
                break;
            }
        }
        CHECK(km[0] > km_before[0]);
        CHECK(km[1] < km_before[1]);
        for (size_t j = 2u; j < 16u; ++j) {
            CHECK(km[j] == km_before[j]);
        }
        std::cout << "  [DinkelbachDFlash2] PASS\n";
    }

    // [NeonMlxAffine4Repack] Byte-exactness check for NEON repack_mlx_affine4_to_q4_1
    {
        for (size_t group_size : {size_t(32), size_t(64), size_t(128)}) {
            const size_t n_rows = 64;
            const size_t n_cols = 256;
            const size_t n_blocks = n_cols / 32;
            const size_t blocks_per_group = group_size / 32;
            const size_t src_pk_row = (n_cols / 8) * 4;
            const size_t src_sc_row = (n_cols / group_size) * 2;
            const size_t dst_row = n_blocks * 20;

            std::vector<uint8_t> pk(n_rows * src_pk_row);
            std::vector<uint8_t> sc(n_rows * src_sc_row);
            std::vector<uint8_t> bi(n_rows * src_sc_row);
            uint32_t rng = 0x13579BDFu ^ static_cast<uint32_t>(group_size);
            auto next_u8 = [&]() -> uint8_t {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                return static_cast<uint8_t>(rng & 0xFFu);
            };
            for (auto& v : pk) v = next_u8();
            for (auto& v : sc) v = next_u8();
            for (auto& v : bi) v = next_u8();

            std::vector<uint8_t> out(n_rows * dst_row, 0xAAu);
            std::vector<uint8_t> ref(n_rows * dst_row, 0x55u);
            phollama::repack_mlx_affine4_to_q4_1(pk.data(), sc.data(), bi.data(),
                                                 out.data(), n_rows, n_cols, group_size, false);
            for (size_t r = 0; r < n_rows; ++r) {
                const uint8_t* pr = pk.data() + r * src_pk_row;
                const uint8_t* sr = sc.data() + r * src_sc_row;
                const uint8_t* br = bi.data() + r * src_sc_row;
                uint8_t* dr = ref.data() + r * dst_row;
                for (size_t b = 0; b < n_blocks; ++b) {
                    const size_t g = b / blocks_per_group;
                    std::memcpy(dr + b * 20 + 0, sr + g * 2, 2);
                    std::memcpy(dr + b * 20 + 2, br + g * 2, 2);
                    uint32_t w[4];
                    std::memcpy(w, pr + b * 16, 16);
                    uint8_t* qs = dr + b * 20 + 4;
                    for (int j = 0; j < 8; ++j) {
                        qs[j] = static_cast<uint8_t>(((w[0] >> (j * 4)) & 0xFu) |
                                                     (((w[2] >> (j * 4)) & 0xFu) << 4));
                        qs[8 + j] = static_cast<uint8_t>(((w[1] >> (j * 4)) & 0xFu) |
                                                         (((w[3] >> (j * 4)) & 0xFu) << 4));
                    }
                }
            }
            CHECK(out == ref);
        }
        std::cout << "  [NeonMlxAffine4Repack] PASS\n";
    }

    // [NemoChonkGgufFix] Verify MXFP8 UE8M0 GGUF promotion, 16GB 192k UMA budgeting, MTP-only filtering, and catalog
    {
        namespace fs = std::filesystem;
        const std::string nc_dir = tmp_dir + "/nemochonk_gguf_fix";
        fs::create_directories(nc_dir);

        // 1. Catalog lookup for mistral-5-nano / iq2_xss
        const std::string resolved_nc = phollama::resolve_model_alias_for_provider("mistral-5-nano", "auto");
        CHECK(resolved_nc == "hf:magnitudedev/NemoChonk-Nano-95B-A7B-Preview-GGUF:IQ2_XXS");
        const std::string resolved_xss = phollama::resolve_model_alias_for_provider("mistral-5-nano:iq2_xss", "auto");
        CHECK(resolved_xss == "hf:magnitudedev/NemoChonk-Nano-95B-A7B-Preview-GGUF:IQ2_XXS");

        // 2. Smart defaults: 16 GiB RAM + 27.66 GiB nemochonk GGUF + 192k ctx
        {
            const uint64_t giB = 1024ULL * 1024ULL * 1024ULL;
            const uint64_t miB = 1024ULL * 1024ULL;
            phollama::EngineLoadOptions lo;
            lo.context_size = 196608u;
            phollama::ExplicitEngineOptions eo;
            eo.context_size = true;
            phollama::SmartLoadModelHints hints;
            hints.has_moe_info = true;
            hints.is_moe = true;
            hints.moe_weight_bytes = static_cast<uint64_t>(21.656 * static_cast<double>(giB));
            hints.kv_q8_bytes_per_token = 5440ULL; // 8 MQA layers (K+V 256) + 8 idx (128) in q8_0
            hints.avail_ram_bytes = 12ULL * giB;

            const auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::Gguf, false,
                static_cast<uint64_t>(27.658 * static_cast<double>(giB)),
                16ULL * giB, "nemochonk", hints);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe == true);
            CHECK(lo.enable_mtp == false);
            CHECK(lo.cache_type_k == "q8_0");
            CHECK(lo.cache_type_v == "q8_0");
            CHECK(lo.moe_cache_mib >= 512u);
            CHECK(lo.moe_cache_mib <= 10240u);
            CHECK(lo.moe_cache_mib * miB <= 16ULL * giB);

            // Explicit enable_mtp must stay untouched even on 16GB RAM
            phollama::EngineLoadOptions lo_exp;
            lo_exp.context_size = 196608u;
            lo_exp.enable_mtp = true;
            phollama::ExplicitEngineOptions eo_exp;
            eo_exp.context_size = true;
            eo_exp.enable_mtp = true;
            phollama::apply_smart_load_defaults(
                lo_exp, eo_exp, phollama::ModelFormat::Gguf, false,
                static_cast<uint64_t>(27.658 * static_cast<double>(giB)),
                16ULL * giB, "nemochonk", hints);
            CHECK(lo_exp.enable_mtp == true);
        }

        // 3. Synthetic GGUF helper
        auto write_gguf_str = [](std::string& out, const std::string& s) {
            uint64_t n = s.size();
            out.append(reinterpret_cast<const char*>(&n), 8);
            out.append(s);
        };
        auto append_u32 = [](std::string& out, uint32_t v) {
            out.append(reinterpret_cast<const char*>(&v), 4);
        };
        auto append_u64 = [](std::string& out, uint64_t v) {
            out.append(reinterpret_cast<const char*>(&v), 8);
        };
        auto append_f32 = [](std::string& out, float v) {
            out.append(reinterpret_cast<const char*>(&v), 4);
        };
        auto append_bool = [](std::string& out, bool v) {
            uint8_t b = v ? 1u : 0u;
            out.append(reinterpret_cast<const char*>(&b), 1);
        };

#if defined(PHOLLAMA_HAS_LLAMACPP)
        // 3a. MTP-only standalone GGUF detection and ModelRegistry::scan_directory filtering
        {
            const std::string mtp_path = nc_dir + "/NemoChonk-Nano-95B-A7B-Preview-MTP.gguf";
            std::string buf;
            buf.append("GGUF", 4);
            append_u32(buf, 3); // version
            append_u64(buf, 1); // n_tensors
            append_u64(buf, 4); // n_kv

            write_gguf_str(buf, "general.architecture"); append_u32(buf, 8); write_gguf_str(buf, "nemochonk");
            write_gguf_str(buf, "nemochonk.block_count"); append_u32(buf, 4); append_u32(buf, 41);
            write_gguf_str(buf, "nemochonk.nextn_predict_layers"); append_u32(buf, 4); append_u32(buf, 1);
            write_gguf_str(buf, "nemochonk.nextn_shared_target_tensors"); append_u32(buf, 7); append_bool(buf, true);

            write_gguf_str(buf, "blk.40.exp_probs_b.bias");
            append_u32(buf, 1); append_u64(buf, 4); append_u32(buf, 0); append_u64(buf, 0);
            while ((buf.size() % 32) != 0) buf.push_back('\0');
            buf.append(16, '\0');

            std::ofstream ofs(mtp_path, std::ios::binary | std::ios::trunc);
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            ofs.close();

            const auto pm = phollama::probe_model_metadata(mtp_path);
            CHECK(pm.architecture == "nemochonk");
            CHECK(pm.extra_details.count("is_mtp_only_draft") &&
                  pm.extra_details.at("is_mtp_only_draft").as_bool(false) == true);

            phollama::ModelRegistry reg(phollama::EngineLoadOptions{});
            CHECK(reg.scan_directory(nc_dir, false) == 0);
        }

        // 3b. UMA dense GPU budget with cpu_moe=true and load_mtp=false on 41-block MoE GGUF
        {
            const std::string bud_path = nc_dir + "/nemochonk_budget_test.gguf";
            std::string buf;
            buf.append("GGUF", 4);
            append_u32(buf, 3);
            const uint64_t n_tensors = 3;
            append_u64(buf, n_tensors);
            append_u64(buf, 7);
            write_gguf_str(buf, "general.architecture"); append_u32(buf, 8); write_gguf_str(buf, "nemochonk");
            write_gguf_str(buf, "nemochonk.block_count"); append_u32(buf, 4); append_u32(buf, 41);
            write_gguf_str(buf, "nemochonk.nextn_predict_layers"); append_u32(buf, 4); append_u32(buf, 1);
            write_gguf_str(buf, "nemochonk.embedding_length"); append_u32(buf, 4); append_u32(buf, 3072);
            write_gguf_str(buf, "nemochonk.attention.head_count"); append_u32(buf, 4); append_u32(buf, 16);
            write_gguf_str(buf, "nemochonk.attention.head_count_kv"); append_u32(buf, 4); append_u32(buf, 1);
            write_gguf_str(buf, "nemochonk.expert_count"); append_u32(buf, 4); append_u32(buf, 512);

            // Large blk.0 routed expert (would exceed 12 GiB if counted) + small blk.0 dense + blk.40 MTP
            const uint64_t off_norm = 4096ULL * 1024ULL * 1024ULL * 4ULL;
            const uint64_t off_mtp = off_norm + 3072ULL * 4ULL;
            write_gguf_str(buf, "blk.0.ffn_up_exps.weight");
            append_u32(buf, 2); append_u64(buf, 4096); append_u64(buf, 1024 * 1024); append_u32(buf, 0); append_u64(buf, 0);
            write_gguf_str(buf, "blk.0.attn_norm.weight");
            append_u32(buf, 1); append_u64(buf, 3072); append_u32(buf, 0); append_u64(buf, off_norm);
            write_gguf_str(buf, "blk.40.ffn_up_exps.weight");
            append_u32(buf, 2); append_u64(buf, 4096); append_u64(buf, 512 * 1024); append_u32(buf, 0); append_u64(buf, off_mtp);
            while ((buf.size() % 32) != 0) buf.push_back('\0');

            std::ofstream ofs(bud_path, std::ios::binary | std::ios::trunc);
            ofs.write(buf.data(), static_cast<std::streamsize>(buf.size()));
            ofs.close();

            phollama::UmaDenseBudgetRequest req;
            req.enabled = true;
            req.gpu_working_set_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
            req.avail_ram_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
            req.context_size = 4096u;
            req.cpu_moe = true;
            req.load_mtp = false;
            const auto bres = phollama::compute_uma_dense_gpu_layers_for_gguf_file(bud_path, req);
            CHECK(!bres.capped);
            CHECK(bres.total_block_count == 40u);
            CHECK(bres.gpu_layers == 999);
            CHECK(bres.gpu_offloadable_bytes == 3072ULL * 4ULL);
        }

        // 3c. Minimal runnable Llama GGUF with Block-32 UE8M0 MXFP8 (.weight F8_E4M3 + .scale I8) + operand_recipe
        {
            const std::string mxfp8_path = nc_dir + "/mini_mxfp8_ue8m0.gguf";
            constexpr int64_t D = 32;
            constexpr int64_t V = 261;
            constexpr int64_t FF = 32;
            // Encode 1.0 in FP8 E4M3 = 0x38, and scale 2^0 in UE8M0 = 127
            auto make_f32_vec = [](size_t n, float v) {
                std::vector<float> vec(n, v);
                return vec;
            };
            std::vector<uint8_t> fp8_1(static_cast<size_t>(D * D), 0x38u); // 1.0
            std::vector<uint8_t> ue8m0_1(static_cast<size_t>((D / 32) * D), 127u); // 2^0 = 1.0
            // Distinct scale on row 1 of attn_k.scale: 128 (2^1 = 2.0)
            std::vector<uint8_t> fp8_k = fp8_1;
            std::vector<uint8_t> ue8m0_k = ue8m0_1;
            ue8m0_k[1] = 128u;
            auto f32_ones_d = make_f32_vec(D, 1.0f);
            auto f32_emb = make_f32_vec(static_cast<size_t>(D * V), 0.125f);
            auto f32_ff = make_f32_vec(static_cast<size_t>(D * FF), 0.03125f);
            // Make token 2 logit slightly larger via output.weight
            auto f32_out = make_f32_vec(static_cast<size_t>(D * V), 0.05f);
            for (int64_t c = 0; c < D; ++c) f32_out[2 * D + c] = 0.25f;

            struct TensorSpec {
                std::string name;
                std::vector<uint64_t> dims;
                uint32_t type;
                const void* data;
                size_t nbytes;
                uint64_t offset;
            };
            std::vector<TensorSpec> ts = {
                {"token_embd.weight", {D, V}, 0, f32_emb.data(), f32_emb.size() * 4, 0},
                {"output_norm.weight", {D}, 0, f32_ones_d.data(), f32_ones_d.size() * 4, 0},
                {"output.weight", {D, V}, 0, f32_out.data(), f32_out.size() * 4, 0},
                {"blk.0.attn_norm.weight", {D}, 0, f32_ones_d.data(), f32_ones_d.size() * 4, 0},
                {"blk.0.attn_q.weight", {D, D}, 43, fp8_1.data(), fp8_1.size(), 0},
                {"blk.0.attn_q.scale", {D / 32, D}, 24, ue8m0_1.data(), ue8m0_1.size(), 0},
                {"blk.0.attn_k.weight", {D, D}, 43, fp8_k.data(), fp8_k.size(), 0},
                {"blk.0.attn_k.scale", {D / 32, D}, 24, ue8m0_k.data(), ue8m0_k.size(), 0},
                {"blk.0.attn_v.weight", {D, D}, 43, fp8_1.data(), fp8_1.size(), 0},
                {"blk.0.attn_v.scale", {D / 32, D}, 24, ue8m0_1.data(), ue8m0_1.size(), 0},
                {"blk.0.attn_output.weight", {D, D}, 43, fp8_1.data(), fp8_1.size(), 0},
                {"blk.0.attn_output.scale", {D / 32, D}, 24, ue8m0_1.data(), ue8m0_1.size(), 0},
                {"blk.0.ffn_norm.weight", {D}, 0, f32_ones_d.data(), f32_ones_d.size() * 4, 0},
                {"blk.0.ffn_gate.weight", {D, FF}, 0, f32_ff.data(), f32_ff.size() * 4, 0},
                {"blk.0.ffn_up.weight", {D, FF}, 0, f32_ff.data(), f32_ff.size() * 4, 0},
                {"blk.0.ffn_down.weight", {FF, D}, 0, f32_ff.data(), f32_ff.size() * 4, 0},
            };
            uint64_t cur_off = 0;
            for (auto& t : ts) {
                t.offset = cur_off;
                cur_off += ((t.nbytes + 31ULL) & ~31ULL);
            }

            std::string hdr;
            hdr.append("GGUF", 4);
            append_u32(hdr, 3);
            append_u64(hdr, ts.size());
            append_u64(hdr, 19);
            write_gguf_str(hdr, "general.architecture"); append_u32(hdr, 8); write_gguf_str(hdr, "llama");
            write_gguf_str(hdr, "general.name"); append_u32(hdr, 8); write_gguf_str(hdr, "mini_mxfp8");
            write_gguf_str(hdr, "magnitude.scale_encoding"); append_u32(hdr, 8); write_gguf_str(hdr, "ue8m0");
            write_gguf_str(hdr, "llama.operand_recipe.version"); append_u32(hdr, 4); append_u32(hdr, 1);
            write_gguf_str(hdr, "llama.operand_recipe.recipes"); append_u32(hdr, 9); append_u32(hdr, 8); append_u64(hdr, 1);
            write_gguf_str(hdr, "mxfp8_e4m3_b32_ue8m0_nearest");
            write_gguf_str(hdr, "llama.block_count"); append_u32(hdr, 4); append_u32(hdr, 1);
            write_gguf_str(hdr, "llama.context_length"); append_u32(hdr, 4); append_u32(hdr, 64);
            write_gguf_str(hdr, "llama.embedding_length"); append_u32(hdr, 4); append_u32(hdr, D);
            write_gguf_str(hdr, "llama.feed_forward_length"); append_u32(hdr, 4); append_u32(hdr, FF);
            write_gguf_str(hdr, "llama.attention.head_count"); append_u32(hdr, 4); append_u32(hdr, 1);
            write_gguf_str(hdr, "llama.attention.head_count_kv"); append_u32(hdr, 4); append_u32(hdr, 1);
            write_gguf_str(hdr, "llama.attention.layer_norm_rms_epsilon"); append_u32(hdr, 6); append_f32(hdr, 1e-5f);
            write_gguf_str(hdr, "tokenizer.ggml.model"); append_u32(hdr, 8); write_gguf_str(hdr, "llama");
            write_gguf_str(hdr, "tokenizer.ggml.tokens"); append_u32(hdr, 9); append_u32(hdr, 8); append_u64(hdr, V);
            write_gguf_str(hdr, "<unk>");
            write_gguf_str(hdr, "<s>");
            write_gguf_str(hdr, "</s>");
            write_gguf_str(hdr, "<|im_end|>");
            write_gguf_str(hdr, "\xE2\x96\x81");
            for (uint32_t b = 0; b < 256; ++b) {
                char tbuf[8];
                std::snprintf(tbuf, sizeof(tbuf), "<0x%02X>", b);
                write_gguf_str(hdr, tbuf);
            }
            write_gguf_str(hdr, "tokenizer.ggml.scores"); append_u32(hdr, 9); append_u32(hdr, 6); append_u64(hdr, V);
            for (int64_t k = 0; k < V; ++k) append_f32(hdr, 0.0f);
            write_gguf_str(hdr, "tokenizer.ggml.token_type"); append_u32(hdr, 9); append_u32(hdr, 5); append_u64(hdr, V);
            append_u32(hdr, 2); // <unk>
            append_u32(hdr, 3); // <s>
            append_u32(hdr, 3); // </s>
            append_u32(hdr, 3); // <|im_end|>
            append_u32(hdr, 1); // space marker
            for (uint32_t b = 0; b < 256; ++b) append_u32(hdr, 6); // BYTE
            write_gguf_str(hdr, "tokenizer.ggml.bos_token_id"); append_u32(hdr, 4); append_u32(hdr, 1);
            write_gguf_str(hdr, "tokenizer.ggml.eos_token_id"); append_u32(hdr, 4); append_u32(hdr, 2);
            write_gguf_str(hdr, "tokenizer.ggml.unknown_token_id"); append_u32(hdr, 4); append_u32(hdr, 0);

            for (const auto& t : ts) {
                write_gguf_str(hdr, t.name);
                append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
                for (uint64_t d : t.dims) append_u64(hdr, d);
                append_u32(hdr, t.type);
                append_u64(hdr, t.offset);
            }
            while ((hdr.size() % 32) != 0) hdr.push_back('\0');
            std::ofstream ofs(mxfp8_path, std::ios::binary | std::ios::trunc);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            for (const auto& t : ts) {
                ofs.write(reinterpret_cast<const char*>(t.data), static_cast<std::streamsize>(t.nbytes));
                size_t pad = ((t.nbytes + 31ULL) & ~31ULL) - t.nbytes;
                if (pad > 0) {
                    std::string z(pad, '\0');
                    ofs.write(z.data(), static_cast<std::streamsize>(pad));
                }
            }
            ofs.close();

            // Verify both Metal/default and CPU loads produce identical finite logits
            std::vector<float> logits_cpu, logits_gpu;
            {
                phollama::EngineLoadOptions lo;
                lo.context_size = 32;
                lo.n_parallel = 1;
                lo.n_gpu_layers = 0;
                lo.enable_mtp = false;
                phollama::LlamaEngine eng_cpu(mxfp8_path, lo);
                std::vector<uint32_t> prompt = {1u, 5u + 'a'};
                CHECK(eng_cpu.eval_next_logits(prompt, logits_cpu));
                CHECK(logits_cpu.size() == V);
                for (float x : logits_cpu) CHECK(std::isfinite(x));
                CHECK(logits_cpu[2] > logits_cpu[0]);
            }
            {
                phollama::EngineLoadOptions lo;
                lo.context_size = 32;
                lo.n_parallel = 1;
                lo.n_gpu_layers = 99;
                lo.enable_mtp = false;
                phollama::LlamaEngine eng_gpu(mxfp8_path, lo);
                std::vector<uint32_t> prompt = {1u, 5u + 'a'};
                CHECK(eng_gpu.eval_next_logits(prompt, logits_gpu));
                CHECK(logits_gpu.size() == V);
                for (size_t i = 0; i < V; ++i) {
                    CHECK(std::isfinite(logits_gpu[i]));
                    CHECK(std::fabs(logits_gpu[i] - logits_cpu[i]) < 1e-2f);
                }
            }
        }
#endif
        std::cout << "  [NemoChonkGgufFix] PASS\n";
    }

    // Computer Use shared library, safety FSM, PNG codec, coordinates, MCP server, and non-vision fallback.
    {
        namespace cu = phollama::computer_use;

        // 1. PNG encode -> decode pixel-exact round-trip + box downscale + crosshair bounds
        cu::RgbaImage src;
        src.width = 48;
        src.height = 36;
        src.pixels.resize(static_cast<size_t>(src.width) * static_cast<size_t>(src.height) * 4u);
        for (int y = 0; y < src.height; ++y) {
            for (int x = 0; x < src.width; ++x) {
                size_t off = (static_cast<size_t>(y) * static_cast<size_t>(src.width) + static_cast<size_t>(x)) * 4u;
                src.pixels[off + 0] = static_cast<uint8_t>((x * 5 + y * 3) & 0xFF);
                src.pixels[off + 1] = static_cast<uint8_t>((x * 2 + y * 7) & 0xFF);
                src.pixels[off + 2] = static_cast<uint8_t>((x * 11 ^ y * 13) & 0xFF);
                src.pixels[off + 3] = 255;
            }
        }
        auto png = cu::encode_rgba_to_png(src);
        CHECK(png.size() > 33);
        cu::RgbaImage dec;
        std::string derr;
        CHECK(cu::decode_png_to_rgba(png.data(), png.size(), dec, derr));
        CHECK(dec.width == src.width && dec.height == src.height);
        CHECK(dec.pixels == src.pixels);

        cu::RgbaImage down = cu::downscale_rgba_box(src, 24);
        CHECK(down.width == 24 && down.height == 18);
        cu::draw_cursor_crosshair(down, 0, 0);
        cu::draw_cursor_crosshair(down, 23, 17);
        cu::draw_cursor_crosshair(down, -10, 999); // safe no-op

        // 2. Multi-monitor and Retina coordinate mapping invariants (INV-C1..C3)
        cu::ScreenshotViewport vp_neg{true, 1, -1920, -1080, 1920, 1080, 1280, 720};
        auto p0 = cu::map_to_os_point(0, 0, "image", vp_neg);
        CHECK(p0.x == -1920 && p0.y == -1080);
        auto p1 = cu::map_to_os_point(1279, 719, "image", vp_neg);
        CHECK(p1.x == -1 && p1.y == -1);
        auto p_nan = cu::map_to_os_point(std::numeric_limits<double>::quiet_NaN(),
                                         std::numeric_limits<double>::infinity(),
                                         "normalized_1000", vp_neg);
        CHECK(p_nan.x >= -1920 && p_nan.x <= -1 && p_nan.y >= -1080 && p_nan.y <= -1);
        auto p_oob = cu::map_to_os_point(99999, -99999, "screen", vp_neg);
        CHECK(p_oob.x == -1 && p_oob.y == -1080);
        auto r_img = cu::project_screen_rect_to_image({-960, -540, 100, 50}, vp_neg);
        CHECK(r_img.x >= 0 && r_img.y >= 0 && r_img.x + r_img.width <= 1280 && r_img.y + r_img.height <= 720);
        auto r_n = cu::project_screen_rect_to_norm1000({-960, -540, 192, 108}, vp_neg);
        CHECK(r_n.x >= 490 && r_n.x <= 510 && r_n.y >= 490 && r_n.y <= 510);

        // 3. Safety FSM: emergency stop blocks mutating calls while read-only status succeeds
        cu::ComputerUseConfig ccfg;
        ccfg.halt_sentinel_path = tmp_dir + "/test_cu.halt";
        cu::ComputerUseDriver drv(ccfg);
        drv.trigger_emergency_stop("unit test halt");
        CHECK(drv.is_emergency_halted());
        auto st_halted = drv.execute_tool("computer_inspect", phollama::JsonValue::parse(R"({"action":"status"})"));
        CHECK(st_halted.ok);
        CHECK(st_halted.content.find("\"emergency_halted\": true") != std::string::npos);
        auto blocked_click = drv.execute_tool("computer", phollama::JsonValue::parse(R"({"action":"left_click","coordinate":[10,10]})"));
        CHECK(!blocked_click.ok);
        CHECK(blocked_click.error.find("emergency stop") != std::string::npos);
        auto resumed = drv.execute_tool("computer", phollama::JsonValue::parse(R"({"action":"resume"})"));
        CHECK(resumed.ok);
        CHECK(!drv.is_emergency_halted());

        // 4. MCP server JSON-RPC: default 8 tools, --computer-use 10 tools, --computer-use-only 2 tools
        {
            phollama::McpServerCliConfig m_def;
            phollama::JsonValue resp;
            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":1,"method":"tools/list"})"), m_def, resp));
            CHECK(resp.at_or_null("result").at_or_null("tools").as_array().size() == 8);

            phollama::McpServerCliConfig m_cu;
            m_cu.enable_computer_use = true;
            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})"), m_cu, resp));
            CHECK(resp.at_or_null("result").at_or_null("tools").as_array().size() == 10);

            phollama::McpServerCliConfig m_only;
            m_only.computer_use_only = true;
            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":3,"method":"tools/list"})"), m_only, resp));
            const auto& tarr = resp.at_or_null("result").at_or_null("tools").as_array();
            CHECK(tarr.size() == 2);
            CHECK(tarr[0].at_or_null("name").as_string() == "computer_inspect");
            CHECK(tarr[0].at_or_null("annotations").at_or_null("readOnlyHint").as_bool(false) == true);
            CHECK(tarr[1].at_or_null("name").as_string() == "computer");
            CHECK(tarr[1].at_or_null("annotations").at_or_null("destructiveHint").as_bool(false) == true);

            CHECK(phollama::handle_mcp_jsonrpc_message(
                phollama::JsonValue::parse(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"computer_inspect","arguments":{"action":"status"}}})"),
                m_only, resp));
            CHECK(!resp.at_or_null("result").at_or_null("isError").as_bool(true));
        }

        // 5. Connect snippet exposes computer-use-mcp
        {
            phollama::ConnectOptions copts;
            bool found_cu_mcp = false;
            for (const auto& t : phollama::list_connect_tools(copts)) {
                if (t.id == "computer-use-mcp") found_cu_mcp = true;
            }
            CHECK(found_cu_mcp);
        }

        // 6. ToolRuntime speculatable check excludes computer_use tools
        {
            phollama::ServerConfig scfg;
            scfg.enable_computer_use = true;
            phollama::ToolRuntime tr(scfg);
            CHECK(!tr.is_speculatable_readonly_tool("computer_inspect"));
            CHECK(!tr.is_speculatable_readonly_tool("computer"));
            auto tj = tr.list_tools_json();
            CHECK(tj.at_or_null("capabilities").at_or_null("computer_use").as_bool(false) == true);
        }

        // 7. End-to-end HTTP checks on temporary PHUF model: /v1/tools/execute, /v1/messages, /v1/responses non-vision tool-image fallback
        {
            std::string cu_phuf = tmp_dir + "/cu_toy.phuf";
            phollama::create_toy_phuf_model(cu_phuf, phollama::DType::F32, 4242);
            phollama::ModelRegistry reg;
            reg.register_model(cu_phuf, "toy");
            phollama::ServerConfig scfg;
            scfg.enable_computer_use = true;
            phollama::HttpServer srv(reg, scfg);

            std::string b64_png = cu::base64_encode_bytes(png.data(), png.size());

            // /v1/tools/execute computer_inspect status
            {
                std::string body = R"({"name":"computer_inspect","arguments":{"action":"status"}})";
                std::string req = "POST /v1/tools/execute HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                std::string resp = http_request_socketpair(srv, req);
                CHECK(resp.find("200 OK") != std::string::npos);
                CHECK(resp.find("\"ok\":true") != std::string::npos || resp.find("\"ok\": true") != std::string::npos);
            }
            // /v1/messages tool_result with image falls back cleanly on non-vision model
            {
                std::string body = R"({"model":"toy","max_tokens":8,"messages":[{"role":"user","content":"Check screen"},{"role":"assistant","content":[{"type":"tool_use","id":"tu1","name":"computer_inspect","input":{"action":"screenshot"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu1","content":[{"type":"text","text":"captured"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + b64_png + R"("}}]}]}]})";
                std::string req = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                std::string resp = http_request_socketpair(srv, req);
                CHECK(resp.find("200 OK") != std::string::npos);
            }
            // /v1/responses computer_call_output with image falls back cleanly on non-vision model
            {
                std::string body = R"({"model":"toy","max_output_tokens":8,"input":[{"role":"user","content":"Check screen"},{"type":"computer_call","call_id":"cc1","action":{"type":"screenshot"}},{"type":"computer_call_output","call_id":"cc1","output":{"type":"input_image","image_url":"data:image/png;base64,)" + b64_png + R"("}}]})";
                std::string req = "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
                                  std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                std::string resp = http_request_socketpair(srv, req);
                CHECK(resp.find("200 OK") != std::string::npos);
            }
        }

        // 8. MCP stdio subprocess round-trip for Phollama mcp-server --computer-use-only
        {
            const std::string bin_path = (argc > 1) ? std::string(argv[1]) : "./build/Phollama";
            int in_p[2] = {-1, -1}, out_p[2] = {-1, -1};
            CHECK(::pipe(in_p) == 0 && ::pipe(out_p) == 0);
            pid_t pid = ::fork();
            CHECK(pid >= 0);
            if (pid == 0) {
                ::dup2(in_p[0], STDIN_FILENO);
                ::dup2(out_p[1], STDOUT_FILENO);
                ::close(in_p[0]); ::close(in_p[1]);
                ::close(out_p[0]); ::close(out_p[1]);
                ::execl(bin_path.c_str(), bin_path.c_str(), "mcp-server", "--computer-use-only", static_cast<char*>(nullptr));
                ::_exit(127);
            }
            ::close(in_p[0]); ::close(out_p[1]);
            std::string reqs =
                "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n"
                "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n";
            CHECK(::write(in_p[1], reqs.data(), reqs.size()) == static_cast<ssize_t>(reqs.size()));
            ::close(in_p[1]);
            std::string out = read_all_fd(out_p[0]);
            ::close(out_p[0]);
            int st = 0;
            ::waitpid(pid, &st, 0);
            CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
            CHECK(out.find("computer_inspect") != std::string::npos);
            CHECK(out.find("\"computer\"") != std::string::npos);
        }

        // 9. McpManager (stdio) + ToolRuntime + POST /v1/tools/execute preserve MCP image blocks verbatim
        {
            std::string b64_png = cu::base64_encode_bytes(png.data(), png.size());
            std::string mock_py = tmp_dir + "/mock_img_mcp.py";
            {
                std::ofstream f(mock_py);
                f << "import json, sys\n";
                f << "B64 = '" << b64_png << "'\n";
                f << "for line in sys.stdin:\n";
                f << "    line = line.strip()\n";
                f << "    if not line: continue\n";
                f << "    msg = json.loads(line)\n";
                f << "    mid = msg.get('id')\n";
                f << "    m = msg.get('method', '')\n";
                f << "    if mid is None or m.startswith('notifications/'): continue\n";
                f << "    if m == 'initialize':\n";
                f << "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'imgmock', 'version': '1.0'}}\n";
                f << "    elif m == 'tools/list':\n";
                f << "        res = {'tools': [{'name': 'snap', 'description': 'returns image', 'inputSchema': {'type': 'object', 'properties': {}}}]}\n";
                f << "    elif m == 'tools/call':\n";
                f << "        res = {'content': [{'type': 'text', 'text': 'snap'}, {'type': 'image', 'mimeType': 'image/png', 'data': B64}], 'isError': False}\n";
                f << "    else:\n";
                f << "        res = {}\n";
                f << "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n')\n";
                f << "    sys.stdout.flush()\n";
            }
            phollama::ServerConfig scfg;
            scfg.enable_mcp = true;
            scfg.enable_mcp_stdio = true;
            scfg.tool_max_output_bytes = 256; // ensure image data is NOT truncated by text cap
            phollama::ToolRuntime tr(scfg);
            phollama::JsonObject add_obj;
            add_obj["id"] = "imgmock";
            add_obj["transport"] = "stdio";
            add_obj["command"] = "python3";
            phollama::JsonArray py_args;
            py_args.emplace_back(mock_py);
            add_obj["args"] = std::move(py_args);
            auto status = tr.add_mcp_server(phollama::JsonValue(std::move(add_obj)));
            CHECK(status.status == "connected");
            auto tres = tr.execute_tool("mcp__imgmock__snap", phollama::JsonValue(phollama::JsonObject{}));
            CHECK(tres.ok);
            CHECK(tres.images.size() == 1);
            CHECK(tres.images[0].mime_type == "image/png");
            CHECK(tres.images[0].data_base64 == b64_png);
        }

        // Batch safety invariant check (INV-S1..S3 preserved across batch sub-actions)
        {
            phollama::computer_use::ComputerUseConfig bcfg;
            bcfg.halt_sentinel_path = tmp_dir + "/cu_batch_test.halt";
            phollama::computer_use::ComputerUseDriver bdrv(bcfg);
            bdrv.reset_emergency_stop();
            bdrv.trigger_emergency_stop("batch halt test");

            phollama::JsonArray bad_acts;
            phollama::JsonObject w0;
            w0["action"] = "wait";
            w0["duration_ms"] = 5;
            bad_acts.emplace_back(w0);
            phollama::JsonObject bargs;
            bargs["action"] = "batch";
            bargs["actions"] = bad_acts;
            bargs["include_screenshot"] = false;
            auto blocked = bdrv.execute_tool("computer", phollama::JsonValue(bargs));
            CHECK(!blocked.ok);
            CHECK(blocked.error.find("Blocked by emergency stop") != std::string::npos);

            bdrv.reset_emergency_stop();
            phollama::JsonArray ok_acts;
            ok_acts.emplace_back(w0);
            phollama::JsonObject s0;
            s0["action"] = "status";
            ok_acts.emplace_back(s0);
            phollama::JsonObject ok_args;
            ok_args["action"] = "batch";
            ok_args["actions"] = std::move(ok_acts);
            ok_args["step_delay_ms"] = 0;
            ok_args["include_screenshot"] = false;
            auto ok_res = bdrv.execute_tool("computer", phollama::JsonValue(std::move(ok_args)));
            CHECK(ok_res.ok);
            auto bj = phollama::JsonValue::parse(ok_res.content);
            CHECK(bj.at_or_null("completed_steps").as_int() == 2);
        }

        // Schema parity check: WebUI DESKTOP_COMPUTER_TOOLS must match C++ computer_control_parameters_schema()
        {
            const std::string& html = phollama::webui_index_html();
            const size_t pos = html.find("const DESKTOP_COMPUTER_TOOLS");
            CHECK(pos != std::string::npos);
            const size_t end_pos = html.find("\n  ];", pos);
            CHECK(end_pos != std::string::npos && end_pos > pos);
            const std::string desktop_block = html.substr(pos, end_pos - pos + 5);
            CHECK(desktop_block.find("'batch'") != std::string::npos);
            CHECK(desktop_block.find("target:") != std::string::npos);
            CHECK(desktop_block.find("actions:") != std::string::npos);
            CHECK(desktop_block.find("step_delay_ms:") != std::string::npos);

            auto cpp_schema = cu::computer_control_parameters_schema();
            const auto& props = cpp_schema.at("properties").as_object();
            CHECK(props.count("target") == 1);
            CHECK(props.count("actions") == 1);
            CHECK(props.count("step_delay_ms") == 1);
        }

        // Real Japanese macOS Sequoia Calculator (計算機) 30-node AX tree resolution test
        {
            auto mk = [](int depth, const char* role, const char* title, const char* desc,
                         const char* value, const char* aid, bool enabled, bool has_b,
                         int x, int y, int w, int h) {
                cu::AxNodeInfo n;
                n.depth = depth;
                n.role = role;
                n.title = title;
                n.description = desc;
                n.value = value;
                n.automation_id = aid;
                n.enabled = enabled;
                n.has_bounds = has_b;
                n.screen_bounds = {x, y, w, h};
                return n;
            };
            std::vector<cu::AxNodeInfo> calc_nodes = {
                mk(0, "AXApplication", "計算機", "", "", "", true, false, 0, 0, 0, 0),
                mk(1, "AXWindow", "計算機", "", "", "main", true, true, -395, 178, 230, 408),
                mk(4, "AXSplitter", "", "", "", "", false, true, -396, 230, 1, 356),
                mk(7, "AXStaticText", "", "フィールドを編集", "自然対数 (, 不適切 )", "", true, true, -219, 265, 44, 38),
                mk(6, "AXButton", "", "削除", "", "Delete", true, true, -385, 311, 48, 48),
                mk(6, "AXButton", "", "消去", "", "Clear", true, true, -331, 311, 48, 48),
                mk(6, "AXButton", "", "パーセント", "", "Percent", true, true, -277, 311, 48, 48),
                mk(6, "AXButton", "", "除算", "", "Divide", true, true, -223, 311, 48, 48),
                mk(6, "AXButton", "", "7", "", "Seven", true, true, -385, 365, 48, 48),
                mk(6, "AXButton", "", "8", "", "Eight", true, true, -331, 365, 48, 48),
                mk(6, "AXButton", "", "9", "", "Nine", true, true, -277, 365, 48, 48),
                mk(6, "AXButton", "", "乗算", "", "Multiply", true, true, -223, 365, 48, 48),
                mk(6, "AXButton", "", "4", "", "Four", true, true, -385, 419, 48, 48),
                mk(6, "AXButton", "", "5", "", "Five", true, true, -331, 419, 48, 48),
                mk(6, "AXButton", "", "6", "", "Six", true, true, -277, 419, 48, 48),
                mk(6, "AXButton", "", "減算", "", "Subtract", true, true, -223, 419, 48, 48),
                mk(6, "AXButton", "", "1", "", "One", true, true, -385, 473, 48, 48),
                mk(6, "AXButton", "", "2", "", "Two", true, true, -331, 473, 48, 48),
                mk(6, "AXButton", "", "3", "", "Three", true, true, -277, 473, 48, 48),
                mk(6, "AXButton", "", "加算", "", "Add", true, true, -223, 473, 48, 48),
                mk(6, "AXButton", "", "記号を変更", "", "Negate", true, true, -385, 527, 48, 48),
                mk(6, "AXButton", "", "0", "", "Zero", true, true, -331, 527, 48, 48),
                mk(6, "AXButton", "", "小数点", "", "Decimal", true, true, -277, 527, 48, 48),
                mk(6, "AXButton", "", "計算実行", "", "Equals", true, true, -223, 527, 48, 48),
                mk(2, "AXToolbar", "", "", "", "", true, true, -395, 178, 230, 52),
                mk(3, "AXButton", "", "サイドバーを表示", "", "", true, true, -303, 178, 44, 52),
                mk(3, "AXButton", "", "モード", "", "Mode: basic; unitConversion: false", true, true, -209, 178, 40, 52),
                mk(2, "AXButton", "", "", "", "", true, true, -377, 196, 16, 16),
                mk(2, "AXButton", "", "", "", "", false, true, -331, 196, 16, 16),
                mk(2, "AXButton", "", "", "", "", true, true, -354, 196, 16, 16),
            };
            CHECK(calc_nodes.size() == 30);

            auto check_center = [&](const char* q, int ex, int ey) {
                cu::AxNodeInfo hit;
                CHECK(cu::find_ax_target_node(calc_nodes, q, hit));
                CHECK(hit.screen_bounds.x + hit.screen_bounds.width / 2 == ex);
                CHECK(hit.screen_bounds.y + hit.screen_bounds.height / 2 == ey);
            };
            check_center("7", -361, 389);
            check_center("*", -199, 389);
            check_center("×", -199, 389);
            check_center("Multiply", -199, 389);
            check_center("乗算", -199, 389);
            check_center("8", -307, 389);
            check_center("=", -199, 551);
            check_center("Equals", -199, 551);
            check_center("計算実行", -199, 551);
            check_center("AC", -307, 335);
            check_center("Clear", -307, 335);
            check_center("消去", -307, 335);
        }

        // Adversarial collision, single-char guard, disabled-node skip & missing-target diagnostics
        {
            std::vector<cu::AxNodeInfo> adv;
            cu::AxNodeInfo win;
            win.role = "AXWindow";
            win.title = "7 * 8";
            win.has_bounds = true;
            win.enabled = true;
            win.screen_bounds = {0, 0, 400, 400};
            adv.push_back(win);

            cu::AxNodeInfo st;
            st.role = "AXStaticText";
            st.description = "7 * 8";
            st.has_bounds = true;
            st.enabled = true;
            st.screen_bounds = {10, 10, 100, 30};
            adv.push_back(st);

            cu::AxNodeInfo dis;
            dis.role = "AXButton";
            dis.description = "7";
            dis.automation_id = "SevenDisabled";
            dis.has_bounds = true;
            dis.enabled = false;
            dis.screen_bounds = {20, 50, 40, 40};
            adv.push_back(dis);

            cu::AxNodeInfo num_lbl;
            num_lbl.role = "AXButton";
            num_lbl.description = "1920";
            num_lbl.has_bounds = true;
            num_lbl.enabled = true;
            num_lbl.screen_bounds = {200, 50, 80, 30};
            adv.push_back(num_lbl);

            cu::AxNodeInfo btn7;
            btn7.role = "AXButton";
            btn7.description = "7";
            btn7.automation_id = "SevenBtn";
            btn7.has_bounds = true;
            btn7.enabled = true;
            btn7.screen_bounds = {80, 50, 40, 40};
            adv.push_back(btn7);

            cu::AxNodeInfo hit;
            CHECK(cu::find_ax_target_node(adv, "7", hit));
            CHECK(hit.automation_id == "SevenBtn");

            std::vector<std::string> avail;
            CHECK(!cu::find_ax_target_node(adv, "9", hit, &avail));
            CHECK(!avail.empty());
            CHECK(std::find(avail.begin(), avail.end(), "7") != avail.end());
            CHECK(std::find(avail.begin(), avail.end(), "1920") != avail.end());
        }

        // Display auto-selection invariant (INV-D1) on real dual-monitor geometry
        {
            std::vector<cu::DisplayInfo> dual;
            cu::DisplayInfo d0;
            d0.index = 0; d0.logical_x = 0; d0.logical_y = 0; d0.logical_width = 3440; d0.logical_height = 1440;
            cu::DisplayInfo d1;
            d1.index = 1; d1.logical_x = -1512; d1.logical_y = 140; d1.logical_width = 1512; d1.logical_height = 982;
            dual.push_back(d0);
            dual.push_back(d1);
            CHECK(cu::pick_display_for_screen_point(dual, 10, -5) == 0);
            CHECK(cu::pick_display_for_screen_point(dual, 1720, 720) == 0);
            CHECK(cu::pick_display_for_screen_point(dual, -532, 602) == 1);
            CHECK(cu::pick_display_for_screen_point(dual, -395, 178) == 1);
            CHECK(cu::pick_display_for_screen_point(dual, -1520, 200) == 1);
        }

        // /v1/models exposes supports_vision and WebUI collapses tool screenshots + checks vision
        {
            std::string vis_phuf = tmp_dir + "/vis_toy.phuf";
            phollama::create_toy_phuf_model(vis_phuf, phollama::DType::F32, 4343);
            phollama::ModelRegistry reg;
            reg.register_model(vis_phuf, "toy");
            phollama::ServerConfig scfg;
            phollama::HttpServer srv(reg, scfg);
            std::string resp = http_request_socketpair(
                srv, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            CHECK(resp.find("200 OK") != std::string::npos);
            CHECK(resp.find("\"supports_vision\":false") != std::string::npos ||
                  resp.find("\"supports_vision\": false") != std::string::npos);

            const std::string& html = phollama::webui_index_html();
            CHECK(html.find("async function activeModelSupportsVision()") != std::string::npos);
            CHECK(html.find("sImg.textContent = validImgs.length > 1") != std::string::npos);
            CHECK(html.find("detImg.appendChild(imgWrap);") != std::string::npos);
            CHECK(html.find("el.appendChild(imgWrap);") == std::string::npos);
        }

        // Live non-RunLoop OS backend test (never moves or focuses any user window)
        {
            cu::ComputerUseDriver ldrv;
            auto st_res = ldrv.execute_tool("computer_inspect", phollama::JsonValue::parse(R"({"action":"status"})"));
            CHECK(st_res.ok);
            auto st_j = phollama::JsonValue::parse(st_res.content);
            auto lw_res = ldrv.execute_tool("computer_inspect", phollama::JsonValue::parse(R"({"action":"list_windows"})"));
            CHECK(lw_res.ok);
            auto lw_j = phollama::JsonValue::parse(lw_res.content);
            const auto& wins = lw_j.at_or_null("windows").as_array();
            if (st_j.at_or_null("accessibility_granted").as_bool(false) && !wins.empty()) {
                auto ax0 = ldrv.execute_tool("computer_inspect", phollama::JsonValue::parse(R"({"action":"ax_tree"})"));
                CHECK(ax0.ok);
                CHECK(phollama::JsonValue::parse(ax0.content).at_or_null("count").as_int(0) > 0);

                int64_t wid0 = wins[0].at_or_null("window_id").as_int(0);
                if (wid0 > 0) {
                    phollama::JsonObject wargs;
                    wargs["action"] = "ax_tree";
                    wargs["window_id"] = wid0;
                    auto axw = ldrv.execute_tool("computer_inspect", phollama::JsonValue(std::move(wargs)));
                    CHECK(axw.ok);
                    CHECK(phollama::JsonValue::parse(axw.content).at_or_null("count").as_int(0) > 0);
                }
            }
        }

        std::cout << "  [ComputerUse] PASS\n";
    }

#include "test_remote_sessions.inc"

    // [DiskKvDFlashFooterRoundTrip] PHDF wraps PHMT and legacy raw blobs cleanly
    {
        const std::vector<uint8_t> raw_ctx = {0x10, 0x20, 0x30, 0x40, 0x50};
        const std::vector<float> pend_h = {1.25f, -2.5f, 3.75f};
        const std::vector<uint8_t> mtp_blob = {0xAA, 0xBB, 0xCC};
        const std::vector<uint8_t> df_blob = {0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6};

        // PHDF over PHMT
        const auto phmt = phollama::encode_disk_kv_with_mtp(raw_ctx, pend_h, mtp_blob);
        const auto phdf_mt = phollama::encode_disk_kv_with_dflash(phmt, 1024ULL, df_blob);
        std::vector<uint8_t> out_inner, out_df, out_ctx, out_mtp;
        std::vector<float> out_h;
        uint64_t out_min_pos = 0;
        bool has_df = false, has_mt = false;
        CHECK(phollama::decode_disk_kv_with_dflash(phdf_mt, out_inner, out_min_pos, out_df, has_df));
        CHECK(has_df);
        CHECK(out_min_pos == 1024ULL);
        CHECK(out_df == df_blob);
        CHECK(phollama::decode_disk_kv_with_mtp(out_inner, out_ctx, out_h, out_mtp, has_mt));
        CHECK(has_mt);
        CHECK(out_ctx == raw_ctx);
        CHECK(out_h == pend_h);
        CHECK(out_mtp == mtp_blob);

        // Legacy PHMT-only payload decodes cleanly with has_df == false
        CHECK(phollama::decode_disk_kv_with_dflash(phmt, out_inner, out_min_pos, out_df, has_df));
        CHECK(!has_df);
        CHECK(out_inner == phmt);

        // Legacy raw blob decodes cleanly with has_df == false and has_mt == false
        CHECK(phollama::decode_disk_kv_with_dflash(raw_ctx, out_inner, out_min_pos, out_df, has_df));
        CHECK(!has_df);
        CHECK(out_inner == raw_ctx);
        std::cout << "  [DiskKvDFlashFooterRoundTrip] PASS\n";
    }

    // [SmartLoadAgentContext] qwen4exp gets 128K default ctx under NVMe-VKV auto (32K when off) and unstarved MoE cache
    {
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        phollama::ExplicitEngineOptions no_exp{};
        phollama::EngineLoadOptions lo16;
        phollama::SmartLoadModelHints h16{true, true, true, 12ULL * kGiB, 13ULL * kGiB, 11ULL * kGiB};
        auto tr16 = phollama::apply_smart_load_defaults(
            lo16, no_exp, phollama::ModelFormat::Gguf, false, 24ULL * kGiB, 16ULL * kGiB, "qwen4exp", h16);
        CHECK(tr16.applied);
        CHECK(lo16.context_size == 131072u);
        CHECK(lo16.cpu_moe);
        CHECK(lo16.moe_cache_mib >= 4096u);

        phollama::EngineLoadOptions lo16_off;
        lo16_off.kv_virtual_mode = "off";
        (void)phollama::apply_smart_load_defaults(
            lo16_off, no_exp, phollama::ModelFormat::Gguf, false, 24ULL * kGiB, 16ULL * kGiB, "qwen4exp", h16);
        CHECK(lo16_off.context_size == 32768u);

        phollama::EngineLoadOptions lo32;
        lo32.hyper_fast = true;
        phollama::ExplicitEngineOptions hf_exp{};
        hf_exp.hyper_fast = true;
        phollama::SmartLoadModelHints h32{true, true, true, 22ULL * kGiB, 25ULL * kGiB, 19ULL * kGiB};
        (void)phollama::apply_smart_load_defaults(
            lo32, hf_exp, phollama::ModelFormat::Gguf, false, 44ULL * kGiB, 32ULL * kGiB, "qwen4exp", h32);
        CHECK(lo32.context_size == 131072u);

        // Compare hybrid 24 KiB/tok vs full-attn 128 KiB/tok cache sizing with explicit 32K ctx
        phollama::EngineLoadOptions lo_hyb, lo_full;
        lo_hyb.context_size = 32768u;
        lo_full.context_size = 32768u;
        phollama::ExplicitEngineOptions ctx_exp{};
        ctx_exp.context_size = true;
        phollama::SmartLoadModelHints hs{true, true, true, 0ULL, 13ULL * kGiB, 15ULL * kGiB};
        (void)phollama::apply_smart_load_defaults(
            lo_hyb, ctx_exp, phollama::ModelFormat::Gguf, false, 17ULL * kGiB, 16ULL * kGiB, "qwen4exp", hs);
        (void)phollama::apply_smart_load_defaults(
            lo_full, ctx_exp, phollama::ModelFormat::Gguf, false, 17ULL * kGiB, 16ULL * kGiB, "llama", hs);
        CHECK(lo_hyb.moe_cache_mib > lo_full.moe_cache_mib + 1024u);

        // Ora-2.6bpw split-PLE geometry (22 GiB total, 11 GiB PLE, 11 GiB non-PLE, 9 GiB MoE on qwen4exp)
        phollama::EngineLoadOptions lo_ora16;
        phollama::SmartLoadModelHints h_ora16{true, true, true, 11ULL * kGiB, 11ULL * kGiB, 9ULL * kGiB};
        (void)phollama::apply_smart_load_defaults(
            lo_ora16, no_exp, phollama::ModelFormat::Gguf, false, 22ULL * kGiB, 16ULL * kGiB, "qwen4exp", h_ora16);
        CHECK(lo_ora16.cpu_moe);
        CHECK(lo_ora16.lazy_mode == "on");
        CHECK(lo_ora16.context_size == 131072u);
        CHECK(lo_ora16.moe_cache_mib >= 4096u);

        phollama::EngineLoadOptions lo_ora32;
        phollama::SmartLoadModelHints h_ora32{true, true, true, 11ULL * kGiB, 20ULL * kGiB, 9ULL * kGiB};
        (void)phollama::apply_smart_load_defaults(
            lo_ora32, no_exp, phollama::ModelFormat::Gguf, false, 22ULL * kGiB, 32ULL * kGiB, "qwen4exp", h_ora32);
        CHECK(!lo_ora32.cpu_moe);
        CHECK(lo_ora32.lazy_mode == "on");
        CHECK(lo_ora32.context_size == 131072u);
        CHECK(lo_ora32.n_parallel == 1u);
        CHECK(lo_ora32.cache_type_k == "q8_0");
        std::cout << "  [SmartLoadAgentContext] PASS\n";
    }

    // [SmartLoadDiscreteGpuAndMeminfo] Discrete GPU VRAM fit/overflow, /proc/meminfo MemAvailable, host RAM query
    {
        constexpr uint64_t kKiB = 1024ULL;
        constexpr uint64_t kMiB = 1024ULL * 1024ULL;
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

        // 1. parse_proc_meminfo_bytes prefers MemAvailable over MemFree
        {
            const std::string text =
                "MemTotal:       32849920 kB\n"
                "MemFree:         1048576 kB\n"
                "MemAvailable:   29360128 kB\n"
                "Buffers:          524288 kB\n"
                "Cached:         20971520 kB\n";
            uint64_t avail = 0, total = 0;
            CHECK(phollama::parse_proc_meminfo_bytes(text, avail, total));
            CHECK(total == 32849920ULL * kKiB);
            CHECK(avail == 29360128ULL * kKiB);
        }
        // 2. Legacy /proc/meminfo without MemAvailable falls back to MemFree + Buffers + Cached + SReclaimable clamped to MemTotal
        {
            const std::string text =
                "MemTotal:       16777216 kB\r\n"
                "MemFree:         2097152 kB\r\n"
                "Buffers:         1048576 kB\r\n"
                "Cached:         12582912 kB\r\n"
                "SReclaimable:    2097152 kB\r\n";
            uint64_t avail = 0, total = 0;
            CHECK(phollama::parse_proc_meminfo_bytes(text, avail, total));
            CHECK(total == 16777216ULL * kKiB);
            CHECK(avail == 16777216ULL * kKiB);
        }
        // 3. Host query_system_ram_bytes sanity check
        {
            uint64_t avail = 0, total = 0;
            phollama::query_system_ram_bytes(avail, total);
            CHECK(total > 0 && avail > 0 && avail <= total);
        }

        const phollama::ExplicitEngineOptions no_exp{};
        const uint64_t w_19_8g = (198ULL * kGiB) / 10ULL;
        const uint64_t l4_total = (225ULL * kGiB) / 10ULL;
        const uint64_t l4_free = 22ULL * kGiB;

        // 4. L4 24 GB + 32 GiB RAM (even with low 2 GiB avail RAM) + 19.8 GiB MoE GGUF -> stays on GPU
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 2ULL * kGiB;
            h.moe_weight_bytes = (175ULL * kGiB) / 10ULL;
            h.kv_q8_bytes_per_token = 11264ULL;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, w_19_8g, 32ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(!lo.cpu_moe);
            CHECK(lo.moe_cache_mib == 0u);
            CHECK(lo.cache_type_k == "q8_0");
            CHECK(lo.cache_type_v == "q8_0");
            CHECK(lo.n_parallel == 1u);
            CHECK(lo.n_batch == 512u);
            CHECK(lo.context_size == 32768u);
            CHECK(tr.summary.find("VRAM") != std::string::npos);
        }

        // 5. Tight 24 GB L4 (21.5 GiB free) + 20.0 GiB MoE GGUF (no kv_q8 hint -> 24 KiB/tok) -> steps down ctx, stays on GPU
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 2ULL * kGiB;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = (215ULL * kGiB) / 10ULL;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, 20ULL * kGiB, 32ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(!lo.cpu_moe);
            CHECK(lo.context_size < 32768u && lo.context_size >= 4096u);
        }

        // 6. 24 GB L4 + 16 GiB RAM + 19.8 GiB MoE GGUF -> stays on GPU even though model > host RAM
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 12ULL * kGiB;
            h.kv_q8_bytes_per_token = 11264ULL;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, w_19_8g, 16ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(!lo.cpu_moe);
        }

        // 7. 12 GB GPU (11.5 GiB free) + 32 GiB RAM + 19.8 GiB MoE GGUF -> auto --cpu-moe, cache sized to VRAM
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 28ULL * kGiB;
            h.moe_weight_bytes = (175ULL * kGiB) / 10ULL;
            h.discrete_gpu_vram_total_bytes = 12ULL * kGiB;
            h.discrete_gpu_vram_free_bytes = (115ULL * kGiB) / 10ULL;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, w_19_8g, 32ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
            CHECK(lo.moe_cache_mib >= 4096u && lo.moe_cache_mib <= 9216u);
        }

        // 8. 24 GB L4 (22.0 GiB free) + 64 GiB RAM + 40 GiB MoE GGUF -> auto --cpu-moe, cache sized to VRAM
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 56ULL * kGiB;
            h.moe_weight_bytes = 36ULL * kGiB;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, 40ULL * kGiB, 64ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
            CHECK(lo.moe_cache_mib >= 12288u && lo.moe_cache_mib <= 19456u);
        }

        // 9. 24 GB L4 with only 12 GiB free (another process holds 10 GiB) + 19.8 GiB MoE GGUF -> respects free_vram
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 28ULL * kGiB;
            h.moe_weight_bytes = (175ULL * kGiB) / 10ULL;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = 12ULL * kGiB;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, w_19_8g, 32ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
        }

        // 10. --gpu-layers 0 ignores discrete GPU VRAM and falls back to host RAM budget
        {
            phollama::EngineLoadOptions lo;
            lo.n_gpu_layers = 0;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 2ULL * kGiB;
            h.moe_weight_bytes = (175ULL * kGiB) / 10ULL;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, w_19_8g, 32ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
        }

        // 11. 24 GB L4 + 32 GiB RAM + 18 GiB compact 4-bit SafeTensors MoE -> stays on GPU, moe_quant="none"
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.is_compact_quant = true;
            h.avail_ram_bytes = 2ULL * kGiB;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::SafeTensors, true, 18ULL * kGiB, 32ULL * kGiB, "nemotron_h_moe", h);
            CHECK(tr.applied);
            CHECK(!lo.cpu_moe);
            CHECK(lo.moe_quant == "none");
        }

        // 12. 24 GB L4 + 32 GiB RAM + 8 GiB MoE GGUF -> no auto-tuning needed
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 28ULL * kGiB;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, 8ULL * kGiB, 32ULL * kGiB, "qwen35moe", h);
            CHECK(!tr.applied);
        }

        // 13. 24 GB L4 + 64 GiB RAM + 50 GiB DENSE GGUF -> never enables --cpu-moe
        {
            phollama::EngineLoadOptions lo;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = false;
            h.avail_ram_bytes = 56ULL * kGiB;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, no_exp, phollama::ModelFormat::Gguf, false, 50ULL * kGiB, 64ULL * kGiB, "llama", h);
            CHECK(tr.applied);
            CHECK(!lo.cpu_moe);
        }

        // 14. Explicit --cpu-moe is always respected even when model fits in discrete VRAM
        {
            phollama::EngineLoadOptions lo;
            lo.cpu_moe = true;
            phollama::ExplicitEngineOptions eo;
            eo.cpu_moe = true;
            phollama::SmartLoadModelHints h;
            h.has_moe_info = true;
            h.is_moe = true;
            h.avail_ram_bytes = 28ULL * kGiB;
            h.kv_q8_bytes_per_token = 11264ULL;
            h.discrete_gpu_vram_total_bytes = l4_total;
            h.discrete_gpu_vram_free_bytes = l4_free;
            auto tr = phollama::apply_smart_load_defaults(
                lo, eo, phollama::ModelFormat::Gguf, false, w_19_8g, 32ULL * kGiB, "qwen35moe", h);
            CHECK(tr.applied);
            CHECK(lo.cpu_moe);
        }

        // Suppress unused-constant warnings if any
        (void)kMiB;
        std::cout << "  [SmartLoadDiscreteGpuAndMeminfo] PASS\n";
    }

    // [TopKPenaltyCandidateReduction] Bit-exact verification of Top-(K+U) candidate reduction on 248,320 vocab
    {
        constexpr int32_t kV = 248320;
        constexpr size_t kTopK = 40;
        std::vector<float> logits(kV);
        uint32_t seed = 0xCAFEBABEu;
        auto next_f = [&]() -> float {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return (static_cast<float>(seed & 0xFFFFFFu) / static_cast<float>(0x800000u) - 1.0f) * 6.0f;
        };
        for (int32_t i = 0; i < kV; ++i) logits[static_cast<size_t>(i)] = next_f();
        // Recent penalized tokens (including a few high logits and a few low logits)
        std::vector<int32_t> recent = {0, 17, 1024, 55555, 123456, 248319, 17, 42};
        const int32_t sup_tid = 1024;
        constexpr float rep_p = 1.15f, freq_p = 0.1f, pres_p = 0.25f;

        auto make_chain = [&](llama_token sup, const bool* flag) {
            auto cp = llama_sampler_chain_default_params();
            llama_sampler* ch = llama_sampler_chain_init(cp);
            llama_sampler_chain_add(ch, llama_sampler_init_penalties(kV, 256, rep_p, freq_p, pres_p));
            llama_sampler_chain_add(ch, llama_sampler_init_top_k(static_cast<int32_t>(kTopK)));
            (void)sup; (void)flag;
            return ch;
        };
        bool flag = true;
        llama_sampler* ref_s = make_chain(sup_tid, &flag);
        llama_sampler* fast_s = make_chain(sup_tid, &flag);
        for (int32_t t : recent) {
            llama_sampler_accept(ref_s, t);
            llama_sampler_accept(fast_s, t);
        }
        std::vector<llama_token_data> ref_c(kV);
        for (int32_t i = 0; i < kV; ++i) {
            ref_c[static_cast<size_t>(i)] = {i, (i == sup_tid) ? -std::numeric_limits<float>::infinity() : logits[static_cast<size_t>(i)], 0.0f};
        }
        llama_token_data_array ref_arr{ref_c.data(), ref_c.size(), -1, false};
        llama_sampler_apply(ref_s, &ref_arr);

        // Build Top-K(V \ (S union {sup})) union S union {sup(-inf)}
        std::vector<uint8_t> excl(kV, 0);
        excl[static_cast<size_t>(sup_tid)] = 1;
        std::vector<int32_t> uniq_s;
        for (int32_t t : recent) {
            if (!excl[static_cast<size_t>(t)]) {
                excl[static_cast<size_t>(t)] = 1;
                uniq_s.push_back(t);
            }
        }
        auto worse = [](const llama_token_data& a, const llama_token_data& b) {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.id < b.id);
        };
        std::vector<llama_token_data> fast_c;
        fast_c.reserve(kTopK + uniq_s.size() + 1);
        for (int32_t i = 0; i < kV; ++i) {
            if (excl[static_cast<size_t>(i)]) continue;
            if (fast_c.size() < kTopK) {
                fast_c.push_back({i, logits[static_cast<size_t>(i)], 0.0f});
                if (fast_c.size() == kTopK) std::make_heap(fast_c.begin(), fast_c.end(), worse);
            } else if (logits[static_cast<size_t>(i)] > fast_c[0].logit) {
                std::pop_heap(fast_c.begin(), fast_c.end(), worse);
                fast_c.back() = {i, logits[static_cast<size_t>(i)], 0.0f};
                std::push_heap(fast_c.begin(), fast_c.end(), worse);
            }
        }
        for (int32_t t : uniq_s) fast_c.push_back({t, logits[static_cast<size_t>(t)], 0.0f});
        fast_c.push_back({sup_tid, -std::numeric_limits<float>::infinity(), 0.0f});
        llama_token_data_array fast_arr{fast_c.data(), fast_c.size(), -1, false};
        llama_sampler_apply(fast_s, &fast_arr);

        CHECK(ref_arr.size == fast_arr.size);
        for (size_t i = 0; i < ref_arr.size; ++i) {
            CHECK(ref_arr.data[i].id == fast_arr.data[i].id);
            CHECK(ref_arr.data[i].logit == fast_arr.data[i].logit);
        }
        llama_sampler_free(ref_s);
        llama_sampler_free(fast_s);
        std::cout << "  [TopKPenaltyCandidateReduction] PASS\n";
    }

    // [MetalIq2Iq3NumericalParity] Verify Metal threadgroup-SRAM IQ2/IQ3 MUL_MAT & MUL_MAT_ID match CPU
    {
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (gpu_dev && cpu_dev) {
            ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
            ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
            CHECK(gpu != nullptr && cpu != nullptr);
            const std::vector<ggml_type> iq_types = {
                GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
            };
            const int64_t K = 256;
            const int64_t N = 64;
            const int64_t n_exp = 8;
            const int64_t n_used = 4;
            std::mt19937 rng(20261225u);
            std::normal_distribution<float> nd(0.0f, 0.25f);
            std::vector<float> src_w(static_cast<size_t>(n_exp * N * K));
            for (float& v : src_w) v = nd(rng);
            std::vector<float> imat(static_cast<size_t>(K), 1.0f);
            float worst_abs_err = 0.0f;

            for (ggml_type qt : iq_types) {
                ggml_quantize_init(qt);
                const size_t row_bytes = ggml_row_size(qt, K);
                std::vector<uint8_t> qbytes(static_cast<size_t>(n_exp * N) * row_bytes);
                const size_t written = ggml_quantize_chunk(
                    qt, src_w.data(), qbytes.data(), 0, n_exp * N, K, imat.data());
                CHECK(written == qbytes.size());

                // Exact float reference dequantized weights
                const auto* traits = ggml_get_type_traits(qt);
                std::vector<float> deq(static_cast<size_t>(n_exp * N * K));
                for (int64_t r = 0; r < n_exp * N; ++r) {
                    traits->to_float(
                        qbytes.data() + static_cast<size_t>(r) * row_bytes,
                        deq.data() + static_cast<size_t>(r) * static_cast<size_t>(K), K);
                }

                for (int64_t n_tok : {1LL, 2LL, 3LL, 8LL}) {
                    std::vector<float> x_data(static_cast<size_t>(n_tok * K));
                    for (float& v : x_data) v = nd(rng);

                    // 1) Dense MUL_MAT (expert 0 slice: [K, N])
                    {
                        auto run_mm = [&](ggml_backend_t be, std::vector<float>& out) {
                            ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
                            ggml_context* ctx = ggml_init(gp);
                            ggml_tensor* W = ggml_new_tensor_2d(ctx, qt, K, N);
                            ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
                            ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
                            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                            ggml_build_forward_expand(gf, Y);
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                            CHECK(buf != nullptr);
                            ggml_backend_tensor_set(W, qbytes.data(), 0, static_cast<size_t>(N) * row_bytes);
                            ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                            ggml_backend_graph_compute(be, gf);
                            out.resize(static_cast<size_t>(n_tok * N));
                            ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                        };
                        std::vector<float> y_gpu, y_cpu;
                        run_mm(gpu, y_gpu);
                        run_mm(cpu, y_cpu);
                        for (int64_t t = 0; t < n_tok; ++t) {
                            for (int64_t r = 0; r < N; ++r) {
                                double ref = 0.0;
                                for (int64_t k = 0; k < K; ++k) {
                                    ref += static_cast<double>(deq[static_cast<size_t>(r * K + k)]) *
                                           static_cast<double>(x_data[static_cast<size_t>(t * K + k)]);
                                }
                                const float err = std::fabs(y_gpu[static_cast<size_t>(t * N + r)] - static_cast<float>(ref));
                                if (err > worst_abs_err) worst_abs_err = err;
                                CHECK(err < 1e-4f);
                                CHECK(std::fabs(y_gpu[static_cast<size_t>(t * N + r)] - y_cpu[static_cast<size_t>(t * N + r)]) < 0.05f);
                            }
                        }
                    }

                    // 2) MoE MUL_MAT_ID ([K, N, n_exp])
                    {
                        std::vector<int32_t> id_data(static_cast<size_t>(n_tok * n_used));
                        for (int64_t t = 0; t < n_tok; ++t) {
                            for (int64_t u = 0; u < n_used; ++u) {
                                // Ensure deliberate expert collisions across tokens to test nr1 >= 2 MMA tiles!
                                id_data[static_cast<size_t>(t * n_used + u)] =
                                    static_cast<int32_t>((t / 2 + u * 2) % n_exp);
                            }
                        }
                        auto run_mm_id = [&](ggml_backend_t be, std::vector<float>& out) {
                            ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
                            ggml_context* ctx = ggml_init(gp);
                            ggml_tensor* W = ggml_new_tensor_3d(ctx, qt, K, N, n_exp);
                            ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
                            ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                            ggml_tensor* Y = ggml_mul_mat_id(ctx, W, X, IDS);
                            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                            ggml_build_forward_expand(gf, Y);
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                            CHECK(buf != nullptr);
                            ggml_backend_tensor_set(W, qbytes.data(), 0, qbytes.size());
                            ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                            ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
                            ggml_backend_graph_compute(be, gf);
                            out.resize(static_cast<size_t>(n_tok * n_used * N));
                            ggml_backend_tensor_get(Y, out.data(), 0, out.size() * sizeof(float));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                        };
                        std::vector<float> y_gpu, y_cpu;
                        run_mm_id(gpu, y_gpu);
                        run_mm_id(cpu, y_cpu);
                        for (int64_t t = 0; t < n_tok; ++t) {
                            for (int64_t u = 0; u < n_used; ++u) {
                                const int64_t e = id_data[static_cast<size_t>(t * n_used + u)];
                                for (int64_t r = 0; r < N; ++r) {
                                    double ref = 0.0;
                                    for (int64_t k = 0; k < K; ++k) {
                                        ref += static_cast<double>(deq[static_cast<size_t>((e * N + r) * K + k)]) *
                                               static_cast<double>(x_data[static_cast<size_t>(t * K + k)]);
                                    }
                                    const size_t oi = static_cast<size_t>((t * n_used + u) * N + r);
                                    const float err = std::fabs(y_gpu[oi] - static_cast<float>(ref));
                                    if (err > worst_abs_err) worst_abs_err = err;
                                    CHECK(err < 1e-4f);
                                    CHECK(std::fabs(y_gpu[oi] - y_cpu[oi]) < 0.05f);
                                }
                            }
                        }
                    }
                }
            }
            ggml_backend_free(gpu);
            ggml_backend_free(cpu);
            std::cout << "  [MetalIq2Iq3NumericalParity] PASS (max_abs_err=" << worst_abs_err << ")\n";
        } else {
            std::cout << "  [MetalIq2Iq3NumericalParity] SKIP (no GPU backend)\n";
        }
    }

    // [MetalFusedMoeSwigluParity] Verify fused MUL_MAT_ID(up)+MUL_MAT_ID(gate)+SWIGLU matches CPU reference
    // across matching and mixed {IQ2_XXS, IQ2_XS, IQ2_S} expert weight pairs (Ora-2.6bpw layer layout).
    {
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (gpu && cpu) {
            struct TypePair { ggml_type tg; ggml_type tu; const char* name; };
            const TypePair pairs[] = {
                { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, "IQ2_XXS/IQ2_XXS" },
                { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  "IQ2_XS/IQ2_XS" },
                { GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S/IQ2_S" },
                { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,  "IQ2_XXS/IQ2_XS" },
                { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XXS, "IQ2_XS/IQ2_XXS" },
                { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_S,   "IQ2_XS/IQ2_S" },
                { GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_XS,  "IQ2_S/IQ2_XS" },
            };
            const int64_t K = 256;
            const int64_t N = 64;
            const int64_t n_exp = 8;
            const int64_t n_used = 4;
            float worst_err = 0.0f;
            for (const auto& tp : pairs) {
                const size_t n_el = static_cast<size_t>(K * N * n_exp);
                std::vector<float> src_g(n_el), src_u(n_el);
                for (size_t i = 0; i < n_el; ++i) {
                    src_g[i] = 0.1f * std::sin(static_cast<float>(i) * 0.017f + 0.3f);
                    src_u[i] = 0.1f * std::cos(static_cast<float>(i) * 0.023f - 0.5f);
                }
                ggml_quantize_init(tp.tg);
                ggml_quantize_init(tp.tu);
                const auto* tg_tr = ggml_get_type_traits(tp.tg);
                const auto* tu_tr = ggml_get_type_traits(tp.tu);
                const size_t rb_g = ggml_row_size(tp.tg, K);
                const size_t rb_u = ggml_row_size(tp.tu, K);
                std::vector<uint8_t> qg(static_cast<size_t>(N * n_exp) * rb_g);
                std::vector<uint8_t> qu(static_cast<size_t>(N * n_exp) * rb_u);
                std::vector<float> imat(static_cast<size_t>(K), 1.0f);
                CHECK(ggml_quantize_chunk(tp.tg, src_g.data(), qg.data(), 0, N * n_exp, K, imat.data()) == qg.size());
                CHECK(ggml_quantize_chunk(tp.tu, src_u.data(), qu.data(), 0, N * n_exp, K, imat.data()) == qu.size());
                std::vector<float> dg(n_el), du(n_el);
                for (int64_t r = 0; r < N * n_exp; ++r) {
                    tg_tr->to_float(qg.data() + r * rb_g, dg.data() + r * K, K);
                    tu_tr->to_float(qu.data() + r * rb_u, du.data() + r * K, K);
                }
                for (int64_t n_tok : {1, 4, 8, 16}) {
                    std::vector<float> x_data(static_cast<size_t>(n_tok * K));
                    for (size_t i = 0; i < x_data.size(); ++i) {
                        x_data[i] = 0.25f * std::sin(static_cast<float>(i) * 0.041f + 0.2f);
                    }
                    std::vector<int32_t> id_data(static_cast<size_t>(n_tok * n_used));
                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int64_t u = 0; u < n_used; ++u) {
                            id_data[static_cast<size_t>(t * n_used + u)] = static_cast<int32_t>((t / 2 + u * 2) % n_exp);
                        }
                    }
                    ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* WG = ggml_new_tensor_3d(ctx, tp.tg, K, N, n_exp);
                    ggml_tensor* WU = ggml_new_tensor_3d(ctx, tp.tu, K, N, n_exp);
                    ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
                    ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                    ggml_tensor* U = ggml_mul_mat_id(ctx, WU, X, IDS);
                    ggml_tensor* G = ggml_mul_mat_id(ctx, WG, X, IDS);
                    ggml_tensor* Y = ggml_swiglu_split(ctx, G, U);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(WG, qg.data(), 0, qg.size());
                    ggml_backend_tensor_set(WU, qu.data(), 0, qu.size());
                    ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                    ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
                    ggml_backend_graph_compute(gpu, gf);
                    std::vector<float> y_gpu(static_cast<size_t>(n_tok * n_used * N));
                    ggml_backend_tensor_get(Y, y_gpu.data(), 0, y_gpu.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);

                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int64_t u = 0; u < n_used; ++u) {
                            const int64_t e = id_data[static_cast<size_t>(t * n_used + u)];
                            for (int64_t r = 0; r < N; ++r) {
                                double rg = 0.0, ru = 0.0;
                                for (int64_t k = 0; k < K; ++k) {
                                    const double xv = static_cast<double>(x_data[static_cast<size_t>(t * K + k)]);
                                    rg += static_cast<double>(dg[static_cast<size_t>((e * N + r) * K + k)]) * xv;
                                    ru += static_cast<double>(du[static_cast<size_t>((e * N + r) * K + k)]) * xv;
                                }
                                const double silu_g = rg / (1.0 + std::exp(-rg));
                                const float ref = static_cast<float>(silu_g * ru);
                                const size_t oi = static_cast<size_t>((t * n_used + u) * N + r);
                                const float err = std::fabs(y_gpu[oi] - ref);
                                if (err > worst_err) worst_err = err;
                                CHECK(err < 1e-4f);
                            }
                        }
                    }
                }
            }
            ggml_backend_free(gpu);
            ggml_backend_free(cpu);
            std::cout << "  [MetalFusedMoeSwigluParity] PASS (max_abs_err=" << worst_err << ")\n";
        } else {
            std::cout << "  [MetalFusedMoeSwigluParity] SKIP (no GPU backend)\n";
        }
    }

    // [MetalMoeV1MultiSplitParity] Verify disjoint nr1==1 specialist (v1) + nr1>=2 MMA split
    // on both MUL_MAT_ID (down_exps) and fused MUL_MAT_ID_SWIGLU (gate/up_exps) with n_expert=64,
    // top_k=8, n_tokens=8 containing a deliberate mixture of nr1==1, nr1==2, and nr1==4 experts.
    {
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (gpu) {
            struct TypePair { ggml_type tg; ggml_type tu; ggml_type td; };
            const TypePair pairs[] = {
                { GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS },
                { GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S  },
                { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XXS },
            };
            const int64_t K = 256;
            const int64_t N = 64;
            const int64_t n_exp = 64;
            const int64_t n_used = 8;
            const int64_t n_tok = 8;
            float worst_sw_err = 0.0f;
            float worst_dn_err = 0.0f;
            std::vector<int32_t> id_data(static_cast<size_t>(n_tok * n_used));
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    if (u == 0 && t < 4) {
                        id_data[static_cast<size_t>(t * n_used + u)] = 3;   // nr1 == 4
                    } else if (u == 1 && (t == 0 || t == 5)) {
                        id_data[static_cast<size_t>(t * n_used + u)] = 11;  // nr1 == 2
                    } else if (u == 2 && (t == 2 || t == 7)) {
                        id_data[static_cast<size_t>(t * n_used + u)] = 27;  // nr1 == 2
                    } else {
                        id_data[static_cast<size_t>(t * n_used + u)] =
                            static_cast<int32_t>(30 + ((t * 4 + u) % 34));  // mostly nr1 == 1
                    }
                }
            }
            std::vector<float> x_data(static_cast<size_t>(n_tok * K));
            for (size_t i = 0; i < x_data.size(); ++i) {
                x_data[i] = 0.2f * std::sin(static_cast<float>(i) * 0.037f + 0.1f);
            }
            for (const auto& tp : pairs) {
                const size_t n_el = static_cast<size_t>(K * N * n_exp);
                std::vector<float> src_g(n_el), src_u(n_el), src_d(n_el);
                for (size_t i = 0; i < n_el; ++i) {
                    src_g[i] = 0.09f * std::sin(static_cast<float>(i) * 0.013f + 0.2f);
                    src_u[i] = 0.09f * std::cos(static_cast<float>(i) * 0.019f - 0.3f);
                    src_d[i] = 0.09f * std::sin(static_cast<float>(i) * 0.029f + 0.5f);
                }
                ggml_quantize_init(tp.tg);
                ggml_quantize_init(tp.tu);
                ggml_quantize_init(tp.td);
                const auto* tg_tr = ggml_get_type_traits(tp.tg);
                const auto* tu_tr = ggml_get_type_traits(tp.tu);
                const auto* td_tr = ggml_get_type_traits(tp.td);
                const size_t rb_g = ggml_row_size(tp.tg, K);
                const size_t rb_u = ggml_row_size(tp.tu, K);
                const size_t rb_d = ggml_row_size(tp.td, K);
                std::vector<uint8_t> qg(static_cast<size_t>(N * n_exp) * rb_g);
                std::vector<uint8_t> qu(static_cast<size_t>(N * n_exp) * rb_u);
                std::vector<uint8_t> qd(static_cast<size_t>(N * n_exp) * rb_d);
                std::vector<float> imat(static_cast<size_t>(K), 1.0f);
                CHECK(ggml_quantize_chunk(tp.tg, src_g.data(), qg.data(), 0, N * n_exp, K, imat.data()) == qg.size());
                CHECK(ggml_quantize_chunk(tp.tu, src_u.data(), qu.data(), 0, N * n_exp, K, imat.data()) == qu.size());
                CHECK(ggml_quantize_chunk(tp.td, src_d.data(), qd.data(), 0, N * n_exp, K, imat.data()) == qd.size());
                std::vector<float> dg(n_el), du(n_el), dd(n_el);
                for (int64_t r = 0; r < N * n_exp; ++r) {
                    tg_tr->to_float(qg.data() + r * rb_g, dg.data() + r * K, K);
                    tu_tr->to_float(qu.data() + r * rb_u, du.data() + r * K, K);
                    td_tr->to_float(qd.data() + r * rb_d, dd.data() + r * K, K);
                }

                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* WG = ggml_new_tensor_3d(ctx, tp.tg, K, N, n_exp);
                ggml_tensor* WU = ggml_new_tensor_3d(ctx, tp.tu, K, N, n_exp);
                ggml_tensor* WD = ggml_new_tensor_3d(ctx, tp.td, K, N, n_exp);
                ggml_tensor* X = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor* U = ggml_mul_mat_id(ctx, WU, X, IDS);
                ggml_tensor* G = ggml_mul_mat_id(ctx, WG, X, IDS);
                ggml_tensor* Y = ggml_swiglu_split(ctx, G, U);
                ggml_tensor* D = ggml_mul_mat_id(ctx, WD, X, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                ggml_build_forward_expand(gf, Y);
                ggml_build_forward_expand(gf, D);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(WG, qg.data(), 0, qg.size());
                ggml_backend_tensor_set(WU, qu.data(), 0, qu.size());
                ggml_backend_tensor_set(WD, qd.data(), 0, qd.size());
                ggml_backend_tensor_set(X, x_data.data(), 0, x_data.size() * sizeof(float));
                ggml_backend_tensor_set(IDS, id_data.data(), 0, id_data.size() * sizeof(int32_t));
                ggml_backend_graph_compute(gpu, gf);
                std::vector<float> y_gpu(static_cast<size_t>(n_tok * n_used * N));
                std::vector<float> d_gpu(static_cast<size_t>(n_tok * n_used * N));
                ggml_backend_tensor_get(Y, y_gpu.data(), 0, y_gpu.size() * sizeof(float));
                ggml_backend_tensor_get(D, d_gpu.data(), 0, d_gpu.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);

                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int64_t u = 0; u < n_used; ++u) {
                        const int64_t e = id_data[static_cast<size_t>(t * n_used + u)];
                        for (int64_t r = 0; r < N; ++r) {
                            double rg = 0.0, ru = 0.0, rd = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                const double xv = static_cast<double>(x_data[static_cast<size_t>(t * K + k)]);
                                rg += static_cast<double>(dg[static_cast<size_t>((e * N + r) * K + k)]) * xv;
                                ru += static_cast<double>(du[static_cast<size_t>((e * N + r) * K + k)]) * xv;
                                rd += static_cast<double>(dd[static_cast<size_t>((e * N + r) * K + k)]) * xv;
                            }
                            const float ref_y = static_cast<float>((rg / (1.0 + std::exp(-rg))) * ru);
                            const float ref_d = static_cast<float>(rd);
                            const size_t oi = static_cast<size_t>((t * n_used + u) * N + r);
                            const float ey = std::fabs(y_gpu[oi] - ref_y);
                            const float ed = std::fabs(d_gpu[oi] - ref_d);
                            if (ey > worst_sw_err) worst_sw_err = ey;
                            if (ed > worst_dn_err) worst_dn_err = ed;
                            CHECK(ey < 1e-4f);
                            CHECK(ed < 1e-4f);
                        }
                    }
                }
            }
            ggml_backend_free(gpu);
            std::cout << "  [MetalMoeV1MultiSplitParity] PASS (swiglu_max_err=" << worst_sw_err
                      << ", down_max_err=" << worst_dn_err << ")\n";
        } else {
            std::cout << "  [MetalMoeV1MultiSplitParity] SKIP (no GPU backend)\n";
        }
    }

    // [MetalTopkMoeParity] Verify fused kernel_topk_moe_f32 register fast path (n_expert<=256, top_k<=32)
    // matches CPU softmax + top-k + norm reference across n_tokens in {1, 2, 8}.
    {
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (gpu) {
            const int64_t n_exp = 256;
            const int64_t top_k = 8;
            float worst_err = 0.0f;
            for (int64_t n_tok : {1LL, 2LL, 8LL}) {
                std::vector<float> logits(static_cast<size_t>(n_tok * n_exp));
                for (size_t i = 0; i < logits.size(); ++i) {
                    logits[i] = 2.5f * std::sin(static_cast<float>(i) * 0.173f + 0.11f)
                              + 0.4f * std::cos(static_cast<float>(i) * 0.719f);
                }
                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* L = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_exp, n_tok);
                ggml_tensor* P = ggml_soft_max(ctx, L);
                ggml_tensor* PR = ggml_reshape_3d(ctx, P, 1, n_exp, n_tok);
                ggml_tensor* IDX_ALL = ggml_argsort(ctx, P, GGML_SORT_ORDER_DESC);
                ggml_tensor* IDS = ggml_view_2d(ctx, IDX_ALL, top_k, n_tok, IDX_ALL->nb[1], 0);
                ggml_tensor* W_RAW = ggml_get_rows(ctx, PR, IDS);
                ggml_tensor* W_2D = ggml_reshape_2d(ctx, W_RAW, top_k, n_tok);
                ggml_tensor* W_SUM = ggml_sum_rows(ctx, W_2D);
                ggml_tensor* W_CL = ggml_clamp(ctx, W_SUM, 1e-6f, INFINITY);
                ggml_tensor* W_N = ggml_div(ctx, W_2D, W_CL);
                ggml_tensor* W_OUT = ggml_reshape_3d(ctx, W_N, 1, top_k, n_tok);
                ggml_tensor* IDS_C = ggml_cont(ctx, IDS);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 128, false);
                ggml_build_forward_expand(gf, W_OUT);
                ggml_build_forward_expand(gf, IDS_C);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(L, logits.data(), 0, logits.size() * sizeof(float));
                ggml_backend_graph_compute(gpu, gf);
                std::vector<float> w_gpu(static_cast<size_t>(n_tok * top_k));
                std::vector<int32_t> id_gpu(static_cast<size_t>(n_tok * top_k));
                ggml_backend_tensor_get(W_OUT, w_gpu.data(), 0, w_gpu.size() * sizeof(float));
                ggml_backend_tensor_get(IDS_C, id_gpu.data(), 0, id_gpu.size() * sizeof(int32_t));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);

                for (int64_t t = 0; t < n_tok; ++t) {
                    const float* row = logits.data() + t * n_exp;
                    double mx = -1e30;
                    for (int64_t e = 0; e < n_exp; ++e) mx = std::max(mx, static_cast<double>(row[e]));
                    std::vector<double> probs(static_cast<size_t>(n_exp));
                    double sm = 0.0;
                    for (int64_t e = 0; e < n_exp; ++e) {
                        probs[static_cast<size_t>(e)] = std::exp(static_cast<double>(row[e]) - mx);
                        sm += probs[static_cast<size_t>(e)];
                    }
                    std::vector<int32_t> ord(static_cast<size_t>(n_exp));
                    for (int64_t e = 0; e < n_exp; ++e) {
                        probs[static_cast<size_t>(e)] /= sm;
                        ord[static_cast<size_t>(e)] = static_cast<int32_t>(e);
                    }
                    std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
                        if (probs[static_cast<size_t>(a)] != probs[static_cast<size_t>(b)]) {
                            return probs[static_cast<size_t>(a)] > probs[static_cast<size_t>(b)];
                        }
                        return a < b;
                    });
                    double top_sm = 0.0;
                    for (int64_t k = 0; k < top_k; ++k) top_sm += probs[static_cast<size_t>(ord[static_cast<size_t>(k)])];
                    top_sm = std::max(top_sm, 1e-6);
                    for (int64_t k = 0; k < top_k; ++k) {
                        const size_t oi = static_cast<size_t>(t * top_k + k);
                        CHECK(id_gpu[oi] == ord[static_cast<size_t>(k)]);
                        const float ref_w = static_cast<float>(probs[static_cast<size_t>(ord[static_cast<size_t>(k)])] / top_sm);
                        const float err = std::fabs(w_gpu[oi] - ref_w);
                        if (err > worst_err) worst_err = err;
                        CHECK(err < 1e-5f);
                    }
                }
            }
            ggml_backend_free(gpu);
            std::cout << "  [MetalTopkMoeParity] PASS (max_abs_err=" << worst_err << ")\n";
        } else {
            std::cout << "  [MetalTopkMoeParity] SKIP (no GPU backend)\n";
        }
    }

    // [HybridLinearUmaBudget] Verify hybrid linear-attention GGUF counts recurrent layers
    // at 3 MiB * n_slots each rather than full-attention KV cache.
    {
        const std::string hdir = (std::filesystem::temp_directory_path() / "phollama_hybrid_uma_test").string();
        std::filesystem::create_directories(hdir);
        const std::string hpath = hdir + "/hybrid.gguf";
        {
            struct gguf_context* gctx = gguf_init_empty();
            CHECK(gctx != nullptr);
            gguf_set_val_str(gctx, "general.architecture", "qwen3next");
            gguf_set_val_u32(gctx, "qwen3next.block_count", 4);
            gguf_set_val_u32(gctx, "qwen3next.context_length", 32768);
            gguf_set_val_u32(gctx, "qwen3next.embedding_length", 256);
            gguf_set_val_u32(gctx, "qwen3next.feed_forward_length", 512);
            gguf_set_val_u32(gctx, "qwen3next.attention.head_count", 4);
            gguf_set_val_u32(gctx, "qwen3next.attention.head_count_kv", 2);
            gguf_set_val_u32(gctx, "qwen3next.attention.key_length", 64);
            gguf_set_val_u32(gctx, "qwen3next.attention.value_length", 64);
            gguf_set_val_u32(gctx, "qwen3next.attention.full_attention_interval", 4);
            gguf_set_val_u32(gctx, "qwen3next.vocab_size", 1024);

            struct ggml_init_params gp = { ggml_tensor_overhead() * 32, nullptr, true };
            struct ggml_context* mctx = ggml_init(gp);
            for (int il = 0; il < 3; ++il) {
                auto* t = ggml_new_tensor_1d(mctx, GGML_TYPE_F32, 4);
                ggml_set_name(t, ("blk." + std::to_string(il) + ".ssm_a").c_str());
                gguf_add_tensor(gctx, t);
            }
            {
                auto* tk = ggml_new_tensor_2d(mctx, GGML_TYPE_F32, 256, 128);
                ggml_set_name(tk, "blk.3.attn_k.weight");
                gguf_add_tensor(gctx, tk);
            }
            gguf_write_to_file(gctx, hpath.c_str(), true);
            ggml_free(mctx);
            gguf_free(gctx);
        }
        phollama::UmaDenseBudgetRequest req;
        req.enabled = true;
        req.gpu_working_set_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        req.avail_ram_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        req.context_size = 32768;
        req.n_parallel = 2;
        req.n_batch = 512;
        req.type_k = GGML_TYPE_F16;
        req.type_v = GGML_TYPE_F16;
        auto r = phollama::compute_uma_dense_gpu_layers_for_gguf_file(hpath, req);
        // 3 recurrent * 3 MiB * 2 slots = 18 MiB; 1 full attn * 65536 tok * (128*2 + 128*2) = 32 MiB; total = 50 MiB
        const uint64_t expected_kv = 3ULL * 3ULL * 1024ULL * 1024ULL * 2ULL +
                                     65536ULL * (2ULL * 64ULL * 2ULL + 2ULL * 64ULL * 2ULL);
        CHECK(r.kv_cache_bytes == expected_kv);
        std::filesystem::remove_all(hdir);
        std::cout << "  [HybridLinearUmaBudget] PASS (kv_cache_bytes=" << r.kv_cache_bytes << ")\n";
    }

    // [MetalFaVecGqaParity] Verify GQA-grouped fa_vec (Q across query heads sharing one KV head)
    // matches CPU reference across DK=DV={128,256}, Q8_0/F16 KV, ne01={1,4,8,15}, dense and sparse masks.
    {
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (gpu && cpu) {
            float worst_err = 0.0f;
            struct FaCfg { int64_t dk; int64_t n_head; int64_t n_kv_head; int64_t n_kv; int32_t n_kv_max; ggml_type kv_type; };
            const FaCfg cfgs[] = {
                { 256, 16, 2, 4096, 512, GGML_TYPE_Q8_0 },
                { 256, 16, 2, 4096, 512, GGML_TYPE_F16  },
                { 256, 16, 2,  512,   0, GGML_TYPE_Q8_0 },
                { 128, 16, 2, 4096, 512, GGML_TYPE_Q8_0 },
                { 128, 16, 2,  512,   0, GGML_TYPE_F16  },
            };
            for (const auto& cfg : cfgs) {
                const int64_t dk = cfg.dk;
                const int64_t n_h = cfg.n_head;
                const int64_t n_kvh = cfg.n_kv_head;
                const int64_t n_kv = cfg.n_kv;
                const int64_t gqa = n_h / n_kvh;
                const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

                std::vector<float> k_f32(static_cast<size_t>(dk * n_kv * n_kvh));
                std::vector<float> v_f32(static_cast<size_t>(dk * n_kv * n_kvh));
                for (size_t i = 0; i < k_f32.size(); ++i) {
                    k_f32[i] = 0.25f * std::sin(static_cast<float>(i) * 0.013f + 0.1f);
                    v_f32[i] = 0.25f * std::cos(static_cast<float>(i) * 0.017f - 0.2f);
                }
                const size_t rb_kv = ggml_row_size(cfg.kv_type, dk);
                std::vector<uint8_t> k_q(static_cast<size_t>(n_kv * n_kvh) * rb_kv);
                std::vector<uint8_t> v_q(static_cast<size_t>(n_kv * n_kvh) * rb_kv);
                ggml_quantize_init(cfg.kv_type);
                const auto* tr = ggml_get_type_traits(cfg.kv_type);
                std::vector<float> k_ref(k_f32.size()), v_ref(v_f32.size());
                if (cfg.kv_type == GGML_TYPE_F16) {
                    for (size_t i = 0; i < k_f32.size(); ++i) {
                        const ggml_fp16_t kh = ggml_fp32_to_fp16(k_f32[i]);
                        const ggml_fp16_t vh = ggml_fp32_to_fp16(v_f32[i]);
                        std::memcpy(k_q.data() + i * sizeof(ggml_fp16_t), &kh, sizeof(kh));
                        std::memcpy(v_q.data() + i * sizeof(ggml_fp16_t), &vh, sizeof(vh));
                        k_ref[i] = ggml_fp16_to_fp32(kh);
                        v_ref[i] = ggml_fp16_to_fp32(vh);
                    }
                } else {
                    CHECK(ggml_quantize_chunk(cfg.kv_type, k_f32.data(), k_q.data(), 0, n_kv * n_kvh, dk, nullptr) == k_q.size());
                    CHECK(ggml_quantize_chunk(cfg.kv_type, v_f32.data(), v_q.data(), 0, n_kv * n_kvh, dk, nullptr) == v_q.size());
                    for (int64_t r = 0; r < n_kv * n_kvh; ++r) {
                        tr->to_float(k_q.data() + r * rb_kv, k_ref.data() + r * dk, dk);
                        tr->to_float(v_q.data() + r * rb_kv, v_ref.data() + r * dk, dk);
                    }
                }

                for (int64_t n_tok : {1, 4, 8, 15}) {
                    std::vector<float> q_f32(static_cast<size_t>(dk * n_tok * n_h));
                    for (size_t i = 0; i < q_f32.size(); ++i) {
                        q_f32[i] = 0.3f * std::sin(static_cast<float>(i) * 0.029f + 0.4f);
                    }
                    std::vector<ggml_fp16_t> mask_f16(static_cast<size_t>(n_kv * n_tok), ggml_fp32_to_fp16(-INFINITY));
                    for (int64_t t = 0; t < n_tok; ++t) {
                        if (cfg.n_kv_max > 0) {
                            const int64_t stride = std::max<int64_t>(1, n_kv / cfg.n_kv_max);
                            for (int64_t s = 0; s < cfg.n_kv_max; ++s) {
                                const int64_t pos = (s * stride + t * 3) % n_kv;
                                mask_f16[static_cast<size_t>(t * n_kv + pos)] = ggml_fp32_to_fp16(0.0f);
                            }
                        } else {
                            const int64_t valid = std::min<int64_t>(n_kv, 64 + t * 17);
                            for (int64_t p = 0; p < valid; ++p) {
                                mask_f16[static_cast<size_t>(t * n_kv + p)] = ggml_fp32_to_fp16(0.0f);
                            }
                        }
                    }

                    ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* Q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, n_tok, n_h);
                    ggml_tensor* K = ggml_new_tensor_3d(ctx, cfg.kv_type, dk, n_kv, n_kvh);
                    ggml_tensor* V = ggml_new_tensor_3d(ctx, cfg.kv_type, dk, n_kv, n_kvh);
                    ggml_tensor* M = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tok);
                    ggml_tensor* O = ggml_flash_attn_ext(ctx, Q, K, V, M, scale, 0.0f, 0.0f);
                    ggml_prec_set_acc(O, GGML_PREC_F32);
                    if (cfg.n_kv_max > 0) {
                        ggml_flash_attn_ext_set_n_kv_max(O, cfg.n_kv_max);
                    }
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
                    ggml_build_forward_expand(gf, O);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(Q, q_f32.data(), 0, q_f32.size() * sizeof(float));
                    ggml_backend_tensor_set(K, k_q.data(), 0, k_q.size());
                    ggml_backend_tensor_set(V, v_q.data(), 0, v_q.size());
                    ggml_backend_tensor_set(M, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
                    ggml_backend_graph_compute(gpu, gf);
                    std::vector<float> o_gpu(static_cast<size_t>(dk * n_h * n_tok));
                    ggml_backend_tensor_get(O, o_gpu.data(), 0, o_gpu.size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);

                    // CPU reference on a subset of tokens/heads covering every GQA lane
                    for (int64_t t : { int64_t(0), n_tok / 2, n_tok - 1 }) {
                        std::vector<int64_t> active_p;
                        for (int64_t p = 0; p < n_kv; ++p) {
                            if (std::isfinite(ggml_fp16_to_fp32(mask_f16[static_cast<size_t>(t * n_kv + p)]))) {
                                active_p.push_back(p);
                            }
                        }
                        for (int64_t h = 0; h < n_h; ++h) {
                            const int64_t kvh = h / gqa;
                            const float* qp = q_f32.data() + static_cast<size_t>((h * n_tok + t) * dk);
                            std::vector<float> scores(active_p.size());
                            float max_s = -INFINITY;
                            for (size_t idx = 0; idx < active_p.size(); ++idx) {
                                const int64_t p = active_p[idx];
                                const float* kp = k_ref.data() + static_cast<size_t>((kvh * n_kv + p) * dk);
                                double dot = 0.0;
                                for (int64_t d = 0; d < dk; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                                const float s = static_cast<float>(dot) * scale;
                                scores[idx] = s;
                                if (s > max_s) max_s = s;
                            }
                            double sum_e = 0.0;
                            for (size_t idx = 0; idx < active_p.size(); ++idx) {
                                scores[idx] = std::exp(scores[idx] - max_s);
                                sum_e += scores[idx];
                            }
                            const double inv = 1.0 / sum_e;
                            for (int64_t d = 0; d < dk; ++d) {
                                double acc = 0.0;
                                for (size_t idx = 0; idx < active_p.size(); ++idx) {
                                    const int64_t p = active_p[idx];
                                    const float* vp = v_ref.data() + static_cast<size_t>((kvh * n_kv + p) * dk);
                                    acc += static_cast<double>(scores[idx]) * inv * static_cast<double>(vp[d]);
                                }
                                const float got = o_gpu[static_cast<size_t>((t * n_h + h) * dk + d)];
                                const float err = std::fabs(got - static_cast<float>(acc));
                                if (err > worst_err) worst_err = err;
                                CHECK(err < 1e-3f);
                            }
                        }
                    }
                }
            }
            ggml_backend_free(gpu);
            ggml_backend_free(cpu);
            std::cout << "  [MetalFaVecGqaParity] PASS (max_abs_err=" << worst_err << ")\n";
        } else {
            std::cout << "  [MetalFaVecGqaParity] SKIP (no GPU backend)\n";
        }
    }

    // [MetalGdnPrefillShiftParity] Regression: Metal GDN 64-bit shift >= 64 must never wipe state at t >= 16 or r >= 16
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (cpu_dev && gpu_dev) {
            ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
            ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
            CHECK(cpu != nullptr && gpu != nullptr);
            const int64_t S_v = 128, H = 16, n_tok = 64, n_pend = 20, n_seqs = 1;
            std::mt19937 rng(20261229u);
            std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
            std::uniform_real_distribution<float> gdist(-0.08f, -0.005f);
            std::uniform_real_distribution<float> bdist(0.05f, 0.35f);

            std::vector<float> q_d(static_cast<size_t>(S_v * H * n_tok * n_seqs));
            std::vector<float> k_d(static_cast<size_t>(S_v * H * n_tok * n_seqs));
            std::vector<float> v_d(static_cast<size_t>(S_v * H * n_tok * n_seqs));
            std::vector<float> g_d(static_cast<size_t>(H * n_tok * n_seqs));
            std::vector<float> b_d(static_cast<size_t>(H * n_tok * n_seqs));
            std::vector<float> s_d(static_cast<size_t>(S_v * S_v * H * n_seqs));
            std::vector<float> pk_d(static_cast<size_t>(S_v * H * n_pend * n_seqs));
            std::vector<float> pv_d(static_cast<size_t>(S_v * H * n_pend * n_seqs));
            std::vector<float> pgb_d(static_cast<size_t>(H * 2 * n_pend * n_seqs));
            for (auto& x : q_d) x = dist(rng);
            for (auto& x : k_d) x = dist(rng);
            for (auto& x : v_d) x = dist(rng);
            for (auto& x : g_d) x = gdist(rng);
            for (auto& x : b_d) x = bdist(rng);
            for (auto& x : s_d) x = dist(rng);
            for (auto& x : pk_d) x = dist(rng);
            for (auto& x : pv_d) x = dist(rng);
            for (int64_t t = 0; t < n_pend; ++t) {
                for (int64_t h = 0; h < H; ++h) {
                    pgb_d[static_cast<size_t>(t * H + h)] = gdist(rng);
                    pgb_d[static_cast<size_t>((n_pend + t) * H + h)] = bdist(rng);
                }
            }

            auto run_gdn = [&](ggml_backend_t bk, int32_t n_rep_val, std::vector<float>& out) {
                ggml_init_params gp = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
                ggml_context* ctx = ggml_init(gp);
                ggml_tensor* Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tok, n_seqs);
                ggml_tensor* K = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tok, n_seqs);
                ggml_tensor* V = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tok, n_seqs);
                ggml_tensor* G = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tok, n_seqs);
                ggml_tensor* B = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, n_tok, n_seqs);
                ggml_tensor* S = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H, n_seqs);
                ggml_tensor* PK = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_pend, n_seqs);
                ggml_tensor* PV = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_pend, n_seqs);
                ggml_tensor* PGB = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, 2 * n_pend, n_seqs);
                ggml_tensor* NR = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                ggml_tensor* O = ggml_gated_delta_net_ext(ctx, Q, K, V, G, B, S, PK, PV, PGB, NR, false);
                ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
                ggml_build_forward_expand(gf, O);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                CHECK(buf != nullptr);
                ggml_backend_tensor_set(Q, q_d.data(), 0, q_d.size() * sizeof(float));
                ggml_backend_tensor_set(K, k_d.data(), 0, k_d.size() * sizeof(float));
                ggml_backend_tensor_set(V, v_d.data(), 0, v_d.size() * sizeof(float));
                ggml_backend_tensor_set(G, g_d.data(), 0, g_d.size() * sizeof(float));
                ggml_backend_tensor_set(B, b_d.data(), 0, b_d.size() * sizeof(float));
                ggml_backend_tensor_set(S, s_d.data(), 0, s_d.size() * sizeof(float));
                ggml_backend_tensor_set(PK, pk_d.data(), 0, pk_d.size() * sizeof(float));
                ggml_backend_tensor_set(PV, pv_d.data(), 0, pv_d.size() * sizeof(float));
                ggml_backend_tensor_set(PGB, pgb_d.data(), 0, pgb_d.size() * sizeof(float));
                ggml_backend_tensor_set(NR, &n_rep_val, 0, sizeof(int32_t));
                ggml_backend_graph_compute(bk, gf);
                out.resize(static_cast<size_t>(ggml_nelements(O)));
                ggml_backend_tensor_get(O, out.data(), 0, ggml_nbytes(O));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };

            float worst_err = 0.0f;
            for (int32_t n_rep_val : { int32_t(0), int32_t(20) }) {
                std::vector<float> o_cpu, o_gpu;
                run_gdn(cpu, n_rep_val, o_cpu);
                run_gdn(gpu, n_rep_val, o_gpu);
                CHECK(o_cpu.size() == o_gpu.size());
                for (size_t i = 0; i < o_cpu.size(); ++i) {
                    const float e = std::fabs(o_cpu[i] - o_gpu[i]);
                    if (e > worst_err) worst_err = e;
                }
            }
            ggml_backend_free(gpu);
            ggml_backend_free(cpu);
            std::cout << "  [MetalGdnPrefillShiftParity] max_abs_err=" << worst_err << "\n";
            CHECK(worst_err < 1e-4f);
        } else {
            std::cout << "  [MetalGdnPrefillShiftParity] SKIP (no GPU backend)\n";
        }
    }

    // [MetalFaVecNsgSmemParity] Verify shared-Q smem layout in fa_vec_common.metal when nsg >= 2 (ne11 > 2048)
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (cpu_dev && gpu_dev) {
            ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
            ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
            CHECK(cpu != nullptr && gpu != nullptr);
            const int64_t DK = 256;
            const int64_t DV = 256;
            const int64_t H_Q = 4;
            const int64_t H_KV = 2;
            const float scale = 1.0f / std::sqrt(static_cast<float>(DK));
            std::mt19937 rng(20261231u);
            std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
            std::uniform_real_distribution<float> mdist(0.0f, 1.0f);

            float worst_err = 0.0f;
            for (ggml_type kv_type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                for (int64_t ne11 : { int64_t(2304), int64_t(4608) }) {
                    for (int64_t ne01 : { int64_t(1), int64_t(4) }) {
                        std::vector<float> q_d(static_cast<size_t>(DK * ne01 * H_Q));
                        std::vector<float> k_f(static_cast<size_t>(DK * ne11 * H_KV));
                        std::vector<float> v_f(static_cast<size_t>(DV * ne11 * H_KV));
                        std::vector<ggml_fp16_t> m_h(static_cast<size_t>(ne11 * ne01));
                        for (auto& x : q_d) x = dist(rng);
                        for (auto& x : k_f) x = dist(rng);
                        for (auto& x : v_f) x = dist(rng);
                        for (int64_t iq = 0; iq < ne01; ++iq) {
                            for (int64_t ik = 0; ik < ne11; ++ik) {
                                const bool keep = (ik >= ne11 - 64) || (mdist(rng) < 0.25f);
                                m_h[static_cast<size_t>(iq * ne11 + ik)] = ggml_fp32_to_fp16(keep ? 0.0f : -INFINITY);
                            }
                        }

                        std::vector<uint8_t> k_b(static_cast<size_t>(ne11 * H_KV) * ggml_row_size(kv_type, DK));
                        std::vector<uint8_t> v_b(static_cast<size_t>(ne11 * H_KV) * ggml_row_size(kv_type, DV));
                        if (kv_type == GGML_TYPE_F16) {
                            auto* kp = reinterpret_cast<ggml_fp16_t*>(k_b.data());
                            auto* vp = reinterpret_cast<ggml_fp16_t*>(v_b.data());
                            for (size_t i = 0; i < k_f.size(); ++i) kp[i] = ggml_fp32_to_fp16(k_f[i]);
                            for (size_t i = 0; i < v_f.size(); ++i) vp[i] = ggml_fp32_to_fp16(v_f[i]);
                        } else {
                            ggml_quantize_chunk(kv_type, k_f.data(), k_b.data(), 0, ne11 * H_KV, DK, nullptr);
                            ggml_quantize_chunk(kv_type, v_f.data(), v_b.data(), 0, ne11 * H_KV, DV, nullptr);
                        }

                        auto run_fa = [&](ggml_backend_t bk, std::vector<float>& out) {
                            ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
                            ggml_context* ctx = ggml_init(gp);
                            ggml_tensor* Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, ne01, H_Q, 1);
                            ggml_tensor* K = ggml_new_tensor_4d(ctx, kv_type,       DK, ne11, H_KV, 1);
                            ggml_tensor* V = ggml_new_tensor_4d(ctx, kv_type,       DV, ne11, H_KV, 1);
                            ggml_tensor* M = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, ne11, ne01, 1, 1);
                            ggml_tensor* O = ggml_flash_attn_ext(ctx, Q, K, V, M, scale, 0.0f, 0.0f);
                            ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                            ggml_build_forward_expand(gf, O);
                            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                            CHECK(buf != nullptr);
                            ggml_backend_tensor_set(Q, q_d.data(), 0, q_d.size() * sizeof(float));
                            ggml_backend_tensor_set(K, k_b.data(), 0, k_b.size());
                            ggml_backend_tensor_set(V, v_b.data(), 0, v_b.size());
                            ggml_backend_tensor_set(M, m_h.data(), 0, m_h.size() * sizeof(ggml_fp16_t));
                            ggml_backend_graph_compute(bk, gf);
                            out.resize(static_cast<size_t>(ggml_nelements(O)));
                            ggml_backend_tensor_get(O, out.data(), 0, ggml_nbytes(O));
                            ggml_backend_buffer_free(buf);
                            ggml_free(ctx);
                        };

                        std::vector<float> o_cpu, o_gpu;
                        run_fa(cpu, o_cpu);
                        run_fa(gpu, o_gpu);
                        CHECK(o_cpu.size() == o_gpu.size());
                        for (size_t i = 0; i < o_cpu.size(); ++i) {
                            CHECK(std::isfinite(o_gpu[i]));
                            const float e = std::fabs(o_cpu[i] - o_gpu[i]);
                            if (e > worst_err) worst_err = e;
                        }
                    }
                }
            }
            ggml_backend_free(gpu);
            ggml_backend_free(cpu);
            std::cout << "  [MetalFaVecNsgSmemParity] max_abs_err=" << worst_err << "\n";
            CHECK(worst_err < 5e-3f);
        } else {
            std::cout << "  [MetalFaVecNsgSmemParity] SKIP (no GPU backend)\n";
        }
    }
    } // end if (!qwen4_only)

    // Shared safe-VRAM Qwen4 loader for [Qwen4ExpVerifyTreeParity] and [Qwen4VkvLifecycleAndWholeContextRestore]
#if defined(PHOLLAMA_HAS_LLAMACPP)
    {
        std::string qwen4_model_path;
        std::vector<std::string> qwen4_cands;
        if (const char* env_p = std::getenv("PHOLLAMA_TEST_QWEN4_GGUF"); env_p && env_p[0] != '\0') {
            qwen4_cands.emplace_back(env_p);
        }
        qwen4_cands.emplace_back("/Volumes/SP_SSD_1TB/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b");
        qwen4_cands.emplace_back("/Volumes/SP_SSD_1TB/models/Qwen4-35B-A3B-Ora-GGUF/Qwen4-35B-A3B-Ora-2.6bpw-00001-of-00002.gguf");
        if (!real_user_home.empty()) {
            qwen4_cands.emplace_back(real_user_home + "/.ollama/models/manifests/registry.ollama.ai/library/qwen4/35b-a3b");
        }
        for (const auto& cand : qwen4_cands) {
            std::error_code fec;
            if (std::filesystem::exists(cand, fec)) {
                qwen4_model_path = cand;
                break;
            }
        }
        if (!qwen4_model_path.empty()) {
            llama_model_params mparams = llama_model_default_params();
            mparams.n_gpu_layers = 999;
            mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
            mparams.lazy_mode = LLAMA_LAZY_MODE_ON;
            mparams.load_mtp = false;
            mparams.tensor_buft_overrides = nullptr;

            llama_model* model = nullptr;
            const auto fmt = phollama::detect_model_format(qwen4_model_path);
            if (fmt == phollama::ModelFormat::OllamaManifest) {
                phollama::OllamaManifestInfo mi;
                std::string merr;
                CHECK(phollama::parse_ollama_manifest(qwen4_model_path, mi, &merr));
                if (mi.is_gguf && !mi.gguf_blob_path.empty()) {
                    model = llama_model_load_from_file(mi.gguf_blob_path.c_str(), mparams);
                } else {
                    auto res = phollama::load_safetensors_model_native(qwen4_model_path, mparams, false, "none", "q4_k");
                    model = res.model;
                }
            } else if (fmt == phollama::ModelFormat::SafeTensors) {
                auto res = phollama::load_safetensors_model_native(qwen4_model_path, mparams, false, "none", "q4_k");
                model = res.model;
            } else {
                model = llama_model_load_from_file(qwen4_model_path.c_str(), mparams);
            }
            CHECK(model != nullptr);
            const llama_vocab* vocab = llama_model_get_vocab(model);
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);

            auto make_ctx = [&]() {
                llama_context_params cp = llama_context_default_params();
                cp.n_ctx = 256;
                cp.n_batch = 32;
                cp.n_ubatch = 32;
                cp.n_seq_max = 1;
                cp.n_rs_seq = 16;
                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                cp.type_k = GGML_TYPE_F16;
                cp.type_v = GGML_TYPE_F16;
                cp.moe_cache_size = 0;
                return llama_init_from_model(model, cp);
            };
            const llama_token prompt[8] = { 1, 2, 100, 200, 300, 400, 500, 600 };
            // 16-node Horton-Strahler pre-order DFS tree (exercises upper 32 bits of uint64_t packed meta):
            //   0 -> [1..7 (sz 7), 8..15 (sz 8)]
            //   1 -> [2(3,4), 5(6,7)]
            //   8 -> [9(10,11), 12(13, 14(15))]
            const llama_token tree_toks[16] = {
                700, 701, 702, 703, 704, 705, 706, 707,
                708, 709, 710, 711, 712, 713, 714, 715
            };
            const int32_t tree_par[16] = {
                -1, 0, 1, 2, 2, 1, 5, 5,
                 0, 8, 9, 9, 8, 12, 12, 14
            };
            const llama_pos tree_depth[16] = {
                0, 1, 2, 3, 3, 2, 3, 3,
                1, 2, 3, 3, 2, 3, 3, 4
            };
            const int32_t     win_path[5] = { 0, 8, 12, 14, 15 };
            const llama_token follow_tok  = 716;

            // Sequential reference along branch [0, 1, 2, 4] (lower 32b) AND [0, 8, 12, 14, 15] (upper 32b) + follow_tok
            std::vector<std::vector<float>> ref_logits(6, std::vector<float>(static_cast<size_t>(n_vocab)));
            std::vector<std::vector<float>> ref_left(4, std::vector<float>(static_cast<size_t>(n_vocab)));
            {
                llama_context* c_seq = make_ctx();
                CHECK(c_seq != nullptr);
                llama_batch_ext* b = llama_batch_ext_init(c_seq);
                for (int i = 0; i < 8; ++i) {
                    int32_t bi = llama_batch_ext_add_token(b, 0, prompt[i]);
                    llama_pos pa[4] = { i, i, i, 0 };
                    llama_batch_ext_set_pos(b, bi, pa);
                    llama_batch_ext_set_output_logits(b, bi, false);
                }
                CHECK(llama_process(c_seq, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                const llama_token seq_left_toks[4] = { tree_toks[0], tree_toks[1], tree_toks[2], tree_toks[4] };
                for (int s = 0; s < 4; ++s) {
                    llama_batch_ext_clear(b);
                    int32_t bi = llama_batch_ext_add_token(b, 0, seq_left_toks[s]);
                    llama_pos p = 8 + s;
                    llama_pos pa[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(b, bi, pa);
                    llama_batch_ext_set_output_logits(b, bi, true);
                    CHECK(llama_process(c_seq, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                    std::memcpy(ref_left[static_cast<size_t>(s)].data(), llama_get_logits_ith(c_seq, bi), static_cast<size_t>(n_vocab) * sizeof(float));
                }
                llama_batch_ext_free(b);
                llama_free(c_seq);
            }
            {
                llama_context* c_seq = make_ctx();
                CHECK(c_seq != nullptr);
                llama_batch_ext* b = llama_batch_ext_init(c_seq);
                for (int i = 0; i < 8; ++i) {
                    int32_t bi = llama_batch_ext_add_token(b, 0, prompt[i]);
                    llama_pos pa[4] = { i, i, i, 0 };
                    llama_batch_ext_set_pos(b, bi, pa);
                    llama_batch_ext_set_output_logits(b, bi, false);
                }
                CHECK(llama_process(c_seq, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                const llama_token seq_step_toks[6] = {
                    tree_toks[0], tree_toks[8], tree_toks[12], tree_toks[14], tree_toks[15], follow_tok
                };
                for (int s = 0; s < 6; ++s) {
                    llama_batch_ext_clear(b);
                    int32_t bi = llama_batch_ext_add_token(b, 0, seq_step_toks[s]);
                    llama_pos p = 8 + s;
                    llama_pos pa[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(b, bi, pa);
                    llama_batch_ext_set_output_logits(b, bi, true);
                    CHECK(llama_process(c_seq, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                    const float* lg = llama_get_logits_ith(c_seq, bi);
                    CHECK(lg != nullptr);
                    std::memcpy(ref_logits[static_cast<size_t>(s)].data(), lg, static_cast<size_t>(n_vocab) * sizeof(float));
                }
                llama_batch_ext_free(b);
                llama_free(c_seq);
            }

            // Tree verify + commit [0, 8, 12, 14, 15] + follow_tok
            float min_cos = 1.0f;
            float max_diff = 0.0f;
            {
                llama_context* c_tree = make_ctx();
                CHECK(c_tree != nullptr);
                llama_batch_ext* b = llama_batch_ext_init(c_tree);
                for (int i = 0; i < 8; ++i) {
                    int32_t bi = llama_batch_ext_add_token(b, 0, prompt[i]);
                    llama_pos pa[4] = { i, i, i, 0 };
                    llama_batch_ext_set_pos(b, bi, pa);
                    llama_batch_ext_set_output_logits(b, bi, false);
                }
                CHECK(llama_process(c_tree, LLAMA_PROCESS_TYPE_DECODE, b) == 0);

                llama_batch_ext_clear(b);
                int32_t bidxs[16] = {};
                for (int i = 0; i < 16; ++i) {
                    bidxs[i] = llama_batch_ext_add_token(b, 0, tree_toks[i]);
                    llama_pos p = 8 + tree_depth[i];
                    llama_pos pa[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(b, bidxs[i], pa);
                    llama_batch_ext_set_output_logits(b, bidxs[i], true);
                }
                llama_set_verify_tree_parents(c_tree, tree_par, 16);
                CHECK(llama_process(c_tree, LLAMA_PROCESS_TYPE_DECODE, b) == 0);

                auto cmp_logits = [&](const char* tag, const float* lg, const std::vector<float>& ref) {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    int32_t t1 = 0, t2 = 0;
                    float m1 = -1e30f, m2 = -1e30f;
                    float step_max = 0.0f;
                    for (int32_t v = 0; v < n_vocab; ++v) {
                        const float a = lg[v], r = ref[static_cast<size_t>(v)];
                        dot += static_cast<double>(a) * r;
                        na += static_cast<double>(a) * a;
                        nb += static_cast<double>(r) * r;
                        const float d = std::fabs(a - r);
                        if (d > max_diff) max_diff = d;
                        if (d > step_max) step_max = d;
                        if (a > m1) { m1 = a; t1 = v; }
                        if (r > m2) { m2 = r; t2 = v; }
                    }
                    const float cos = static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
                    if (cos < min_cos) min_cos = cos;
                    std::cout << "    [" << tag << "] cos=" << cos << " max_diff=" << step_max
                              << " top1_tree=" << t1 << " top1_ref=" << t2 << "\n";
                    return cos > 0.9999f && t1 == t2;
                };

                bool ok_all = true;
                ok_all &= cmp_logits("L_node0", llama_get_logits_ith(c_tree, bidxs[0]), ref_left[0]);
                ok_all &= cmp_logits("L_node1", llama_get_logits_ith(c_tree, bidxs[1]), ref_left[1]);
                ok_all &= cmp_logits("L_node2", llama_get_logits_ith(c_tree, bidxs[2]), ref_left[2]);
                ok_all &= cmp_logits("L_node4", llama_get_logits_ith(c_tree, bidxs[4]), ref_left[3]);
                const char* tags[5] = { "node0", "node8", "node12", "node14", "node15" };
                for (int s = 0; s < 5; ++s) {
                    const float* lg = llama_get_logits_ith(c_tree, bidxs[win_path[s]]);
                    CHECK(lg != nullptr);
                    ok_all &= cmp_logits(tags[s], lg, ref_logits[static_cast<size_t>(s)]);
                }

                const bool commit_ok = llama_commit_verify_tree_path(c_tree, 0, 8, win_path, 5);
                std::cout << "    [commit] ok=" << commit_ok << "\n";

                llama_batch_ext_clear(b);
                int32_t fbi = llama_batch_ext_add_token(b, 0, follow_tok);
                llama_pos pa[4] = { 13, 13, 13, 0 };
                llama_batch_ext_set_pos(b, fbi, pa);
                llama_batch_ext_set_output_logits(b, fbi, true);
                const int frc = llama_process(c_tree, LLAMA_PROCESS_TYPE_DECODE, b);
                if (frc == 0) {
                    ok_all &= cmp_logits("follow", llama_get_logits_ith(c_tree, fbi), ref_logits[5]);
                } else {
                    std::cout << "    [follow] rc=" << frc << "\n";
                    ok_all = false;
                }

                llama_batch_ext_free(b);
                llama_free(c_tree);
                CHECK(commit_ok && ok_all);
            }
            std::cout << "  [Qwen4ExpVerifyTreeParity] PASS (min_cos=" << min_cos
                      << ", max_logit_diff=" << max_diff << ")\n";

            // [Qwen4VkvLifecycleAndWholeContextRestore]
            {
                struct EnvGuard {
                    const char* name;
                    bool had;
                    std::string val;
                    explicit EnvGuard(const char* n) : name(n) {
                        const char* cur = std::getenv(n);
                        had = (cur != nullptr);
                        if (had) val = cur;
                    }
                    ~EnvGuard() {
                        if (had) ::setenv(name, val.c_str(), 1);
                        else ::unsetenv(name);
                    }
                };
                EnvGuard g_vkv("PHOLLAMA_KV_VIRTUAL");
                EnvGuard g_hot("PHOLLAMA_KV_VIRTUAL_HOT_TOKENS");
                ::setenv("PHOLLAMA_KV_VIRTUAL", "1", 1);
                ::setenv("PHOLLAMA_KV_VIRTUAL_HOT_TOKENS", "128", 1);

                // 1. v_trans == true (flash_attn disabled) must disable VKV cleanly.
                {
                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx = 16384;
                    cp.n_batch = 256;
                    cp.n_ubatch = 256;
                    cp.n_seq_max = 1;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                    cp.type_k = GGML_TYPE_F16;
                    cp.type_v = GGML_TYPE_F16;
                    cp.moe_cache_size = 0;
                    llama_context* c_vt = llama_init_from_model(model, cp);
                    CHECK(c_vt != nullptr);
                    llama_kv_runtime_stats st{};
                    CHECK(llama_get_kv_runtime_stats(c_vt, &st));
                    CHECK(!st.vkv_enabled);
                    llama_free(c_vt);
                }

                // 2. n_ubatch = 1536 > 1024 must succeed with VKV enabled.
                {
                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx = 16384;
                    cp.n_batch = 1536;
                    cp.n_ubatch = 1536;
                    cp.n_seq_max = 1;
                    cp.kv_unified = true;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp.type_k = GGML_TYPE_Q8_0;
                    cp.type_v = GGML_TYPE_Q8_0;
                    cp.moe_cache_size = 0;
                    llama_context* c_ub = llama_init_from_model(model, cp);
                    CHECK(c_ub != nullptr);
                    llama_kv_runtime_stats st{};
                    CHECK(llama_get_kv_runtime_stats(c_ub, &st));
                    CHECK(st.vkv_enabled);
                    llama_batch_ext* b = llama_batch_ext_init(c_ub);
                    for (int32_t i = 0; i < 1536; ++i) {
                        const llama_token tok = static_cast<llama_token>(100 + (i % 500));
                        const int32_t bi = llama_batch_ext_add_token(b, 0, tok);
                        llama_pos pa[4] = { i, i, i, 0 };
                        llama_batch_ext_set_pos(b, bi, pa);
                        llama_batch_ext_set_output_logits(b, bi, i == 1535);
                    }
                    CHECK(llama_process(c_ub, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                    llama_batch_ext_free(b);
                    llama_free(c_ub);
                }

                // 3-5. Real NvmeKvStore + VkvSessionManager: cold eviction (n_seq_max=2),
                //      whole-context save/restore (dest_seq_id == -1) logits parity,
                //      seq_keep(1), and seq_rm(-1, -1, -1).
                {
                    const std::string vdir = tmp_dir + "/qwen4_vkv_lifecycle";
                    std::filesystem::create_directories(vdir);

                    llama_context_params cp = llama_context_default_params();
                    cp.n_ctx = 32768;
                    cp.n_batch = 512;
                    cp.n_ubatch = 512;
                    cp.n_seq_max = 2;
                    cp.kv_unified = true;
                    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                    cp.type_k = GGML_TYPE_Q8_0;
                    cp.type_v = GGML_TYPE_Q8_0;
                    cp.moe_cache_size = 0;
                    llama_context* c1 = llama_init_from_model(model, cp);
                    CHECK(c1 != nullptr);
                    llama_kv_runtime_stats st0{};
                    CHECK(llama_get_kv_runtime_stats(c1, &st0));
                    CHECK(st0.vkv_enabled);

                    phollama::VkvStoreConfig vcfg;
                    vcfg.dir = vdir;
                    vcfg.model_fingerprint = 0x9E4A1001ULL;
                    vcfg.max_bytes = 2048ULL << 20;
                    vcfg.n_layers = static_cast<uint32_t>(std::max(1, llama_model_n_layer(model)));
                    vcfg.n_head_kv = st0.vkv_n_head_kv;
                    vcfg.head_dim_k = st0.vkv_head_dim_k;
                    vcfg.head_dim_v = st0.vkv_head_dim_v;
                    vcfg.block_tokens = st0.vkv_block_tokens;
                    vcfg.idx_dim = st0.vkv_idx_dim;
                    vcfg.quant = phollama::VkvQuantType::Q8_0;
                    vcfg.index_kind = phollama::VkvIndexKind::QsaPooledKey;
                    vcfg.hadamard_enabled = false;
                    vcfg.persistent = false;
                    vcfg.check_disk_guard = false;
                    auto store = std::make_shared<phollama::NvmeKvStore>(vcfg);
                    CHECK(store->open());

                    phollama::VkvSessionManager::Config sm_cfg;
                    sm_cfg.tracker_cfg.jaccard_threshold = 1.0f;
                    sm_cfg.tracker_cfg.max_age_steps = 4u;
                    sm_cfg.tracker_cfg.priority_top_k = 4u;
                    sm_cfg.gpu_type_k = phollama::VkvGpuKvFormat::Q8_0;
                    sm_cfg.gpu_type_v = phollama::VkvGpuKvFormat::Q8_0;
                    sm_cfg.n_head_kv = vcfg.n_head_kv;
                    sm_cfg.head_dim_k = vcfg.head_dim_k;
                    sm_cfg.head_dim_v = vcfg.head_dim_v;
                    sm_cfg.block_tokens = vcfg.block_tokens;
                    sm_cfg.max_prefetch_workers = 2u;
                    phollama::VkvSessionManager sm1(store, sm_cfg);

                    uint32_t first_qsa_layer = UINT32_MAX;
                    auto make_cbs = [&](phollama::VkvSessionManager* sm, uint32_t* out_first_layer) {
                        llama_vkv_callbacks cbs{};
                        cbs.append_cold_block = [](int32_t layer, llama_seq_id seq_id, llama_pos start_pos,
                                                   uint32_t n_valid, const void* k_bytes, size_t k_nbytes,
                                                   const void* v_bytes, size_t v_nbytes,
                                                   const float* pooled_idx_f32, uint32_t idx_dim,
                                                   uint64_t* out_phys_id, void* ud) -> bool {
                            (void)idx_dim;
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (!m || !m->store() || layer < 0 || seq_id < 0) return false;
                            return m->store()->append_block_raw(
                                static_cast<uint32_t>(seq_id), static_cast<uint32_t>(layer),
                                start_pos, n_valid, k_bytes, k_nbytes, v_bytes, v_nbytes,
                                pooled_idx_f32, nullptr, nullptr, out_phys_id);
                        };
                        cbs.on_seed_ws_slot = [](int32_t layer, llama_seq_id seq_id,
                                                 uint32_t slot, uint64_t phys_id,
                                                 uint32_t max_ws_blocks, void* ud) {
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (!m || layer < 0 || seq_id < 0) return;
                            m->seed_ws_slot(static_cast<uint32_t>(seq_id), static_cast<uint32_t>(layer),
                                            slot, phys_id, max_ws_blocks);
                        };
                        cbs.score_and_fetch = [](int32_t layer, llama_seq_id seq_id, const float* q_idx_f32,
                                                 uint32_t n_idx_heads, uint32_t n_tokens, uint32_t idx_dim,
                                                 uint32_t demand_blocks, uint32_t max_ws_blocks,
                                                 bool /*is_decode_single*/,
                                                 uint32_t* out_active_slots, bool* out_reused,
                                                 void* out_k_slot_bufs, size_t k_block_bytes,
                                                 void* out_v_slot_bufs, size_t v_block_bytes,
                                                 float* out_pooled_slot_bufs, uint32_t* out_delta_slot_indices,
                                                 uint32_t* out_n_delta, void* ud) -> bool {
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (!m || layer < 0 || seq_id < 0) return false;
                            return m->score_and_fetch_sync(
                                static_cast<uint32_t>(layer), static_cast<uint32_t>(seq_id),
                                q_idx_f32, n_idx_heads, n_tokens, idx_dim,
                                demand_blocks, max_ws_blocks,
                                out_active_slots, out_reused,
                                out_k_slot_bufs, k_block_bytes,
                                out_v_slot_bufs, v_block_bytes,
                                out_pooled_slot_bufs, out_delta_slot_indices, out_n_delta);
                        };
                        cbs.on_seq_fork = [](llama_seq_id src, llama_seq_id dst, void* ud) {
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (m && src >= 0 && dst >= 0) {
                                (void)m->fork_sequence(static_cast<uint32_t>(src), static_cast<uint32_t>(dst));
                            }
                        };
                        cbs.on_seq_rm = [](llama_seq_id seq_id, llama_pos p0, llama_pos p1, void* ud) {
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (m) m->remove_sequence(seq_id, p0, p1);
                        };
                        cbs.on_seq_keep = [](llama_seq_id seq_id, void* ud) {
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (m) m->keep_only_sequence(seq_id);
                        };
                        cbs.on_clear = [](void* ud) {
                            auto* m = static_cast<phollama::VkvSessionManager*>(ud);
                            if (m) m->clear_live_sequences();
                        };
                        cbs.user_data = sm;
                        (void)out_first_layer;
                        return cbs;
                    };
                    llama_vkv_callbacks cbs1 = make_cbs(&sm1, &first_qsa_layer);
                    llama_set_vkv_callbacks(c1, &cbs1);

                    // Prefill seq 0 and seq 1 with 448 tokens each to trigger cold eviction (> 128 hot).
                    constexpr int32_t kPrefill = 448;
                    for (llama_seq_id s = 0; s < 2; ++s) {
                        llama_batch_ext* b = llama_batch_ext_init(c1);
                        for (int32_t i = 0; i < kPrefill; ++i) {
                            const llama_token tok = static_cast<llama_token>(200 + s * 300 + (i % 197));
                            const int32_t bi = llama_batch_ext_add_token(b, s, tok);
                            llama_pos pa[4] = { i, i, i, 0 };
                            llama_batch_ext_set_pos(b, bi, pa);
                            llama_batch_ext_set_output_logits(b, bi, false);
                        }
                        CHECK(llama_process(c1, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                        llama_batch_ext_free(b);
                    }
                    llama_kv_runtime_stats st1{};
                    CHECK(llama_get_kv_runtime_stats(c1, &st1));
                    CHECK(st1.vkv_cold_blocks > 0u);
                    CHECK(store->stats().active_bytes > 0u);
                    for (uint32_t l = 0; l < vcfg.n_layers; ++l) {
                        if (store->sequence_block_count(0u, l) > 0u) {
                            first_qsa_layer = l;
                            break;
                        }
                    }
                    CHECK(first_qsa_layer != UINT32_MAX);
                    CHECK(store->sequence_block_count(1u, first_qsa_layer) > 0u);

                    // Save whole-context state BEFORE reference decode step.
                    const size_t state_sz = llama_state_get_size(c1);
                    CHECK(state_sz > 0u);
                    std::vector<uint8_t> state_buf(state_sz);
                    CHECK(llama_state_get_data(c1, state_buf.data(), state_buf.size()) == state_sz);

                    auto eval_next_token = [&](llama_context* ctx, llama_seq_id s, llama_token tok, llama_pos pos,
                                               std::vector<float>& out_logits) {
                        llama_batch_ext* b = llama_batch_ext_init(ctx);
                        const int32_t bi = llama_batch_ext_add_token(b, s, tok);
                        llama_pos pa[4] = { pos, pos, pos, 0 };
                        llama_batch_ext_set_pos(b, bi, pa);
                        llama_batch_ext_set_output_logits(b, bi, true);
                        CHECK(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
                        const float* lg = llama_get_logits_ith(ctx, bi);
                        CHECK(lg != nullptr);
                        out_logits.assign(lg, lg + n_vocab);
                        llama_batch_ext_free(b);
                    };

                    std::vector<float> ref_lg[2], got_lg[2];
                    eval_next_token(c1, 0, 777, kPrefill, ref_lg[0]);
                    eval_next_token(c1, 1, 888, kPrefill, ref_lg[1]);

                    // Snapshot seq 0 and seq 1 before restoring into c2 sharing store.
                    phollama::VkvSnapshotHandle sn0 = sm1.create_snapshot(0u);
                    phollama::VkvSnapshotHandle sn1 = sm1.create_snapshot(1u);
                    CHECK(sn0.valid() && sn1.valid());

                    // Verify whole-context restore into a fresh context (dest_seq_id == -1).
                    llama_context* c2 = llama_init_from_model(model, cp);
                    CHECK(c2 != nullptr);
                    phollama::VkvSessionManager sm2(store, sm_cfg);
                    CHECK(sm2.restore_snapshot(sn0, 0u));
                    CHECK(sm2.restore_snapshot(sn1, 1u));
                    llama_vkv_callbacks cbs2 = make_cbs(&sm2, nullptr);
                    llama_set_vkv_callbacks(c2, &cbs2);
                    CHECK(llama_state_set_data(c2, state_buf.data(), state_buf.size()) == state_sz);

                    eval_next_token(c2, 0, 777, kPrefill, got_lg[0]);
                    eval_next_token(c2, 1, 888, kPrefill, got_lg[1]);

                    float min_vkv_cos = 1.0f;
                    for (int s = 0; s < 2; ++s) {
                        double dot = 0.0, na = 0.0, nb = 0.0;
                        int32_t top_ref = 0, top_got = 0;
                        for (int32_t i = 0; i < n_vocab; ++i) {
                            const double a = ref_lg[s][static_cast<size_t>(i)];
                            const double b = got_lg[s][static_cast<size_t>(i)];
                            dot += a * b;
                            na += a * a;
                            nb += b * b;
                            if (ref_lg[s][static_cast<size_t>(i)] > ref_lg[s][static_cast<size_t>(top_ref)]) top_ref = i;
                            if (got_lg[s][static_cast<size_t>(i)] > got_lg[s][static_cast<size_t>(top_got)]) top_got = i;
                        }
                        const float cos_sim = static_cast<float>(dot / std::sqrt(na * nb));
                        if (cos_sim < min_vkv_cos) min_vkv_cos = cos_sim;
                        CHECK(cos_sim > 0.9999f);
                        CHECK(top_ref == top_got);
                    }
                    llama_set_vkv_callbacks(c2, nullptr);
                    llama_free(c2);
                    sn0.reset();
                    sn1.reset();

                    // seq_keep(1) must drop seq 0 VKV while preserving seq 1.
                    llama_memory_seq_keep(llama_get_memory(c1), 1);
                    CHECK(store->sequence_block_count(0u, first_qsa_layer) == 0u);
                    CHECK(store->sequence_block_count(1u, first_qsa_layer) > 0u);

                    // seq_rm(-1, -1, -1) must succeed and release all active NVMe bytes.
                    CHECK(llama_memory_seq_rm(llama_get_memory(c1), -1, -1, -1));
                    CHECK(store->stats().active_bytes == 0u);

                    llama_set_vkv_callbacks(c1, nullptr);
                    llama_free(c1);
                    sm1.shutdown_prefetch();
                    sm2.shutdown_prefetch();
                    store->close();
                    std::cout << "  [Qwen4VkvLifecycleAndWholeContextRestore] PASS (min_cos=" << min_vkv_cos << ")\n";
                }
            }

            llama_model_free(model);
        } else {
            std::cout << "  [Qwen4ExpVerifyTreeParity] SKIP (Qwen4 model not found)\n";
            std::cout << "  [Qwen4VkvLifecycleAndWholeContextRestore] SKIP (Qwen4 model not found)\n";
        }
    }
#endif

    // [MultiRoundStochasticTreeUnbiasedness]
    // Verify multi-round without-replacement stochastic SpecInfer with top_k/top_p/min_p/temp,
    // Horton-Strahler child permutation restored by sibling_round sorting, and exact two-pointer
    // residual subtraction including a zero-probability target token P(x0) = 0 < Q(x0).
    {
        struct TestTP {
            int32_t id;
            float p;
        };
        struct TestDraft {
            int32_t token;
            int32_t sibling_round;
            float q_selected;
            std::vector<TestTP> q_probs;
        };
        const int32_t V = 6;
        // Token 0 has P=0.0 (e.g. masked by Target top_p/grammar) while draft still puts high mass on it.
        const std::array<float, V> target_P = { 0.0f, 0.34f, 0.26f, 0.20f, 0.12f, 0.08f };
        const std::array<float, V> draft_scores = { 2.0f, 1.5f, 1.2f, 0.8f, 0.4f, 0.1f };
        const float top_p = 0.90f;
        const float min_p = 0.05f;
        const float temp = 0.70f;

        auto make_filtered_q = [&](const std::vector<int32_t>& excluded) -> std::vector<TestTP> {
            struct Cand { int32_t id; float s; };
            std::vector<Cand> cands;
            for (int32_t i = 0; i < V; ++i) {
                cands.push_back({i, draft_scores[static_cast<size_t>(i)]});
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                return (a.s != b.s) ? (a.s > b.s) : (a.id < b.id);
            });
            const float max_s1 = cands[0].s;
            std::vector<double> p1(cands.size(), 0.0);
            double s1 = 0.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                p1[i] = std::exp(static_cast<double>(cands[i].s - max_s1));
                s1 += p1[i];
            }
            for (double& v : p1) v /= s1;
            size_t keep_n = cands.size();
            double cum = 0.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                cum += p1[i];
                if (cum >= static_cast<double>(top_p)) {
                    keep_n = i + 1u;
                    break;
                }
            }
            cands.resize(std::max<size_t>(1u, keep_n));
            p1.resize(std::max<size_t>(1u, keep_n));
            const double thr = p1[0] * static_cast<double>(min_p);
            size_t wi = 1u;
            for (size_t i = 1u; i < cands.size(); ++i) {
                if (p1[i] >= thr) cands[wi++] = cands[i];
            }
            cands.resize(wi);
            wi = 0;
            for (size_t i = 0; i < cands.size(); ++i) {
                if (std::find(excluded.begin(), excluded.end(), cands[i].id) == excluded.end()) {
                    cands[wi++] = cands[i];
                }
            }
            cands.resize(wi);
            if (cands.empty()) return {};
            const float max_rem = cands[0].s;
            double sw = 0.0;
            std::vector<double> w(cands.size(), 0.0);
            for (size_t i = 0; i < cands.size(); ++i) {
                w[i] = std::exp(static_cast<double>(cands[i].s - max_rem) / static_cast<double>(temp));
                sw += w[i];
            }
            std::vector<TestTP> out;
            for (size_t i = 0; i < cands.size(); ++i) {
                out.push_back({cands[i].id, static_cast<float>(w[i] / sw)});
            }
            std::sort(out.begin(), out.end(), [](const TestTP& a, const TestTP& b) { return a.id < b.id; });
            return out;
        };

        std::mt19937_64 rng(9001007ULL);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::array<int64_t, V> counts{};
        const int64_t N = 60000;
        for (int64_t it = 0; it < N; ++it) {
            std::vector<int32_t> excl;
            std::vector<TestDraft> drafts;
            for (int32_t r = 0; r < 3; ++r) {
                auto q = make_filtered_q(excl);
                if (q.empty()) break;
                double draw = u01(rng);
                int32_t tok = q.back().id;
                float q_sel = q.back().p;
                for (const auto& tp : q) {
                    draw -= static_cast<double>(tp.p);
                    if (draw < 0.0) {
                        tok = tp.id;
                        q_sel = tp.p;
                        break;
                    }
                }
                excl.push_back(tok);
                drafts.push_back({tok, r, q_sel, std::move(q)});
            }
            // Simulate Horton-Strahler reordering (reverse order), then restore by sibling_round.
            std::reverse(drafts.begin(), drafts.end());
            std::sort(drafts.begin(), drafts.end(), [](const TestDraft& a, const TestDraft& b) {
                if (a.sibling_round != b.sibling_round) return a.sibling_round < b.sibling_round;
                return a.q_selected > b.q_selected;
            });

            std::vector<TestTP> cur_p;
            for (int32_t i = 0; i < V; ++i) {
                if (target_P[static_cast<size_t>(i)] > 0.0f) {
                    cur_p.push_back({i, target_P[static_cast<size_t>(i)]});
                }
            }
            int32_t emitted = -1;
            for (const auto& d : drafts) {
                if (cur_p.empty()) break;
                float p_c = 0.0f;
                for (const auto& tp : cur_p) {
                    if (tp.id == d.token) {
                        p_c = tp.p;
                        break;
                    }
                }
                const bool acc = (p_c > 0.0f) &&
                                 (d.q_selected <= 0.0f || u01(rng) <= std::min(1.0, static_cast<double>(p_c) / d.q_selected));
                if (acc) {
                    emitted = d.token;
                    break;
                }
                size_t qj = 0;
                const size_t qn = d.q_probs.size();
                double rem_sum = 0.0;
                size_t out_w = 0;
                for (size_t ti = 0; ti < cur_p.size(); ++ti) {
                    const int32_t tid = cur_p[ti].id;
                    while (qj < qn && d.q_probs[qj].id < tid) ++qj;
                    const float qv = (qj < qn && d.q_probs[qj].id == tid) ? d.q_probs[qj].p : 0.0f;
                    const float w = std::max(0.0f, cur_p[ti].p - qv);
                    if (w > 0.0f) {
                        cur_p[out_w++] = {tid, w};
                        rem_sum += static_cast<double>(w);
                    }
                }
                cur_p.resize(out_w);
                if (rem_sum <= 1e-12) {
                    cur_p.clear();
                    break;
                }
                const float inv_rem = static_cast<float>(1.0 / rem_sum);
                for (auto& tp : cur_p) tp.p *= inv_rem;
            }
            if (emitted < 0) {
                double draw = u01(rng);
                emitted = cur_p.back().id;
                for (const auto& tp : cur_p) {
                    draw -= static_cast<double>(tp.p);
                    if (draw < 0.0) {
                        emitted = tp.id;
                        break;
                    }
                }
            }
            CHECK(emitted >= 0 && emitted < V);
            counts[static_cast<size_t>(emitted)]++;
        }
        CHECK(counts[0] == 0);
        double max_err = 0.0;
        double tv = 0.0;
        for (int32_t i = 0; i < V; ++i) {
            const double emp = static_cast<double>(counts[static_cast<size_t>(i)]) / static_cast<double>(N);
            const double err = std::fabs(emp - static_cast<double>(target_P[static_cast<size_t>(i)]));
            if (err > max_err) max_err = err;
            tv += 0.5 * err;
        }
        CHECK(max_err < 0.01 && tv < 0.01);
        std::cout << "  [MultiRoundStochasticTreeUnbiasedness] PASS (N=" << N
                  << ", max_err=" << max_err << ", tv=" << tv << ")\n";
    }

#if defined(PHOLLAMA_HAS_LLAMACPP)
    {
        ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev != nullptr) {
            ggml_backend_t gpu_be = ggml_backend_dev_init(gpu_dev, nullptr);
            CHECK(gpu_be != nullptr);

            // [MetalQ5KLmHeadNsg1Parity]: exercises ne01 >= 32768 -> nsg=1, nt=2, smem=0
            {
                const int64_t K = 256;
                const int64_t N = 32768;
                const size_t q_row = ggml_row_size(GGML_TYPE_Q5_K, K);
                std::vector<float> wf(static_cast<size_t>(N * K));
                std::vector<float> imat(static_cast<size_t>(K), 1.0f);
                for (size_t i = 0; i < wf.size(); ++i) {
                    wf[i] = std::sin(static_cast<float>(i % 8191) * 0.031f + static_cast<float>(i / 8191) * 0.17f) * 0.25f;
                }
                ggml_quantize_init(GGML_TYPE_Q5_K);
                std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
                CHECK(ggml_quantize_chunk(GGML_TYPE_Q5_K, wf.data(), wq.data(), 0, N, K, imat.data()) == wq.size());
                const auto* tr = ggml_get_type_traits(GGML_TYPE_Q5_K);
                CHECK(tr != nullptr && tr->to_float != nullptr);

                // Spot-check representative rows spanning first, middle, and tail tiles
                std::vector<int64_t> check_rows = {0, 1, 7, 15, 16, 1024, 16383, 16384, 32752, 32766, 32767};
                std::vector<std::vector<float>> ref_rows(check_rows.size(), std::vector<float>(static_cast<size_t>(K)));
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    tr->to_float(wq.data() + static_cast<size_t>(check_rows[ri]) * q_row, ref_rows[ri].data(), K);
                }

                float max_err = 0.0f;
                for (int64_t M : {int64_t(2), int64_t(4), int64_t(7), int64_t(8)}) {
                    std::vector<float> xv(static_cast<size_t>(M * K));
                    for (size_t i = 0; i < xv.size(); ++i) {
                        xv[i] = std::cos(static_cast<float>(i) * 0.053f) * 0.4f;
                    }
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, K, N);
                    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                    ggml_backend_graph_compute(gpu_be, gf);
                    std::vector<float> got(static_cast<size_t>(M * N));
                    ggml_backend_tensor_get(Y, got.data(), 0, got.size() * sizeof(float));
                    for (int64_t m = 0; m < M; ++m) {
                        for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                            const int64_t r = check_rows[ri];
                            double acc = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(ref_rows[ri][static_cast<size_t>(k)]) * xv[static_cast<size_t>(m * K + k)];
                            }
                            const float err = std::fabs(got[static_cast<size_t>(m * N + r)] - static_cast<float>(acc));
                            if (err > max_err) max_err = err;
                        }
                    }
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
                CHECK(max_err < 5e-3f);
                std::cout << "  [MetalQ5KLmHeadNsg1Parity] PASS (max_abs_err=" << max_err << ")\n";
            }

            // [MetalMoe4PassAndHalfMmaParity]: 4-pass down_exps + half4x4 MMA + dot16_*_tg
            {
                float max_err = 0.0f;
                for (ggml_type qtype : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
                    ggml_quantize_init(qtype);
                    const auto* tr = ggml_get_type_traits(qtype);
                    CHECK(tr != nullptr && tr->to_float != nullptr);
                    for (int64_t N : {int64_t(1500), int64_t(2048)}) {
                        const int64_t K = 512, n_exp = 4, n_used = 2, n_tok = 8;
                        const size_t q_row = ggml_row_size(qtype, K);
                        std::vector<float> wf(static_cast<size_t>(n_exp * N * K));
                        std::vector<float> imat(static_cast<size_t>(K), 1.0f);
                        for (size_t i = 0; i < wf.size(); ++i) {
                            wf[i] = std::sin(static_cast<float>(i % 4099) * 0.027f + static_cast<float>(i / 4099) * 0.13f) * 0.3f;
                        }
                        std::vector<uint8_t> wq(static_cast<size_t>(n_exp * N) * q_row);
                        CHECK(ggml_quantize_chunk(qtype, wf.data(), wq.data(), 0, n_exp * N, K, imat.data()) == wq.size());

                        std::vector<float> bv(static_cast<size_t>(n_tok * n_used * K));
                        for (size_t i = 0; i < bv.size(); ++i) {
                            bv[i] = std::cos(static_cast<float>(i) * 0.039f) * 0.4f;
                        }
                        std::vector<int32_t> ids(static_cast<size_t>(n_tok * n_used));
                        for (int64_t t = 0; t < n_tok; ++t) {
                            ids[static_cast<size_t>(t * n_used + 0)] = (t < 7) ? 0 : 1; // 7 tokens -> expert 0 (nr1 >= 2)
                            ids[static_cast<size_t>(t * n_used + 1)] = (t == 0) ? 2 : 3; // 1 token -> expert 2 (nr1 == 1)
                        }

                        ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                        ggml_context* ctx = ggml_init(gp);
                        ggml_tensor* W = ggml_new_tensor_3d(ctx, qtype, K, N, n_exp);
                        ggml_tensor* B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
                        ggml_tensor* IDS = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                        ggml_tensor* OUT = ggml_mul_mat_id(ctx, W, B, IDS);
                        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 64, false);
                        ggml_build_forward_expand(gf, OUT);
                        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_be);
                        CHECK(buf != nullptr);
                        ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                        ggml_backend_tensor_set(B, bv.data(), 0, bv.size() * sizeof(float));
                        ggml_backend_tensor_set(IDS, ids.data(), 0, ids.size() * sizeof(int32_t));
                        ggml_backend_graph_compute(gpu_be, gf);
                        std::vector<float> got(static_cast<size_t>(n_tok * n_used * N));
                        ggml_backend_tensor_get(OUT, got.data(), 0, got.size() * sizeof(float));

                        std::vector<int64_t> check_n = {0, 31, 32, 375, 749, N / 2, N - 33, N - 1};
                        std::vector<float> ref_row(static_cast<size_t>(K));
                        for (int64_t t = 0; t < n_tok; ++t) {
                            for (int64_t u = 0; u < n_used; ++u) {
                                const int32_t ex = ids[static_cast<size_t>(t * n_used + u)];
                                const float* brow = bv.data() + static_cast<size_t>((t * n_used + u) * K);
                                for (int64_t n : check_n) {
                                    tr->to_float(wq.data() + static_cast<size_t>(ex * N + n) * q_row, ref_row.data(), K);
                                    double acc = 0.0;
                                    for (int64_t k = 0; k < K; ++k) {
                                        acc += static_cast<double>(ref_row[static_cast<size_t>(k)]) * brow[static_cast<size_t>(k)];
                                    }
                                    const float err = std::fabs(got[static_cast<size_t>((t * n_used + u) * N + n)] - static_cast<float>(acc));
                                    if (err > max_err) max_err = err;
                                }
                            }
                        }
                        ggml_backend_buffer_free(buf);
                        ggml_free(ctx);
                    }
                }
                // Dense ggml_mul_mat on IQ4_XS (ne00=512, ne01=64, ne11=7)
                {
                    ggml_quantize_init(GGML_TYPE_IQ4_XS);
                    const auto* tr = ggml_get_type_traits(GGML_TYPE_IQ4_XS);
                    const int64_t K = 512, N = 64, M = 7;
                    const size_t q_row = ggml_row_size(GGML_TYPE_IQ4_XS, K);
                    std::vector<float> wf(static_cast<size_t>(N * K));
                    std::vector<float> imat(static_cast<size_t>(K), 1.0f);
                    std::vector<float> xv(static_cast<size_t>(M * K));
                    for (size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.35f;
                    for (size_t i = 0; i < xv.size(); ++i) xv[i] = std::cos(static_cast<float>(i) * 0.047f) * 0.45f;
                    std::vector<uint8_t> wq(static_cast<size_t>(N) * q_row);
                    CHECK(ggml_quantize_chunk(GGML_TYPE_IQ4_XS, wf.data(), wq.data(), 0, N, K, imat.data()) == wq.size());
                    ggml_init_params gp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
                    ggml_context* ctx = ggml_init(gp);
                    ggml_tensor* W = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_XS, K, N);
                    ggml_tensor* X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
                    ggml_tensor* Y = ggml_mul_mat(ctx, W, X);
                    ggml_cgraph* gf = ggml_new_graph_custom(ctx, 32, false);
                    ggml_build_forward_expand(gf, Y);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_be);
                    CHECK(buf != nullptr);
                    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(X, xv.data(), 0, xv.size() * sizeof(float));
                    ggml_backend_graph_compute(gpu_be, gf);
                    std::vector<float> got(static_cast<size_t>(M * N));
                    ggml_backend_tensor_get(Y, got.data(), 0, got.size() * sizeof(float));
                    std::vector<float> ref_row(static_cast<size_t>(K));
                    for (int64_t m = 0; m < M; ++m) {
                        for (int64_t n = 0; n < N; ++n) {
                            tr->to_float(wq.data() + static_cast<size_t>(n) * q_row, ref_row.data(), K);
                            double acc = 0.0;
                            for (int64_t k = 0; k < K; ++k) {
                                acc += static_cast<double>(ref_row[static_cast<size_t>(k)]) * xv[static_cast<size_t>(m * K + k)];
                            }
                            const float err = std::fabs(got[static_cast<size_t>(m * N + n)] - static_cast<float>(acc));
                            if (err > max_err) max_err = err;
                        }
                    }
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
                CHECK(max_err < 2e-2f);
                std::cout << "  [MetalMoe4PassAndHalfMmaParity] PASS (max_abs_err=" << max_err << ")\n";
            }

            ggml_backend_free(gpu_be);
        } else {
            std::cout << "  [MetalQ5KLmHeadNsg1Parity] SKIP (no GPU backend)\n";
            std::cout << "  [MetalMoe4PassAndHalfMmaParity] SKIP (no GPU backend)\n";
        }
    }
#endif

    // Regression: DenseDiskCache (.phdc) must persist and hit cleanly on models with tied embeddings
    // (TENSOR_DUPLICATED token_embd.weight, as in Gemma4ForConditionalGeneration).
    {
        const std::string g4_dir = tmp_dir + "/gemma4_tied_phdc";
        const std::string g4_cache = tmp_dir + "/gemma4_phdc_cache";
        ::mkdir(g4_dir.c_str(), 0755);
        ::mkdir(g4_cache.c_str(), 0755);

        const uint32_t n_vocab = 64;
        const uint32_t n_embd = 256;
        const uint32_t n_ff = 256;
        const uint32_t n_head = 4;
        const uint32_t n_kv = 2;
        const uint32_t n_kv_global = 1;
        const uint32_t head_dim = 64;
        const uint32_t global_head_dim = 64;
        const uint32_t n_layers = 2;

        std::string g4_tok;
        {
            std::ostringstream oss;
            oss << R"({"version":"1.0","model":{"type":"BPE","vocab":{)";
            for (uint32_t i = 0; i < n_vocab; ++i) {
                if (i) oss << ",";
                std::string tok;
                if (i == 0) tok = "<pad>";
                else if (i == 1) tok = "<eos>";
                else if (i == 2) tok = "<bos>";
                else if (i == 3) tok = "<unk>";
                else if (i == 4) tok = "a";
                else if (i == 5) tok = "b";
                else if (i == 6) tok = "ab";
                else tok = "t" + std::to_string(i);
                oss << "\"" << tok << "\":" << i;
            }
            oss << R"(},"merges":["a b"]}})";
            g4_tok = oss.str();
        }
        const std::string g4_cfg = R"({
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "tie_word_embeddings": true,
            "bos_token_id": 2,
            "eos_token_id": 1,
            "text_config": {
                "model_type": "gemma4_text",
                "vocab_size": 64,
                "hidden_size": 256,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": 1,
                "head_dim": 64,
                "global_head_dim": 64,
                "hidden_size_per_layer_input": 0,
                "num_kv_shared_layers": 0,
                "sliding_window": 128,
                "layer_types": ["sliding_attention", "full_attention"],
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "tie_word_embeddings": true,
                "bos_token_id": 2,
                "eos_token_id": 1,
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25}
                }
            }
        })";
        std::ofstream(g4_dir + "/config.json") << g4_cfg;
        std::ofstream(g4_dir + "/tokenizer.json") << g4_tok;
        std::ofstream(g4_dir + "/tokenizer_config.json") << R"({"bos_token":"<bos>","eos_token":"<eos>"})";

        auto make_f32_det = [](size_t n, uint32_t seed, bool ones) {
            std::vector<uint8_t> buf(n * sizeof(float));
            float* p = reinterpret_cast<float*>(buf.data());
            for (size_t i = 0; i < n; ++i) {
                p[i] = ones ? 1.0f : (0.04f * std::sin(static_cast<float>(i * 13 + seed * 7)));
            }
            return buf;
        };

        std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
        // Tied embeddings: NO lm_head.weight, so llama.cpp duplicates token_embd.weight as output.
        ts.emplace_back("model.language_model.embed_tokens.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32_det(n_vocab * n_embd, 1, false));
        ts.emplace_back("model.language_model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_det(n_embd, 2, true));
        for (uint32_t l = 0; l < n_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            const bool is_swa = (l == 0);
            const uint32_t l_kv = is_swa ? n_kv : n_kv_global;
            const uint32_t l_hd = is_swa ? head_dim : global_head_dim;
            ts.emplace_back(p + "input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_det(n_embd, 10 + l, true));
            ts.emplace_back(p + "post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_det(n_embd, 20 + l, true));
            ts.emplace_back(p + "pre_feedforward_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_det(n_embd, 30 + l, true));
            ts.emplace_back(p + "post_feedforward_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_det(n_embd, 40 + l, true));
            ts.emplace_back(p + "self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_head * l_hd, n_embd}, make_f32_det(n_head * l_hd * n_embd, 50 + l, false));
            ts.emplace_back(p + "self_attn.k_proj.weight", "F32", std::vector<int64_t>{l_kv * l_hd, n_embd}, make_f32_det(l_kv * l_hd * n_embd, 60 + l, false));
            ts.emplace_back(p + "self_attn.v_proj.weight", "F32", std::vector<int64_t>{l_kv * l_hd, n_embd}, make_f32_det(l_kv * l_hd * n_embd, 70 + l, false));
            ts.emplace_back(p + "self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_head * l_hd}, make_f32_det(n_embd * n_head * l_hd, 80 + l, false));
            ts.emplace_back(p + "self_attn.q_norm.weight", "F32", std::vector<int64_t>{l_hd}, make_f32_det(l_hd, 90 + l, true));
            ts.emplace_back(p + "self_attn.k_norm.weight", "F32", std::vector<int64_t>{l_hd}, make_f32_det(l_hd, 100 + l, true));
            ts.emplace_back(p + "mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32_det(n_ff * n_embd, 110 + l, false));
            ts.emplace_back(p + "mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32_det(n_ff * n_embd, 120 + l, false));
            ts.emplace_back(p + "mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32_det(n_embd * n_ff, 130 + l, false));
        }
        write_safetensors_single(g4_dir + "/model.safetensors", "", ts);

        const char* prev_dir_c = std::getenv("PHOLLAMA_DENSE_CACHE_DIR");
        const bool had_prev_dir = (prev_dir_c != nullptr);
        const std::string prev_dir = had_prev_dir ? prev_dir_c : "";
        ::setenv("PHOLLAMA_DENSE_CACHE_DIR", g4_cache.c_str(), 1);
        struct EnvRestore {
            bool had;
            std::string val;
            ~EnvRestore() {
                if (had) ::setenv("PHOLLAMA_DENSE_CACHE_DIR", val.c_str(), 1);
                else ::unsetenv("PHOLLAMA_DENSE_CACHE_DIR");
            }
        } env_guard{had_prev_dir, prev_dir};

        phollama::EngineLoadOptions lo;
        lo.context_size = 64;
        lo.n_batch = 16;
        lo.n_parallel = 1;
        lo.n_gpu_layers = 0;
        lo.lazy_mode = "on";
        lo.dense_quant = "q4_0";
        lo.enable_prefix_cache = false;

        std::vector<float> logits1, logits2;
        {
            auto e1 = phollama::load_engine(g4_dir, lo);
            CHECK(e1->eval_next_logits({2u, 4u, 5u}, logits1));
        }

        size_t phdc_count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(g4_cache)) {
            const std::string fn = entry.path().filename().string();
            if (fn.find("dense-q4_0-") == 0 && fn.size() > 5 && fn.substr(fn.size() - 5) == ".phdc") {
                ++phdc_count;
            }
        }
        CHECK(phdc_count == 1);

        {
            auto e2 = phollama::load_engine(g4_dir, lo);
            CHECK(e2->eval_next_logits({2u, 4u, 5u}, logits2));
        }
        CHECK(logits1.size() == logits2.size() && !logits1.empty());
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits1.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(logits1[i] - logits2[i]));
        }
        CHECK(max_diff < 1e-4f);
        std::cout << "  [DenseDiskCacheTiedGemma4] PASS (max_diff=" << max_diff << ")\n";
    }

    // Regression: Unigram SafeTensors -> UGM byte-fallback + Harmony chat/parsing/think_relay
    {
        // 1. Harmony parsing & streaming
        {
            const std::string raw =
                "<|start|>assistant<|channel|>analysis<|message|>plan<|end|>"
                "<|start|>assistant<|channel|>final<|message|>答え<|return|>";
            const auto parsed = phollama::parse_assistant_output_text(raw);
            CHECK(parsed.reasoning_content == "plan");
            CHECK(parsed.content == "答え");

            phollama::ThinkStreamSplitter sp(false);
            phollama::ChatStreamCallbacks cb;
            std::string r_acc, c_acc;
            std::vector<std::string> order;
            int end_count = 0;
            cb.on_reasoning = [&](std::string_view sv) {
                r_acc.append(sv.data(), sv.size());
                order.push_back("r");
            };
            cb.on_think_end = [&]() {
                ++end_count;
                order.push_back("end");
            };
            cb.on_content = [&](std::string_view sv) {
                c_acc.append(sv.data(), sv.size());
                order.push_back("c");
            };
            sp.feed(raw, cb);
            sp.finish(cb);
            CHECK(r_acc == "plan");
            CHECK(c_acc == "答え");
            CHECK(end_count == 1);
            CHECK(c_acc.find("<|channel|>") == std::string::npos);
            CHECK(c_acc.find("<|message|>") == std::string::npos);
            CHECK(c_acc.find("<|end|>") == std::string::npos);
            CHECK(c_acc.find("<|return|>") == std::string::npos);
            size_t first_end = order.size();
            for (size_t i = 0; i < order.size(); ++i) {
                if (order[i] == "end") { first_end = i; break; }
            }
            CHECK(first_end < order.size());
            for (size_t i = 0; i < first_end; ++i) CHECK(order[i] == "r");
            for (size_t i = first_end + 1; i < order.size(); ++i) CHECK(order[i] == "c");
        }

        // 2. Harmony think_relay Stage 2 prompt formatting
        {
            struct MockHarmonyEngine final : public phollama::InferenceEngine {
                phollama::ModelMetadata meta;
                bool is_writer = false;
                mutable std::vector<uint32_t> last_prompt_ids;
                mutable std::string last_formatted;
                MockHarmonyEngine(std::string name, bool writer) : is_writer(writer) {
                    meta.model_name = std::move(name);
                    meta.architecture = "llama";
                    meta.format = "mock";
                    meta.vocab_size = 64;
                    meta.max_context_tokens = 2048;
                }
                const phollama::ModelMetadata& metadata() const override { return meta; }
                std::vector<uint32_t> tokenize(std::string_view s, bool) const override {
                    last_formatted = std::string(s);
                    return {1u, 2u};
                }
                std::string detokenize(const std::vector<uint32_t>&, bool) const override { return ""; }
                std::string format_chat(const std::vector<phollama::ChatMessage>&, const phollama::JsonArray&, bool) const override {
                    if (is_writer) {
                        return "<|start|>system<|message|>You are LLM-jp-4.\n# Valid channels: analysis, commentary, final.<|end|>"
                               "<|start|>user<|message|>Hi<|end|><|start|>assistant";
                    }
                    return "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n";
                }
                phollama::ParsedAssistantReply parse_assistant_output(std::string_view raw) const override {
                    return phollama::parse_assistant_output_text(raw);
                }
                std::vector<std::string> default_stop_sequences() const override { return {"<|return|>"}; }
                phollama::GenerationResult generate(
                    const std::vector<uint32_t>& ids, const phollama::SamplingParams&,
                    const std::function<bool(uint32_t, std::string_view)>& on_tok) const override {
                    last_prompt_ids = ids;
                    phollama::GenerationResult r;
                    r.text = is_writer ? "最終回答" : "stage1-note";
                    if (on_tok) on_tok(1u, r.text);
                    return r;
                }
                std::string inspect_report() const override { return "mock_harmony"; }
            };
            auto r_eng = std::make_shared<MockHarmonyEngine>("reasoner", false);
            auto w_eng = std::make_shared<MockHarmonyEngine>("harmony_writer", true);
            phollama::FusionConfig fcfg;
            fcfg.mode = phollama::FusionMode::ThinkRelay;
            fcfg.models = {"reasoner", "harmony_writer"};
            phollama::OrchestratedFusionEngine relay(
                fcfg,
                [&](const std::string& id) -> std::shared_ptr<phollama::InferenceEngine> {
                    return (id == "reasoner") ? r_eng : w_eng;
                },
                r_eng->metadata());
            phollama::SamplingParams sp;
            sp.reasoning_budget_tokens = 32;
            sp.max_tokens = 64;
            std::vector<phollama::ChatMessage> msgs = {{"user", "Hi", "", {}}};
            const auto out = relay.generate_chat(msgs, {}, sp, nullptr);
            CHECK(out.text.find("最終回答") != std::string::npos);
            CHECK(w_eng->last_formatted.find(
                      "<|channel|>analysis<|message|>stage1-note<|end|><|start|>assistant<|channel|>final<|message|>") !=
                  std::string::npos);
        }

        // 3. Synthetic Unigram SafeTensors -> UGM byte-fallback + Harmony chat_template.jinja
        {
            const std::string ugm_dir = tmp_dir + "/ugm_harmony_llama";
            ::mkdir(ugm_dir.c_str(), 0755);
            constexpr uint32_t n_vocab = 288;
            constexpr uint32_t n_embd = 64;
            constexpr uint32_t n_ff = 64;
            constexpr uint32_t n_head = 4;
            constexpr uint32_t n_kv = 2;
            constexpr uint32_t head_dim = 16;

            std::vector<std::pair<std::string, double>> ugm_vocab(n_vocab, {"", -15.0});
            ugm_vocab[0] = {"<|unk|>", 0.0};
            ugm_vocab[1] = {"<|startoftext|>", 0.0};
            ugm_vocab[2] = {"<|return|>", 0.0};
            ugm_vocab[4] = {"<|endoftext|>", 0.0};
            ugm_vocab[8] = {"<|constrain|>", 0.0};
            ugm_vocab[9] = {"<|channel|>", 0.0};
            ugm_vocab[10] = {"<|start|>", 0.0};
            ugm_vocab[11] = {"<|end|>", 0.0};
            ugm_vocab[12] = {"<|message|>", 0.0};
            ugm_vocab[13] = {"<|call|>", 0.0};
            for (uint32_t i = 3; i < 16; ++i) {
                if (ugm_vocab[i].first.empty()) ugm_vocab[i] = {"<|res_" + std::to_string(i) + "|>", 0.0};
            }
            constexpr uint32_t kByteBase = 16;
            for (uint32_t b = 0; b < 256; ++b) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                ugm_vocab[kByteBase + b] = {buf, 0.0};
            }
            constexpr uint32_t kTokHelloPrefix = 272;
            ugm_vocab[272] = {"▁こんにちは", -11.4};
            ugm_vocab[273] = {"こんにちは", -12.6};
            ugm_vocab[274] = {"▁", -3.5};
            ugm_vocab[275] = {"世", -9.0};
            ugm_vocab[276] = {"界", -9.1};
            ugm_vocab[277] = {"こ", -10.7};
            ugm_vocab[278] = {"ん", -10.9};
            ugm_vocab[279] = {"に", -7.2};
            ugm_vocab[280] = {"ち", -11.3};
            ugm_vocab[281] = {"は", -6.8};
            for (uint32_t i = 282; i < n_vocab; ++i) {
                ugm_vocab[i] = {"u" + std::to_string(i), -16.0};
            }

            std::ostringstream tok_ss;
            tok_ss << R"({"version":"1.0","added_tokens":[)";
            for (int id : {0, 1, 2, 4, 8, 9, 10, 11, 12, 13}) {
                if (id != 0) tok_ss << ",";
                tok_ss << R"({"id":)" << id << R"(,"content":")" << ugm_vocab[id].first << R"(","special":true})";
            }
            tok_ss << R"(],"normalizer":{"type":"Sequence","normalizers":[)"
                   << R"({"type":"Replace","pattern":{"Regex":"(?<!\\n)^"},"content":"▁"},)"
                   << R"({"type":"Replace","pattern":{"Regex":" "},"content":"▁"}]},)"
                   << R"("model":{"type":"Unigram","unk_id":0,"vocab":[)";
            for (uint32_t i = 0; i < n_vocab; ++i) {
                if (i) tok_ss << ",";
                tok_ss << "[\"" << ugm_vocab[i].first << "\"," << ugm_vocab[i].second << "]";
            }
            tok_ss << "]}}";

            std::ofstream(ugm_dir + "/config.json") << R"({
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "vocab_size": 288,
                "hidden_size": 64,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 500000,
                "tie_word_embeddings": true,
                "bos_token_id": 1,
                "eos_token_id": [2, 13],
                "pad_token_id": 4
            })";
            std::ofstream(ugm_dir + "/tokenizer.json") << tok_ss.str();
            std::ofstream(ugm_dir + "/tokenizer_config.json") << R"({
                "add_bos_token": true,
                "add_eos_token": false,
                "bos_token": "<|startoftext|>",
                "eos_token": "<|return|>",
                "pad_token": "<|endoftext|>",
                "unk_token": "<|unk|>"
            })";
            std::ofstream(ugm_dir + "/chat_template.jinja")
                << "You are LLM-jp-4\n"
                   "<|channel|>analysis<|message|><|end|>"
                   "<|channel|>final<|message|><|return|>";

            auto make_f32_ugm = [](size_t n, float val) {
                std::vector<uint8_t> buf(n * sizeof(float));
                float* p = reinterpret_cast<float*>(buf.data());
                for (size_t i = 0; i < n; ++i) p[i] = val;
                return buf;
            };
            std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;
            ts.emplace_back("model.embed_tokens.weight", "F32", std::vector<int64_t>{n_vocab, n_embd}, make_f32_ugm(n_vocab * n_embd, 0.01f));
            ts.emplace_back("model.norm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_ugm(n_embd, 1.0f));
            const std::string lp = "model.layers.0.";
            ts.emplace_back(lp + "input_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_ugm(n_embd, 1.0f));
            ts.emplace_back(lp + "post_attention_layernorm.weight", "F32", std::vector<int64_t>{n_embd}, make_f32_ugm(n_embd, 1.0f));
            ts.emplace_back(lp + "self_attn.q_proj.weight", "F32", std::vector<int64_t>{n_head * head_dim, n_embd}, make_f32_ugm(n_head * head_dim * n_embd, 0.01f));
            ts.emplace_back(lp + "self_attn.k_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32_ugm(n_kv * head_dim * n_embd, 0.01f));
            ts.emplace_back(lp + "self_attn.v_proj.weight", "F32", std::vector<int64_t>{n_kv * head_dim, n_embd}, make_f32_ugm(n_kv * head_dim * n_embd, 0.01f));
            ts.emplace_back(lp + "self_attn.o_proj.weight", "F32", std::vector<int64_t>{n_embd, n_head * head_dim}, make_f32_ugm(n_embd * n_head * head_dim, 0.01f));
            ts.emplace_back(lp + "mlp.gate_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32_ugm(n_ff * n_embd, 0.01f));
            ts.emplace_back(lp + "mlp.up_proj.weight", "F32", std::vector<int64_t>{n_ff, n_embd}, make_f32_ugm(n_ff * n_embd, 0.01f));
            ts.emplace_back(lp + "mlp.down_proj.weight", "F32", std::vector<int64_t>{n_embd, n_ff}, make_f32_ugm(n_embd * n_ff, 0.01f));
            write_safetensors_single(ugm_dir + "/model.safetensors", "", ts);

            phollama::EngineLoadOptions lo;
            lo.context_size = 64;
            lo.n_batch = 16;
            lo.n_parallel = 1;
            lo.n_gpu_layers = 0;
            lo.lazy_mode = "off";
            lo.dense_quant = "";
            lo.enable_prefix_cache = false;
            auto eng = phollama::load_engine(ugm_dir, lo);

            const auto ids = eng->tokenize("こんにちは\n世界", false);
            CHECK(std::find(ids.begin(), ids.end(), kTokHelloPrefix) != ids.end());
            CHECK(std::find(ids.begin(), ids.end(), kByteBase + 0x0Au) != ids.end());
            CHECK(std::find(ids.begin(), ids.end(), 0u) == ids.end());

            const std::string fmt = eng->format_chat({{"user", "こんにちは", "", {}}}, {}, true);
            CHECK(fmt.find("# Valid channels: analysis, commentary, final.") != std::string::npos);
            CHECK(fmt.find("<|start|>user<|message|>こんにちは<|end|><|start|>assistant") != std::string::npos);
        }

        std::cout << "  [UnigramUgmAndHarmony] PASS\n";
    }

    // [EngineConfigParallelPersistence] Verify AppStorageConfig::n_parallel round-trip
    // and ModelRegistry preserving explicit n_parallel = 4 against smart defaults.
    {
        const std::string cfg_path = tmp_dir + "/phollama_test_parallel_cfg.json";
        const char* prev_cfg = std::getenv("PHOLLAMA_CONFIG_PATH");
        std::string saved_cfg = prev_cfg ? prev_cfg : "";
        ::setenv("PHOLLAMA_CONFIG_PATH", cfg_path.c_str(), 1);
        phollama::AppStorageConfig sc;
        sc.context_size = 262144;
        sc.kv_virtual_mode = "on";
        sc.kv_virtual_quant = "hq4_0";
        sc.n_parallel = 4;
        std::string serr;
        CHECK(phollama::save_app_storage_config(sc, &serr));
        bool found = false;
        const phollama::AppStorageConfig loaded = phollama::load_app_storage_config(&found);
        CHECK(found);
        CHECK(loaded.n_parallel == 4u);
        CHECK(loaded.context_size == 262144u);
        if (prev_cfg) ::setenv("PHOLLAMA_CONFIG_PATH", saved_cfg.c_str(), 1);
        else ::unsetenv("PHOLLAMA_CONFIG_PATH");

        phollama::ModelRegistry reg;
        (void)reg.update_engine_config_and_unload(262144u, "on", "hq4_0", 512u, 16384u, "", 4u);
        auto opts4 = reg.default_load_options_copy();
        CHECK(opts4.n_parallel == 4u && opts4.n_parallel_explicit);
        (void)reg.update_engine_config_and_unload(262144u, "on", "hq4_0", 512u, 16384u, "", 0u);
        auto opts0 = reg.default_load_options_copy();
        CHECK(!opts0.n_parallel_explicit);
        std::cout << "  [EngineConfigParallelPersistence] PASS\n";
    }

    // [UmaSmartDefaultsParallelKvReserve]
    {
        constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
        phollama::SmartLoadModelHints hints;
        hints.has_moe_info = true;
        hints.is_moe = true;
        hints.moe_weight_bytes = 30ULL * kGiB;
        hints.kv_q8_bytes_per_token = 20480ULL;
        hints.avail_ram_bytes = 30ULL * kGiB;

        size_t cache_mib[4] = {};
        const uint32_t pars[4] = {1u, 2u, 4u, 8u};
        for (size_t i = 0; i < 4; ++i) {
            phollama::EngineLoadOptions lo;
            lo.context_size = 32768u;
            lo.n_parallel = pars[i];
            lo.kv_virtual_mode = "off";
            phollama::ExplicitEngineOptions ex;
            ex.context_size = true;
            ex.n_parallel = true;
            (void)phollama::apply_smart_load_defaults(
                lo, ex, phollama::ModelFormat::Gguf, false, 36ULL * kGiB, 32ULL * kGiB, "qwen4exp", hints);
            cache_mib[i] = lo.moe_cache_mib;
        }
        // Baseline n_parallel=1 must match omitting explicit n_parallel.
        {
            phollama::EngineLoadOptions lo_base;
            lo_base.context_size = 32768u;
            lo_base.kv_virtual_mode = "off";
            phollama::ExplicitEngineOptions ex_base;
            ex_base.context_size = true;
            (void)phollama::apply_smart_load_defaults(
                lo_base, ex_base, phollama::ModelFormat::Gguf, false, 36ULL * kGiB, 32ULL * kGiB, "qwen4exp", hints);
            CHECK(cache_mib[0] == lo_base.moe_cache_mib);
        }
        CHECK(cache_mib[0] >= cache_mib[1]);
        CHECK(cache_mib[1] >= cache_mib[2]);
        CHECK(cache_mib[2] >= cache_mib[3]);
        CHECK(cache_mib[0] > cache_mib[3]);
        std::cout << "  [UmaSmartDefaultsParallelKvReserve] PASS (p1=" << cache_mib[0]
                  << " p2=" << cache_mib[1] << " p4=" << cache_mib[2]
                  << " p8=" << cache_mib[3] << " MiB)\n";
    }

    // [TuiOverviewEightSlotsParity]
    {
        phollama::ServerTelemetrySnapshot snap;
        snap.engine.model_name = "qwen4-35b-a3b";
        snap.engine.n_slots = 8u;
        snap.engine.active_slots = 8u;
        snap.engine.slots.resize(8u);
        for (uint32_t s = 0; s < 8u; ++s) {
            auto& sl = snap.engine.slots[s];
            sl.seq_id = static_cast<int32_t>(s);
            sl.phase = phollama::SlotPhase::Decode;
            sl.prompt_tokens = 1024u + s * 10u;
            sl.generated_tokens = 64u + s;
            sl.max_tokens = 256u;
            sl.n_ctx_slot = 4096u;
            sl.current_tok_per_sec = 12.5;
        }
        phollama::TuiState st;
        phollama::ScreenBuffer buf(120, 40);
        phollama::render_server_tui_frame(buf, snap, st);
        const std::string text = buf.to_plain_text();
        for (uint32_t s = 0; s < 8u; ++s) {
            CHECK(text.find("#" + std::to_string(s)) != std::string::npos);
        }
        std::cout << "  [TuiOverviewEightSlotsParity] PASS\n";
    }

    // [HybridRadixMultiSeqEvictionProtection]
    {
        const int32_t kThinkTid = 248068;
        const std::vector<uint32_t> base = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        std::vector<uint32_t> think_nl = base;
        think_nl.push_back(static_cast<uint32_t>(kThinkTid));
        think_nl.push_back(198u);
        std::vector<uint32_t> think_empty_closed = base;
        think_empty_closed.push_back(static_cast<uint32_t>(kThinkTid));
        think_empty_closed.push_back(271u);
        think_empty_closed.push_back(248069u);
        think_empty_closed.push_back(271u);
        CHECK(phollama::is_redundant_post_think_hybrid_prefix(base, think_nl, kThinkTid));
        CHECK(phollama::is_redundant_post_think_hybrid_prefix(base, think_empty_closed, kThinkTid));

        std::vector<uint32_t> long_cont = think_nl;
        for (uint32_t i = 0; i < 6; ++i) long_cont.push_back(50u + i);
        CHECK(!phollama::is_redundant_post_think_hybrid_prefix(base, long_cont, kThinkTid));

        std::vector<uint32_t> non_think = base;
        non_think.push_back(999u);
        non_think.push_back(198u);
        CHECK(!phollama::is_redundant_post_think_hybrid_prefix(base, non_think, kThinkTid));
        CHECK(!phollama::is_redundant_post_think_hybrid_prefix(base, think_nl, -1));
        CHECK(!phollama::is_redundant_post_think_hybrid_prefix({1, 2, 3}, {1, 2, 3, static_cast<uint32_t>(kThinkTid)}, kThinkTid));

        // Staggered batch=2, batch=4, batch=8 eviction traces: oldest pinned sibling must survive.
        for (size_t batch : {size_t(2), size_t(4), size_t(8)}) {
            std::vector<uint64_t> ids, ticks;
            for (size_t i = 0; i < batch; ++i) {
                ids.push_back(100u + i);
                ticks.push_back(10u + i);
            }
            const std::vector<uint64_t> pinned = {100u};
            const size_t victim = phollama::select_hybrid_radix_victim_index(ids, ticks, pinned);
            CHECK(victim == 1u);
            // When every entry is pinned, fallback is deterministic global LRU (index 0).
            CHECK(phollama::select_hybrid_radix_victim_index(ids, ticks, ids) == 0u);
        }
        std::cout << "  [HybridRadixMultiSeqEvictionProtection] PASS\n";
    }

    std::string rm_cmd = "rm -rf \"" + tmp_dir + "\"";
    (void)std::system(rm_cmd.c_str());

    std::cout << "\nALL PHOLLAMA TESTS PASSED!\n";
    return 0;
}
