#include "phollama/engine.hpp"
#include "phollama/grammar.hpp"
#include "phollama/json.hpp"
#include "phollama/photon.hpp"
#include "phollama/phuf.hpp"
#include "phollama/pull.hpp"
#include "phollama/registry.hpp"
#include "phollama/server.hpp"
#include "phollama/tensor.hpp"
#include "phollama/tokenizer.hpp"

#if defined(PHOLLAMA_HAS_LLAMACPP)
#include "ggml.h"
#include "gguf.h"
#endif

#include <arpa/inet.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <netinet/in.h>
#include <random>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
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
}

void test_tensor_and_quantization() {
    std::cout << "[2/15] Testing F32 / F16 / Q8_0 tensor kernels...\n";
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

        std::string body = R"({"model":"mock-tool-model","messages":[{"role":"user","content":"Read main.cpp"}],"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}],"stream":true})";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        std::string raw = http_request_socketpair(mock_srv, req);
        CHECK(raw.find("Content-Type: text/event-stream") != std::string::npos);
        CHECK(raw.find("\"tool_calls\"") != std::string::npos);
        CHECK(raw.find("\"read_file\"") != std::string::npos);
        CHECK(raw.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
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

void create_toy_gguf_llama_model(const std::string& out_path, uint32_t seed = 42) {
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
    gguf_set_val_str(gf, "tokenizer.chat_template",
                     "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}");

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
    CHECK(r1.stats.backend == "llama.cpp");
    CHECK(r1.stats.architecture == "llama");

    // Second turn extending the exact same prefix must reuse KV cache!
    std::vector<uint32_t> p2 = p1;
    p2.insert(p2.end(), r1.token_ids.begin(), r1.token_ids.begin() + 4);
    auto r2 = eng->generate(p2, sp);
    CHECK(r2.token_ids.size() == 10);
    CHECK(r2.stats.cached_prompt_tokens == p1.size() + 3);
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
        }
        CHECK(saw_photon && saw_llama);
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

        std::string show_body = R"({"model":"toy-llama-gguf"})";
        std::string show_req = "POST /api/show HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
                               std::to_string(show_body.size()) + "\r\n\r\n" + show_body;
        auto sj = phollama::JsonValue::parse(extract_http_body(http_request_socketpair(srv, show_req)));
        CHECK(sj.at_or_null("model_info").at_or_null("general.architecture").as_string() == "llama");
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
    lopts.context_size = 512;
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
            "max_tokens": 96,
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
            "max_tokens": 128,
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
}

} // namespace

int main(int argc, char** argv) {
    char tmpl[] = "/tmp/phollama_test_XXXXXX";
    char* dir_ptr = ::mkdtemp(tmpl);
    CHECK(dir_ptr != nullptr);
    std::string tmp_dir(dir_ptr);

    test_json();
    test_tensor_and_quantization();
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
    std::cout << "[9-12/15] Skipping GGUF llama.cpp tests (PHOLLAMA_HAS_LLAMACPP not enabled).\n";
#endif

    test_reasoning_content_separation();

#if defined(PHOLLAMA_HAS_LLAMACPP)
    test_continuous_batching_multislot(tmp_dir);
#else
    std::cout << "[14/15] Skipping Continuous Batching test (PHOLLAMA_HAS_LLAMACPP not enabled).\n";
#endif

    test_native_pull_and_live_registration(argc >= 2 ? argv[1] : "", tmp_dir);

    std::string rm_cmd = "rm -rf \"" + tmp_dir + "\"";
    (void)std::system(rm_cmd.c_str());

    std::cout << "\nALL PHOLLAMA TESTS PASSED!\n";
    return 0;
}
