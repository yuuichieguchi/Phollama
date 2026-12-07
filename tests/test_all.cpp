#include "phollama/json.hpp"
#include "phollama/photon.hpp"
#include "phollama/phuf.hpp"
#include "phollama/server.hpp"
#include "phollama/tensor.hpp"
#include "phollama/tokenizer.hpp"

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

std::string extract_http_body(const std::string& raw_resp) {
    size_t pos = raw_resp.find("\r\n\r\n");
    CHECK(pos != std::string::npos);
    return raw_resp.substr(pos + 4);
}

void test_json() {
    std::cout << "[1/7] Testing JSON parser & serializer...\n";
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
    std::cout << "[2/7] Testing F32 / F16 / Q8_0 tensor kernels...\n";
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
    std::cout << "[3/7] Testing UTF-8 Byte-level BPE Tokenizer...\n";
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
    std::cout << "[4/7] Testing SafeTensors -> PHUF converter...\n";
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
    std::cout << "[5/7] Testing PHOTON Theorem A.6 (RecGen == HierGen under bottleneck consistency) & arbitrary prompt lengths...\n";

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
    std::cout << "[6/7] Testing HTTP/1.1 Server (/health, /v1/models, /v1/chat/completions non-stream & SSE, /api/chat)...\n";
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

    // 2. Live AF_INET TCP listener verification when permitted by host OS sandbox
    int probe_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (probe_fd >= 0) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        bool can_bind_tcp = (::bind(probe_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        ::close(probe_fd);

        if (can_bind_tcp) {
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
    }
}

void test_cli_binary_subprocess_e2e(const std::string& bin_path, const std::string& tmp_dir) {
    std::cout << "[7/7] Testing real CLI binary subprocess (`serve --stdio` keep-alive & `count-tokens`)...\n";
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

    // Pipeline two HTTP/1.1 requests: GET /v1/models (keep-alive) followed by POST /v1/chat/completions (close)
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
    std::cout << "[8/8] Testing long-context multi-resolution tail prefill & needle sensitivity...\n";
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

    std::string rm_cmd = "rm -rf \"" + tmp_dir + "\"";
    (void)std::system(rm_cmd.c_str());

    std::cout << "\nALL PHOLLAMA TESTS PASSED!\n";
    return 0;
}
