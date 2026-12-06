#include "phollama/json.hpp"
#include "phollama/photon.hpp"
#include "phollama/phuf.hpp"
#include "phollama/server.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

phollama::HttpServer* g_active_server = nullptr;

void handle_signal(int) {
    if (g_active_server != nullptr) {
        g_active_server->stop();
    }
}

phollama::DType parse_dtype(const std::string& s) {
    if (s == "f32" || s == "F32") return phollama::DType::F32;
    if (s == "f16" || s == "F16") return phollama::DType::F16;
    if (s == "q8_0" || s == "Q8_0") return phollama::DType::Q8_0;
    throw std::runtime_error("Unsupported quantization dtype '" + s + "' (expected f32, f16, or q8_0)");
}

phollama::InferenceMode parse_mode(const std::string& s) {
    if (s == "recgen") return phollama::InferenceMode::RecGen;
    if (s == "hiergen") return phollama::InferenceMode::HierGen;
    throw std::runtime_error("Unsupported mode '" + s + "' (expected recgen or hiergen)");
}

std::string format_bytes(size_t bytes) {
    char buf[64];
    if (bytes >= 1024ULL * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= 1024ULL * 1024) {
        std::snprintf(buf, sizeof(buf), "%.2f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else if (bytes >= 1024ULL) {
        std::snprintf(buf, sizeof(buf), "%.2f KiB", static_cast<double>(bytes) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%zu B", bytes);
    }
    return std::string(buf);
}

void print_usage() {
    std::cout << R"(Phollama - Lightweight Inference Server for PHOTON Hierarchical Language Models
Reference: arXiv:2512.20687v2 (Hierarchical Autoregressive Modeling with RecGen & HierGen)

Usage:
  Phollama serve --model <model.phuf> [--host 127.0.0.1] [--port 11435] [--socket <uds.sock>] [--stdio] [--ollama-compat] [--mode recgen|hiergen]
  Phollama run <model.phuf> [-p <prompt>] [--mode recgen|hiergen] [--max-tokens <n>] [--temp <f>]
  Phollama convert --in <safetensors_dir> --out <model.phuf> [--quant f32|f16|q8_0]
  Phollama init-toy --out <model.phuf> [--quant f32|f16|q8_0] [--seed <n>]
  Phollama inspect <model.phuf>
  Phollama count-tokens --model <model.phuf> [-q]
  Phollama bench --model <model.phuf> [--prompt-tokens <n>] [--gen-tokens <n>]

Endpoints served by `Phollama serve`:
  GET  /health               Readiness & active mode check
  GET  /v1/models            OpenAI-compatible model metadata
  POST /v1/chat/completions  OpenAI-compatible chat completions (SSE streaming & non-streaming, tool calls)
)";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }
        std::string cmd = argv[1];
        if (cmd == "-h" || cmd == "--help" || cmd == "help") {
            print_usage();
            return 0;
        }

        if (cmd == "init-toy") {
            std::string out_path = "photon-toy.phuf";
            phollama::DType quant = phollama::DType::F32;
            uint32_t seed = 42;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (arg == "--quant" && i + 1 < argc) quant = parse_dtype(argv[++i]);
                else if (arg == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::stoul(argv[++i]));
                else throw std::runtime_error("Unknown argument for init-toy: " + arg);
            }
            phollama::create_toy_phuf_model(out_path, quant, seed);
            std::cout << "Created runnable PHOTON PHUF model: " << out_path
                      << " (dtype=" << phollama::dtype_name(quant) << ")\n";
            return 0;
        }

        if (cmd == "convert") {
            std::string in_dir;
            std::string out_path;
            phollama::DType quant = phollama::DType::Q8_0;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--in" && i + 1 < argc) in_dir = argv[++i];
                else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (arg == "--quant" && i + 1 < argc) quant = parse_dtype(argv[++i]);
                else throw std::runtime_error("Unknown argument for convert: " + arg);
            }
            if (in_dir.empty() || out_path.empty()) {
                throw std::runtime_error("Usage: Phollama convert --in <safetensors_dir> --out <model.phuf> [--quant f32|f16|q8_0]");
            }
            phollama::convert_safetensors_dir_to_phuf(in_dir, out_path, quant);
            std::cout << "Converted SafeTensors directory '" << in_dir << "' -> '" << out_path
                      << "' (dtype=" << phollama::dtype_name(quant) << ")\n";
            return 0;
        }

        if (cmd == "inspect") {
            if (argc < 3) throw std::runtime_error("Usage: Phollama inspect <model.phuf>");
            phollama::PhufFile pf;
            pf.open(argv[2]);
            phollama::PhotonEngine eng(pf);
            const auto& cfg = eng.config();

            std::cout << "Model Name         : " << cfg.model_name << "\n"
                      << "Primary DType      : " << phollama::dtype_name(pf.primary_dtype()) << "\n"
                      << "Parameters         : " << pf.total_parameter_count() << "\n"
                      << "Weight Size        : " << format_bytes(pf.total_weight_bytes()) << "\n"
                      << "Vocab Size         : " << cfg.vocab_size << "\n"
                      << "Base Embed Dim D_0 : " << cfg.d_embed_0 << "\n"
                      << "Hierarchy Levels L : " << cfg.num_levels()
                      << " (Meta-context B = " << cfg.meta_context_size() << " tokens)\n\n";

            for (size_t i = 0; i < cfg.levels.size(); ++i) {
                const auto& lv = cfg.levels[i];
                std::cout << "  Level l=" << (i + 1)
                          << ": C_" << (i + 1) << "=" << lv.chunk_size
                          << ", R_" << (i + 1) << "=" << lv.converter_tokens
                          << ", D_" << (i + 1) << "=" << lv.d_model
                          << ", FFN=" << lv.d_ff
                          << ", Heads=" << lv.n_heads << " (KV=" << lv.n_kv_heads << ")"
                          << ", EncLayers=" << lv.n_enc_layers
                          << ", DecLayers=" << lv.n_dec_layers
                          << ", Chunker=" << (lv.chunker_has_linear ? "concat+linear" : "concat") << "\n";
            }

            std::cout << "\nKV-Cache Footprint Comparison (RecGen vs HierGen vs Vanilla Transformer):\n";
            for (size_t ctx : {2048ULL, 32768ULL, 131072ULL, 1048576ULL}) {
                auto est = eng.estimate_kv_memory(ctx);
                size_t rec_total = est.recgen_global_kv_bytes + est.local_decoder_kv_bytes;
                size_t hier_total = est.hiergen_global_kv_bytes + est.local_decoder_kv_bytes;
                double ratio = static_cast<double>(est.vanilla_transformer_kv_bytes) / static_cast<double>(rec_total);
                std::cout << "  Context " << std::setw(7) << ctx << " tok | "
                          << "RecGen: " << std::setw(10) << format_bytes(rec_total) << " | "
                          << "HierGen: " << std::setw(10) << format_bytes(hier_total) << " | "
                          << "Vanilla: " << std::setw(10) << format_bytes(est.vanilla_transformer_kv_bytes)
                          << " (" << std::fixed << std::setprecision(1) << ratio << "x smaller in RecGen)\n";
            }
            return 0;
        }

        if (cmd == "count-tokens") {
            std::string model_path;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                else if (arg == "-q") continue;
                else if (model_path.empty()) model_path = arg;
            }
            if (model_path.empty()) throw std::runtime_error("Usage: Phollama count-tokens --model <model.phuf> [-q]");
            phollama::PhufFile pf;
            pf.open(model_path);
            std::ostringstream oss;
            oss << std::cin.rdbuf();
            auto ids = pf.tokenizer().encode(oss.str(), false);
            std::cout << ids.size() << "\n";
            return 0;
        }

        if (cmd == "serve") {
            std::string model_path;
            phollama::ServerConfig scfg;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                else if (arg == "--host" && i + 1 < argc) scfg.host = argv[++i];
                else if (arg == "--port" && i + 1 < argc) scfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
                else if (arg == "--socket" && i + 1 < argc) scfg.unix_socket_path = argv[++i];
                else if (arg == "--stdio") scfg.stdio_mode = true;
                else if (arg == "--ollama-compat") scfg.ollama_compat = true;
                else if (arg == "--mode" && i + 1 < argc) scfg.default_mode = parse_mode(argv[++i]);
                else if (model_path.empty() && arg[0] != '-') model_path = arg;
                else throw std::runtime_error("Unknown argument for serve: " + arg);
            }
            if (model_path.empty()) {
                throw std::runtime_error("Usage: Phollama serve --model <model.phuf> [--port 11435 | --socket <path> | --stdio]");
            }

            phollama::PhufFile pf;
            pf.open(model_path);
            phollama::PhotonEngine engine(pf);
            phollama::HttpServer server(engine, scfg);

            g_active_server = &server;
            std::signal(SIGINT, handle_signal);
            std::signal(SIGTERM, handle_signal);

            if (!scfg.stdio_mode) {
                server.bind_listener();
                if (!scfg.unix_socket_path.empty()) {
                    std::cerr << "Phollama serving '" << engine.config().model_name
                              << "' on unix:" << scfg.unix_socket_path
                              << " (mode=" << (scfg.default_mode == phollama::InferenceMode::RecGen ? "recgen" : "hiergen")
                              << ")" << std::endl;
                } else {
                    std::cerr << "Phollama serving '" << engine.config().model_name
                              << "' on http://" << scfg.host << ":" << server.bound_port()
                              << " (mode=" << (scfg.default_mode == phollama::InferenceMode::RecGen ? "recgen" : "hiergen")
                              << ")" << std::endl;
                }
            }
            server.run();
            g_active_server = nullptr;
            return 0;
        }

        if (cmd == "run") {
            std::string model_path;
            std::string prompt = "Hello PHOTON!";
            phollama::SamplingParams sp;
            sp.max_tokens = 64;

            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if ((arg == "-p" || arg == "--prompt") && i + 1 < argc) prompt = argv[++i];
                else if (arg == "--mode" && i + 1 < argc) sp.mode = parse_mode(argv[++i]);
                else if (arg == "--max-tokens" && i + 1 < argc) sp.max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
                else if (arg == "--temp" && i + 1 < argc) sp.temperature = std::stof(argv[++i]);
                else if (arg == "--seed" && i + 1 < argc) sp.seed = std::stoull(argv[++i]);
                else if (model_path.empty() && arg[0] != '-') model_path = arg;
                else throw std::runtime_error("Unknown argument for run: " + arg);
            }
            if (model_path.empty()) throw std::runtime_error("Usage: Phollama run <model.phuf> [-p <prompt>]");

            phollama::PhufFile pf;
            pf.open(model_path);
            phollama::PhotonEngine engine(pf);
            auto ids = pf.tokenizer().encode(prompt, true);
            auto res = engine.generate(ids, sp, [](uint32_t, std::string_view piece) {
                std::cout << piece << std::flush;
                return true;
            });
            std::cout << "\n\n[" << (sp.mode == phollama::InferenceMode::RecGen ? "RecGen" : "HierGen")
                      << " | prefill " << std::fixed << std::setprecision(2) << res.stats.prefill_ms << " ms"
                      << " | decode " << res.stats.tokens_per_sec() << " tok/s"
                      << " | global KV " << format_bytes(res.stats.global_kv_bytes)
                      << " + local KV " << format_bytes(res.stats.local_kv_bytes)
                      << " (" << std::setprecision(1) << res.stats.kv_reduction_ratio << "x vs Vanilla)]\n";
            return 0;
        }

        if (cmd == "bench") {
            std::string model_path;
            size_t prompt_len = 64;
            uint32_t gen_len = 64;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                else if (arg == "--prompt-tokens" && i + 1 < argc) prompt_len = std::stoull(argv[++i]);
                else if (arg == "--gen-tokens" && i + 1 < argc) gen_len = static_cast<uint32_t>(std::stoul(argv[++i]));
                else if (model_path.empty() && arg[0] != '-') model_path = arg;
            }
            if (model_path.empty()) throw std::runtime_error("Usage: Phollama bench --model <model.phuf>");

            phollama::PhufFile pf;
            pf.open(model_path);
            phollama::PhotonEngine engine(pf);

            std::vector<uint32_t> prompt(prompt_len, 40);
            for (auto mode : {phollama::InferenceMode::HierGen, phollama::InferenceMode::RecGen}) {
                phollama::SamplingParams sp;
                sp.mode = mode;
                sp.temperature = 0.0f;
                sp.max_tokens = gen_len;
                auto res = engine.generate(prompt, sp);
                std::cout << (mode == phollama::InferenceMode::RecGen ? "RecGen " : "HierGen")
                          << " | Prefill: " << std::fixed << std::setprecision(2) << res.stats.prefill_ms << " ms"
                          << " | Decode: " << res.stats.decode_ms << " ms (" << res.stats.tokens_per_sec() << " tok/s)"
                          << " | Global KV: " << format_bytes(res.stats.global_kv_bytes)
                          << " | Local KV: " << format_bytes(res.stats.local_kv_bytes)
                          << " | KV Reduction: " << std::setprecision(1) << res.stats.kv_reduction_ratio << "x\n";
            }
            return 0;
        }

        throw std::runtime_error("Unknown command: " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
