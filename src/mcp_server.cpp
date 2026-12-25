#include "phollama/mcp_server.hpp"

#include "phollama/catalog.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/daemon.hpp"
#include "phollama/engine.hpp"
#include "phollama/planner.hpp"
#include "phollama/version.hpp"

#ifdef PHOLLAMA_HAS_CURL
#include <curl/curl.h>
#endif

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <csignal>
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace phollama {

namespace {

#ifdef PHOLLAMA_HAS_CURL
size_t curl_write_str(char* ptr, size_t size, size_t nmemb, void* userdata) {
    size_t n = size * nmemb;
    static_cast<std::string*>(userdata)->append(ptr, n);
    return n;
}
#endif

bool http_call(const McpServerCliConfig& cfg,
               const std::string& method,
               const std::string& path,
               const std::string& body,
               long& status_out,
               std::string& resp_out,
               std::string& err_out) {
    status_out = 0;
    resp_out.clear();
#ifdef PHOLLAMA_HAS_CURL
    CURL* curl = curl_easy_init();
    if (!curl) {
        err_out = "curl_easy_init failed";
        return false;
    }
    std::string url = cfg.server_url;
    while (!url.empty() && url.back() == '/') url.pop_back();
    url += path;

    struct curl_slist* hdrs = nullptr;
    hdrs = curl_slist_append(hdrs, "Content-Type: application/json");
    if (!cfg.api_key.empty()) {
        hdrs = curl_slist_append(hdrs, ("Authorization: Bearer " + cfg.api_key).c_str());
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_str);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &resp_out);
    if (method == "POST") {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    }
    CURLcode rc = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status_out);
    curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    if (rc != CURLE_OK) {
        err_out = curl_easy_strerror(rc);
        return false;
    }
    return true;
#else
    (void)cfg;
    (void)method;
    (void)path;
    (void)body;
    err_out = "libcurl is not enabled in this build";
    return false;
#endif
}

JsonObject make_tool_def(const std::string& name,
                         const std::string& description,
                         JsonObject properties = {},
                         std::vector<std::string> required = {}) {
    JsonObject schema;
    schema["type"] = "object";
    schema["properties"] = std::move(properties);
    if (!required.empty()) {
        JsonArray req;
        for (const auto& r : required) req.emplace_back(r);
        schema["required"] = std::move(req);
    }
    JsonObject tool;
    tool["name"] = name;
    tool["description"] = description;
    tool["inputSchema"] = std::move(schema);
    return tool;
}

JsonValue make_tool_result(const std::string& text, bool is_error = false) {
    JsonObject block;
    block["type"] = "text";
    block["text"] = text;
    JsonArray content;
    content.emplace_back(std::move(block));
    JsonObject result;
    result["content"] = std::move(content);
    result["isError"] = is_error;
    return JsonValue(std::move(result));
}

JsonArray build_mcp_tools_list() {
    JsonArray tools;
    tools.emplace_back(make_tool_def("phollama_status",
                                     "Inspect running Phollama daemon/server status and telemetry."));
    tools.emplace_back(make_tool_def("phollama_list_models",
                                     "List models loaded or registered on the Phollama server."));
    tools.emplace_back(make_tool_def("phollama_doctor",
                                     "Run local hardware detection and catalog fit analysis."));
    {
        JsonObject props;
        JsonObject model_p;
        model_p["type"] = "string";
        model_p["description"] = "Model path, alias, or HuggingFace spec.";
        props["model"] = std::move(model_p);
        JsonObject tier_p;
        tier_p["type"] = "string";
        tier_p["description"] = "Optional tier preset: compact, balanced, ultra.";
        props["tier"] = std::move(tier_p);
        JsonObject ctx_p;
        ctx_p["type"] = "integer";
        ctx_p["description"] = "Optional context length.";
        props["ctx_size"] = std::move(ctx_p);
        tools.emplace_back(make_tool_def("phollama_plan",
                                         "Compute a dry-run memory and launch plan without starting or downloading.",
                                         std::move(props),
                                         {"model"}));
    }
    {
        JsonObject props;
        JsonObject model_p;
        model_p["type"] = "string";
        model_p["description"] = "Model path or directory to serve.";
        props["model"] = std::move(model_p);
        JsonObject port_p;
        port_p["type"] = "integer";
        port_p["description"] = "Port number (default 11435).";
        props["port"] = std::move(port_p);
        tools.emplace_back(make_tool_def("phollama_start_server",
                                         "Start a Phollama server in background daemon mode.",
                                         std::move(props),
                                         {"model"}));
    }
    tools.emplace_back(make_tool_def("phollama_stop_server",
                                     "Stop the background Phollama daemon server if running."));
    tools.emplace_back(make_tool_def("phollama_clear_cache",
                                     "Clear in-memory Radix prefix KV cache on the running server."));
    {
        JsonObject props;
        JsonObject msgs_p;
        msgs_p["type"] = "array";
        msgs_p["description"] = "Conversation messages array.";
        props["messages"] = std::move(msgs_p);
        JsonObject eff_p;
        eff_p["type"] = "string";
        eff_p["description"] = "Reasoning effort for compaction: off, low, medium, high.";
        props["reasoning_effort"] = std::move(eff_p);
        tools.emplace_back(make_tool_def("phollama_compact",
                                         "Compact conversation history via POST /v1/compact.",
                                         std::move(props),
                                         {"messages"}));
    }
    return tools;
}

} // namespace

bool handle_mcp_jsonrpc_message(const JsonValue& req,
                                const McpServerCliConfig& cfg,
                                JsonValue& resp_out) {
    if (!req.is_object()) {
        JsonObject err;
        err["code"] = static_cast<int64_t>(-32600);
        err["message"] = "Invalid Request";
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = JsonValue();
        r["error"] = std::move(err);
        resp_out = JsonValue(std::move(r));
        return true;
    }

    const std::string method = req.at_or_null("method").as_string();
    const bool has_id = req.contains("id");
    const JsonValue id_val = has_id ? req.at_or_null("id") : JsonValue();

    // Notifications require no response
    if (!has_id || method.rfind("notifications/", 0) == 0) {
        return false;
    }

    auto reply_result = [&](JsonValue result) {
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = id_val;
        r["result"] = std::move(result);
        resp_out = JsonValue(std::move(r));
        return true;
    };
    auto reply_error = [&](int64_t code, const std::string& message) {
        JsonObject err;
        err["code"] = code;
        err["message"] = message;
        JsonObject r;
        r["jsonrpc"] = "2.0";
        r["id"] = id_val;
        r["error"] = std::move(err);
        resp_out = JsonValue(std::move(r));
        return true;
    };

    if (method == "initialize") {
        JsonObject caps;
        caps["tools"] = JsonObject{};
        JsonObject info;
        info["name"] = "phollama";
        info["version"] = std::string(version_string());
        JsonObject res;
        res["protocolVersion"] = "2024-11-05";
        res["capabilities"] = std::move(caps);
        res["serverInfo"] = std::move(info);
        return reply_result(JsonValue(std::move(res)));
    }
    if (method == "ping") {
        return reply_result(JsonValue(JsonObject{}));
    }
    if (method == "tools/list") {
        JsonArray tools;
        if (!cfg.computer_use_only) {
            tools = build_mcp_tools_list();
        }
        if (cfg.enable_computer_use || cfg.computer_use_only) {
            JsonArray cu = computer_use::build_computer_use_mcp_tools_list();
            for (auto& t : cu) tools.emplace_back(std::move(t));
        }
        JsonObject res;
        res["tools"] = std::move(tools);
        return reply_result(JsonValue(std::move(res)));
    }
    if (method == "tools/call") {
        const JsonValue& params = req.at_or_null("params");
        const std::string tname = params.at_or_null("name").as_string();
        const JsonValue& args = params.at_or_null("arguments");

        if ((cfg.enable_computer_use || cfg.computer_use_only) &&
            computer_use::is_computer_use_tool_name(tname)) {
            return reply_result(computer_use::execute_computer_use_mcp_call(
                computer_use::shared_computer_use_driver(), tname, args));
        }
        if (cfg.computer_use_only) {
            return reply_error(-32601, "Unknown tool: " + tname);
        }

        if (tname == "phollama_doctor") {
            auto hw = detect_hardware(cfg.models_dir);
            auto recs = recommend_models(hw);
            auto local = discover_local_models(hw.models_dir);
            return reply_result(make_tool_result(format_doctor_report(hw, recs, local, true)));
        }
        if (tname == "phollama_plan") {
            std::string model = args.at_or_null("model").as_string();
            if (model.empty()) {
                return reply_result(make_tool_result("Missing required argument 'model'.", true));
            }
            EngineLoadOptions opts;
            std::string tier = args.at_or_null("tier").as_string();
            if (!tier.empty()) {
                std::string perr;
                if (!apply_tier_preset(tier, opts, false, false, false, false, false, perr)) {
                    return reply_result(make_tool_result(perr, true));
                }
            }
            int64_t ctx = args.at_or_null("ctx_size").as_int(0);
            if (ctx > 0) opts.context_size = static_cast<uint32_t>(ctx);
            auto hw = detect_hardware(cfg.models_dir);
            auto plan = compute_launch_plan(model, opts, hw);
            return reply_result(make_tool_result(launch_plan_to_json(plan).dump()));
        }
        if (tname == "phollama_status") {
            DaemonState st;
            bool has_state = read_daemon_state(st);
            bool alive = has_state && is_process_alive(st.pid);
            long status = 0;
            std::string body, err;
            bool reachable = http_call(cfg, "GET", "/health", "", status, body, err) && status == 200;
            JsonObject out;
            out["daemon_state_present"] = has_state;
            out["daemon_pid"] = has_state ? st.pid : 0;
            out["daemon_alive"] = alive;
            out["server_reachable"] = reachable;
            out["server_url"] = cfg.server_url;
            if (reachable) out["health_raw"] = body;
            return reply_result(make_tool_result(JsonValue(std::move(out)).dump()));
        }
        if (tname == "phollama_list_models") {
            long status = 0;
            std::string body, err;
            if (!http_call(cfg, "GET", "/v1/models", "", status, body, err)) {
                return reply_result(make_tool_result("Failed to reach server: " + err, true));
            }
            return reply_result(make_tool_result(body, status >= 400));
        }
        if (tname == "phollama_clear_cache") {
            long status = 0;
            std::string body, err;
            if (!http_call(cfg, "POST", "/v1/cache/clear", "{}", status, body, err)) {
                return reply_result(make_tool_result("Failed to reach server: " + err, true));
            }
            return reply_result(make_tool_result(body, status >= 400));
        }
        if (tname == "phollama_compact") {
            long status = 0;
            std::string body, err;
            if (!http_call(cfg, "POST", "/v1/compact", args.dump(), status, body, err)) {
                return reply_result(make_tool_result("Failed to reach server: " + err, true));
            }
            return reply_result(make_tool_result(body, status >= 400));
        }
        if (tname == "phollama_start_server") {
#if defined(_WIN32)
            return reply_result(make_tool_result("Daemon start is not supported on Windows.", true));
#else
            std::string model = args.at_or_null("model").as_string();
            if (model.empty()) {
                return reply_result(make_tool_result("Missing required argument 'model'.", true));
            }
            int64_t port = args.at_or_null("port").as_int(11435);
            pid_t pid = ::fork();
            if (pid < 0) {
                return reply_result(make_tool_result("fork() failed while starting server.", true));
            }
            if (pid == 0) {
                ::setsid();
                std::string port_s = std::to_string(port);
                execlp("Phollama", "Phollama", "serve", model.c_str(),
                       "--daemon", "--port", port_s.c_str(), static_cast<char*>(nullptr));
                ::_exit(127);
            }
            DaemonState st;
            st.port = static_cast<uint16_t>(port);
            bool ready = wait_for_daemon_ready(st, 15000);
            return reply_result(make_tool_result(
                ready ? ("Started Phollama server on port " + std::to_string(port))
                      : "Server launch initiated but readiness timed out.",
                !ready));
#endif
        }
        if (tname == "phollama_stop_server") {
#if defined(_WIN32)
            return reply_result(make_tool_result("Daemon stop is not supported on Windows.", true));
#else
            DaemonState st;
            if (!read_daemon_state(st) || !is_process_alive(st.pid)) {
                remove_daemon_state();
                return reply_result(make_tool_result("No running Phollama daemon found."));
            }
            ::kill(static_cast<pid_t>(st.pid), SIGTERM);
            for (int i = 0; i < 50 && is_process_alive(st.pid); ++i) {
                ::usleep(100000);
            }
            bool stopped = !is_process_alive(st.pid);
            if (stopped) remove_daemon_state();
            return reply_result(make_tool_result(
                stopped ? "Phollama daemon stopped." : "Timed out waiting for daemon to stop.",
                !stopped));
#endif
        }
        return reply_error(-32601, "Unknown tool: " + tname);
    }

    return reply_error(-32601, "Method not found: " + method);
}

int run_mcp_server_cli(int argc, char** argv) {
    McpServerCliConfig cfg;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--url" && i + 1 < argc) {
            cfg.server_url = argv[++i];
        } else if (arg == "--api-key" && i + 1 < argc) {
            cfg.api_key = argv[++i];
        } else if (arg == "--models-dir" && i + 1 < argc) {
            cfg.models_dir = argv[++i];
        } else if (arg == "--computer-use") {
            cfg.enable_computer_use = true;
        } else if (arg == "--computer-use-only") {
            cfg.enable_computer_use = true;
            cfg.computer_use_only = true;
        } else if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: Phollama mcp-server [--url http://127.0.0.1:11435] [--api-key <token>] [--models-dir <dir>] [--computer-use] [--computer-use-only]\n";
            return 0;
        }
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        JsonValue resp;
        try {
            JsonValue req = JsonValue::parse(line);
            if (handle_mcp_jsonrpc_message(req, cfg, resp)) {
                std::cout << resp.dump() << "\n" << std::flush;
            }
        } catch (const std::exception& e) {
            JsonObject err;
            err["code"] = static_cast<int64_t>(-32700);
            err["message"] = std::string("Parse error: ") + e.what();
            JsonObject r;
            r["jsonrpc"] = "2.0";
            r["id"] = JsonValue();
            r["error"] = std::move(err);
            std::cout << JsonValue(std::move(r)).dump() << "\n" << std::flush;
        }
    }
    return 0;
}

} // namespace phollama
