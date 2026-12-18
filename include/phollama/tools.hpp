#pragma once

#include "phollama/json.hpp"
#include "phollama/mcp.hpp"
#include "phollama/server.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

struct ToolDefinition {
    std::string name;
    std::string display_name;
    std::string description;
    std::string category; // "web", "local_read", "local_write", "local_exec", "mcp"
    std::string source;   // "builtin" or "mcp:<id>"
    bool requires_approval = false;
    bool enabled = true;
    std::string disabled_reason;
    JsonObject parameters;
};

struct ToolExecutionResult {
    bool ok = false;
    std::string content;
    std::string error;
    int http_status = 200; // 200 on execution outcome, 400/403/404 on request/policy rejection
    double duration_ms = 0.0;
    bool truncated = false;
};

// Pure helpers exposed for unit testing.
bool is_ssrf_blocked_ip(const std::string& ip_str);
bool validate_public_http_url(const std::string& url,
                              std::string& err_out,
                              bool allow_private_for_test = false);
std::string html_to_readable_text(std::string_view html, std::string* title_out = nullptr);
JsonArray parse_duckduckgo_html_results(std::string_view html, size_t max_results);

class ToolRuntime {
public:
    explicit ToolRuntime(const ServerConfig& cfg);
    ~ToolRuntime();

    ToolRuntime(const ToolRuntime&) = delete;
    ToolRuntime& operator=(const ToolRuntime&) = delete;

    JsonValue list_tools_json() const;
    ToolExecutionResult execute_tool(const std::string& name, const JsonValue& arguments_val);

    JsonValue list_mcp_servers_json() const;
    McpServerStatus add_mcp_server(const JsonValue& body);
    McpServerStatus refresh_mcp_server(const std::string& id);
    bool remove_mcp_server(const std::string& id);

private:
    ToolExecutionResult exec_web_fetch(const JsonObject& args);
    ToolExecutionResult exec_web_search(const JsonObject& args);
    ToolExecutionResult exec_list_dir(const JsonObject& args);
    ToolExecutionResult exec_read_file(const JsonObject& args);
    ToolExecutionResult exec_search_files(const JsonObject& args);
    ToolExecutionResult exec_write_file(const JsonObject& args);
    ToolExecutionResult exec_edit_file(const JsonObject& args);
    ToolExecutionResult exec_run_shell(const JsonObject& args);

    std::vector<ToolDefinition> build_builtin_definitions() const;

    ServerConfig cfg_;
    std::unique_ptr<McpManager> mcp_;
};

} // namespace phollama
