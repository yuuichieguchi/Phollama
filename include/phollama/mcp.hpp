#pragma once

#include "phollama/json.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

struct McpServerConfig {
    std::string id;
    std::string name;
    std::string transport; // "http" or "stdio"
    std::string url;
    std::map<std::string, std::string> headers;
    std::string command;
    std::vector<std::string> args;
    std::map<std::string, std::string> env;
    uint32_t timeout_ms = 30000;
};

struct McpToolInfo {
    std::string server_id;
    std::string original_name;
    std::string exposed_name;
    std::string description;
    JsonObject input_schema;
    bool read_only = false; // annotations.readOnlyHint && !destructiveHint
};

struct McpServerStatus {
    McpServerConfig config;
    std::string status; // "connected" or "error"
    std::string last_error;
    std::vector<McpToolInfo> tools;
};

// Parses an MCP HTTP response payload (either application/json or text/event-stream SSE).
JsonValue parse_mcp_http_response_body(std::string_view content_type,
                                       std::string_view body,
                                       int64_t expected_id = -1);

// Serializes an MCP server status for API responses, redacting header and env secrets.
JsonValue server_status_to_json(const McpServerStatus& s);

class McpManager {
public:
    struct McpImageContent {
        std::string mime_type = "image/png";
        std::string data_base64;
    };

    struct CallResult {
        bool ok = false;
        std::string content;
        std::string error;
        double duration_ms = 0.0;
        bool truncated = false;
        std::vector<McpImageContent> images;
    };

    McpManager(bool enable_stdio, uint32_t default_timeout_ms, size_t max_output_bytes);
    ~McpManager();

    McpManager(const McpManager&) = delete;
    McpManager& operator=(const McpManager&) = delete;

    McpServerStatus add_server(McpServerConfig cfg);
    McpServerStatus refresh_server(const std::string& id);
    bool remove_server(const std::string& id);

    std::vector<McpServerStatus> list_servers() const;
    std::vector<McpToolInfo> all_tools() const;
    bool has_tool(const std::string& exposed_name) const;
    bool is_read_only_tool(const std::string& exposed_name) const;
    CallResult call_tool(const std::string& exposed_name, const JsonObject& arguments);

    void load_config_file(const std::string& path);

private:
    struct ServerEntry;

    std::string make_unique_id_locked(const std::string& candidate) const;
    McpServerStatus connect_and_list(const std::shared_ptr<ServerEntry>& entry);
    void close_entry_transport(const std::shared_ptr<ServerEntry>& entry);

    bool enable_stdio_ = false;
    uint32_t default_timeout_ms_ = 30000;
    size_t max_output_bytes_ = 65536;

    mutable std::mutex mu_;
    std::vector<std::shared_ptr<ServerEntry>> servers_;
    std::map<std::string, std::pair<std::string, std::string>> exposed_to_target_; // exposed_name -> {server_id, orig_name}
};

} // namespace phollama
