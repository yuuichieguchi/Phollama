#pragma once

#include "phollama/json.hpp"

#include <string>

namespace phollama {

struct McpServerCliConfig {
    std::string server_url = "http://127.0.0.1:11435";
    std::string api_key;
    std::string models_dir;
    bool enable_computer_use = false;
    bool computer_use_only = false;
};

// Pure JSON-RPC 2.0 dispatcher for unit testing and stdio loop.
// Returns true when a response JSON object should be written back (false for notifications).
bool handle_mcp_jsonrpc_message(const JsonValue& req,
                                const McpServerCliConfig& cfg,
                                JsonValue& resp_out);

// CLI entrypoint: `Phollama mcp-server [--url ...] [--api-key ...] [--models-dir ...]`
int run_mcp_server_cli(int argc, char** argv);

} // namespace phollama
