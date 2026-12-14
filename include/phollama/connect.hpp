#pragma once

#include <string>
#include <vector>

namespace phollama {

struct ConnectOptions {
    std::string base_url = "http://127.0.0.1:11435";
    std::string model = "default";
    std::string api_key;
    bool json_output = false;
};

struct ConnectToolInfo {
    std::string id;
    std::string display_name;
    std::string binary_name;
    bool detected = false;
    std::string api_style; // "anthropic", "openai", "ollama"
    std::string quick_command;
    std::string config_snippet;
};

std::vector<ConnectToolInfo> list_connect_tools(const ConnectOptions& opts = {});
bool get_connect_tool(const std::string& tool_id, const ConnectOptions& opts, ConnectToolInfo& out);
std::string format_connect_output(const std::string& tool_filter, const ConnectOptions& opts);
int run_connect_cli(int argc, char** argv);

} // namespace phollama
