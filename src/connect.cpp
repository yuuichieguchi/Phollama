#include "phollama/connect.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace phollama {
namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  return out;
}

std::string trim_trailing_slash(std::string url) {
  while (!url.empty() && url.back() == '/') {
    url.pop_back();
  }
  return url.empty() ? "http://127.0.0.1:11435" : url;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(static_cast<char>(c)); break;
    }
  }
  return out;
}

bool binary_in_path(const std::string& bin) {
  if (bin.empty()) return false;
  const char* path_env = std::getenv("PATH");
  if (!path_env || *path_env == '\0') return false;

#if defined(_WIN32)
  const char sep = ';';
#else
  const char sep = ':';
#endif

  std::string path_str(path_env);
  size_t start = 0;
  std::error_code ec;
  while (start <= path_str.size()) {
    size_t end = path_str.find(sep, start);
    if (end == std::string::npos) end = path_str.size();
    std::string dir = path_str.substr(start, end - start);
    if (!dir.empty()) {
      std::filesystem::path candidate = std::filesystem::path(dir) / bin;
#if defined(_WIN32)
      if (std::filesystem::is_regular_file(candidate, ec) ||
          std::filesystem::is_regular_file(candidate.string() + ".exe", ec) ||
          std::filesystem::is_regular_file(candidate.string() + ".cmd", ec)) {
        return true;
      }
#else
      if (std::filesystem::is_regular_file(candidate, ec) &&
          ::access(candidate.c_str(), X_OK) == 0) {
        return true;
      }
#endif
    }
    if (end == path_str.size()) break;
    start = end + 1;
  }
  return false;
}

}  // namespace

std::vector<ConnectToolInfo> list_connect_tools(const ConnectOptions& opts) {
  const std::string base = trim_trailing_slash(opts.base_url);
  const std::string model = opts.model.empty() ? "default" : opts.model;
  const std::string key = opts.api_key.empty() ? "phollama" : opts.api_key;

  std::vector<ConnectToolInfo> tools;
  tools.reserve(8);

  // 1. Claude Code (Anthropic Messages API)
  tools.push_back({
      "claude-code",
      "Claude Code",
      "claude",
      binary_in_path("claude"),
      "anthropic",
      "ANTHROPIC_BASE_URL=\"" + base + "\" ANTHROPIC_AUTH_TOKEN=\"" + key +
          "\" claude --model " + model,
      "export ANTHROPIC_BASE_URL=\"" + base + "\"\n"
      "export ANTHROPIC_AUTH_TOKEN=\"" + key + "\"\n"
      "claude --model " + model,
  });

  // 2. OpenAI Codex CLI (OpenAI Responses / Chat Completions)
  tools.push_back({
      "codex",
      "OpenAI Codex CLI",
      "codex",
      binary_in_path("codex"),
      "openai",
      "OPENAI_BASE_URL=\"" + base + "/v1\" OPENAI_API_KEY=\"" + key +
          "\" codex --model " + model,
      "# ~/.codex/config.toml\n"
      "model = \"" + model + "\"\n"
      "model_provider = \"phollama\"\n\n"
      "[model_providers.phollama]\n"
      "name = \"Phollama\"\n"
      "base_url = \"" + base + "/v1\"\n"
      "env_key = \"PHOLLAMA_API_KEY\"",
  });

  // 3. OpenCode
  tools.push_back({
      "opencode",
      "OpenCode",
      "opencode",
      binary_in_path("opencode"),
      "openai",
      "OPENAI_BASE_URL=\"" + base + "/v1\" OPENAI_API_KEY=\"" + key + "\" opencode",
      "// opencode.json\n"
      "{\n"
      "  \"provider\": {\n"
      "    \"phollama\": {\n"
      "      \"npm\": \"@ai-sdk/openai-compatible\",\n"
      "      \"options\": { \"baseURL\": \"" + base + "/v1\", \"apiKey\": \"" + key + "\" },\n"
      "      \"models\": { \"" + model + "\": { \"name\": \"" + model + "\" } }\n"
      "    }\n"
      "  }\n"
      "}",
  });

  // 4. Cursor
  tools.push_back({
      "cursor",
      "Cursor IDE",
      "cursor",
      binary_in_path("cursor"),
      "openai",
      "Settings -> Models -> Override OpenAI Base URL: " + base + "/v1",
      "Cursor Settings -> Models:\n"
      "  OpenAI API Key          : " + key + "\n"
      "  Override OpenAI Base URL: " + base + "/v1\n"
      "  Custom Model Name       : " + model,
  });

  // 5. Cline / Roo Code (VS Code)
  tools.push_back({
      "cline",
      "Cline / Roo Code",
      "code",
      binary_in_path("code"),
      "openai",
      "API Provider: OpenAI Compatible | Base URL: " + base + "/v1 | Model: " + model,
      "Cline / Roo Code Extension Settings:\n"
      "  API Provider : OpenAI Compatible\n"
      "  Base URL     : " + base + "/v1\n"
      "  API Key      : " + key + "\n"
      "  Model ID     : " + model,
  });

  // 6. Aider
  tools.push_back({
      "aider",
      "Aider",
      "aider",
      binary_in_path("aider"),
      "openai",
      "OPENAI_API_BASE=\"" + base + "/v1\" OPENAI_API_KEY=\"" + key +
          "\" aider --model openai/" + model,
      "export OPENAI_API_BASE=\"" + base + "/v1\"\n"
      "export OPENAI_API_KEY=\"" + key + "\"\n"
      "aider --model openai/" + model,
  });

  // 7. OpenClaw
  tools.push_back({
      "openclaw",
      "OpenClaw",
      "openclaw",
      binary_in_path("openclaw"),
      "openai",
      "OPENAI_BASE_URL=\"" + base + "/v1\" OPENAI_API_KEY=\"" + key +
          "\" openclaw --model " + model,
      "# ~/.openclaw/config.yaml\n"
      "provider: openai-compatible\n"
      "base_url: \"" + base + "/v1\"\n"
      "api_key: \"" + key + "\"\n"
      "model: \"" + model + "\"",
  });

  // 8. Ollama-compatible clients
  tools.push_back({
      "ollama",
      "Ollama-Compatible Clients",
      "ollama",
      binary_in_path("ollama"),
      "ollama",
      "OLLAMA_HOST=\"" + base + "\"",
      "export OLLAMA_HOST=\"" + base + "\"\n"
      "curl " + base + "/api/tags",
  });

  // 9. Built-in Phollama MCP Server (manage Phollama from Claude Code / Cursor / VS Code)
  tools.push_back({
      "mcp-server",
      "Phollama Built-In MCP Server",
      "Phollama",
      true,
      "mcp",
      "Phollama mcp-server --url \"" + base + "\"",
      "{\n"
      "  \"mcpServers\": {\n"
      "    \"phollama\": {\n"
      "      \"command\": \"Phollama\",\n"
      "      \"args\": [\"mcp-server\", \"--url\", \"" + base + "\"]\n"
      "    }\n"
      "  }\n"
      "}",
  });

  // 10. Built-in Phollama Computer Use MCP Server (shared native OS driver)
  tools.push_back({
      "computer-use-mcp",
      "Phollama Computer Use MCP Server",
      "Phollama",
      true,
      "mcp",
#if defined(__APPLE__)
      "/Applications/Phollama.app/Contents/MacOS/PhollamaDesktop --mcp-computer-use",
      "{\n"
      "  \"mcpServers\": {\n"
      "    \"phollama-computer-use\": {\n"
      "      \"command\": \"/Applications/Phollama.app/Contents/MacOS/PhollamaDesktop\",\n"
      "      \"args\": [\"--mcp-computer-use\"]\n"
      "    }\n"
      "  }\n"
      "}\n"
      "// Or combined with Phollama server tools:\n"
      "// \"command\": \"Phollama\", \"args\": [\"mcp-server\", \"--computer-use\", \"--url\", \"" + base + "\"]",
#else
      "PhollamaDesktop --mcp-computer-use",
      "{\n"
      "  \"mcpServers\": {\n"
      "    \"phollama-computer-use\": {\n"
      "      \"command\": \"PhollamaDesktop\",\n"
      "      \"args\": [\"--mcp-computer-use\"]\n"
      "    }\n"
      "  }\n"
      "}\n"
      "// Or combined with Phollama server tools:\n"
      "// \"command\": \"Phollama\", \"args\": [\"mcp-server\", \"--computer-use\", \"--url\", \"" + base + "\"]",
#endif
  });

  return tools;
}

bool get_connect_tool(const std::string& tool_id, const ConnectOptions& opts, ConnectToolInfo& out) {
  const std::string target = to_lower_ascii(tool_id);
  for (const auto& t : list_connect_tools(opts)) {
    if (to_lower_ascii(t.id) == target ||
        (target == "claude" && t.id == "claude-code") ||
        (target == "roo" && t.id == "cline")) {
      out = t;
      return true;
    }
  }
  return false;
}

std::string format_connect_output(const std::string& tool_filter, const ConnectOptions& opts) {
  std::vector<ConnectToolInfo> selected;
  if (!tool_filter.empty()) {
    ConnectToolInfo info;
    if (!get_connect_tool(tool_filter, opts, info)) {
      return "Unknown tool '" + tool_filter +
             "'. Supported tools: claude-code, codex, opencode, cursor, cline, aider, openclaw, ollama, mcp-server, computer-use-mcp\n";
    }
    selected.push_back(std::move(info));
  } else {
    selected = list_connect_tools(opts);
  }

  std::ostringstream oss;
  if (opts.json_output) {
    oss << "{\n";
    oss << "  \"base_url\": \"" << json_escape(trim_trailing_slash(opts.base_url)) << "\",\n";
    oss << "  \"model\": \"" << json_escape(opts.model) << "\",\n";
    oss << "  \"capabilities\": {\n";
    oss << "    \"interject_endpoint\": \"/v1/interject\",\n";
    oss << "    \"active_requests_endpoint\": \"/v1/requests/active\",\n";
    oss << "    \"kv_branches_endpoint\": \"/v1/kv/branches\",\n";
    oss << "    \"kv_daemon_endpoint\": \"/v1/kv/daemon\",\n";
    oss << "    \"soft_thinking\": true,\n";
    oss << "    \"verify_code\": true\n";
    oss << "  },\n";
    oss << "  \"tools\": [\n";
    for (size_t i = 0; i < selected.size(); ++i) {
      const auto& t = selected[i];
      oss << "    {\"id\": \"" << json_escape(t.id)
          << "\", \"display_name\": \"" << json_escape(t.display_name)
          << "\", \"binary\": \"" << json_escape(t.binary_name)
          << "\", \"detected\": " << (t.detected ? "true" : "false")
          << ", \"api_style\": \"" << json_escape(t.api_style)
          << "\", \"quick_command\": \"" << json_escape(t.quick_command)
          << "\", \"config_snippet\": \"" << json_escape(t.config_snippet) << "\"}"
          << (i + 1 < selected.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
  }

  oss << "Phollama Connect — Coding Agent & Client Setup\n";
  oss << "==============================================\n";
  oss << "Server URL : " << trim_trailing_slash(opts.base_url) << "\n";
  oss << "Model      : " << (opts.model.empty() ? "default" : opts.model) << "\n\n";

  for (const auto& t : selected) {
    oss << "[" << t.id << "] " << t.display_name
        << " (" << t.api_style << " API)"
        << (t.detected ? "  [INSTALLED]" : "  [not found in PATH]") << "\n";
    oss << "  Quick start:\n";
    oss << "    " << t.quick_command << "\n";
    if (!tool_filter.empty()) {
      oss << "\n  Config snippet:\n";
      std::istringstream lines(t.config_snippet);
      std::string line;
      while (std::getline(lines, line)) {
        oss << "    " << line << "\n";
      }
    }
    oss << "\n";
  }

  if (tool_filter.empty()) {
    oss << "Tip: Run `Phollama connect <tool>` (e.g. `Phollama connect claude-code`) for full config snippets.\n";
  }
  return oss.str();
}

int run_connect_cli(int argc, char** argv) {
  ConnectOptions opts;
  std::string tool_filter;

  for (int i = 0; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: Phollama connect [tool] [--url <base_url>] [--model <name>] [--api-key <key>] [--json]\n\n"
                << "Supported tools:\n"
                << "  claude-code, codex, opencode, cursor, cline, aider, openclaw, ollama\n";
      return 0;
    } else if ((arg == "--url" || arg == "--base-url") && i + 1 < argc) {
      opts.base_url = argv[++i];
    } else if (arg == "--model" && i + 1 < argc) {
      opts.model = argv[++i];
    } else if (arg == "--api-key" && i + 1 < argc) {
      opts.api_key = argv[++i];
    } else if (arg == "--json") {
      opts.json_output = true;
    } else if (!arg.empty() && arg[0] != '-' && tool_filter.empty()) {
      tool_filter = std::string(arg);
    }
  }

  if (!tool_filter.empty()) {
    ConnectToolInfo info;
    if (!get_connect_tool(tool_filter, opts, info)) {
      std::cerr << format_connect_output(tool_filter, opts);
      return 1;
    }
  }

  std::cout << format_connect_output(tool_filter, opts);
  return 0;
}

}  // namespace phollama
