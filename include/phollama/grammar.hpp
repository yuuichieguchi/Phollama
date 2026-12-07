#pragma once

#include "phollama/json.hpp"

#include <string>
#include <vector>

namespace phollama {

struct ToolGrammarResult {
    std::string grammar;
    std::string root = "root";
    std::vector<std::string> trigger_patterns;
};

// Generic RFC 8259 JSON object GBNF grammar (root ::= ws object ws)
std::string generic_json_object_gbnf();

// Compiles a JSON Schema object into a llama.cpp-compatible GBNF grammar (root rule)
std::string json_schema_to_gbnf(const JsonValue& schema);

// Compiles OpenAI `tools` array into a GBNF grammar matching `<tool_call>{...}</tool_call>` blocks.
// - If `forced_function_name` is non-empty, only that function is permitted.
// - If `lazy` is true (`tool_choice: "auto"`), `trigger_patterns` is populated so free-form text
//   preceding `<tool_call>` is allowed and strict grammar activates upon `<tool_call>`.
ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name = "",
                                bool lazy = true);

} // namespace phollama
