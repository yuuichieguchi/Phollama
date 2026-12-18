#pragma once

#include "phollama/json.hpp"

#include <string>
#include <vector>

namespace phollama {

enum class ToolCallFormat {
    Json,
    QwenXml,
    DeepSeekDsmlV4,
    DeepSeekDsmlV41,
    MistralV15,
};

struct ToolGrammarResult {
    std::string grammar;
    std::string root = "root";
    std::vector<std::string> trigger_patterns;
};

// Generic RFC 8259 JSON object GBNF grammar (root ::= ws object ws)
std::string generic_json_object_gbnf();

// Compiles a JSON Schema object into a llama.cpp-compatible GBNF grammar (root rule)
std::string json_schema_to_gbnf(const JsonValue& schema);

// Compiles OpenAI `tools` array into a GBNF grammar matching tool call blocks.
// - If `forced_function_name` is non-empty, only that function is permitted.
// - If `lazy` is true (`tool_choice: "auto"`), `trigger_patterns` is populated so free-form text
//   preceding `<tool_call>` (or DSML block open) is allowed and strict grammar activates upon trigger.
ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name,
                                bool lazy,
                                ToolCallFormat format);

ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name = "",
                                bool lazy = true,
                                bool xml_format = false);

} // namespace phollama
