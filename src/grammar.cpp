#include "phollama/grammar.hpp"

#include <algorithm>
#include <cctype>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace phollama {

namespace {

const char* kJsonBaseRules = R"(
ws ::= | " " | "\r"? "\n" [ \t]{0,20}
string ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}))* "\"" ws
integer ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [0-9]{0,15})? ws
boolean ::= ("true" | "false") ws
null ::= "null" ws
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws
array ::= "[" ws (value ("," ws value)*)? "]" ws
)";

// Escape a string so it matches the exact literal inside a GBNF `"..."` terminal.
std::string gbnf_literal(std::string_view text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02X", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

// Match an exact JSON string literal (including surrounding quotes and JSON escaping + trailing ws).
std::string gbnf_json_string_literal(const std::string& raw) {
    std::string dumped = JsonValue(raw).dump();
    return gbnf_literal(dumped) + " ws";
}

std::string gbnf_json_const_literal(const JsonValue& val) {
    if (val.is_string()) return gbnf_json_string_literal(val.as_string());
    if (val.is_null()) return "null";
    if (val.is_bool()) return val.as_bool() ? "(\"true\" ws)" : "(\"false\" ws)";
    if (val.is_number()) return "(" + gbnf_literal(val.dump()) + " ws)";
    // For complex const objects/arrays, emit exact serialized JSON (compact)
    return "(" + gbnf_literal(val.dump()) + " ws)";
}

std::string sanitize_rule_name(std::string_view raw) {
    std::string out;
    for (unsigned char c : raw) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('-');
        }
    }
    if (out.empty()) out = "rule";
    return out;
}

class SchemaCompiler {
public:
    explicit SchemaCompiler(const JsonValue& root_schema) : root_(root_schema) {}

    std::string compile() {
        std::string entry = compile_node("root", root_);
        if (entry != "root") {
            rules_["root"] = entry;
        }
        return serialize("root");
    }

    // Compile a sub-schema into rules under a unique prefix, returning the entry rule name.
    std::string compile_subschema(const std::string& prefix, const JsonValue& schema) {
        const JsonValue* prev = active_root_;
        active_root_ = &schema;
        std::string res = compile_node(prefix, schema);
        active_root_ = prev;
        return res;
    }

    std::string emit_rules_body() const {
        std::ostringstream oss;
        for (const auto& name : order_) {
            auto it = rules_.find(name);
            if (it != rules_.end()) {
                oss << name << " ::= " << it->second << "\n";
            }
        }
        return oss.str();
    }

private:
    const JsonValue& root_;
    const JsonValue* active_root_ = &root_;
    std::unordered_map<std::string, std::string> rules_;
    std::unordered_map<std::string, std::string> ref_cache_;
    std::vector<std::string> order_;
    int counter_ = 0;

    std::string fresh_name(std::string_view hint) {
        std::string base = sanitize_rule_name(hint);
        std::string cand = base;
        if (rules_.count(cand) || cand == "ws" || cand == "string" || cand == "integer" ||
            cand == "number" || cand == "boolean" || cand == "null" || cand == "value" ||
            cand == "object" || cand == "array") {
            cand = base + "-" + std::to_string(++counter_);
        }
        while (rules_.count(cand)) {
            cand = base + "-" + std::to_string(++counter_);
        }
        return cand;
    }

    void add_rule(const std::string& name, const std::string& rhs) {
        if (!rules_.count(name)) {
            order_.push_back(name);
        }
        rules_[name] = rhs;
    }

    const JsonValue* resolve_ref(const std::string& ref) const {
        const JsonValue& base = active_root_ ? *active_root_ : root_;
        if (ref.rfind("#/$defs/", 0) == 0) {
            std::string key = ref.substr(8);
            const JsonValue& defs = base.at_or_null("$defs");
            if (defs.is_object() && defs.contains(key)) return &defs.at_or_null(key);
        } else if (ref.rfind("#/definitions/", 0) == 0) {
            std::string key = ref.substr(14);
            const JsonValue& defs = base.at_or_null("definitions");
            if (defs.is_object() && defs.contains(key)) return &defs.at_or_null(key);
        }
        return nullptr;
    }

    std::string compile_primitive(const std::string& t) {
        if (t == "string") return "string";
        if (t == "integer") return "integer";
        if (t == "number") return "number";
        if (t == "boolean") return "boolean";
        if (t == "null") return "null";
        if (t == "object") return "object";
        if (t == "array") return "array";
        return "value";
    }

    std::string compile_node(const std::string& hint, const JsonValue& schema) {
        if (!schema.is_object()) {
            return "value";
        }

        if (schema.contains("$ref") && schema.at_or_null("$ref").is_string()) {
            std::string ref = schema.at_or_null("$ref").as_string();
            std::string cache_key = std::to_string(reinterpret_cast<uintptr_t>(active_root_)) + "::" + ref;
            auto rit = ref_cache_.find(cache_key);
            if (rit != ref_cache_.end()) {
                return rit->second;
            }
            const JsonValue* target = resolve_ref(ref);
            if (target != nullptr) {
                std::string rname = fresh_name(hint);
                // Pre-register placeholder to handle recursive schemas cleanly
                ref_cache_[cache_key] = rname;
                add_rule(rname, "value");
                std::string rhs = compile_node_body(rname, *target);
                add_rule(rname, rhs);
                return rname;
            }
        }

        if (schema.contains("const")) {
            std::string rname = fresh_name(hint);
            add_rule(rname, gbnf_json_const_literal(schema.at_or_null("const")));
            return rname;
        }

        if (schema.contains("enum") && schema.at_or_null("enum").is_array()) {
            const auto& arr = schema.at_or_null("enum").as_array();
            if (!arr.empty()) {
                std::string rname = fresh_name(hint);
                std::string rhs;
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) rhs += " | ";
                    rhs += gbnf_json_const_literal(arr[i]);
                }
                add_rule(rname, rhs);
                return rname;
            }
        }

        const JsonValue* union_arr = nullptr;
        if (schema.contains("anyOf") && schema.at_or_null("anyOf").is_array()) {
            union_arr = &schema.at_or_null("anyOf");
        } else if (schema.contains("oneOf") && schema.at_or_null("oneOf").is_array()) {
            union_arr = &schema.at_or_null("oneOf");
        }
        if (union_arr != nullptr && !union_arr->as_array().empty()) {
            std::string rname = fresh_name(hint);
            std::string rhs;
            const auto& alts = union_arr->as_array();
            for (size_t i = 0; i < alts.size(); ++i) {
                if (i > 0) rhs += " | ";
                rhs += compile_node(hint + "-alt-" + std::to_string(i), alts[i]);
            }
            add_rule(rname, rhs);
            return rname;
        }

        const JsonValue& type_val = schema.at_or_null("type");
        if (type_val.is_array()) {
            const auto& tarr = type_val.as_array();
            if (!tarr.empty()) {
                std::string rname = fresh_name(hint);
                std::string rhs;
                for (size_t i = 0; i < tarr.size(); ++i) {
                    if (i > 0) rhs += " | ";
                    if (tarr[i].as_string() == "object" && schema.contains("properties")) {
                        rhs += compile_object(hint + "-obj", schema);
                    } else if (tarr[i].as_string() == "array" && schema.contains("items")) {
                        rhs += compile_array(hint + "-arr", schema);
                    } else {
                        rhs += compile_primitive(tarr[i].as_string());
                    }
                }
                add_rule(rname, rhs);
                return rname;
            }
        }

        std::string t = type_val.as_string();
        if (t.empty()) {
            if (schema.contains("properties")) t = "object";
            else if (schema.contains("items")) t = "array";
        }

        if (t == "object") {
            return compile_object(hint, schema);
        }
        if (t == "array") {
            return compile_array(hint, schema);
        }
        if (!t.empty()) {
            std::string prim = compile_primitive(t);
            if (hint == "root") {
                add_rule("root", prim);
                return "root";
            }
            return prim;
        }
        if (hint == "root") {
            add_rule("root", "value");
            return "root";
        }
        return "value";
    }

    std::string compile_node_body(const std::string& hint, const JsonValue& schema) {
        if (!schema.is_object()) return "value";
        const std::string t = schema.at_or_null("type").as_string();
        if (t == "object" || schema.contains("properties")) {
            return compile_object_rhs(hint, schema);
        }
        if (t == "array" || schema.contains("items")) {
            return compile_array_rhs(hint, schema);
        }
        return compile_node(hint + "-inner", schema);
    }

    std::string compile_object(const std::string& hint, const JsonValue& schema) {
        const JsonValue& props = schema.at_or_null("properties");
        if (!props.is_object() || props.as_object().empty()) {
            if (hint == "root") {
                add_rule("root", "object");
                return "root";
            }
            return "object";
        }
        std::string rname = fresh_name(hint);
        add_rule(rname, "object"); // placeholder
        std::string rhs = compile_object_rhs(rname, schema);
        add_rule(rname, rhs);
        return rname;
    }

    std::string compile_object_rhs(const std::string& hint, const JsonValue& schema) {
        const JsonValue& props = schema.at_or_null("properties");
        if (!props.is_object() || props.as_object().empty()) {
            return "object";
        }

        std::vector<std::string> req_keys;
        std::set<std::string> req_set;
        const JsonValue& req_val = schema.at_or_null("required");
        if (req_val.is_array()) {
            for (const auto& r : req_val.as_array()) {
                if (r.is_string() && props.contains(r.as_string())) {
                    if (req_set.insert(r.as_string()).second) {
                        req_keys.push_back(r.as_string());
                    }
                }
            }
        }

        std::vector<std::string> opt_keys;
        for (const auto& [k, _] : props.as_object()) {
            if (!req_set.count(k)) {
                opt_keys.push_back(k);
            }
        }

        auto compile_prop = [&](const std::string& k) {
            std::string val_rule = compile_node(hint + "-" + k, props.at_or_null(k));
            return gbnf_json_string_literal(k) + " \":\" ws " + val_rule;
        };

        std::ostringstream rhs;
        rhs << "\"{\" ws ";

        if (!req_keys.empty()) {
            for (size_t i = 0; i < req_keys.size(); ++i) {
                if (i > 0) rhs << " \",\" ws ";
                rhs << compile_prop(req_keys[i]);
            }
            for (const auto& ok : opt_keys) {
                rhs << " (\",\" ws " << compile_prop(ok) << ")?";
            }
        } else {
            // All properties are optional: allow empty object or ordered subset without leading comma
            rhs << "(";
            for (size_t i = 0; i < opt_keys.size(); ++i) {
                if (i > 0) rhs << " | ";
                rhs << "(" << compile_prop(opt_keys[i]);
                for (size_t j = i + 1; j < opt_keys.size(); ++j) {
                    rhs << " (\",\" ws " << compile_prop(opt_keys[j]) << ")?";
                }
                rhs << ")";
            }
            rhs << ")?";
        }

        rhs << " \"}\" ws";
        return rhs.str();
    }

    std::string compile_array(const std::string& hint, const JsonValue& schema) {
        if (!schema.contains("items") || !schema.at_or_null("items").is_object()) {
            if (hint == "root") {
                add_rule("root", "array");
                return "root";
            }
            return "array";
        }
        std::string rname = fresh_name(hint);
        add_rule(rname, "array");
        std::string rhs = compile_array_rhs(rname, schema);
        add_rule(rname, rhs);
        return rname;
    }

    std::string compile_array_rhs(const std::string& hint, const JsonValue& schema) {
        std::string item_rule = compile_node(hint + "-item", schema.at_or_null("items"));
        int64_t min_items = schema.contains("minItems") ? std::max<int64_t>(0, schema.at_or_null("minItems").as_int(0)) : 0;
        int64_t max_items = schema.contains("maxItems") ? schema.at_or_null("maxItems").as_int(-1) : -1;

        if (min_items == 0 && max_items < 0) {
            return "\"[\" ws (" + item_rule + " (\",\" ws " + item_rule + ")*)? \"]\" ws";
        }
        if (min_items >= 1 && max_items < 0) {
            std::ostringstream oss;
            oss << "\"[\" ws " << item_rule;
            for (int64_t i = 1; i < min_items; ++i) {
                oss << " \",\" ws " << item_rule;
            }
            oss << " (\",\" ws " << item_rule << ")* \"]\" ws";
            return oss.str();
        }
        // Bounded array [min_items, max_items]
        int64_t cap = std::min<int64_t>(16, std::max(min_items, max_items));
        if (cap == 0) {
            return "\"[\" ws \"]\" ws";
        }
        std::ostringstream oss;
        oss << "\"[\" ws ";
        if (min_items == 0) {
            oss << "(" << item_rule;
            for (int64_t i = 1; i < cap; ++i) {
                oss << " (\",\" ws " << item_rule << ")?";
            }
            oss << ")?";
        } else {
            oss << item_rule;
            for (int64_t i = 1; i < min_items; ++i) {
                oss << " \",\" ws " << item_rule;
            }
            for (int64_t i = min_items; i < cap; ++i) {
                oss << " (\",\" ws " << item_rule << ")?";
            }
        }
        oss << " \"]\" ws";
        return oss.str();
    }

    std::string serialize(const std::string& root_name) const {
        std::ostringstream oss;
        if (root_name != "root") {
            oss << "root ::= " << root_name << "\n";
        }
        oss << emit_rules_body();
        oss << kJsonBaseRules;
        return oss.str();
    }
};

/// Partition property names into deduplicated required keys and optional keys.
std::pair<std::vector<std::string>, std::vector<std::string>> partition_props_by_required(
    const JsonValue& schema,
    const JsonObject& props) {
    std::vector<std::string> req_keys;
    std::set<std::string> req_set;
    const JsonValue& req_val = schema.at_or_null("required");
    if (req_val.is_array()) {
        for (const auto& r : req_val.as_array()) {
            if (r.is_string() && props.count(r.as_string())) {
                if (req_set.insert(r.as_string()).second) {
                    req_keys.push_back(r.as_string());
                }
            }
        }
    }
    std::vector<std::string> opt_keys;
    for (const auto& [k, _] : props) {
        if (!req_set.count(k)) {
            opt_keys.push_back(k);
        }
    }
    return {std::move(req_keys), std::move(opt_keys)};
}

/// Emit GBNF parameter sequence enforcing required parameter atoms while allowing optional atoms around them.
void append_param_atoms_grammar(std::ostringstream& cr,
                              const std::vector<std::string>& req_atoms,
                              const std::vector<std::string>& opt_atoms) {
    std::string opt_star;
    if (!opt_atoms.empty()) {
        opt_star = "(";
        for (size_t i = 0; i < opt_atoms.size(); ++i) {
            if (i > 0) opt_star += " | ";
            opt_star += opt_atoms[i];
        }
        opt_star += ")* ";
    }
    if (req_atoms.empty()) {
        cr << opt_star;
    } else if (req_atoms.size() == 1 && opt_atoms.size() == 1) {
        cr << "((" << opt_atoms[0] << " " << req_atoms[0] << ") | ("
           << req_atoms[0] << " (" << opt_atoms[0] << ")?)) ";
    } else if (req_atoms.size() == 1) {
        cr << opt_star << req_atoms[0] << " " << opt_star;
    } else if (req_atoms.size() == 2) {
        cr << opt_star << "((" << req_atoms[0] << " " << opt_star << req_atoms[1] << ") | ("
           << req_atoms[1] << " " << opt_star << req_atoms[0] << ")) " << opt_star;
    } else {
        cr << opt_star;
        for (const auto& ra : req_atoms) {
            cr << ra << " " << opt_star;
        }
    }
}

} // namespace

std::string generic_json_object_gbnf() {
    std::ostringstream oss;
    oss << "root ::= ws object\n" << kJsonBaseRules;
    return oss.str();
}

std::string json_schema_to_gbnf(const JsonValue& schema) {
    SchemaCompiler compiler(schema);
    return compiler.compile();
}

ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name,
                                bool lazy,
                                ToolCallFormat format) {
    ToolGrammarResult out;
    out.root = "root";
    if (tools.empty()) return out;

    const bool is_dsml =
        (format == ToolCallFormat::DeepSeekDsmlV4 ||
         format == ToolCallFormat::DeepSeekDsmlV41);
    const bool is_dsml_v41 = (format == ToolCallFormat::DeepSeekDsmlV41);
    const bool is_xml = (format == ToolCallFormat::QwenXml);
    const bool is_mistral_v15 = (format == ToolCallFormat::MistralV15);

    const std::string dsml_tok = "｜DSML｜";
    const std::string dsml_block = is_dsml_v41 ? " calls" : "tool_calls";
    const std::string dsml_invoke = is_dsml_v41 ? " invoke" : "invoke";
    const std::string dsml_param = is_dsml_v41 ? " parameter" : "parameter";
    const std::string dsml_block_open = "<" + dsml_tok + dsml_block + ">";
    const std::string dsml_block_close = "</" + dsml_tok + dsml_block + ">";
    const std::string dsml_inv_close = "</" + dsml_tok + dsml_invoke + ">";
    const std::string dsml_param_close = "</" + dsml_tok + dsml_param + ">";

    JsonObject dummy_root;
    SchemaCompiler compiler(JsonValue(std::move(dummy_root)));

    std::vector<std::string> call_rules;
    size_t idx = 0;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        const JsonValue& fn = t.at_or_null("function");
        if (!fn.is_object()) continue;
        std::string fname = fn.at_or_null("name").as_string();
        if (fname.empty()) continue;
        if (!forced_function_name.empty() && fname != forced_function_name) continue;

        std::string call_rule = "tool-call-" + std::to_string(idx);
        const JsonValue& params = fn.at_or_null("parameters");
        if (is_dsml) {
            const JsonValue& props = params.is_object() ? params.at_or_null("properties") : JsonValue(nullptr);
            std::ostringstream cr;
            cr << call_rule << " ::= "
               << gbnf_literal("<" + dsml_tok + dsml_invoke + " name=\"" + fname + "\">") << " dsml-ws ";
            if (props.is_object() && !props.as_object().empty()) {
                auto [req_keys, opt_keys] = partition_props_by_required(params, props.as_object());
                size_t pidx = 0;
                auto build_dsml_param_atom = [&](const std::string& pname) {
                    const JsonValue& pschema = props.at_or_null(pname);
                    std::string ptype = pschema.is_object() ? pschema.at_or_null("type").as_string() : "";
                    std::string p_open = gbnf_literal("<" + dsml_tok + dsml_param + " name=\"" + pname + "\" string=");
                    std::ostringstream atom;
                    atom << "(" << p_open;
                    if (ptype == "string") {
                        const JsonValue& enum_val = pschema.is_object()
                                                        ? pschema.at_or_null("enum")
                                                        : JsonValue(nullptr);
                        bool all_enum_strings = enum_val.is_array() && !enum_val.as_array().empty();
                        if (all_enum_strings) {
                            for (const auto& ev : enum_val.as_array()) {
                                if (!ev.is_string() || ev.as_string().empty()) {
                                    all_enum_strings = false;
                                    break;
                                }
                            }
                        }
                        if (all_enum_strings) {
                            atom << " \"\\\"true\\\">\" (";
                            const auto& earr = enum_val.as_array();
                            for (size_t ei = 0; ei < earr.size(); ++ei) {
                                if (ei > 0) atom << " | ";
                                atom << gbnf_literal(earr[ei].as_string());
                            }
                            atom << ") ";
                        } else {
                            atom << " \"\\\"true\\\">\" dsml-str-val ";
                        }
                    } else if (ptype == "integer" || ptype == "number" || ptype == "boolean" ||
                               ptype == "array" || ptype == "object" || ptype == "null") {
                        std::string val_rule = compiler.compile_subschema(
                            "tool-" + std::to_string(idx) + "-param-" + std::to_string(pidx), pschema);
                        atom << " \"\\\"false\\\">\" " << val_rule << " ";
                    } else {
                        std::string val_rule = pschema.is_object()
                                                   ? compiler.compile_subschema(
                                                         "tool-" + std::to_string(idx) + "-param-" + std::to_string(pidx),
                                                         pschema)
                                                   : "value";
                        atom << " (\"\\\"true\\\">\" dsml-str-val | \"\\\"false\\\">\" " << val_rule << ") ";
                    }
                    atom << gbnf_literal(dsml_param_close) << " dsml-ws)";
                    ++pidx;
                    return atom.str();
                };
                std::vector<std::string> req_atoms;
                std::vector<std::string> opt_atoms;
                for (const auto& k : req_keys) req_atoms.push_back(build_dsml_param_atom(k));
                for (const auto& k : opt_keys) opt_atoms.push_back(build_dsml_param_atom(k));
                append_param_atoms_grammar(cr, req_atoms, opt_atoms);
            }
            cr << gbnf_literal(dsml_inv_close) << " dsml-ws";
            call_rules.push_back(cr.str());
        } else if (is_xml) {
            const JsonValue& props = params.is_object() ? params.at_or_null("properties") : JsonValue(nullptr);
            std::ostringstream cr;
            cr << call_rule << " ::= " << gbnf_literal("<function=" + fname + ">") << " ws ";
            if (props.is_object() && !props.as_object().empty()) {
                auto [req_keys, opt_keys] = partition_props_by_required(params, props.as_object());
                auto build_xml_param_atom = [&](const std::string& pname) {
                    return "(" + gbnf_literal("<parameter=" + pname + ">") +
                           " xml-param-val \"</parameter>\" ws)";
                };
                std::vector<std::string> req_atoms;
                std::vector<std::string> opt_atoms;
                for (const auto& k : req_keys) req_atoms.push_back(build_xml_param_atom(k));
                for (const auto& k : opt_keys) opt_atoms.push_back(build_xml_param_atom(k));
                append_param_atoms_grammar(cr, req_atoms, opt_atoms);
            }
            cr << "\"</function>\" ws";
            call_rules.push_back(cr.str());
        } else if (is_mistral_v15) {
            std::string args_rule = (!lazy && params.is_object())
                                        ? compiler.compile_subschema("tool-" + std::to_string(idx) + "-args", params)
                                        : "object";
            std::string call_rhs =
                gbnf_literal("[TOOL_CALLS]" + fname + "[ARGS]") + " " + args_rule + " ws";
            call_rules.push_back(call_rule + " ::= " + call_rhs);
        } else {
            std::string args_rule = (!lazy && params.is_object())
                                        ? compiler.compile_subschema("tool-" + std::to_string(idx) + "-args", params)
                                        : "object";

            std::string call_rhs =
                "\"{\" ws \"\\\"name\\\"\" ws \":\" ws " + gbnf_json_string_literal(fname) +
                " \",\" ws \"\\\"arguments\\\"\" ws \":\" ws " + args_rule + " \"}\" ws";
            call_rules.push_back(call_rule + " ::= " + call_rhs);
        }
        ++idx;
    }

    if (call_rules.empty()) {
        if (!forced_function_name.empty()) {
            throw std::runtime_error("Requested tool_choice function not found: " + forced_function_name);
        }
        return out;
    }

    std::ostringstream g;
    if (is_dsml) {
        g << "root ::= dsml-ws " << gbnf_literal(dsml_block_open) << " dsml-ws (";
        for (size_t i = 0; i < call_rules.size(); ++i) {
            if (i > 0) g << " | ";
            size_t sp = call_rules[i].find(" ::=");
            g << call_rules[i].substr(0, sp);
        }
        g << ")+ " << gbnf_literal(dsml_block_close) << " \"\\n\"?\n";
    } else if (is_mistral_v15) {
        g << "root ::= (";
        for (size_t i = 0; i < call_rules.size(); ++i) {
            if (i > 0) g << " | ";
            size_t sp = call_rules[i].find(" ::=");
            g << call_rules[i].substr(0, sp);
        }
        g << ")+\n";
    } else {
        g << "root ::= tool-call+\n";
        g << "tool-call ::= \"<tool_call>\" ws (";
        for (size_t i = 0; i < call_rules.size(); ++i) {
            if (i > 0) g << " | ";
            // Extract rule name before " ::="
            size_t sp = call_rules[i].find(" ::=");
            g << call_rules[i].substr(0, sp);
        }
        g << ") \"</tool_call>\" ws\n";
    }

    for (const auto& cr : call_rules) {
        g << cr << "\n";
    }
    if (is_dsml) {
        g << "dsml-ws ::= (\"\\r\"? \"\\n\" [ \\t]{0,4} | \" \")?\n";
        g << "dsml-str-val ::= ([^<] | \"<\" [^/\\uFF5C])*\n";
        g << compiler.emit_rules_body();
        g << kJsonBaseRules;
    } else if (is_xml) {
        g << "xml-param-val ::= ([^<] | \"<\" ([^/] | \"/\" ([^p] | \"p\" ([^a] | \"a\" ([^r] | \"r\" ([^a] | \"a\" ([^m] | \"m\" ([^e] | \"e\" ([^t] | \"t\" ([^e] | \"e\" ([^r] | \"r\" [^>])))))))))))*\n";
        g << "ws ::= | \" \" | \"\\r\"? \"\\n\" [ \\t]{0,20}\n";
    } else {
        g << compiler.emit_rules_body();
        g << kJsonBaseRules;
    }

    out.grammar = g.str();
    if (lazy) {
        if (is_dsml) {
            out.trigger_patterns.push_back(dsml_block_open + "\\s*<" + dsml_tok + dsml_invoke);
            out.trigger_patterns.push_back("</think>\\s*(<)$");
            out.trigger_patterns.push_back("</think>[^<]*\\n\\n(<)$");
        } else if (is_mistral_v15) {
            out.trigger_patterns.push_back("\\[TOOL_CALLS\\]");
        } else {
            out.trigger_patterns.push_back("<tool_call>");
        }
    }
    return out;
}

ToolGrammarResult tools_to_gbnf(const JsonArray& tools,
                                const std::string& forced_function_name,
                                bool lazy,
                                bool xml_format) {
    return tools_to_gbnf(
        tools, forced_function_name, lazy,
        xml_format ? ToolCallFormat::QwenXml : ToolCallFormat::Json);
}

/// Partition property names into deduplicated required keys and optional keys.
std::pair<std::vector<std::string>, std::vector<std::string>> partition_props_by_required(
    const JsonValue& schema,
    const JsonObject& props) {
    std::vector<std::string> req_keys;
    std::set<std::string> req_set;
    const JsonValue& req_val = schema.at_or_null("required");
    if (req_val.is_array()) {
        for (const auto& r : req_val.as_array()) {
            if (r.is_string() && props.count(r.as_string())) {
                if (req_set.insert(r.as_string()).second) {
                    req_keys.push_back(r.as_string());
                }
            }
        }
    }
    std::vector<std::string> opt_keys;
    for (const auto& [k, _] : props) {
        if (!req_set.count(k)) {
            opt_keys.push_back(k);
        }
    }
    return {std::move(req_keys), std::move(opt_keys)};
}

/// Emit GBNF parameter sequence enforcing required parameter atoms while allowing optional atoms around them.
void append_param_atoms_grammar(std::ostringstream& cr,
                              const std::vector<std::string>& req_atoms,
                              const std::vector<std::string>& opt_atoms) {
    std::string opt_star;
    if (!opt_atoms.empty()) {
        opt_star = "(";
        for (size_t i = 0; i < opt_atoms.size(); ++i) {
            if (i > 0) opt_star += " | ";
            opt_star += opt_atoms[i];
        }
        opt_star += ")* ";
    }
    if (req_atoms.empty()) {
        cr << opt_star;
    } else if (req_atoms.size() == 1 && opt_atoms.size() == 1) {
        cr << "((" << opt_atoms[0] << " " << req_atoms[0] << ") | ("
           << req_atoms[0] << " (" << opt_atoms[0] << ")?)) ";
    } else if (req_atoms.size() == 1) {
        cr << opt_star << req_atoms[0] << " " << opt_star;
    } else if (req_atoms.size() == 2) {
        cr << opt_star << "((" << req_atoms[0] << " " << opt_star << req_atoms[1] << ") | ("
           << req_atoms[1] << " " << opt_star << req_atoms[0] << ")) " << opt_star;
    } else {
        cr << opt_star;
        for (const auto& ra : req_atoms) {
            cr << ra << " " << opt_star;
        }
    }
}

} // namespace phollama
