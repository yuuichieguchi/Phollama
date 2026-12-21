#include "phollama/grammar.hpp"
#include "phollama/tools.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

void order_path_before_edit_target(std::vector<std::string>& keys);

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
        order_path_before_edit_target(req_keys);
        order_path_before_edit_target(opt_keys);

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
/// Path-like keys are ordered ahead of edit-target keys so the file path is generated
/// before the substring that must be grounded in that file.
void order_path_before_edit_target(std::vector<std::string>& keys) {
    auto is_path = [](const std::string& k) { return is_entity_path_key(k); };
    auto is_old = [](const std::string& k) { return is_entity_old_text_key(k); };
    auto first_old = std::find_if(keys.begin(), keys.end(), is_old);
    if (first_old == keys.end()) return;
    std::vector<std::string> paths;
    std::vector<std::string> rest;
    for (size_t i = 0; i < keys.size(); ++i) {
        const bool before_old = (keys.begin() + static_cast<ptrdiff_t>(i)) < first_old;
        if (is_path(keys[i]) && !before_old) paths.push_back(keys[i]);
        else rest.push_back(keys[i]);
    }
    if (paths.empty()) return;
    auto ins = std::find_if(rest.begin(), rest.end(), is_old);
    rest.insert(ins, paths.begin(), paths.end());
    keys = std::move(rest);
}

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
    order_path_before_edit_target(req_keys);
    order_path_before_edit_target(opt_keys);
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

// ===========================================================================
// F2: Suffix automaton, workspace path trie and entity-grounding tracker
// ===========================================================================

SuffixAutomaton::SuffixAutomaton() : build_(std::make_unique<Build>()) {
    root_table_.assign(256, -1);
    ensure_root();
}

void SuffixAutomaton::ensure_root() {
    if (len_.empty()) {
        len_.push_back(0);
        link_.push_back(-1);
        build_->next.emplace_back();
        build_->last = 0;
    }
}

namespace {

inline int32_t sam_find(const std::vector<std::pair<uint8_t, int32_t>>& edges, uint8_t c) {
    for (const auto& e : edges) {
        if (e.first == c) return e.second;
    }
    return -1;
}

inline void sam_set(std::vector<std::pair<uint8_t, int32_t>>& edges, uint8_t c, int32_t target) {
    for (auto& e : edges) {
        if (e.first == c) {
            e.second = target;
            return;
        }
    }
    edges.emplace_back(c, target);
}

} // namespace

void SuffixAutomaton::extend_byte(uint8_t c) {
    auto& next = build_->next;
    int32_t last = build_->last;

    // Generalized-SAM extension: if the transition already exists, reuse or split it
    // instead of creating a state (keeps the structure canonical across documents).
    int32_t existing = sam_find(next[static_cast<size_t>(last)], c);
    if (existing >= 0) {
        if (len_[static_cast<size_t>(last)] + 1 == len_[static_cast<size_t>(existing)]) {
            build_->last = existing;
            return;
        }
        const int32_t clone = static_cast<int32_t>(len_.size());
        len_.push_back(len_[static_cast<size_t>(last)] + 1);
        link_.push_back(link_[static_cast<size_t>(existing)]);
        next.push_back(next[static_cast<size_t>(existing)]);
        link_[static_cast<size_t>(existing)] = clone;
        int32_t p = last;
        while (p != -1 && sam_find(next[static_cast<size_t>(p)], c) == existing) {
            sam_set(next[static_cast<size_t>(p)], c, clone);
            p = link_[static_cast<size_t>(p)];
        }
        build_->last = clone;
        return;
    }

    const int32_t cur = static_cast<int32_t>(len_.size());
    len_.push_back(len_[static_cast<size_t>(last)] + 1);
    link_.push_back(0);
    next.emplace_back();
    int32_t p = last;
    while (p != -1 && sam_find(next[static_cast<size_t>(p)], c) < 0) {
        next[static_cast<size_t>(p)].emplace_back(c, cur);
        p = link_[static_cast<size_t>(p)];
    }
    if (p == -1) {
        link_[static_cast<size_t>(cur)] = 0;
    } else {
        const int32_t q = sam_find(next[static_cast<size_t>(p)], c);
        if (len_[static_cast<size_t>(p)] + 1 == len_[static_cast<size_t>(q)]) {
            link_[static_cast<size_t>(cur)] = q;
        } else {
            const int32_t clone = static_cast<int32_t>(len_.size());
            len_.push_back(len_[static_cast<size_t>(p)] + 1);
            link_.push_back(link_[static_cast<size_t>(q)]);
            next.push_back(next[static_cast<size_t>(q)]);
            while (p != -1 && sam_find(next[static_cast<size_t>(p)], c) == q) {
                sam_set(next[static_cast<size_t>(p)], c, clone);
                p = link_[static_cast<size_t>(p)];
            }
            link_[static_cast<size_t>(q)] = clone;
            link_[static_cast<size_t>(cur)] = clone;
        }
    }
    build_->last = cur;
}

void SuffixAutomaton::build(std::string_view text) {
    len_.clear();
    link_.clear();
    mask_.clear();
    edge_offset_.clear();
    edge_targets_.clear();
    root_table_.assign(256, -1);
    build_ = std::make_unique<Build>();
    text_len_ = 0;
    finalized_ = false;
    ensure_root();
    extend_generalized(text);
    finalize();
}

void SuffixAutomaton::extend_generalized(std::string_view text) {
    if (!build_) return; // already finalized: not extendable
    ensure_root();
    build_->last = 0; // document border
    for (unsigned char c : text) {
        extend_byte(c);
    }
    text_len_ += text.size();
    finalized_ = false;
}

void SuffixAutomaton::finalize() {
    if (!build_) return;
    const size_t n = len_.size();
    mask_.assign(n * 4, 0);
    edge_offset_.assign(n + 1, 0);
    edge_targets_.clear();
    root_table_.assign(256, -1);
    for (size_t s = 0; s < n; ++s) {
        auto edges = build_->next[s];
        std::sort(edges.begin(), edges.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        edge_offset_[s] = static_cast<uint32_t>(edge_targets_.size());
        for (const auto& e : edges) {
            mask_[s * 4 + (e.first >> 6)] |= (1ULL << (e.first & 63));
            edge_targets_.push_back(e.second);
            if (s == 0) root_table_[e.first] = e.second;
        }
    }
    edge_offset_[n] = static_cast<uint32_t>(edge_targets_.size());
    build_.reset();
    finalized_ = true;
}

int32_t SuffixAutomaton::step(int32_t state, uint8_t ch) const noexcept {
    if (state < 0 || !finalized_) return -1;
    if (state == 0) return root_table_[ch];
    const size_t s = static_cast<size_t>(state);
    const size_t w = ch >> 6;
    const uint64_t bit = 1ULL << (ch & 63);
    const uint64_t* m = &mask_[s * 4];
    if ((m[w] & bit) == 0) return -1;
    size_t idx = edge_offset_[s];
    for (size_t k = 0; k < w; ++k) idx += static_cast<size_t>(std::popcount(m[k]));
    idx += static_cast<size_t>(std::popcount(m[w] & (bit - 1)));
    return edge_targets_[idx];
}

int32_t SuffixAutomaton::advance(int32_t state, std::string_view bytes) const noexcept {
    for (unsigned char c : bytes) {
        state = step(state, c);
        if (state < 0) return -1;
    }
    return state;
}

bool SuffixAutomaton::contains(std::string_view sub) const noexcept {
    return advance(0, sub) >= 0;
}

size_t SuffixAutomaton::edge_count() const noexcept {
    if (finalized_) return edge_targets_.size();
    size_t n = 0;
    if (build_) {
        for (const auto& e : build_->next) n += e.size();
    }
    return n;
}

WorkspacePathTrie::WorkspacePathTrie() {
    nodes_.emplace_back();
}

void WorkspacePathTrie::insert(std::string_view path) {
    if (path.empty()) return;
    int32_t cur = 0;
    for (unsigned char c : path) {
        auto& kids = nodes_[static_cast<size_t>(cur)].kids;
        int32_t nxt = -1;
        for (const auto& k : kids) {
            if (k.first == c) {
                nxt = k.second;
                break;
            }
        }
        if (nxt < 0) {
            nxt = static_cast<int32_t>(nodes_.size());
            nodes_.emplace_back();
            nodes_[static_cast<size_t>(cur)].kids.emplace_back(c, nxt);
        }
        cur = nxt;
    }
    if (!nodes_[static_cast<size_t>(cur)].terminal) {
        nodes_[static_cast<size_t>(cur)].terminal = true;
        ++size_;
    }
}

void WorkspacePathTrie::finalize() {
    for (auto& n : nodes_) {
        std::sort(n.kids.begin(), n.kids.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }
}

int32_t WorkspacePathTrie::step(int32_t node, uint8_t ch) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return -1;
    const auto& kids = nodes_[static_cast<size_t>(node)].kids;
    auto it = std::lower_bound(kids.begin(), kids.end(), ch,
                               [](const auto& e, uint8_t c) { return e.first < c; });
    if (it != kids.end() && it->first == ch) return it->second;
    return -1;
}

bool WorkspacePathTrie::is_terminal(int32_t node) const noexcept {
    if (node < 0 || static_cast<size_t>(node) >= nodes_.size()) return false;
    return nodes_[static_cast<size_t>(node)].terminal;
}

bool is_entity_path_key(std::string_view key) {
    return key == "path" || key == "file_path" || key == "filepath" || key == "target_file";
}

bool is_entity_old_text_key(std::string_view key) {
    return key == "old_text" || key == "old_string" || key == "old_str" || key == "Target" ||
           key == "target";
}

bool tool_schema_is_edit_capable(const JsonValue& fn) {
    const JsonValue& params = fn.at_or_null("parameters");
    if (!params.is_object()) return false;
    const JsonValue& props = params.at_or_null("properties");
    if (!props.is_object()) return false;
    bool has_path = false;
    bool has_old = false;
    for (const auto& [k, _] : props.as_object()) {
        if (is_entity_path_key(k)) has_path = true;
        if (is_entity_old_text_key(k)) has_old = true;
    }
    return has_path && has_old;
}

namespace {

std::string normalize_rel_path(std::string rel) {
    while (rel.rfind("./", 0) == 0) rel.erase(0, 2);
    return rel;
}

uint64_t file_mtime_ns(const std::filesystem::path& p) {
    std::error_code ec;
    auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
}

constexpr size_t kMaxCachedFiles = 32;
constexpr size_t kMaxCachedBytes = 32u * 1024u * 1024u;
constexpr auto kTrieTtl = std::chrono::milliseconds(2000);

} // namespace

EntityGroundingCache& EntityGroundingCache::instance() {
    static EntityGroundingCache inst;
    return inst;
}

void EntityGroundingCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    files_.clear();
    tries_.clear();
    ws_sams_.clear();
    total_bytes_ = 0;
}

std::shared_ptr<const SuffixAutomaton> EntityGroundingCache::get_file_sam(const std::string& tools_root,
                                                                          const std::string& rel_path) {
    const std::string rel = normalize_rel_path(rel_path);
    if (rel.empty() || tools_root.empty()) return nullptr;
    std::string err;
    std::filesystem::path abs = resolve_workspace_jailed_path(tools_root, rel, err);
    if (abs.empty()) return nullptr;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(abs, ec)) return nullptr;
    const uint64_t sz = std::filesystem::file_size(abs, ec);
    if (ec) return nullptr;
    const uint64_t mt = file_mtime_ns(abs);
    const std::string key = abs.string();

    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : files_) {
            if (e.key == key && e.mtime_ns == mt && e.size == sz) {
                e.last_used = ++tick_;
                return e.sam;
            }
        }
    }

    std::string content;
    uint64_t mt2 = 0;
    if (!read_workspace_text_file_exact(tools_root, rel, content, &mt2, err)) return nullptr;
    if (content.empty()) return nullptr;
    auto sam = std::make_shared<SuffixAutomaton>();
    sam->build(content);

    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < files_.size(); ++i) {
        if (files_[i].key == key) {
            total_bytes_ -= std::min<size_t>(total_bytes_, files_[i].size);
            files_.erase(files_.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }
    FileEntry fe;
    fe.key = key;
    fe.mtime_ns = mt;
    fe.size = sz;
    fe.sam = sam;
    fe.last_used = ++tick_;
    files_.push_back(std::move(fe));
    total_bytes_ += static_cast<size_t>(sz);
    while (files_.size() > kMaxCachedFiles || total_bytes_ > kMaxCachedBytes) {
        size_t victim = 0;
        for (size_t i = 1; i < files_.size(); ++i) {
            if (files_[i].last_used < files_[victim].last_used) victim = i;
        }
        total_bytes_ -= std::min<size_t>(total_bytes_, files_[victim].size);
        files_.erase(files_.begin() + static_cast<ptrdiff_t>(victim));
        if (files_.empty()) break;
    }
    return sam;
}

std::shared_ptr<const WorkspacePathTrie> EntityGroundingCache::get_path_trie(const std::string& tools_root) {
    if (tools_root.empty()) return nullptr;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : tries_) {
            if (e.root == tools_root && now - e.built < kTrieTtl) return e.trie;
        }
    }
    auto trie = std::make_shared<WorkspacePathTrie>();
    for (const auto& rel : list_workspace_editable_files(tools_root)) {
        trie->insert(rel);
        trie->insert("./" + rel);
    }
    trie->finalize();
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : tries_) {
        if (e.root == tools_root) {
            e.built = now;
            e.trie = trie;
            return trie;
        }
    }
    tries_.push_back({tools_root, now, trie});
    if (tries_.size() > 8) tries_.erase(tries_.begin());
    return trie;
}

std::shared_ptr<const SuffixAutomaton> EntityGroundingCache::get_workspace_sam(const std::string& tools_root) {
    if (tools_root.empty()) return nullptr;
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : ws_sams_) {
            if (e.root == tools_root && now - e.built < kTrieTtl) return e.sam;
        }
    }
    constexpr size_t kMaxWorkspaceBytes = 1u * 1024u * 1024u;
    auto sam = std::make_shared<SuffixAutomaton>();
    size_t total = 0;
    bool too_big = false;
    for (const auto& rel : list_workspace_editable_files(tools_root)) {
        std::string content;
        uint64_t mt = 0;
        std::string err;
        if (!read_workspace_text_file_exact(tools_root, rel, content, &mt, err)) continue;
        total += content.size();
        if (total > kMaxWorkspaceBytes) {
            too_big = true;
            break;
        }
        sam->extend_generalized(content);
    }
    std::shared_ptr<const SuffixAutomaton> result;
    if (!too_big && total > 0) {
        sam->finalize();
        result = sam;
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : ws_sams_) {
        if (e.root == tools_root) {
            e.built = now;
            e.sam = result;
            return result;
        }
    }
    ws_sams_.push_back({tools_root, now, result});
    if (ws_sams_.size() > 8) ws_sams_.erase(ws_sams_.begin());
    return result;
}

std::shared_ptr<const WorkspacePathTrie> EntityGroundingCache::get_path_trie_containing(
    const std::string& tools_root, const std::string& needle) {
    if (tools_root.empty() || needle.empty()) return nullptr;
    const auto files = list_workspace_editable_files(tools_root, 256);
    if (files.empty() || files.size() >= 256) return nullptr;
    auto trie = std::make_shared<WorkspacePathTrie>();
    size_t total = 0;
    for (const auto& rel : files) {
        std::string content;
        uint64_t mt = 0;
        std::string err;
        if (!read_workspace_text_file_exact(tools_root, rel, content, &mt, err)) continue;
        total += content.size();
        if (total > 4u * 1024u * 1024u) return nullptr;
        if (content.find(needle) != std::string::npos) {
            trie->insert(rel);
            trie->insert("./" + rel);
        }
    }
    if (trie->empty()) return nullptr;
    trie->finalize();
    return trie;
}

namespace {

constexpr std::string_view kXmlClose[3] = {"</parameter>", "\n</parameter>", "\r\n</parameter>"};
constexpr std::string_view kDsmlClose[2] = {"</｜DSML｜ parameter>", "</｜DSML｜parameter>"};

// Incremental RFC 8259 string-body decoder. Returns 0 invalid, 1 ok (n decoded bytes), 2 closing quote.
struct JsonDecState {
    uint8_t st = 0;     // 0 normal, 1 after backslash, 2 hex digits, 3 expect '\\', 4 expect 'u'
    uint8_t nhex = 0;
    uint32_t code = 0;
    uint32_t high = 0;
};

int utf8_encode(uint32_t cp, uint8_t out[4]) {
    if (cp <= 0x7F) {
        out[0] = static_cast<uint8_t>(cp);
        return 1;
    }
    if (cp <= 0x7FF) {
        out[0] = static_cast<uint8_t>(0xC0 | (cp >> 6));
        out[1] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp <= 0xFFFF) {
        out[0] = static_cast<uint8_t>(0xE0 | (cp >> 12));
        out[1] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F));
        out[2] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = static_cast<uint8_t>(0xF0 | (cp >> 18));
    out[1] = static_cast<uint8_t>(0x80 | ((cp >> 12) & 0x3F));
    out[2] = static_cast<uint8_t>(0x80 | ((cp >> 6) & 0x3F));
    out[3] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
    return 4;
}

template <typename Dec>
int json_dec_feed(Dec& d, uint8_t c, uint8_t out[4], int& n) {
    n = 0;
    switch (d.st) {
        case 0:
            if (c == '"') return 2;
            if (c == '\\') {
                d.st = 1;
                return 1;
            }
            if (c < 0x20) return 0;
            out[0] = c;
            n = 1;
            return 1;
        case 1: {
            uint8_t v = 0;
            switch (c) {
                case '"': v = '"'; break;
                case '\\': v = '\\'; break;
                case '/': v = '/'; break;
                case 'b': v = 8; break;
                case 'f': v = 12; break;
                case 'n': v = 10; break;
                case 'r': v = 13; break;
                case 't': v = 9; break;
                case 'u':
                    d.st = 2;
                    d.nhex = 0;
                    d.code = 0;
                    return 1;
                default: return 0;
            }
            d.st = 0;
            out[0] = v;
            n = 1;
            return 1;
        }
        case 2: {
            uint32_t hv;
            if (c >= '0' && c <= '9') hv = c - '0';
            else if (c >= 'a' && c <= 'f') hv = 10 + (c - 'a');
            else if (c >= 'A' && c <= 'F') hv = 10 + (c - 'A');
            else return 0;
            d.code = d.code * 16 + hv;
            if (++d.nhex < 4) return 1;
            if (d.high == 0) {
                if (d.code >= 0xD800 && d.code <= 0xDBFF) {
                    d.high = d.code;
                    d.st = 3;
                    return 1;
                }
                if (d.code >= 0xDC00 && d.code <= 0xDFFF) return 0;
                n = utf8_encode(d.code, out);
                d.st = 0;
                return 1;
            }
            if (d.code < 0xDC00 || d.code > 0xDFFF) return 0;
            n = utf8_encode(0x10000 + ((d.high - 0xD800) << 10) + (d.code - 0xDC00), out);
            d.high = 0;
            d.st = 0;
            return 1;
        }
        case 3:
            if (c != '\\') return 0;
            d.st = 4;
            return 1;
        case 4:
            if (c != 'u') return 0;
            d.st = 2;
            d.nhex = 0;
            d.code = 0;
            return 1;
        default: return 0;
    }
}

bool ends_with_sv(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

} // namespace

EntityGroundingTracker::EntityGroundingTracker(EntityGroundingOptions opts)
    : opts_(std::make_shared<const EntityGroundingOptions>(std::move(opts))) {
    in_think_ = opts_->prompt_opens_think;
}

bool EntityGroundingTracker::is_edit_tool(const std::string& name) const {
    static const char* kBuiltin[] = {"edit_file", "str_replace_editor", "str_replace",
                                     "replace_in_file", "str_replace_based_edit_tool"};
    for (const char* b : kBuiltin) {
        if (name == b) return true;
    }
    if (opts_) {
        for (const auto& n : opts_->edit_tools) {
            if (n == name) return true;
        }
    }
    return false;
}

uint8_t EntityGroundingTracker::role_for_key(const std::string& key) const {
    if (is_entity_path_key(key)) return 1;
    if (is_entity_old_text_key(key)) return 2;
    return 0;
}

bool EntityGroundingTracker::target_step(const Cursor& c, int32_t st, uint8_t b, int32_t& out) const noexcept {
    if (c.is_path) {
        if (!trie_) return false;
        out = trie_->step(st, b);
    } else {
        if (!sam_) return false;
        out = sam_->step(st, b);
    }
    return out >= 0;
}

bool EntityGroundingTracker::target_terminal(const Cursor& c, int32_t st) const noexcept {
    if (!c.is_path || !trie_) return false;
    return trie_->is_terminal(st);
}

// True when at least one Unicode scalar value in [cp_lo, cp_hi] (surrogates excluded) has a UTF-8
// byte path from automaton/trie state q.
bool EntityGroundingTracker::cp_range_reachable(const Cursor& c,
                                                int32_t q,
                                                uint32_t cp_lo,
                                                uint32_t cp_hi) const noexcept {
    if (q < 0 || cp_lo > cp_hi) return false;
    if (cp_lo <= 0x7Fu) {
        const uint32_t hi = std::min<uint32_t>(cp_hi, 0x7Fu);
        for (uint32_t cp = cp_lo; cp <= hi; ++cp) {
            int32_t ns = -1;
            if (target_step(c, q, static_cast<uint8_t>(cp), ns)) return true;
        }
    }
    if (cp_hi >= 0x80u && cp_lo <= 0x7FFu) {
        const uint32_t a = std::max<uint32_t>(cp_lo, 0x80u);
        const uint32_t b = std::min<uint32_t>(cp_hi, 0x7FFu);
        for (uint32_t b0 = 0xC0u | (a >> 6); b0 <= (0xC0u | (b >> 6)); ++b0) {
            int32_t q1 = -1;
            if (!target_step(c, q, static_cast<uint8_t>(b0), q1)) continue;
            const uint32_t sub_lo = std::max<uint32_t>(a, (b0 & 0x1Fu) << 6);
            const uint32_t sub_hi = std::min<uint32_t>(b, ((b0 & 0x1Fu) << 6) | 0x3Fu);
            for (uint32_t b1 = 0x80u | (sub_lo & 0x3Fu); b1 <= (0x80u | (sub_hi & 0x3Fu)); ++b1) {
                int32_t q2 = -1;
                if (target_step(c, q1, static_cast<uint8_t>(b1), q2)) return true;
            }
        }
    }
    auto check_3byte = [&](uint32_t lo3, uint32_t hi3) -> bool {
        if (cp_hi < lo3 || cp_lo > hi3) return false;
        const uint32_t a = std::max<uint32_t>(cp_lo, lo3);
        const uint32_t b = std::min<uint32_t>(cp_hi, hi3);
        for (uint32_t b0 = 0xE0u | (a >> 12); b0 <= (0xE0u | (b >> 12)); ++b0) {
            int32_t q1 = -1;
            if (!target_step(c, q, static_cast<uint8_t>(b0), q1)) continue;
            const uint32_t s1_lo = std::max<uint32_t>(a, (b0 & 0x0Fu) << 12);
            const uint32_t s1_hi = std::min<uint32_t>(b, ((b0 & 0x0Fu) << 12) | 0xFFFu);
            for (uint32_t b1 = 0x80u | ((s1_lo >> 6) & 0x3Fu); b1 <= (0x80u | ((s1_hi >> 6) & 0x3Fu)); ++b1) {
                int32_t q2 = -1;
                if (!target_step(c, q1, static_cast<uint8_t>(b1), q2)) continue;
                const uint32_t p12 = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6);
                const uint32_t s2_lo = std::max<uint32_t>(s1_lo, p12);
                const uint32_t s2_hi = std::min<uint32_t>(s1_hi, p12 | 0x3Fu);
                for (uint32_t b2 = 0x80u | (s2_lo & 0x3Fu); b2 <= (0x80u | (s2_hi & 0x3Fu)); ++b2) {
                    int32_t q3 = -1;
                    if (target_step(c, q2, static_cast<uint8_t>(b2), q3)) return true;
                }
            }
        }
        return false;
    };
    if (check_3byte(0x800u, 0xD7FFu)) return true;
    if (check_3byte(0xE000u, 0xFFFFu)) return true;
    if (cp_hi >= 0x10000u && cp_lo <= 0x10FFFFu) {
        const uint32_t a = std::max<uint32_t>(cp_lo, 0x10000u);
        const uint32_t b = std::min<uint32_t>(cp_hi, 0x10FFFFu);
        for (uint32_t b0 = 0xF0u | (a >> 18); b0 <= (0xF0u | (b >> 18)); ++b0) {
            int32_t q1 = -1;
            if (!target_step(c, q, static_cast<uint8_t>(b0), q1)) continue;
            const uint32_t s1_lo = std::max<uint32_t>(a, (b0 & 0x07u) << 18);
            const uint32_t s1_hi = std::min<uint32_t>(b, ((b0 & 0x07u) << 18) | 0x3FFFFu);
            for (uint32_t b1 = 0x80u | ((s1_lo >> 12) & 0x3Fu); b1 <= (0x80u | ((s1_hi >> 12) & 0x3Fu)); ++b1) {
                int32_t q2 = -1;
                if (!target_step(c, q1, static_cast<uint8_t>(b1), q2)) continue;
                const uint32_t p18 = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12);
                const uint32_t s2_lo = std::max<uint32_t>(s1_lo, p18);
                const uint32_t s2_hi = std::min<uint32_t>(s1_hi, p18 | 0xFFFu);
                for (uint32_t b2 = 0x80u | ((s2_lo >> 6) & 0x3Fu); b2 <= (0x80u | ((s2_hi >> 6) & 0x3Fu)); ++b2) {
                    int32_t q3 = -1;
                    if (!target_step(c, q2, static_cast<uint8_t>(b2), q3)) continue;
                    const uint32_t p24 = p18 | ((b2 & 0x3Fu) << 6);
                    const uint32_t s3_lo = std::max<uint32_t>(s2_lo, p24);
                    const uint32_t s3_hi = std::min<uint32_t>(s2_hi, p24 | 0x3Fu);
                    for (uint32_t b3 = 0x80u | (s3_lo & 0x3Fu); b3 <= (0x80u | (s3_hi & 0x3Fu)); ++b3) {
                        int32_t q4 = -1;
                        if (target_step(c, q3, static_cast<uint8_t>(b3), q4)) return true;
                    }
                }
            }
        }
    }
    return false;
}

// A pending JSON escape (\ , \u, \uXX.., high surrogate awaiting its low half) is viable only if some
// completion decodes to bytes that continue the grounded target.
bool EntityGroundingTracker::json_escape_prefix_viable(const Cursor& c) const noexcept {
    if (!c.a_alive) return false;
    const int32_t q = c.a_state;
    const auto& d = c.dec;
    if (d.st == 0) return true;
    if (d.high == 0) {
        if (d.st == 1) return cp_range_reachable(c, q, 0x0000u, 0x10FFFFu);
        if (d.st == 2 && d.nhex < 4) {
            const uint32_t shift = static_cast<uint32_t>(4 - d.nhex) * 4u;
            const uint32_t u_lo = d.code << shift;
            const uint32_t u_hi = u_lo | ((1u << shift) - 1u);
            if (u_lo <= 0xD7FFu && cp_range_reachable(c, q, u_lo, std::min<uint32_t>(u_hi, 0xD7FFu))) return true;
            if (u_hi >= 0xE000u && cp_range_reachable(c, q, std::max<uint32_t>(u_lo, 0xE000u), u_hi)) return true;
            const uint32_t h_lo = std::max<uint32_t>(u_lo, 0xD800u);
            const uint32_t h_hi = std::min<uint32_t>(u_hi, 0xDBFFu);
            if (h_lo <= h_hi) {
                const uint32_t sup_lo = 0x10000u + ((h_lo - 0xD800u) << 10);
                const uint32_t sup_hi = 0x10000u + ((h_hi - 0xD800u) << 10) + 0x3FFu;
                if (cp_range_reachable(c, q, sup_lo, sup_hi)) return true;
            }
            return false;
        }
        return false;
    }
    if (d.high < 0xD800u || d.high > 0xDBFFu) return false;
    const uint32_t base = 0x10000u + ((d.high - 0xD800u) << 10);
    if (d.st == 3 || d.st == 4 || (d.st == 2 && d.nhex == 0)) {
        return cp_range_reachable(c, q, base, base + 0x3FFu);
    }
    if (d.st == 2 && d.nhex < 4) {
        const uint32_t shift = static_cast<uint32_t>(4 - d.nhex) * 4u;
        const uint32_t u_lo = std::max<uint32_t>(d.code << shift, 0xDC00u);
        const uint32_t u_hi = std::min<uint32_t>((d.code << shift) | ((1u << shift) - 1u), 0xDFFFu);
        if (u_lo > u_hi) return false;
        return cp_range_reachable(c, q, base + (u_lo - 0xDC00u), base + (u_hi - 0xDC00u));
    }
    return false;
}

// Returns true when the byte is acceptable. When a value closes (validly or not) c.closed is set.
bool EntityGroundingTracker::cursor_feed(Cursor& c, uint8_t b, std::string* sink, bool allow_close) const noexcept {
    if (c.closed) return true;

    if (c.fmt == Fmt::Json) {
        JsonDecState d;
        d.st = c.dec.st;
        d.nhex = c.dec.nhex;
        d.code = c.dec.code;
        d.high = c.dec.high;
        uint8_t out[4];
        int n = 0;
        const int r = json_dec_feed(d, b, out, n);
        c.dec.st = d.st;
        c.dec.nhex = d.nhex;
        c.dec.code = d.code;
        c.dec.high = d.high;
        if (r == 0) return false;
        if (r == 2) {
            if (!allow_close && !c.is_path) return false;
            c.closed = true;
            return c.a_alive && (c.is_path ? target_terminal(c, c.a_state) : c.matched >= 1);
        }
        for (int i = 0; i < n; ++i) {
            int32_t ns = -1;
            if (!c.a_alive || !target_step(c, c.a_state, out[i], ns)) {
                c.a_alive = false;
                return false;
            }
            c.a_state = ns;
            ++c.matched;
            ++c.consumed;
            if (sink) sink->push_back(static_cast<char>(out[i]));
        }
        if (c.dec.st != 0 && (!c.a_alive || !json_escape_prefix_viable(c))) return false;
        return true;
    }

    auto content_byte = [&](uint8_t cb) -> bool {
        const bool xml = (c.fmt == Fmt::Xml);
        const size_t npat = xml ? 3 : 2;
        const std::string_view* pats = xml ? kXmlClose : kDsmlClose;
        Hyp next_h[6];
        uint8_t newn = 0;
        bool have_win = false;
        Hyp win;
        for (uint8_t i = 0; i < c.nh; ++i) {
            Hyp h = c.hyp[i];
            if (static_cast<uint8_t>(pats[h.pat][h.pos]) == cb) {
                ++h.pos;
                if (h.pos == pats[h.pat].size()) {
                    if (!have_win || h.start_idx < win.start_idx) {
                        win = h;
                        have_win = true;
                    }
                } else if (newn < 6) {
                    next_h[newn++] = h;
                }
            }
        }
        if (c.a_alive) {
            const bool can_close_here =
                (allow_close || c.is_path) &&
                (c.is_path ? target_terminal(c, c.a_state) : c.matched >= 1);
            if (can_close_here) {
                for (size_t p = 0; p < npat; ++p) {
                    if (static_cast<uint8_t>(pats[p][0]) == cb && newn < 6) {
                        Hyp h;
                        h.pat = static_cast<uint8_t>(p);
                        h.pos = 1;
                        h.start_alive = true;
                        h.start_state = c.a_state;
                        h.start_matched = c.matched;
                        h.start_idx = c.consumed;
                        next_h[newn++] = h;
                    }
                }
            }
            int32_t ns = -1;
            if (target_step(c, c.a_state, cb, ns)) {
                c.a_state = ns;
                ++c.matched;
            } else {
                c.a_alive = false;
            }
        }
        ++c.consumed;
        if (sink) sink->push_back(static_cast<char>(cb));
        for (uint8_t i = 0; i < newn; ++i) c.hyp[i] = next_h[i];
        c.nh = newn;
        if (have_win) {
            c.closed = true;
            c.close_start_idx = win.start_idx;
            return win.start_alive &&
                   (c.is_path ? target_terminal(c, win.start_state) : win.start_matched >= 1);
        }
        return c.a_alive || c.nh > 0;
    };

    if (c.fmt == Fmt::Xml && c.lead != 2) {
        if (c.lead == 0) {
            if (b == '\n') {
                c.lead = 2;
                return true;
            }
            if (b == '\r') {
                c.lead = 1;
                return true;
            }
            c.lead = 2;
        } else {
            if (b == '\n') {
                c.lead = 2;
                return true;
            }
            c.lead = 2;
            if (!content_byte('\r')) return false;
            if (c.closed) return true;
        }
    }
    return content_byte(b);
}

void EntityGroundingTracker::compute_valid_first_bytes(bool valid_first_byte[256], bool allow_close) const noexcept {
    for (int b = 0; b < 256; ++b) {
        if (!cursor_active_) {
            valid_first_byte[b] = true;
            continue;
        }
        Cursor c = cursor_;
        valid_first_byte[b] = cursor_feed(c, static_cast<uint8_t>(b), nullptr, allow_close);
    }
}

bool EntityGroundingTracker::can_accept_piece(std::string_view piece, bool is_eog, bool allow_close) const noexcept {
    if (!cursor_active_) return true;
    if (is_eog || piece.empty()) return false;
    Cursor c = cursor_;
    for (unsigned char b : piece) {
        if (c.closed) return true;
        if (!cursor_feed(c, b, nullptr, allow_close)) return false;
    }
    return true;
}

bool EntityGroundingTracker::should_allow_close(std::string_view top_piece, bool top_is_eog) const noexcept {
    if (!cursor_active_ || cursor_.is_path) return true;
    if (top_is_eog || top_piece.empty()) return true;
    if (cursor_.fmt == Fmt::Json) {
        JsonDecState d;
        d.st = cursor_.dec.st;
        d.nhex = cursor_.dec.nhex;
        d.code = cursor_.dec.code;
        d.high = cursor_.dec.high;
        uint8_t out[4];
        int n = 0;
        for (unsigned char ch : top_piece) {
            const int r = json_dec_feed(d, ch, out, n);
            if (r == 2) return true;
            if (r == 0) break;
        }
        return false;
    }
    if (cursor_.nh > 0) return true;
    const char c0 = top_piece[0];
    if (cursor_.fmt == Fmt::Xml) {
        return c0 == '<' || c0 == '\n' || c0 == '\r' ||
               top_piece.find("</") != std::string_view::npos;
    }
    return c0 == '<' || top_piece.find("</") != std::string_view::npos;
}

void EntityGroundingTracker::drop_constraint() {
    if (!cursor_active_) return;
    cursor_active_ = false;
    if (cursor_.fmt == Fmt::Json) {
        json_in_string_ = true;
        json_string_is_key_ = false;
        json_string_is_name_ = false;
        json_dec_.st = cursor_.dec.st;
        json_dec_.nhex = cursor_.dec.nhex;
        json_dec_.code = cursor_.dec.code;
        json_dec_.high = cursor_.dec.high;
        mode_ = Mode::Json;
    } else if (cursor_.fmt == Fmt::Xml) {
        mode_ = Mode::XmlPlain;
        tail_.clear();
    } else {
        mode_ = Mode::DsmlPlain;
        tail_.clear();
    }
    sam_.reset();
    trie_.reset();
    cursor_sink_.clear();
}

bool EntityGroundingTracker::start_cursor(Fmt fmt, uint8_t role) {
    if (!opts_ || opts_->tools_root.empty()) return false;
    auto& cache = EntityGroundingCache::instance();
    Cursor c;
    c.fmt = fmt;
    c.is_path = (role == 1);
    c.lead = (fmt == Fmt::Xml) ? 0 : 2;
    std::shared_ptr<const SuffixAutomaton> sam;
    std::shared_ptr<const WorkspacePathTrie> trie;
    if (role == 1) {
        if (!captured_old_.empty() && !captured_old_overflow_) {
            trie = cache.get_path_trie_containing(opts_->tools_root, captured_old_);
        }
        if (!trie) trie = cache.get_path_trie(opts_->tools_root);
        if (!trie || trie->empty()) return false;
    } else {
        if (!current_path_.empty()) sam = cache.get_file_sam(opts_->tools_root, current_path_);
        else sam = cache.get_workspace_sam(opts_->tools_root);
        if (!sam || sam->empty()) return false;
    }
    sam_ = std::move(sam);
    trie_ = std::move(trie);
    cursor_ = c;
    cursor_active_ = true;
    cursor_role_ = role;
    cursor_sink_.clear();
    return true;
}

void EntityGroundingTracker::finish_cursor(bool valid) {
    const Fmt fmt = cursor_.fmt;
    std::string content;
    if (fmt == Fmt::Json) {
        content = cursor_sink_;
    } else {
        content = cursor_sink_.substr(0, std::min<size_t>(cursor_.close_start_idx, cursor_sink_.size()));
    }
    if (valid) {
        if (cursor_role_ == 1) {
            current_path_ = normalize_rel_path(content);
        } else if (cursor_role_ == 2) {
            if (content.size() > 8192) {
                captured_old_.clear();
                captured_old_overflow_ = true;
            } else {
                captured_old_ = content;
                captured_old_overflow_ = false;
            }
        }
    }
    cursor_active_ = false;
    sam_.reset();
    trie_.reset();
    cursor_sink_.clear();
    if (fmt == Fmt::Json) {
        json_in_string_ = false;
        mode_ = Mode::Json;
    } else if (fmt == Fmt::Xml) {
        mode_ = Mode::XmlBody;
        tail_.clear();
    } else {
        mode_ = Mode::DsmlBody;
        tail_.clear();
    }
}

void EntityGroundingTracker::enter_mode(Mode m) {
    mode_ = m;
    tail_.clear();
    key_buf_.clear();
    if (m == Mode::Json) {
        frames_.clear();
        deep_ = 0;
        json_in_string_ = false;
        json_string_is_key_ = false;
        json_string_is_name_ = false;
        json_dec_ = JsonDec{};
        json_str_buf_.clear();
    }
    if (m == Mode::ToolCallStart || m == Mode::MistralName || m == Mode::XmlFnName ||
        m == Mode::DsmlFnName) {
        tool_name_.clear();
        tool_is_edit_ = false;
        args_only_ = false;
        current_path_.clear();
        captured_old_.clear();
        captured_old_overflow_ = false;
    }
}

void EntityGroundingTracker::handle_free(uint8_t b) {
    tail_.push_back(static_cast<char>(b));
    if (tail_.size() > 192) tail_.erase(0, tail_.size() - 96);
    const std::string_view t = tail_;
    if (ends_with_sv(t, "<think>") || ends_with_sv(t, "[THINK]")) {
        in_think_ = true;
        return;
    }
    if (ends_with_sv(t, "</think>") || ends_with_sv(t, "[/THINK]")) {
        in_think_ = false;
        return;
    }
    if (in_think_) return;
    if (b == '{' && opts_ && !opts_->forced_tool_name.empty()) {
        // Root JSON of a forced tool call (arguments object, or {"name":..., "arguments":...}).
        enter_mode(Mode::Json);
        tool_name_ = opts_->forced_tool_name;
        tool_is_edit_ = is_edit_tool(tool_name_);
        args_only_ = false;
        json_byte(b);
        return;
    }
    if (ends_with_sv(t, "<tool_call>")) {
        enter_mode(Mode::ToolCallStart);
        return;
    }
    if (ends_with_sv(t, "[TOOL_CALLS]")) {
        enter_mode(Mode::MistralName);
        return;
    }
    if (ends_with_sv(t, "<function=")) {
        enter_mode(Mode::XmlFnName);
        return;
    }
    if (ends_with_sv(t, "invoke name=\"") && t.find("DSML") != std::string_view::npos) {
        enter_mode(Mode::DsmlFnName);
        return;
    }
}

void EntityGroundingTracker::json_byte(uint8_t b) {
    if (json_in_string_) {
        JsonDecState d;
        d.st = json_dec_.st;
        d.nhex = json_dec_.nhex;
        d.code = json_dec_.code;
        d.high = json_dec_.high;
        uint8_t out[4];
        int n = 0;
        const int r = json_dec_feed(d, b, out, n);
        json_dec_.st = d.st;
        json_dec_.nhex = d.nhex;
        json_dec_.code = d.code;
        json_dec_.high = d.high;
        if (r == 0) {
            enter_mode(Mode::Free);
            return;
        }
        if (r == 2) {
            json_in_string_ = false;
            if (json_string_is_key_) {
                if (!frames_.empty()) {
                    uint8_t role = role_for_key(json_str_buf_);
                    if (json_str_buf_ == "name" && frames_.size() == 1 && !args_only_) role = 3;
                    frames_.back().role = role;
                }
                json_string_is_key_ = false;
            } else if (json_string_is_name_) {
                tool_name_ = json_str_buf_;
                tool_is_edit_ = is_edit_tool(tool_name_);
                json_string_is_name_ = false;
            }
            return;
        }
        if ((json_string_is_key_ || json_string_is_name_) && json_str_buf_.size() < 128) {
            for (int i = 0; i < n; ++i) json_str_buf_.push_back(static_cast<char>(out[i]));
        }
        return;
    }
    switch (b) {
        case ' ':
        case '\t':
        case '\r':
        case '\n':
            return;
        case '{':
        case '[':
            if (frames_.size() < 32) {
                JsonFrame f;
                f.is_object = (b == '{');
                f.expect_key = f.is_object;
                frames_.push_back(f);
            } else {
                ++deep_;
            }
            return;
        case '}':
        case ']':
            if (deep_ > 0) {
                --deep_;
                return;
            }
            if (!frames_.empty()) frames_.pop_back();
            if (frames_.empty()) enter_mode(Mode::Free);
            return;
        case ':':
            if (!frames_.empty() && frames_.back().is_object) frames_.back().expect_key = false;
            return;
        case ',':
            if (!frames_.empty() && frames_.back().is_object) {
                frames_.back().expect_key = true;
                frames_.back().role = 0;
            }
            return;
        case '"': {
            json_dec_ = JsonDec{};
            json_str_buf_.clear();
            if (!frames_.empty() && frames_.back().is_object && frames_.back().expect_key) {
                json_string_is_key_ = true;
                json_in_string_ = true;
                return;
            }
            uint8_t role = (!frames_.empty() && frames_.back().is_object) ? frames_.back().role : 0;
            if (role == 3) {
                json_string_is_name_ = true;
                json_in_string_ = true;
                return;
            }
            if (tool_is_edit_ && (role == 1 || role == 2) && start_cursor(Fmt::Json, role)) {
                return; // cursor now owns the string body
            }
            json_in_string_ = true;
            return;
        }
        default:
            return;
    }
}

void EntityGroundingTracker::process_byte(uint8_t b) {
    if (cursor_active_) {
        const bool ok = cursor_feed(cursor_, b, &cursor_sink_);
        if (cursor_.closed) {
            finish_cursor(ok);
            return;
        }
        if (!ok) drop_constraint();
        return;
    }

    auto tail_push = [&](uint8_t c) {
        tail_.push_back(static_cast<char>(c));
        if (tail_.size() > 192) tail_.erase(0, tail_.size() - 96);
    };

    switch (mode_) {
        case Mode::Free:
            handle_free(b);
            return;
        case Mode::ToolCallStart:
            if (b == ' ' || b == '\t' || b == '\r' || b == '\n') return;
            if (b == '{') {
                enter_mode(Mode::Json);
                args_only_ = false;
                json_byte(b);
            } else {
                mode_ = Mode::Free;
                tail_.clear();
                handle_free(b);
            }
            return;
        case Mode::Json:
            json_byte(b);
            return;
        case Mode::MistralName:
            tool_name_.push_back(static_cast<char>(b));
            if (ends_with_sv(tool_name_, "[ARGS]")) {
                tool_name_.resize(tool_name_.size() - 6);
                while (!tool_name_.empty() && std::isspace(static_cast<unsigned char>(tool_name_.back()))) {
                    tool_name_.pop_back();
                }
                const std::string name = tool_name_;
                const std::string saved_path = current_path_;
                enter_mode(Mode::Json);
                tool_name_ = name;
                tool_is_edit_ = is_edit_tool(name);
                args_only_ = true;
                current_path_ = saved_path;
            } else if (tool_name_.size() > 128) {
                enter_mode(Mode::Free);
            }
            return;
        case Mode::XmlFnName:
            if (b == '>') {
                const std::string name = tool_name_;
                mode_ = Mode::XmlBody;
                tail_.clear();
                tool_name_ = name;
                tool_is_edit_ = is_edit_tool(name);
            } else {
                tool_name_.push_back(static_cast<char>(b));
                if (tool_name_.size() > 128) enter_mode(Mode::Free);
            }
            return;
        case Mode::XmlBody:
            tail_push(b);
            if (ends_with_sv(tail_, "<parameter=")) {
                mode_ = Mode::XmlKey;
                key_buf_.clear();
                tail_.clear();
            } else if (ends_with_sv(tail_, "</function>")) {
                enter_mode(Mode::Free);
            }
            return;
        case Mode::XmlKey:
            if (b == '>') {
                std::string key = key_buf_;
                if (key.size() >= 2 && (key.front() == '"' || key.front() == '\'') && key.back() == key.front()) {
                    key = key.substr(1, key.size() - 2);
                }
                const uint8_t role = role_for_key(key);
                tail_.clear();
                if (tool_is_edit_ && (role == 1 || role == 2) && start_cursor(Fmt::Xml, role)) {
                    return;
                }
                mode_ = Mode::XmlPlain;
            } else {
                key_buf_.push_back(static_cast<char>(b));
                if (key_buf_.size() > 128) enter_mode(Mode::Free);
            }
            return;
        case Mode::XmlPlain:
            tail_push(b);
            if (ends_with_sv(tail_, "</parameter>")) {
                mode_ = Mode::XmlBody;
                tail_.clear();
            }
            return;
        case Mode::DsmlFnName:
            if (b == '"') {
                const std::string name = tool_name_;
                mode_ = Mode::DsmlBody;
                tail_.clear();
                tool_name_ = name;
                tool_is_edit_ = is_edit_tool(name);
            } else {
                tool_name_.push_back(static_cast<char>(b));
                if (tool_name_.size() > 128) enter_mode(Mode::Free);
            }
            return;
        case Mode::DsmlBody:
            tail_push(b);
            if (ends_with_sv(tail_, "parameter name=\"") && tail_.find("DSML") != std::string::npos) {
                mode_ = Mode::DsmlKey;
                key_buf_.clear();
                tail_.clear();
            } else if ((ends_with_sv(tail_, "｜DSML｜ invoke>") || ends_with_sv(tail_, "｜DSML｜invoke>")) &&
                       tail_.find("</") != std::string::npos) {
                enter_mode(Mode::Free);
            }
            return;
        case Mode::DsmlKey:
            if (b == '"') {
                mode_ = Mode::DsmlAttrs;
                tail_.clear();
            } else {
                key_buf_.push_back(static_cast<char>(b));
                if (key_buf_.size() > 128) enter_mode(Mode::Free);
            }
            return;
        case Mode::DsmlAttrs:
            if (b == '>') {
                const bool is_string = (tail_.find("true") != std::string::npos);
                const uint8_t role = role_for_key(key_buf_);
                tail_.clear();
                if (is_string && tool_is_edit_ && (role == 1 || role == 2) && start_cursor(Fmt::Dsml, role)) {
                    return;
                }
                mode_ = Mode::DsmlPlain;
            } else {
                tail_.push_back(static_cast<char>(b));
                if (tail_.size() > 64) enter_mode(Mode::Free);
            }
            return;
        case Mode::DsmlPlain:
            tail_push(b);
            if (ends_with_sv(tail_, "</｜DSML｜ parameter>") || ends_with_sv(tail_, "</｜DSML｜parameter>")) {
                mode_ = Mode::DsmlBody;
                tail_.clear();
            }
            return;
    }
}

void EntityGroundingTracker::accept_piece(std::string_view piece) {
    if (!opts_) return;
    for (unsigned char b : piece) process_byte(b);
}

} // namespace phollama
