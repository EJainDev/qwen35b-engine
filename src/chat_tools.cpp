#include "chat_tools.hpp"
#include "response_schema.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>

namespace qwen35b {
namespace json = boost::json;
namespace {

void require(bool condition, const char * message) {
    if (!condition) throw std::invalid_argument(message);
}

const json::value & field(const json::object & object, const char * key) {
    const auto * value = object.if_contains(key);
    require(value != nullptr, "missing tool field");
    return *value;
}

std::string str(const json::value & value) {
    require(value.is_string(), "expected a tool string");
    return std::string(value.as_string());
}

const json::object & function(const json::value & value) {
    require(value.is_object(), "expected function tool");
    const auto & item = value.as_object();
    require(field(item, "type") == "function" && field(item, "function").is_object(), "expected function tool");
    const auto & fn = item.at("function").as_object();
    const auto name = str(field(fn, "name"));
    require(!name.empty() && name.size() <= 64 &&
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == name.npos,
            "invalid function name");
    return fn;
}

std::string_view trim(std::string_view value) {
    const auto start = value.find_first_not_of(" \r\n\t");
    return start == value.npos ? std::string_view{} : value.substr(start, value.find_last_not_of(" \r\n\t")-start+1);
}

std::string_view take(std::string_view & data, std::string_view end) {
    const auto pos = data.find(end);
    require(pos != data.npos, "incomplete tool markup");
    const auto part = data.substr(0, pos);
    data.remove_prefix(pos + end.size());
    return part;
}

json::value argument(const json::object & params, const std::string & key, std::string_view raw) {
    const auto * properties = params.if_contains("properties");
    const auto * spec = properties && properties->is_object() ? properties->as_object().if_contains(key) : nullptr;
    const auto * type = spec && spec->is_object() ? spec->as_object().if_contains("type") : nullptr;
    if (!spec && params.contains("additionalProperties") && params.at("additionalProperties") == false)
        throw std::invalid_argument("unexpected tool parameter");
    if (raw.starts_with('\n')) raw.remove_prefix(1);
    if (raw.ends_with('\n')) raw.remove_suffix(1);
    if (type && *type == "string") return json::value(raw);
    boost::system::error_code ec;
    auto value = json::parse(raw, ec);
    if (!type || !type->is_string()) return ec ? json::value(raw) : value;
    require(!ec && ((*type == "integer" && (value.is_int64() || value.is_uint64())) ||
                    (*type == "number" && value.is_number()) || (*type == "boolean" && value.is_bool()) ||
                    (*type == "object" && value.is_object()) || (*type == "array" && value.is_array()) ||
                    (*type == "null" && value.is_null())), "incorrect tool parameter type");
    return value;
}

}

void ChatTools::configure(const json::object & input) {
    std::set<std::string> names;
    if (const auto * tools = input.if_contains("tools")) {
        require(tools->is_array() && tools->as_array().size() <= 128, "expected up to 128 tools");
        for (const auto & tool : tools->as_array()) {
            const auto & fn = function(tool);
            require(names.insert(str(fn.at("name"))).second, "duplicate function name");
            if (const auto * strict = fn.if_contains("strict")) {
                require(strict->is_null() || strict->is_bool(), "invalid strict flag");
                if (*strict == true) {
                    require(field(fn,"parameters").is_object(), "strict tools require parameters");
                    check_schema(fn.at("parameters").as_object());
                }
            }
            if (const auto * params = fn.if_contains("parameters")) {
                require(params->is_object(), "expected function parameters schema");
                const auto & schema = params->as_object();
                require(!schema.contains("type") || schema.at("type") == "object", "parameters must describe an object");
                if (const auto * props = schema.if_contains("properties"))
                    require(props->is_object(), "invalid function properties");
                if (const auto * keys = schema.if_contains("required"))
                    require(keys->is_array() && std::ranges::all_of(keys->as_array(), [](const auto & k) {
                        return k.is_string();
                    }), "invalid required parameters");
            }
            definitions.push_back(tool);
        }
    }
    if (const auto * option = input.if_contains("parallel_tool_calls")) {
        require(option->is_bool(), "parallel_tool_calls must be a boolean");
        parallel = option->as_bool();
    }
    if (const auto * choice = input.if_contains("tool_choice")) {
        if (*choice == "none") definitions.clear();
        else if (*choice == "required") required = true;
        else if (*choice != "auto") {
            selected = str(function(*choice).at("name"));
            require(names.contains(selected), "unknown tool_choice function");
            required = true;
        }
    }
    require(!required || !definitions.empty(), "tool_choice requires tools");
}

std::string ChatTools::instructions() const {
    if (definitions.empty()) return {};
    std::string text = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto & tool : definitions) {
        if (selected.empty() || str(function(tool).at("name")) == selected)
            text += json::serialize(tool) + "\n";
    }
    text += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
    return text;
}

json::object ChatTools::parse_call(std::string_view body, const std::string & id) const {
    body = trim(body);
    require(body.starts_with("<function="), "invalid function markup");
    body.remove_prefix(10);
    const std::string name(take(body, ">"));
    const auto it = std::ranges::find_if(definitions, [&](const auto & tool) { return str(function(tool).at("name")) == name; });
    require(it != definitions.end() && (selected.empty() || selected == name), "unexpected function");
    const auto * schema = function(*it).if_contains("parameters");
    const json::object empty;
    const auto & params = schema ? schema->as_object() : empty;
    json::object args;
    body = trim(body);
    while (body.starts_with("<parameter=")) {
        body.remove_prefix(11);
        const std::string key(take(body, ">"));
        require(!key.empty() && !args.contains(key), "invalid tool argument");
        args[key] = argument(params, key, take(body, "</parameter>"));
        body = trim(body);
    }
    require(body == "</function>", "invalid function closing tag");
    if (const auto * keys = params.if_contains("required"))
        for (const auto & key : keys->as_array()) require(args.contains(str(key)), "missing tool argument");
    if (function(*it).contains("strict") && function(*it).at("strict") == true)
        require(matches_schema(params,args), "tool arguments failed schema validation");
    return {{"id", id}, {"type", "function"},
            {"function", json::object{{"name", name}, {"arguments", json::serialize(args)}}}};
}

std::string call_body(const json::value & call) {
    const auto & fn = function(call);
    const auto & supplied = field(fn, "arguments");
    boost::system::error_code ec;
    const auto args = supplied.is_string() ? json::parse(supplied.as_string(), ec) : supplied;
    require(!ec && args.is_object(), "tool arguments must encode a JSON object");
    std::string body = "\n<function=" + str(fn.at("name")) + ">\n";
    for (const auto & item : args.as_object()) {
        require(item.key().find_first_of("<>\r\n") == std::string_view::npos, "invalid parameter name");
        body += "<parameter=" + std::string(item.key()) + ">\n";
        body += item.value().is_string() ? str(item.value()) : json::serialize(item.value());
        body += "\n</parameter>\n";
    }
    return body + "</function>\n";
}

std::vector<const json::value *> ordered_messages(const json::array & messages) {
    std::vector<const json::value *> output;
    output.reserve(messages.size());
    for (std::size_t i = 0; i < messages.size();) {
        const auto & entry = messages[i++];
        require(entry.is_object(), "expected a chat message");
        const auto & message = entry.as_object();
        const auto & role = field(message, "role");
        require(role != "tool", "unmatched tool result");
        output.push_back(&entry);
        const auto * calls = message.if_contains("tool_calls");
        if (!calls || calls->is_null()) continue;
        require(role == "assistant" && calls->is_array(), "expected assistant tool_calls");
        std::map<std::string, std::size_t> order;
        auto & list = calls->as_array();
        require(list.size() <= messages.size()-i, "missing tool results");
        for (const auto & call : list) {
            require(call.is_object(), "expected a tool call");
            const auto id = str(field(call.as_object(), "id"));
            require(!id.empty() && order.emplace(id, output.size()).second, "invalid tool call ID");
            output.emplace_back(nullptr);
        }
        while (!order.empty()) {
            const auto & result = messages[i++];
            require(result.is_object() && field(result.as_object(), "role") == "tool", "expected a tool result");
            const auto found = order.find(str(field(result.as_object(), "tool_call_id")));
            require(found != order.end(), "unknown tool_call_id");
            output[found->second] = &result;
            order.erase(found);
        }
    }
    return output;
}

}
