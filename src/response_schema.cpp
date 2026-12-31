#include "response_schema.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen35b {
namespace json = boost::json;
namespace {
using namespace boost::json;
void require(bool valid) {
    if (!valid) throw std::invalid_argument("invalid or unsupported JSON schema");
}

bool type_matches(const value & type, const value & data) {
    if (type == "string") return data.is_string();
    if (type == "object") return data.is_object();
    if (type == "array") return data.is_array();
    if (type == "null") return data.is_null();
    if (type == "boolean") return data.is_bool();
    if (type == "number") return data.is_number();
    if (type == "integer") return data.is_number() &&
        (!data.is_double() || std::trunc(data.as_double()) == data.as_double());
    throw std::invalid_argument("invalid JSON schema type");
}

const value & resolve(const object & root, const value & ref) {
    require(ref.is_string() && root.contains("$defs") && root.at("$defs").is_object());
    std::string_view path = ref.as_string();
    require(path.starts_with("#/$defs/"));
    auto child = root.at("$defs").as_object().if_contains(path.substr(8));
    require(child && child->is_object());
    return *child;
}

void validate(const object & root, const value & v) {
    require(v.is_object());
    for (auto & field : v.as_object()) {
        auto k = field.key();
        auto & x = field.value();
        if (k == "type") {
            if (x.is_array()) {
                require(!x.as_array().empty());
                for (auto & type : x.as_array()) type_matches(type,nullptr);
            } else type_matches(x,nullptr);
        } else if (k == "$ref") {
            resolve(root,x);
        } else if (k == "properties" || k == "$defs") {
            require(x.is_object());
            for (auto & property : x.as_object()) validate(root,property.value());
        } else if (k == "required") {
            require(x.is_array());
            for (auto & name : x.as_array()) require(name.is_string());
        } else if (k == "items") validate(root,x);
        else if (k == "anyOf" || k == "enum") {
            require(x.is_array() && !x.as_array().empty());
            if (k == "anyOf") for (auto & alt : x.as_array()) validate(root,alt);
        } else if (k == "additionalProperties") require(x.is_bool());
        else if (k == "minimum" || k == "maximum") require(x.is_number());
        else if (k == "minItems" || k == "maxItems") require(x.is_int64() && x.as_int64() >= 0);
        else if (k != "title" && k != "description" && k != "default" && k != "const")
            throw std::invalid_argument("unsupported schema keyword: " + std::string(k));
    }
}
}

void check_schema(const json::object & schema) {
    require(schema.contains("type") && schema.at("type") == "object");
    validate(schema,schema);
}

namespace {
bool matches(const json::object & root, const json::object & schema, const json::value & data,
             unsigned depth, unsigned & budget) {
    if (depth > 128 || !budget) return false;
    --budget;
    auto child_matches = [&](const json::value & child, const json::value & item) {
        return matches(root,child.as_object(),item,depth+1,budget);
    };
    if (auto ref = schema.if_contains("$ref"); ref && !child_matches(resolve(root,*ref),data)) return false;
    if (auto type = schema.if_contains("type")) {
        if (type->is_array()) {
            if (!std::ranges::any_of(type->as_array(), [&](auto & t){ return type_matches(t,data); })) return false;
        } else if (!type_matches(*type,data)) return false;
    }
    if (auto v = schema.if_contains("const"); v && *v != data) return false;
    if (auto e = schema.if_contains("enum"); e && std::ranges::find(e->as_array(),data) == e->as_array().end()) return false;
    if (auto a = schema.if_contains("anyOf"); a && !std::ranges::any_of(a->as_array(),
        [&](auto & alt){ return child_matches(alt,data); })) return false;
    if (data.is_object()) {
        auto & o = data.as_object();
        if (auto keys = schema.if_contains("required"))
            for (auto & key : keys->as_array()) if (!o.contains(key.as_string())) return false;
        auto props = schema.if_contains("properties");
        for (auto & entry : o) {
            auto child = props ? props->as_object().if_contains(entry.key()) : nullptr;
            if (child) {
                if (!child_matches(*child,entry.value())) return false;
            } else if (schema.contains("additionalProperties") && schema.at("additionalProperties") == false) return false;
        }
    } else if (data.is_array()) {
        auto & items = data.as_array();
        if (auto lo = schema.if_contains("minItems"); lo && items.size() < lo->to_number<std::size_t>()) return false;
        if (auto hi = schema.if_contains("maxItems"); hi && items.size() > hi->to_number<std::size_t>()) return false;
        if (auto child = schema.if_contains("items"))
            for (auto & item : items) if (!child_matches(*child,item)) return false;
    } else if (data.is_number()) {
        if (auto lo = schema.if_contains("minimum"); lo && data.to_number<double>() < lo->to_number<double>()) return false;
        if (auto hi = schema.if_contains("maximum"); hi && data.to_number<double>() > hi->to_number<double>()) return false;
    }
    return true;
}
}

bool matches_schema(const json::object & schema, const json::value & data) {
    unsigned budget = 100000;
    return matches(schema,schema,data,0,budget);
}
}
