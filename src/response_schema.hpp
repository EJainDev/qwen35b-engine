#pragma once
#include <boost/json.hpp>

namespace qwen35b {
void check_schema(const boost::json::object & schema);
bool matches_schema(const boost::json::object & schema, const boost::json::value & value);
}
