#pragma once

#include <boost/json.hpp>
#include <algorithm>
#include <string>
#include <vector>

namespace qwen35b {

// Only for Chat Completions requests that omit both token limit fields.
inline std::size_t default_chat_limit(bool thinking, std::size_t remaining) {
    return thinking ? remaining : std::min<std::size_t>(2048, remaining);
}

struct ChatTools {
    boost::json::array definitions;
    bool required = false;
    bool parallel = true;
    std::string selected;

    void configure(const boost::json::object & input);
    std::string instructions() const;
    boost::json::object parse_call(std::string_view body, const std::string & id) const;
};

// Order consecutive tool results by the preceding assistant's call IDs.
// Views borrow the original request, including any large image or tool payloads.
std::vector<const boost::json::value *> ordered_messages(const boost::json::array & messages);
std::string call_body(const boost::json::value & call);

}
