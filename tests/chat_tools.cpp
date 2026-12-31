#include "../src/chat_tools.hpp"
#include "../src/request_log.hpp"
#include <boost/json/src.hpp>
#include <iostream>
#include <stdexcept>

namespace json = boost::json;

int main() try {
    if (qwen35b::default_chat_limit(true, 131072 - 106864) != 24208 ||
        qwen35b::default_chat_limit(true, 131072 - 111029) != 20043 ||
        qwen35b::default_chat_limit(false, 24208) != 2048 ||
        qwen35b::default_chat_limit(true, 1) != 1 || qwen35b::default_chat_limit(false, 1) != 1)
        throw std::runtime_error("incorrect default chat limit");
    {
        qwen35b::RequestLog log;
        qwen35b::RequestLog retry;
        retry.effort = "off";
        retry.consider(0, 9, "reasoning", "xhigh", "effort");
        if (!retry.start("req-3", 1, 106898, 0, false, "").contains("next reasoning (xhigh -> off)"))
            throw std::runtime_error("effort transition missing");
        log.limit = log.reasoning_tokens = 2048;
        log.default_limit = true;
        log.consider(0, 68149, "message_4");
        log.consider(2, 3, "reasoning");
        auto start = log.start("req-10", 1, 68189, 0, false, "");
        auto finish = log.finish("req-9", 0, "length", true, 2048, 0, 92.13, 92.39, 127.81);
        if (!start.contains("slot 0 matched 68149") || !start.contains("next message_4") ||
                !finish.contains("limit reached during reasoning") || !finish.contains("2048/2048 (default limit)") ||
                !log.start("req-11", 0, 68396, 67584, false, "").contains("replay 565") ||
                !log.start("req-12", 0, 68149, 68149, true, "").contains("live 68149/68149  prefill 0"))
            throw std::runtime_error("cache or completion diagnostics lost request context");
    }
    qwen35b::ChatTools tools;
    tools.configure(json::parse(R"({
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{
            "type":"object","properties":{"zip":{"type":"string"},"days":{"type":"integer"},
            "flags":{"type":"array"},"options":{"type":"object"},"local":{"type":"boolean"}},
            "required":["zip","days"],"additionalProperties":false}}}],
        "tool_choice":"required"
    })").as_object());
    const json::value call = tools.parse_call(R"(<function=lookup>
<parameter=zip>
00123
</parameter>
<parameter=days>
3
</parameter>
<parameter=flags>
["today",2]
</parameter>
<parameter=options>
{"count":3}
</parameter>
<parameter=local>
true
</parameter>
</function>)", "call_a");
    const auto & args = call.as_object().at("function").as_object().at("arguments");
    if (json::parse(args.as_string()) != json::parse(
            R"({"zip":"00123","days":3,"flags":["today",2],"options":{"count":3},"local":true})"))
        throw std::runtime_error("tool argument types changed");
    if (tools.parse_call(qwen35b::call_body(call), "call_a") != call)
        throw std::runtime_error("tool call round trip failed");

    for (auto body : {"<function=other></function>", "<function=lookup></function>",
                      "<function=lookup><parameter=zip>foo</parameter><parameter=days>1.2</parameter></function>",
                      "<function=lookup><parameter=zip>foo</parameter><parameter=days>2</parameter>"}) {
        try {
            tools.parse_call(body, "bad");
            throw std::runtime_error("invalid tool call accepted");
        } catch (const std::invalid_argument &) {}
    }
    const auto history = json::parse(R"([
        {"role":"assistant","tool_calls":[{"id":"a"},{"id":"b"}]},
        {"role":"tool","tool_call_id":"b","content":"second"},
        {"role":"tool","tool_call_id":"a","content":"first"}
    ])");
    const auto ordered = qwen35b::ordered_messages(history.as_array());
    if (ordered.at(0) != &history.as_array().at(0) || ordered.at(1) != &history.as_array().at(2) ||
        ordered.at(2) != &history.as_array().at(1))
        throw std::runtime_error("parallel results out of order");
} catch (const std::exception & failure) {
    std::cerr << failure.what() << '\n';
    return 1;
}
