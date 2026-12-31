#pragma once
#include <boost/json.hpp>
#include <atomic>
#include <functional>
#include <memory>
#include <stdexcept>
#include <span>

namespace qwen35b {
struct EventLog;
struct ResponseStorageBusy : std::runtime_error {
    ResponseStorageBusy() : std::runtime_error("response storage busy") {}
};
struct MissingResponse : std::invalid_argument {
    using invalid_argument::invalid_argument;
};

struct Responses {
    using Object = boost::json::object;
    using Array = boost::json::array;
    using Event = std::function<void(const Object &)>;
    Object body;
    Event emit;
    std::function<void(std::string_view,std::string_view)> wire;
    using Replay = std::function<bool(std::string_view,std::string_view)>;
    std::shared_ptr<std::atomic_bool> cancelled = std::make_shared<std::atomic_bool>();
    bool store = true, background = false, started = false, automatic = false;
    int top_logprobs = -1;
    Array pending_probs;
    std::size_t reasoning_tokens = 0;

    Object prepare(const Object & request, const char * model, std::int64_t created, bool count,
                   bool compact_endpoint = false);
    static Object resource(std::string_view method, std::string_view target);
    static void replay(std::string_view target, const Replay & write);
    void begin();
    bool finish_cancelled();
    void piece(bool reasoning, std::string_view text);
    void call(const Object & call);
    void finish(bool incomplete, std::size_t input, std::size_t cached, std::size_t written, std::size_t generated);
    void fail(const char * message);
    bool truncate(Array & messages, std::span<const std::size_t> offsets, std::size_t excess);

private:
    Array history;
    std::shared_ptr<const std::string> saved_history;
    std::size_t sequence = 0, prefix = 0;
    bool active = false, summary = false, structured = false;
    bool encrypted = false;
    bool compacting = false, compact_endpoint = false;
    bool obfuscate = true;
    std::shared_ptr<EventLog> events;
    std::string buffered, reasoning_text;
    void event(const char * name, Object fields);
    void close(bool incomplete = false);
    void save();
    void text_delta(bool thought, std::string_view text);
};
}
