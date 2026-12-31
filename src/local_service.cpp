#include "host_budget.hpp"
#include "local_service.hpp"
#include "request_log.hpp"
#include "decode_profile.hpp"
#include <unistd.h>
#include <poll.h>
#include "chat_tools.hpp"
#include "responses.hpp"
#include "image_projector.hpp"
#include "prompt_encoding.hpp"
#include "prompt_tokens.hpp"
#include "prompt_checkpoints.hpp"
#include "rtx_arena.hpp"

#include "qwen35b/byte_pair_text.hpp"

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/json/src.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <mutex>
#include <semaphore>
#include <numeric>
#include <syncstream>
#include <boost/asio/thread_pool.hpp>
#include <cstdio>
#include <boost/asio/post.hpp>
#include <unicode/unistr.h>
#include <unicode/utf8.h>
#include <boost/beast/core/tcp_stream.hpp>
#include <iostream>
#include <stdexcept>

namespace qwen35b {
namespace {

namespace net = boost::asio;
namespace http = boost::beast::http;
namespace json = boost::json;
using net::ip::tcp;
using Request = http::request<http::string_body>;
using Response = http::response<http::string_body>;

bool terminal_log() {
    static const bool enabled = [] {
        if (const char * format = std::getenv("QWEN35B_LOG_FORMAT")) {
            if (std::string_view(format) == "text") return true;
            if (std::string_view(format) == "json") return false;
        }
        return ::isatty(STDERR_FILENO) != 0;
    }();
    return enabled;
}

std::string_view string(const json::value & value) {
    if (!value.is_string()) {
        throw std::invalid_argument("expected a JSON string");
    }
    return {value.as_string().data(), value.as_string().size()};
}

std::int64_t integer(const json::object & object, const char * key, std::int64_t fallback) {
    if (const auto * value = object.if_contains(key)) {
        if (!value->is_int64()) {
            throw std::invalid_argument(std::string(key) + " must be an integer");
        }
        return value->as_int64();
    }
    return fallback;
}

float number(const json::object & object, const char * key, float fallback) {
    if (const auto * value = object.if_contains(key)) {
        if (!value->is_number()) {
            throw std::invalid_argument(std::string(key) + " must be a number");
        }
        return value->to_number<float>();
    }
    return fallback;
}

struct ChatPrompt {
    PromptTokens tokens;
    PromptEncodingCache * cache;
    std::size_t reused_ids = 0;
    bool thinking = true;
    std::string effort;
    std::size_t boundary = 0;
    std::size_t effort_end = 0, tools_end = 0;
    std::size_t conversation_boundary = 0, tool_boundary = 0;
    std::vector<std::size_t> offsets;

    ChatPrompt(bool count, PromptEncodingCache * cache) : tokens(count), cache(cache) {}

    // Describe the next input token after the longest match without logging
    // message contents, tool names, cache keys or token IDs.
    std::string region(std::size_t pos) const {
        if (pos >= tokens.size()) return "complete";
        if (offsets.empty()) return "text";
        if (pos < effort_end) return "reasoning";
        if (pos < tools_end) return "tools";
        if (pos < offsets.front()) return "tool_policy";
        if (pos >= boundary) return "assistant_suffix";
        return "message_" + std::to_string(std::upper_bound(offsets.begin(), offsets.end(), pos) - offsets.begin() - 1);
    }

    void token(std::uint32_t id) { tokens.token(id); }
    void append(const BytePairText & text, std::string_view value) {
        if (!cache) return tokens.append(text.encode(value));
        cache->encode(text, value, [&](const auto & ids, bool hit) {
            tokens.append(ids);
            if (hit) reused_ids += ids.size();
        });
    }
    void image(const BytePairText & text, std::string_view url) {
        token(text.special("<|vision_start|>"));
        tokens.image(text.special("<|image_pad|>"), read_image(url));
        token(text.special("<|vision_end|>"));
    }
};

void chat_prompt(ChatPrompt & result, const BytePairText & text, const json::object & input, const ChatTools & tools) {
    const auto * messages = input.if_contains("messages");
    if (!messages || !messages->is_array() || messages->as_array().empty()) {
        throw std::invalid_argument("messages must be a nonempty array");
    }
    const auto start = text.special("<|im_start|>");
    const auto end = text.special("<|im_end|>");
    std::string_view effort = "high";
    if (const auto * requested = input.if_contains("reasoning_effort")) {
        effort = string(*requested);
        if (effort == "none") effort = "off";
    }
    if (const auto * thinking = input.if_contains("enable_thinking")) {
        if (!thinking->is_bool()) {
            throw std::invalid_argument("enable_thinking must be a boolean");
        }
        if (!thinking->as_bool() && !input.if_contains("reasoning_effort")) {
            effort = "off";
        }
        if (thinking->as_bool() == (effort == "off")) {
            throw std::invalid_argument("enable_thinking and reasoning_effort conflict");
        }
    }
    if (effort != "high" && effort != "xhigh" && effort != "low" && effort != "off") {
        throw std::invalid_argument("invalid reasoning_effort");
    }
    result.thinking = effort != "off";
    result.effort = effort;
    result.token(start);
    result.append(text, "system\nReasoning effort is set to " + std::string(effort) + ".");
    result.effort_end = result.tokens.size();
    if (!tools.definitions.empty()) {
        result.append(text, tools.instructions());
        result.token(text.special("<tool_call>"));
        result.append(text, "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}"
                "\n</parameter>\n</function>\n");
        result.token(text.special("</tool_call>"));
        result.tools_end = result.tokens.size();
        if (!tools.parallel) result.append(text, "\nCall at most one function.");
        else result.append(text, "\nFor independent requests, emit all calls in the same assistant turn. "
                "Repeat the entire tool_call block for each call, including repeated uses of the same function.");
        if (tools.required) result.append(text, "\nYou must call " +
                (tools.selected.empty() ? std::string("one or more provided functions") : tools.selected) + " in this response.");
    }
    result.token(end);
    for (const auto * entry : ordered_messages(messages->as_array())) {
        result.offsets.push_back(result.tokens.size());
        const auto & message = entry->as_object();
        const auto * role_value = message.if_contains("role");
        const auto * calls = message.if_contains("tool_calls");
        const bool calling = calls && calls->is_array() && !calls->as_array().empty();
        const json::value empty("");
        const auto * content = message.if_contains("content");
        if (calling && (!content || content->is_null())) content = &empty;
        if (!role_value || !content || (!content->is_string() && !content->is_array())) {
            throw std::invalid_argument("each chat message requires a role and content");
        }
        auto role = string(*role_value);
        if (role == "user") {
            result.conversation_boundary = result.tokens.size();
            result.tool_boundary = 0;
        }
        if (calling) result.tool_boundary = 0;
        if (role == "tool" && !result.tool_boundary) result.tool_boundary = result.tokens.size();
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("unsupported chat role");
        }
        result.append(text, "\n");
        result.token(start);
        std::string pending = std::string(role) + "\n";
        if (calling || (role == "assistant" && message.contains("reasoning_content"))) {
            result.append(text, pending);
            pending.clear();
            result.token(text.special("<think>"));
            if (const auto * thought = message.if_contains("reasoning_content"); thought && !thought->is_null())
                result.append(text, string(*thought));
            result.token(text.special("</think>"));
        }
        if (content->is_string()) {
            pending += string(*content);
        } else {
            for (const auto & value : content->as_array()) {
                if (!value.is_object()) {
                    throw std::invalid_argument("each content part must be an object");
                }
                const auto & part = value.as_object();
                const auto * type = part.if_contains("type");
                if (type && string(*type) == "text" && part.if_contains("text")) {
                    pending += string(part.at("text"));
                } else if (type && string(*type) == "image_url" && (role == "user" || role == "tool") && part.if_contains("image_url") &&
                        part.at("image_url").is_object() && part.at("image_url").as_object().if_contains("url")) {
                    result.append(text, pending);
                    pending.clear();
                    result.image(text, string(part.at("image_url").as_object().at("url")));
                } else {
                    throw std::invalid_argument("unsupported chat content part");
                }
            }
        }
        if (role == "tool") pending += "\n";
        result.append(text, pending);
        if (calling) {
            for (const auto & call : calls->as_array()) {
                result.token(text.special("<tool_call>"));
                result.append(text, call_body(call));
                result.token(text.special("</tool_call>"));
            }
        }
        result.token(end);
    }
    result.boundary = result.tokens.size();
    result.append(text, "\n");
    result.token(start);
    result.append(text, "assistant\n");
    result.token(text.special("<think>"));
    if (!result.thinking) {
        result.token(text.special("</think>"));
    }
}

constexpr char model_id[] = "Qwen4-35B-A3B";
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point from, Clock::time_point to = Clock::now()) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

bool flag(const json::object & input, const char * key, bool fallback = false) {
    const auto * value = input.if_contains(key);
    if (!value || value->is_null()) return fallback;
    if (!value->is_bool()) throw std::invalid_argument(std::string(key) + " must be a boolean");
    return value->as_bool();
}

std::vector<std::string> stop_strings(const json::object & input) {
    std::vector<std::string> stops;
    const auto * value = input.if_contains("stop");
    if (!value || value->is_null()) return stops;
    if (value->is_array()) {
        if (value->as_array().empty() || value->as_array().size() > 4)
            throw std::invalid_argument("provide one to four stop sequences");
        for (const auto & item : value->as_array())
            stops.emplace_back(string(item));
    } else
        stops.emplace_back(string(*value));
    for (const auto & stop : stops)
        if (stop.empty() || stop.size() > 1024) throw std::invalid_argument("invalid stop sequence length");
    return stops;
}

std::int64_t timestamp() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

struct Agents {
    unsigned count = TextInference::max_agents;
    std::atomic_uint in_flight{0};
    PromptEncodingCache encodings{PromptCheckpoints::tokenizer_budget()};
    std::array<std::mutex, TextInference::max_agents> slots;
    // Access each key only while holding that slot's lease.
    std::array<std::string, TextInference::max_agents> keys;
    std::mutex vision;
    // Leave two of the four auxiliary workers available even with every slot busy.
    std::counting_semaphore<2> readers{2};

    Agents() {
        if (const char * value = std::getenv("QWEN35B_AGENTS")) {
            if (!*value || value[1] || *value < '1' || *value >= '1' + TextInference::max_agents)
                throw std::invalid_argument("QWEN35B_AGENTS must be 1 through 4");
            count = *value - '0';
        }
    }
};

struct Exchange {
    bool assigned = false;
    net::io_context & io;
    boost::beast::tcp_stream socket;
    const BytePairText & text;
    const std::string id;
    const std::int64_t created = timestamp();
    const Clock::time_point accepted, started = Clock::now();
    Clock::time_point received;
    double dispatch_ms = 0, vision_wait_ms = 0, projection_ms = 0;
    std::size_t reused_ids = 0;
    Clock::time_point last_write = started, next_probe{};
    CompletionTiming timing;
    RequestProfile phases;
    DecodeProfile decode;
    std::size_t message_count = 0, tool_count = 0;
    json::array cache_candidates;
    RequestLog details;
    bool discovery = false, image_input = false;
    std::string finish_reason;
    bool chat = false, legacy = false, stream = false, committed = false;
    bool reasoning = false, stopped = false, include_usage = false;
    std::uint32_t closing = 0, open_call = 0, close_call = 0;
    ChatTools tools;
    std::optional<Responses> responses;
    json::array calls;
    std::string call_bytes;
    std::vector<std::uint32_t> score_ids;
    bool in_call = false, invalid_call = false;
    std::size_t prompt_tokens = 0, generated = 0;
    std::size_t vision_before = 0, vision_loaded = 0;
    int status = 200;
    std::string route = "unknown", pending, content, thoughts;
    std::vector<std::string> stops;
    boost::system::error_code error;

    Exchange(net::io_context & context, tcp::socket client, const BytePairText & tokenizer, Clock::time_point arrival)
        : io(context), socket(std::move(client)), text(tokenizer), id(next_id()), accepted(arrival) {}

    static std::string next_id() {
        static std::atomic_uint64_t counter{0};
        return "req-" + std::to_string(timestamp()) + "-" + std::to_string(++counter);
    }

    std::string_view bypass() const {
        if (!timing.cache_prompt) return "disabled";
        if (image_input) return "image";
        if (!timing.cache_eligible) return "ineligible";
        return {};
    }

    void log_start() const {
        std::osyncstream(std::cerr) << details.start(id, timing.agent, prompt_tokens,
                timing.cached_tokens, timing.live_cache_hit, bypass())
                << "  dispatch " << std::fixed << std::setprecision(2) << dispatch_ms << "ms" << '\n';
    }

    void log() const {
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        const auto code = error ? 499 : status;
        const std::string reason = code == 499 ? "disconnected" : code >= 400 ?
                (details.failure.empty() ? "error" : details.failure) : finish_reason;
        if (terminal_log()) {
            if (assigned) {
                std::osyncstream(std::cerr) << details.finish(id, timing.agent, reason, reasoning,
                        generated, calls.size(), timing.prefill_seconds, timing.first_token_seconds, elapsed) << '\n';
            } else if (code >= 400 && !(discovery && code == 404)) {
                std::osyncstream(std::cerr) << id << "  HTTP " << code << "  " << route << "  " << reason << '\n';
            }
            return;
        }
        json::object entry{{"event", "request"},
                           {"created", created},
                           {"request_id", id},
                           {"route", route},
                           {"status", error ? 499 : status},
                           {"stream", stream},
                           {"prompt_tokens", prompt_tokens},
                           {"cached_tokens", timing.cached_tokens},
                           {"completion_tokens", generated},
                           {"tool_calls", calls.size()},
                           {"prefill_ms", timing.prefill_seconds * 1000},
                           {"first_token_ms", timing.first_token_seconds * 1000},
                           {"elapsed_ms", elapsed * 1000}};
        if (assigned) {
            entry["agent"] = timing.agent;
            entry["worker_wait_ms"] = milliseconds(accepted, started);
            entry["read_ms"] = milliseconds(started, received);
            entry["dispatch_ms"] = dispatch_ms;
            entry["agent_pinned"] = details.pinned;
            entry["finish_reason"] = reason;
            entry["output_limit"] = details.limit;
            entry["default_limit"] = details.default_limit;
            entry["reasoning_tokens"] = details.reasoning_tokens;
            entry["ended_in_reasoning"] = reasoning;
            entry["reasoning_effort"] = details.effort;
            entry["tool_policy"] = details.policy;
            entry["message_count"] = message_count;
            entry["tool_count"] = tool_count;
            if (timing.phases) {
                const auto ms = [&](DecodePhase phase) { return 1000 * decode.seconds[static_cast<std::size_t>(phase)]; };
                entry["decode_ms"] = json::object{
                    {"attention", ms(DecodePhase::attention)}, {"recurrent", ms(DecodePhase::recurrent)},
                    {"dense", ms(DecodePhase::cuda_dense)}, {"head", ms(DecodePhase::cuda_head)},
                    {"cpu_miss", ms(DecodePhase::cpu_miss)}, {"merge", ms(DecodePhase::route_merge)},
                    {"admit", ms(DecodePhase::cache_admit)}, {"engram", ms(DecodePhase::engram)}};
                entry["phases"] = json::object{
                    {"render_ms", phases.render_ms}, {"route_ms", phases.route_ms},
                    {"vision_wait_ms", vision_wait_ms}, {"image_projection_ms", projection_ms},
                    {"tokenizer_reused_ids", reused_ids}, {"compute_wait_ms", phases.compute_wait_ms},
                    {"kv_pin_ms", phases.kv_pin_ms}, {"first_batch_wait_ms", phases.first_batch_wait_ms},
                    {"restore_ms", phases.restore_ms}, {"model_ms", phases.model_ms},
                    {"save_ms", phases.save_ms}, {"saves", phases.saves},
                    {"first_projection_ms", (timing.first_token_seconds - timing.prefill_seconds) * 1000},
                    {"tiles", json::value_from(phases.tiles)}, {"scalar_tokens", phases.scalar_tokens},
                    {"expert_hits", phases.hits}, {"cpu_misses", phases.misses},
                    {"streamed_routes", phases.streamed_routes}, {"streamed_bytes", phases.streamed_bytes},
                    {"decode_hits", phases.decode_hits}, {"decode_misses", phases.decode_misses},
                    {"evictions", phases.evictions}, {"resident_bytes", phases.resident_bytes}};
            }
            entry["prefill_tokens"] = prompt_tokens - timing.cached_tokens;
            if (!bypass().empty()) entry["cache_bypass"] = std::string(bypass());
            entry["cache_candidates"] = cache_candidates;
            entry["cache_eligible"] = timing.cache_eligible;
            entry["cache_entries_before"] = timing.cache_entries;
            entry["matching_tokens"] = timing.matching_tokens;
            entry["live_cache_hit"] = timing.live_cache_hit;
            entry["cache_bytes_before"] = timing.cache_bytes_before;
            entry["prefill_batch"] = timing.prefill_batch;
            entry["decode_batch"] = timing.decode_batch;
            entry["shared_decode_steps"] = timing.shared_decode_steps;
        }
        if (vision_before) {
            entry["arena_free_before_vision_bytes"] = vision_before;
            entry["arena_free_with_vision_bytes"] = vision_loaded;
        }
        std::osyncstream(std::cerr) << json::serialize(entry) << '\n';
    }

    // Drive this connection alone. Deadlines apply to network I/O, never to prefill.
    template <class Operation> void transfer(Operation operation, Clock::time_point start = Clock::now()) {
        if (error) return;
        io.restart();
        socket.expires_at(start + std::chrono::seconds(30));
        operation([this](boost::system::error_code ec, std::size_t) { error = ec; });
        io.run();
    }

    void send(const json::object & body) {
        Response message(static_cast<http::status>(status), 11);
        message.keep_alive(false);
        message.set(http::field::content_type, "application/json");
        message.set("x-request-id", id);
        if (assigned) message.set("x-qwen-agent", std::to_string(timing.agent));
        message.body() = json::serialize(body);
        message.prepare_payload();
        transfer([&](auto done) { http::async_write(socket, message, done); });
    }

    void write(std::string_view bytes) {
        transfer([&](auto done) { net::async_write(socket, net::buffer(bytes), done); });
        last_write = Clock::now();
    }

    void event(const json::object & body) { write("data: " + json::serialize(body) + "\n\n"); }

    void response_frame(std::string_view name, std::string_view data) {
        if (error) return;
        if (!committed) start_stream();
        std::string frame;
        frame.reserve(name.size()+data.size()+16);
        frame.append("event: ").append(name).append("\ndata: ").append(data).append("\n\n");
        write(frame);
    }

    void start_stream() {
        committed = true;
        write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
              "Connection: close\r\nx-request-id: " + id +
              (assigned ? "\r\nx-qwen-agent: " + std::to_string(timing.agent) : "") + "\r\n\r\n");
    }

    bool disconnected() const {
        return error && !(responses && responses->background);
    }

    // A valid client may half-close its send side after uploading a request.
    // Probe only hard errors and full hangups, never EOF or POLLRDHUP.
    bool peer_gone() {
        if (responses && responses->background) return false;
        if (error) return true;
        auto now = Clock::now();
        if (now < next_probe) return false;
        next_probe = now + std::chrono::milliseconds(250);
        pollfd fd{socket.socket().native_handle(),0,0};
        if (::poll(&fd,1,0) > 0 && (fd.revents & (POLLERR | POLLHUP | POLLNVAL)))
            error = net::error::connection_reset;
        return bool(error);
    }

    void fail(int code, const char * message, const char * reason = nullptr) {
        status = code;
        if (reason) details.failure = reason;
        if (responses && responses->started && (committed || responses->background))
            return responses->fail(message);
        json::object detail{{"message", message},
                            {"type", code >= 500 ? "server_error" : "invalid_request_error"},
                            {"param", nullptr},
                            {"code", reason ? json::value(reason) : json::value(nullptr)}};
        if (committed) {
            if (route == "/v1/responses/:id")
                return response_frame("error",json::serialize(json::object{
                    {"type","error"},{"code","stream_error"},{"message",message},{"param",nullptr}}));
            event({{"error", detail}});
            write("data: [DONE]\n\n");
        } else
            send({{"error", detail}});
    }

    json::object envelope(json::array choices) const {
        return {{"id", (chat ? "chatcmpl-" : "cmpl-") + id},
                {"created", created},
                {"model", model_id},
                {"object", chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion"},
                {"choices", std::move(choices)}};
    }

    void chunk(json::object delta, const char * finish = nullptr) {
        json::object choice{{"index", 0}, {"finish_reason", finish ? json::value(finish) : json::value(nullptr)}};
        if (chat)
            choice["delta"] = std::move(delta);
        else {
            choice["logprobs"] = nullptr;
            choice["text"] = finish ? json::value("") : delta.at("content");
        }
        auto body = envelope({choice});
        if (include_usage) body["usage"] = nullptr;
        event(body);
    }

    // Withhold partial UTF-8 and any suffix that could still become a stop string.
    void flush(bool final) {
        auto count = pending.size();
        for (const auto & stop : stops) {
            const auto pos = pending.find(stop);
            if (pos != std::string::npos) {
                stopped = true;
                count = std::min(count, pos);
            }
        }
        if (!final && !stopped) {
            U8_TRUNCATE_IF_INCOMPLETE(pending.data(), 0, count);
            for (const auto & stop : stops) {
                for (auto n = std::min(pending.size(), stop.size() - 1); n; --n) {
                    if (pending.ends_with(std::string_view(stop).substr(0, n))) {
                        count = std::min(count, pending.size() - n);
                        break;
                    }
                }
            }
        }
        if (!count) {
            if (stopped) pending.clear();
            return;
        }
        std::string piece;
        const std::string_view bytes(pending.data(),count);
        if (std::ranges::all_of(bytes, [](unsigned char c) { return c < 128; }))
            piece.assign(bytes);
        else
            icu::UnicodeString::fromUTF8(icu::StringPiece(bytes.data(),count)).toUTF8String(piece);
        pending.erase(0, stopped ? pending.size() : count);
        if (piece.empty()) return;
        if (responses)
            responses->piece(reasoning,piece);
        else if (!stream)
            (reasoning ? thoughts : content) += piece;
        else if (legacy)
            event({{"content", piece}, {"tokens_predicted", 1}});
        else
            chunk({{reasoning ? "reasoning_content" : "content", piece}});
    }

    void token_scores(std::uint32_t token, std::span<const float> logits) {
        if (reasoning || in_call || (!tools.definitions.empty() && (token == open_call || token == close_call))) return;
        double peak = *std::ranges::max_element(logits);
        double sum = 0;
        for (auto score : logits) sum += std::exp(score-peak);
        double normalizer = peak + std::log(sum);
        auto probability = [&](std::uint32_t id) {
            auto bytes = text.decode_bytes(std::span(&id,1));
            json::array raw;
            for (unsigned char byte : bytes) raw.push_back(byte);
            std::string label;
            icu::UnicodeString::fromUTF8(bytes).toUTF8String(label);
            return json::object{{"token",label},{"bytes",raw},{"logprob",logits[id]-normalizer}};
        };
        auto entry = probability(token);
        json::array alternatives;
        if (auto k = responses->top_logprobs) {
            auto & ids = score_ids;
            ids.resize(logits.size());
            std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),
                [&](auto a, auto b){ return logits[a] > logits[b]; });
            for (int i = 0; i < k; ++i) alternatives.push_back(probability(ids[i]));
        }
        entry["top_logprobs"] = std::move(alternatives);
        responses->pending_probs.push_back(std::move(entry));
    }

    void token(std::uint32_t value) {
        ++generated;
        if (reasoning) ++details.reasoning_tokens;
        if (responses && reasoning) ++responses->reasoning_tokens;
        if (!reasoning && !tools.definitions.empty() && (value == open_call || value == close_call || in_call)) {
            if (value == open_call && !in_call) {
                flush(true);
                in_call = true;
            } else if (value == close_call && in_call) {
                in_call = false;
                try {
                    std::string utf8;
                    icu::UnicodeString::fromUTF8(call_bytes).toUTF8String(utf8);
                    auto call = tools.parse_call(utf8, "call_" + id + "_" + std::to_string(calls.size()));
                    calls.push_back(call);
                    if (responses) responses->call(call);
                    else if (stream) {
                        call["index"] = calls.size() - 1;
                        chunk({{"tool_calls", json::array{call}}});
                    }
                    if (!tools.parallel) stopped = true;
                } catch (const std::invalid_argument &) {
                    invalid_call = true;
                }
                call_bytes.clear();
            } else if (value == open_call || value == close_call) {
                invalid_call = true;
            } else {
                call_bytes += text.decode_bytes(std::span(&value, 1));
            }
        } else if (reasoning && value == closing) {
            flush(true);
            reasoning = false;
        } else {
            pending += text.decode_bytes(std::span(&value, 1));
            flush(false);
        }
    }

    void finish(const Completion & result, std::size_t limit, bool include_usage, bool thinking) {
        if (disconnected()) return;
        if (responses && responses->finish_cancelled()) {
            finish_reason = "cancelled";
            return;
        }
        flush(true);
        const bool truncated = !stopped && generated == limit;
        finish_reason = truncated && (in_call || calls.empty()) ? "length" : calls.empty() ? "stop" : "tool_calls";

        if (invalid_call || (!truncated && (in_call || (tools.required && calls.empty()))))
            return fail(500, "model failed to produce a valid function call", "invalid_tool_call");
        if (responses) {
            responses->finish(truncated,prompt_tokens,timing.cached_tokens,timing.cache_write_tokens,generated);
            if (*responses->cancelled) finish_reason = "cancelled";
            if (!stream && !responses->background) send(responses->body);
            return;
        }
        const auto * reason = finish_reason.c_str();
        json::object usage{{"prompt_tokens", prompt_tokens},
                           {"completion_tokens", generated},
                           {"total_tokens", prompt_tokens + generated},
                           {"prompt_tokens_details", json::object{{"cached_tokens", timing.cached_tokens}}}};
        if (stream) {
            if (!legacy) {
                chunk({}, reason);
                if (include_usage) {
                    auto last = envelope({});
                    last["usage"] = usage;
                    event(last);
                }
            }
            write("data: [DONE]\n\n");
            return;
        }
        json::object details{{"proposed", result.proposed}, {"matched", result.matched}};
        if (legacy) {
            send({{"content", content}, {"tokens_predicted", generated}, {"mtp", details}, {"usage", usage}});
            return;
        }
        json::object choice{{"index", 0}, {"finish_reason", reason}, {"logprobs", nullptr}};
        if (chat) {
            json::object message{{"role", "assistant"}, {"content", content}};
            if (thinking) message["reasoning_content"] = thoughts;
            if (!calls.empty()) {
                message["tool_calls"] = calls;
                if (content.empty()) message["content"] = nullptr;
            }
            choice["message"] = message;
        } else
            choice["text"] = content;
        auto body = envelope({choice});
        body["usage"] = usage;
        if (chat) body["mtp"] = details;
        send(body);
    }

    void handle(Request & request, TextInference & engine, ImageProjector & projector, Agents & agents) {
        received = Clock::now();
        const std::string_view target(request.target().data(),request.target().size());
        const auto path = target.substr(0,target.find('?'));
        const bool count = path == "/v1/responses/input_tokens";
        const bool compact = path == "/v1/responses/compact";
        constexpr std::string_view prefix = "/v1/responses/";
        if (path.starts_with(prefix) && !count && !compact) {
            route = "/v1/responses/:id";
            if (request.method() == http::verb::get &&
                (target.find("?stream=true") != target.npos || target.find("&stream=true") != target.npos)) {
                if (!agents.readers.try_acquire()) return fail(503,"too many stream readers","server_busy");
                struct Permit {
                    Agents & agents;
                    ~Permit() { agents.readers.release(); }
                } permit{agents};
                stream = true;
                return Responses::replay(target.substr(prefix.size()),[this](auto name,auto data) {
                    if (name.empty()) start_stream();
                    else if (name == ":") write(": keep-alive\n\n");
                    else response_frame(name,data);
                    return !error;
                });
            }
            return send(Responses::resource(std::string(request.method_string()),target.substr(prefix.size())));
        }
        if (request.method() == http::verb::get) {
            discovery = true;
            if (path == "/health") {
                route = "/health";
                return send({{"status", "ok"}, {"agents", agents.count}, {"context_per_agent", engine.context_per_agent()},
                             {"context_pool", TextInference::max_context}, {"host_limit_bytes", host::limit},
                             {"host_charged_bytes", host::used.load()}, {"host_peak_bytes", host::peak.load()},
                             {"host_pinned_bytes", host::pinned.load()}, {"host_expert_bytes", engine.expert_bytes()},
                             {"arena_peak_bytes", arena_peak(device_arena())}});
            }
            json::object model{{"id", model_id}, {"object", "model"}, {"created", 0}, {"owned_by", "local"}};
            if (path == "/v1/models") {
                route = "/v1/models";
                return send({{"object", "list"}, {"data", json::array{model}}});
            }
            if (path == "/v1/models/Qwen4-35B-A3B") {
                route = "/v1/models/:model";
                return send(model);
            }
        }
        if (path == "/v1/responses" || count || compact) responses.emplace();
        chat = responses.has_value() || path == "/v1/chat/completions";
        legacy = path == "/completion";
        if (!chat && !legacy && path != "/v1/completions") return fail(404, "unknown endpoint");
        route.assign(path.data(), path.size());
        if (request.method() != http::verb::post) return fail(405, "expected POST");
        struct InFlight {
            std::atomic_uint & requests;
            bool active;
            InFlight(std::atomic_uint & n, bool generate) : requests(n), active(generate) {
                if (active) ++requests;
            }
            void finish() { if (std::exchange(active, false)) --requests; }
            ~InFlight() { finish(); }
        } arrival(agents.in_flight, !count);
        boost::system::error_code parse_error;
        auto parsed = json::parse(request.body(), parse_error);
        std::string().swap(request.body());
        if (parse_error || !parsed.is_object()) return fail(400, "request must be a JSON object");
        auto & input = parsed.as_object();
        for (auto it = input.begin(); it != input.end();) {
            if (it->value().is_null())
                it = input.erase(it);
            else
                ++it;
        }
        if (const auto * model = input.if_contains("model"); model && string(*model) != model_id)
            return fail(404, "unknown model", "model_not_found");
        std::string cache_key;
        if (auto * key = input.if_contains("prompt_cache_key")) {
            auto value = string(*key);
            if (value.size() > 1024) return fail(400,"prompt_cache_key exceeds 1024 bytes");
            cache_key = value;
        }
        if (responses) input = responses->prepare(input,model_id,created,count,compact);
        stream = flag(input, "stream");
        if (const auto * options = input.if_contains("stream_options")) {
            if (!stream || !options->is_object()) return fail(400, "stream_options requires streaming and an object");
            if (!responses) {
                for (const auto & option : options->as_object())
                    if (option.key() != "include_usage") return fail(400,"unsupported stream option");
                include_usage = flag(options->as_object(), "include_usage");
            }
        }
        if (integer(input, "n", 1) != 1 || integer(input, "best_of", 1) != 1 || flag(input, "echo") ||
            number(input, "frequency_penalty", 0) != 0 || number(input, "presence_penalty", 0) != 0 ||
            (input.contains("logprobs") && input.at("logprobs") != false))
            return fail(400, "unsupported generation option");
        if (chat) {
            tools.configure(input);
            if (!tools.definitions.empty()) {
                open_call = text.special("<tool_call>");
                close_call = text.special("</tool_call>");
            }
        } else if (input.contains("tools") || input.contains("tool_choice") || input.contains("parallel_tool_calls"))
            return fail(400, "tools require chat completions");
        for (auto key : {"functions", "function_call", "logit_bias", "suffix", "audio",
                         "modalities", "prediction", "top_logprobs"})
            if (input.contains(key)) throw std::invalid_argument(std::string(key) + " is unsupported");
        if (const auto * format = input.if_contains("response_format");
            format && (!format->is_object() || !format->as_object().contains("type") ||
                       string(format->as_object().at("type")) != "text"))
            return fail(400, "only text response_format is supported");
        if (input.contains("max_tokens") && input.contains("max_completion_tokens"))
            return fail(400, "choose one token limit");
        const auto limit_key = legacy                                    ? "n_predict"
                               : input.contains("max_completion_tokens") ? "max_completion_tokens"
                                                                         : "max_tokens";
        auto limit = integer(input, limit_key, chat ? TextInference::max_context : 32);
        const auto k = integer(input, "top_k", 20);
        const auto temperature = number(input, "temperature", 1);
        const auto p = number(input, "top_p", 0.95f);
        if (limit < 0 || limit > TextInference::max_context || k < 1 || k > 248320 ||
            !(temperature >= 0 && temperature <= 2) || !(p > 0 && p <= 1))
            return fail(400, "invalid generation limit or sampling settings");
        const Sampling sampling{temperature, static_cast<unsigned>(k), p,
                                static_cast<std::uint64_t>(integer(input, "seed", 0))};
        stops = stop_strings(input);
        timing.cache_prompt = flag(input, "cache_prompt", true);
        unsigned first = 0, end = agents.count;
        if (!count) {
            if (const auto it = request.find("x-qwen-agent"); it != request.end()) {
                const auto value = it->value();
                if (value.size() != 1 || value[0] < '0' || unsigned(value[0] - '0') >= agents.count)
                    return fail(400, "invalid X-Qwen-Agent header");
                first = value[0] - '0';
                details.pinned = true;
                end = first + 1;
            }
        }
        if (const char * profile = std::getenv("QWEN35B_REQUEST_PROFILE"); profile && std::string_view(profile) == "1") {
            timing.phases = &phases;
            timing.profile = &decode;
        }
        auto phase_start = Clock::now();
        const bool reuse = timing.cache_prompt && !count && (!responses || responses->store);
        auto * cache = reuse ? &agents.encodings : nullptr;
        ChatPrompt prompt(count, cache);
        if (chat) {
            chat_prompt(prompt, text, input, tools);
        } else {
            if (!input.contains("prompt")) return fail(400, "prompt is required");
            prompt.append(text, string(input.at("prompt")));
        }
        timing.cache_boundary = prompt.boundary;
        reused_ids = prompt.reused_ids;
        message_count = prompt.offsets.size();
        tool_count = tools.definitions.size();
        timing.effort = prompt.effort;
        details.effort = prompt.effort;
        image_input = prompt.tokens.has_images();
        if (!tools.definitions.empty()) {
            details.policy = !tools.selected.empty() ? "named" : tools.required ? "required" : "auto";
            if (!tools.parallel) details.policy += "/single";
        }
        timing.conversation_boundary = prompt.conversation_boundary;
        timing.tool_boundary = prompt.tool_boundary;
        prompt_tokens = prompt.tokens.size();
        if (count) return send({{"object","response.input_tokens"},{"input_tokens",prompt_tokens}});
        if (!prompt_tokens) return fail(400, "empty prompt");
        if (!input.contains(limit_key) && prompt_tokens < TextInference::max_context) {
            const auto remaining = TextInference::max_context - prompt_tokens;
            limit = chat && !responses ? default_chat_limit(prompt.thinking, remaining)
                                      : std::min<std::int64_t>(limit, remaining);
        }
        details.limit = limit;
        details.default_limit = !input.contains(limit_key);
        if (prompt_tokens >= TextInference::max_context || prompt_tokens + limit > TextInference::max_context)
            return fail(400, "prompt and generation exceed context", "context_length_exceeded");
        parsed = nullptr;
        if (peer_gone()) return;
        auto items = prompt.tokens.expand([&](const ImagePixels & pixels) {
            const auto waiting = Clock::now();
            std::lock_guard vision(agents.vision);
            const auto acquired = Clock::now();
            vision_wait_ms += milliseconds(waiting, acquired);
            const auto arena = device_arena();
            if (!vision_before) vision_before = arena_available(arena);
            auto features = projector.encode(pixels);
            vision_loaded = arena_available(arena);
            projection_ms += milliseconds(acquired);
            return features;
        });
        phases.render_ms = milliseconds(phase_start);
        // Rank only free agents, after rendering and context validation.
        // A pinned request still considers exactly one slot.
        std::unique_lock<std::mutex> lock;
        TextInference::CacheCandidate best;
        bool affinity = false;
        const bool route = timing.cache_prompt && !image_input;
        phase_start = Clock::now();
        for (auto i = first; i < end; ++i) {
            std::unique_lock candidate(agents.slots[i], std::try_to_lock);
            if (!candidate) {
                ++details.busy;
                cache_candidates.push_back({{"agent", i}, {"busy", true}});
                continue;
            }
            const auto hit = engine.cache_candidate(i, route ? std::span<const PromptItem>(items)
                                                             : std::span<const PromptItem>{});
            // Keep unrelated requests away from warm conversations, including
            // requests that invalidate the selected slot's text cache.
            const bool keyed = route && !cache_key.empty() && agents.keys[i] == cache_key;
            if (route) {
                json::object info{{"agent", i}, {"matching_tokens", hit.matching},
                        {"restorable_tokens", hit.tokens}, {"key_match", keyed}};
                if (hit.last_use) {
                    auto region = prompt.region(hit.matching);
                    std::string change;
                    if (hit.matching == prompt_tokens) change = "prefix_replay";
                    else if (hit.matching == hit.prior_length) change = "append";
                    else if (region == "reasoning" && !hit.prior_effort.empty() && hit.prior_effort != prompt.effort)
                        change = "effort";
                    else if (region == "tools") change = "tool_instructions";
                    else if (region.starts_with("message_")) change = "message_divergence";
                    else change = region;
                    info["next_region"] = region;
                    info["prior_effort"] = hit.prior_effort;
                    info["change"] = change;
                    details.consider(i, hit.matching, region, hit.prior_effort, change);
                }
                else info["empty"] = true;
                cache_candidates.push_back(std::move(info));
            }
            const bool colder = !hit.tokens && hit.last_use < best.last_use;
            if (lock && (hit.tokens < best.tokens || (hit.tokens == best.tokens &&
                    (keyed != affinity ? !keyed : !colder)))) continue;
            best = hit;
            affinity = keyed;
            timing.agent = i;
            lock = std::move(candidate);
            if ((best.tokens == prompt_tokens && (cache_key.empty() || affinity)) || (!route && !best.last_use)) break;
        }
        if (!lock) return fail(503, "requested agent capacity is busy", "server_busy");
        timing.reservation = engine.reserve(timing.agent, prompt_tokens + limit);
        if (!timing.reservation)
            return fail(503, "active agents cannot share the requested context", "server_busy");
        phases.route_ms = milliseconds(phase_start);
        // Publish affinity only for a completed engine call. A failed dispatch
        // must not leave the incoming key attached to the prior conversation.
        auto & slot_key = agents.keys[timing.agent];
        assigned = true;
        closing = text.special("</think>");
        reasoning = chat && prompt.thinking;
        timing.generated_token_context = this;
        if (terminal_log()) timing.cache_ready = [](void * ctx) { static_cast<Exchange *>(ctx)->log_start(); };
        if (responses && responses->top_logprobs >= 0)
            timing.token_scores = [](std::uint32_t id, std::span<const float> logits, void * ctx) {
                static_cast<Exchange *>(ctx)->token_scores(id,logits);
            };
        timing.generated_token = [](std::uint32_t id, void * ctx) { static_cast<Exchange *>(ctx)->token(id); };
        timing.stop_requested = [](void * ctx) {
            auto & exchange = *static_cast<Exchange *>(ctx);
            if (exchange.stream && !exchange.error && Clock::now()-exchange.last_write >= std::chrono::seconds(10))
                exchange.write(": keep-alive\n\n");
            return exchange.stopped || exchange.invalid_call || exchange.peer_gone() ||
                   (exchange.responses && *exchange.responses->cancelled);
        };
        if (peer_gone()) return;
        if (stream) {
            // Commit Responses headers on the first event, after storage admission.
            if (responses) {
                responses->wire = [this](auto name, auto data) { response_frame(name,data); };
                responses->emit = [this](const json::object & event) {
                    if (!error) response_frame(event.at("type").as_string(),json::serialize(event));
                };
            } else {
                start_stream();
                if (chat) chunk({{"role", "assistant"}});
            }
            if (disconnected()) return;
        }
        if (responses) {
            responses->begin();
            if (!stream && responses->background) send(responses->body);
        }
        if (disconnected()) return;
        if (responses && responses->finish_cancelled()) {
            finish_reason = "cancelled";
            return;
        }
        timing.concurrent_requests = agents.in_flight.load();
        dispatch_ms = milliseconds(received);
        slot_key.clear();
        const auto result = engine.complete(items, limit, sampling, &timing);
        if (route && !disconnected() && !invalid_call && !(responses && *responses->cancelled))
            slot_key = std::move(cache_key);
        timing.reservation.reset();
        arrival.finish();
        lock.unlock();
        finish(result, limit, include_usage, chat && prompt.thinking);
    }

    void process(TextInference & engine, ImageProjector & projector, Agents & agents) {
        try {
            boost::beast::flat_buffer buffer;
            http::request_parser<http::string_body> parser;
            parser.body_limit(16 * 1024 * 1024);
            if (Clock::now()-accepted >= std::chrono::seconds(30)) {
                fail(408,"request queue timeout");
            } else {
                transfer([&](auto done) { http::async_read(socket, buffer, parser, done); }, accepted);
                const auto read_error = std::exchange(error, {});
                if (!read_error)
                    handle(parser.get(), engine, projector, agents);
                else if (read_error == http::error::body_limit)
                    fail(413, "request body exceeds 16 MiB");
                else if (read_error == http::error::header_limit)
                    fail(431,"request headers too large");
                else if (read_error == boost::beast::error::timeout)
                    status = 408; // Beast already closed the socket.
                else if (read_error != http::error::end_of_stream)
                    fail(400, "invalid HTTP request");
                else
                    status = 499;
            }
        } catch (const std::bad_alloc &) {
            fail(503, "engine host memory exhausted", "server_busy");
        } catch (const ResponseStorageBusy & busy) {
            fail(503,busy.what(),"server_busy");
        } catch (const MissingResponse & missing) {
            fail(404, missing.what(), "response_not_found");
        } catch (const std::invalid_argument & invalid) {
            fail(400, invalid.what());
        } catch (const std::exception & error) {
            if (std::string_view(error.what()).starts_with("RTX arena cannot fit "))
                std::cerr << error.what() << '\n';
            fail(500, "inference failed");
        }
    }
};

} // namespace

void serve_local(const ModelArchive & model, const Engram & engram, const ModelArchive & archive, unsigned port) {
    if (port == 0 || port > 65535) throw std::invalid_argument("listen port is out of range");
    const BytePairText text(model);
    const auto arena = device_arena();
    const auto before = arena_available(arena);
    ImageProjector projector(archive);
    if (!terminal_log()) std::cerr << json::serialize(json::object{{"event", "vision_workspace"},
            {"reserved_bytes", before - arena_available(arena)}}) << '\n';
    Agents agents;
    TextInference engine(model, engram, TextInference::max_context, false, agents.count);
    net::io_context service;
    tcp::acceptor listener(service, {net::ip::address_v4::loopback(), static_cast<std::uint16_t>(port)});
    std::atomic_uint clients{0};
    net::thread_pool workers(agents.count + 4);
    std::cout << "Qwen4 server listening on 127.0.0.1:" << port << std::endl;
    for (;;) {
        auto io = std::make_unique<net::io_context>();
        auto connection = listener.accept(*io);
        const auto accepted = Clock::now();
        if (clients >= 16) {
            try {
                Exchange exchange(*io, std::move(connection), text, accepted);
                exchange.fail(503, "too many connections", "server_busy");
                exchange.log();
            } catch (const std::bad_alloc &) {
                // Closing the socket is the last resort if even a 503 cannot fit.
            }
            continue;
        }
        ++clients;
        net::post(workers, [&, accepted, io = std::move(io), socket = std::move(connection)]() mutable {
            struct ClientSlot {
                std::atomic_uint & count;
                ~ClientSlot() { --count; }
            } slot{clients};
            try {
                Exchange exchange(*io, std::move(socket), text, accepted);
                exchange.process(engine,projector,agents);
                exchange.log();
            } catch (const std::exception &) {
                // Error serialization and logging can themselves exhaust the
                // ledger. Never let a failed request terminate the worker pool.
                std::fputs("request closed during setup, error handling or logging\n", stderr);
            }
        });
    }
}

} // namespace qwen35b
