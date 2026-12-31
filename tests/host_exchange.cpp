#include <utility>
#include "local_service.hpp"
#include "image_projector.hpp"
#include "prompt_tokens.hpp"
#include "rtx_arena.hpp"
#include "qwen35b/byte_pair_text.hpp"
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <future>
namespace qwen35b {
struct StubEngine {
    using CacheCandidate = TextInference::CacheCandidate;
    static constexpr unsigned max_agents = 4;
    static constexpr size_t max_context = TextInference::max_context;
    size_t expert_bytes() const { return 0; }
    size_t context_per_agent() const { return max_context; }
    auto reserve(unsigned agent, size_t n) { return std::make_shared<ContextReservation>(agent, n); }
    bool fail_next = false;
    unsigned calls = 0;
    size_t inputs = 0;
    StubEngine() = default;
    StubEngine(const ModelArchive &, const Engram &, size_t, bool, unsigned) {}
    CacheCandidate cache_candidate(unsigned, std::span<const PromptItem>) { return {}; }
    Completion complete(std::span<const PromptItem> items, size_t, Sampling, CompletionTiming *t) {
        ++calls;
        inputs = items.size();
        if (std::exchange(fail_next, false))
            throw std::runtime_error("test failure");
        if (t->concurrent_requests != 1)
            throw std::runtime_error("request count");
        if (t->cache_ready)
            t->cache_ready(t->generated_token_context);
        t->generated_token(88, t->generated_token_context);
        return {{88}};
    }
};
struct StubProjector {
    unsigned calls = 0;
    StubProjector() = default;
    StubProjector(const ModelArchive &) {}
    ImageFeatures encode(const ImagePixels &p) {
        ++calls;
        return {p.width / 32, p.height / 32, std::vector<std::vector<float>>(p.tokens(), {1})};
    }
};
std::shared_ptr<RtxArena> device_arena() { return {}; }
size_t arena_peak(const std::shared_ptr<RtxArena> &) { return 100; }
size_t arena_available(const std::shared_ptr<RtxArena> &) { return 100; }
} // namespace qwen35b
#define ImageProjector StubProjector
#define TextInference StubEngine

#include "local_service.cpp"
#undef ImageProjector
#undef TextInference

using namespace qwen35b;
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("handler assertion");
}
int main(int argc, char **argv) {
    Agents agents;
    StubEngine engine;
    StubProjector projector;
    ModelArchive fixture(argv[1]);
    BytePairText text(fixture);
    auto run = [&](std::string path, std::string body, int code, size_t reused) {
        int sockets[2];
        check(!socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
        net::io_context io;
        tcp::socket peer(io, tcp::v4(), sockets[0]), client(io, tcp::v4(), sockets[1]);
        Exchange exchange(io, std::move(peer), text, Clock::now());
        Request request(http::verb::post, path, 11);
        request.body() = body;
        request.prepare_payload();
        exchange.handle(request, engine, projector, agents);
        check(!exchange.error && agents.in_flight == 0 && request.body().empty());
        boost::beast::flat_buffer buf;
        Response response;
        http::read(client, buf, response);
        check(response.result_int() == code && exchange.reused_ids == reused);
        exchange.log();
        return json::parse(response.body()).as_object();
    };
    std::string s(70, 'a');
    auto chat = [&](bool cache) {
        return run("/v1/chat/completions",
                   "{\"messages\":[{\"role\":\"user\",\"content\":\"" + s +
                       "\"}],\"max_tokens\":1,\"cache_prompt\":" + (cache ? "true" : "false") + "}",
                   200, 0);
    };
    std::unique_lock vision(agents.vision);
    auto first = std::async(std::launch::async, [&] { return chat(true); });
    if (first.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        vision.unlock();
        throw std::runtime_error("text blocked on vision");
    }
    check(first.get().at("usage").as_object().at("completion_tokens") == 1);
    vision.unlock();
    chat(false);
    run("/v1/completions", "{\"prompt\":\"" + s + "\"}", 200, 0);
    run("/v1/completions", "{\"prompt\":\"" + s + "\"}", 200,
        std::getenv("QWEN35B_TOKENIZER_CACHE_MIB") ? 0 : text.encode(s).size());
    const std::string input =
        R"({"model":"Qwen4-35B-A3B","input":[{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3IPanc8OLDQitxAAAAAElFTkSuQmCC"}]}],"store":false})";
    auto count = run("/v1/responses/input_tokens", input, 200, 0);
    check(!projector.calls && engine.calls == 4);
    check(read_image(
              "data:image/"
              "png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+"
              "aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUN"
              "yPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3IPanc8OLDQitxAAAAAElFTkSuQmCC")
              .tokens() == 9);
    auto reply = run("/v1/responses", input, 200, 0);
    check(projector.calls == 1 && engine.calls == 5 && count.at("input_tokens") == engine.inputs);
    run("/v1/completions", "{\"prompt\":\"hi\",\"prompt_cache_key\":\"" + std::string(1025, 'x') + "\"}", 400,
        0);
    check(engine.calls == 5);
    auto wire = [&](std::string bytes, int status, int age = 0) {
        int pair[2];
        check(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair));
        net::io_context io;
        tcp::socket peer(io, tcp::v4(), pair[0]), client(io, tcp::v4(), pair[1]);
        Exchange exchange(io, std::move(peer), text, Clock::now() - std::chrono::seconds(age));
        net::write(client, net::buffer(bytes));
        exchange.process(engine, projector, agents);
        exchange.socket.socket().close();
        boost::beast::flat_buffer buffer;
        Response response;
        http::read(client, buffer, response);
        check(response.result_int() == status && agents.in_flight == 0);
        return response.body();
    };
    wire("", 408, 31);
    wire("GET /health HTTP/1.1\r\nX: " + std::string(9000, 'a') + "\r\n\r\n", 431);
    wire("POST /v1/responses HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n", 413);
    for (int i = 0; i < 3; ++i)
        wire("GET /v1/responses/missing?stream=true HTTP/1.1\r\n\r\n", 404);
    agents.readers.acquire();
    agents.readers.acquire();
    wire("GET /v1/responses/missing?stream=true HTTP/1.1\r\n\r\n", 503);
    agents.readers.release(2);
    auto post = [&](std::string body, int code) {
        return wire("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) +
                        "\r\n\r\n" + body,
                    code);
    };
    post("{", 400);
    const std::string body =
        R"({"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"stream":true,"stream_options":{"include_usage":true}})";
    for (auto &slot : agents.slots)
        slot.lock();
    std::async(std::launch::async, [&] { post(body, 503); }).get();
    for (auto &slot : agents.slots)
        slot.unlock();
    check(engine.calls == 5);
    auto frames = post(body, 200);
    check(frames.contains("\"usage\":null") && frames.contains("\"finish_reason\":\"length\""));
    check(frames.contains("\"choices\":[]") && frames.ends_with("data: [DONE]\n\n"));
    check(frames.find("[DONE]") == frames.rfind("[DONE]"));
    auto keyed = R"({"messages":[{"role":"user","content":"a"}],"prompt_cache_key":"abc","max_tokens":1})";
    post(keyed, 200);
    check(agents.keys[0] == "abc");
    engine.fail_next = true;
    post(keyed, 500);
    check(agents.keys[0].empty() && agents.in_flight == 0);
    engine.fail_next = true;
    auto failure = post(body, 200);
    check(failure.contains("\"error\"") && failure.ends_with("data: [DONE]\n\n"));
    check(failure.find("[DONE]") == failure.rfind("[DONE]"));
    const std::string job =
        R"({"model":"Qwen4-35B-A3B","input":"hello","stream":true,"background":true,"max_output_tokens":1})";
    auto live = wire("POST /v1/responses HTTP/1.1\r\nContent-Length: " + std::to_string(job.size()) +
                         "\r\n\r\n" + job,
                     200);
    auto start = live.find("data: ") + 6;
    auto first_event = json::parse(live.substr(start, live.find("\n", start) - start));
    auto id = std::string(first_event.as_object().at("response").as_object().at("id").as_string());
    auto replay = wire("GET /v1/responses/" + id + "?stream=true HTTP/1.1\r\n\r\n", 200);
    check(live == replay && live.contains("event: response.incomplete") && !live.contains("[DONE]"));
    {
        int pair[2];
        check(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair));
        net::io_context io;
        tcp::socket peer(io, tcp::v4(), pair[0]);
        Exchange exchange(io, std::move(peer), text, Clock::now());
        ::close(pair[1]);
        check(exchange.peer_gone());
        exchange.responses.emplace();
        exchange.responses->background = true;
        check(!exchange.peer_gone());
    }
    std::cout << "handler passed: fake dispatch, admission, errors, Chat SSE, Responses replay, disconnect\n";
}
