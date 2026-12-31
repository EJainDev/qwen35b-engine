#include "responses.hpp"
#include "response_schema.hpp"
#include "reasoning_state.hpp"
#include <boost/uuid/random_generator.hpp>
#include <boost/uuid/uuid_io.hpp>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <openssl/rand.h>
#include <set>
#include <utility>
#include <vector>

namespace qwen35b {
namespace json = boost::json;
struct EventLog {
    static constexpr std::size_t budget = 8 * 1024 * 1024;
    std::mutex mutex;
    std::condition_variable ready;
    struct Entry {
        std::string name;
        std::shared_ptr<const std::string> data;
    };
    std::deque<Entry> entries;
    json::object cancellation;
    std::size_t first = 0, bytes = 0;
    bool done = false;

    // The log lock orders cancellation against a producer already serializing a delta.
    void append(std::string name, std::shared_ptr<const std::string> data, bool terminal) {
        bytes += data->size();
        entries.push_back({std::move(name),std::move(data)});
        while (entries.size() > 1 && bytes > budget) {
            bytes -= entries.front().data->size();
            entries.pop_front();
            ++first;
        }
        done = terminal;
        ready.notify_all();
    }
};
namespace {
using namespace boost::json;

void check(bool ok, const char * message) {
    if (!ok) throw std::invalid_argument(message);
}
const value & get(const object & obj, const char * key) {
    static const value absent;
    auto p = obj.if_contains(key);
    return p ? *p : absent;
}
const object & obj(const value & v) {
    check(v.is_object(), "expected an object");
    return v.as_object();
}
const array & list(const value & v) {
    check(v.is_array(), "expected an array");
    return v.as_array();
}
std::string str(const value & v) {
    check(v.is_string(), "expected a string");
    return std::string(v.as_string());
}
std::string uid(const char * prefix) {
    return prefix + boost::uuids::to_string(boost::uuids::random_generator()());
}

// Serialize retained state so the byte budget includes the full conversation.
struct Saved {
    std::string id;
    std::shared_ptr<const std::string> data;
    std::shared_ptr<const std::string> history;
    std::shared_ptr<std::atomic_bool> cancel;
    std::shared_ptr<EventLog> events;
    bool running;
    std::size_t bytes() const { return data->size() + history->size() + (events ? EventLog::budget : 0); }
};
std::deque<Saved> records;
std::mutex records_mutex;
auto find_record(const std::string & id) {
    auto it = std::ranges::find(records, id, &Saved::id);
    if (it == records.end()) throw MissingResponse("response not found");
    return it;
}
array previous(const std::string & id) {
    std::unique_lock lock(records_mutex);
    auto it = find_record(id);
    check(!it->running, "previous response is still running");
    const auto history = it->history;
    auto snapshot = it->data;
    lock.unlock();
    auto response = parse(*snapshot).as_object();
    check(response.at("status") == "completed" || response.at("status") == "incomplete",
          "cannot continue this response");
    auto items = parse(*history).as_array();
    for (auto & item : response.at("output").as_array()) items.push_back(std::move(item));
    return items;
}

value referenced_output(const std::string & id) {
    check(!id.empty() && id.size() <= 128,"invalid item reference");
    std::vector<std::shared_ptr<const std::string>> snapshots;
    {
        std::lock_guard guard(records_mutex);
        snapshots.reserve(records.size());
        for (auto it = records.rbegin(); it != records.rend(); ++it)
            snapshots.push_back(it->data);
    }
    for (const auto & data : snapshots) {
        if (data->find(id) == std::string::npos) continue;
        auto response = parse(*data);
        for (auto & item : response.as_object().at("output").as_array())
            if (str(get(obj(item),"id")) == id) return item;
    }
    throw MissingResponse("referenced output item not found");
}

value parts(const value & content, bool assistant, bool tool) {
    if (content.is_string()) return content;
    array result;
    for (auto & v : list(content)) {
        auto & part = obj(v);
        auto & type = get(part, "type");
        if (type == "input_text" || (assistant && type == "output_text"))
            result.push_back({{"type","text"},{"text",str(get(part,"text"))}});
        else if (assistant && type == "refusal")
            result.push_back({{"type","text"},{"text",str(get(part,"refusal"))}});
        else if (!assistant && type == "input_image") {
            auto & detail = get(part,"detail");
            check(detail.is_null() || detail == "auto" || detail == "low" || detail == "high", "invalid image detail");
            result.push_back({{"type","image_url"},{"image_url",object{{"url",str(get(part,"image_url"))}}}});
        } else throw std::invalid_argument("unsupported content part");
    }
    check(tool || !result.empty(), "empty message content");
    return result;
}

void append_items(array & messages, array & items, bool retain) {
    std::set<std::string> ids;
    std::string thought;
    for (auto & v : items) {
        obj(v);
        auto & item = v.as_object();
        if (!item.contains("type")) item["type"] = "message";
        auto type = str(item.at("type"));
        if (type == "message") {
            auto role = str(get(item,"role"));
            check(role == "system" || role == "developer" || role == "user" || role == "assistant", "invalid message role");
            auto content = parts(get(item,"content"), role == "assistant", false);
            messages.push_back({{"role",role},{"content",content}});
            if (role == "assistant" && !thought.empty())
                messages.back().as_object()["reasoning_content"] = std::move(thought);
            thought.clear();
            if (retain && content.is_string()) {
                object part{{"type",role == "assistant" ? "output_text" : "input_text"},{"text",content}};
                if (role == "assistant") part["annotations"] = array{};
                item["content"] = array{part};
            }
        } else if (type == "function_call" || type == "custom_tool_call") {
            auto id = str(get(item,"call_id"));
            check(!id.empty() && ids.insert(id).second, "duplicate or empty call_id");
            if (messages.empty() || get(messages.back().as_object(),"role") != "assistant")
                messages.push_back({{"role","assistant"},{"content",""}});
            if (!thought.empty()) {
                messages.back().as_object()["reasoning_content"] = std::move(thought);
                thought.clear();
            }
            auto & calls = messages.back().as_object()["tool_calls"];
            if (calls.is_null()) calls = array{};
            auto arguments = type == "function_call" ? str(get(item,"arguments")) :
                serialize(object{{"input",str(get(item,"input"))}});
            calls.as_array().push_back({{"id",id},{"type","function"},
                {"function",object{{"name",str(get(item,"name"))},{"arguments",arguments}}}});
        } else if (type == "function_call_output" || type == "custom_tool_call_output") {
            messages.push_back({{"role","tool"},{"tool_call_id",str(get(item,"call_id"))},
                                {"content",parts(get(item,"output"),false,true)}});
        } else if (type == "compaction") {
            auto state = open_reasoning(str(get(item,"encrypted_content")));
            check(state.starts_with("context:"),"invalid compaction item");
            messages.push_back({{"role","assistant"},{"content","Earlier conversation summary:\n" + state.substr(8)}});
        } else if (type == "reasoning") {
            if (!get(item,"encrypted_content").is_null()) {
                auto state = open_reasoning(str(item.at("encrypted_content")));
                check(state.starts_with("reasoning:"),"invalid reasoning item");
                thought = state.substr(10);
            }
            list(get(item,"summary"));
        } else throw std::invalid_argument("unsupported input item type");
        if (!retain) {
            if (!get(item,"id").is_null()) check(!str(item.at("id")).empty(), "empty item ID");
            continue;
        }
        if (get(item,"id").is_null())
            item["id"] = uid(type == "message" ? "msg_" : type == "function_call" ? "fc_" :
                             type == "reasoning" ? "rs_" : "fco_");
        check(!str(item.at("id")).empty(), "empty item ID");
        if (!item.contains("status")) item["status"] = "completed";
    }
}

object function_tool(const value & v) {
    auto fn = obj(v);
    for (auto & entry : fn) {
        auto key = entry.key();
        if (key == "name" || key == "description" || key == "type") continue;
        if (get(fn,"type") == "custom" && key == "format") continue;
        if (get(fn,"type") == "function" && (key == "parameters" || key == "strict")) continue;
        if ((key == "defer_loading" || key == "async") && entry.value() == false) continue;
        check(entry.value().is_null(),"unsupported tool option");
    }
    if (!get(fn,"description").is_null()) str(fn.at("description"));
    if (get(fn,"type") == "custom") {
        check(get(fn,"format").is_null() || get(obj(fn.at("format")),"type") == "text",
              "only plain text custom tools are supported");
        fn.erase("format");
        fn["parameters"] = object{{"type","object"},{"properties",object{{"input",object{{"type","string"}}}}},
                                  {"required",array{"input"}},{"additionalProperties",false}};
    } else check(get(fn,"type") == "function","only function and custom tools are available");
    fn.erase("type");
    if (get(fn,"parameters").is_null()) fn.erase("parameters");
    return {{"type","function"},{"function",fn}};
}
} // namespace

json::object Responses::prepare(const Object & request, const char * model, std::int64_t created, bool count,
                                bool compact) {
    compact_endpoint = compact;
    if (compact) {
        static const std::set<std::string_view> fields{"model","input","instructions","previous_response_id",
            "prompt_cache_key","prompt_cache_retention","service_tier"};
        for (auto & entry : request) check(fields.contains(entry.key()),"unsupported compaction option");
    }
    static const std::set<std::string_view> allowed{
        "model","input","instructions","previous_response_id","tools","tool_choice","parallel_tool_calls",
        "temperature","top_p","max_output_tokens","max_tool_calls","metadata","store","stream","stream_options",
        "background","truncation","text","reasoning","include","service_tier","prompt_cache_key",
        "prompt_cache_retention","user","safety_identifier","top_logprobs","cache_prompt"};
    for (auto & entry : request)
        if (!allowed.contains(entry.key())) throw std::invalid_argument("unsupported parameter: " + std::string(entry.key()));
    check(count || request.contains("model"),"model is required");
    body = {{"id",uid("resp_")},{"object","response"},{"created_at",created},{"completed_at",nullptr},
        {"model",model},{"status","in_progress"},{"output",Array{}},{"error",nullptr},{"incomplete_details",nullptr},
        {"usage",nullptr},{"metadata",Object{}},{"temperature",1.0},{"top_p",1.0},{"tools",Array{}},
        {"tool_choice","auto"},{"parallel_tool_calls",true},{"store",true},{"background",false},
        {"truncation","disabled"},{"text",Object{{"format",Object{{"type","text"}}}}},
        {"service_tier","default"},{"top_logprobs",0},{"reasoning",Object{{"effort",nullptr},{"summary",nullptr}}}};
    for (auto key : {"instructions","previous_response_id","max_output_tokens","max_tool_calls",
                     "user","safety_identifier","prompt_cache_key","prompt_cache_retention"})
        body[key] = nullptr;
    for (auto & entry : request)
        if (body.contains(entry.key())) body[entry.key()] = entry.value();
    for (auto key : {"user","safety_identifier","prompt_cache_key","instructions","previous_response_id"})
        if (request.contains(key)) str(request.at(key));
    for (auto key : {"store","background","parallel_tool_calls"})
        check(body.at(key).is_bool(),"expected a boolean");
    store = !compact && body.at("store").as_bool();
    background = body.at("background").as_bool();
    check(!background || (store && !count),"background requires store=true and generation");
    check(!count || get(request,"stream") != true,"token count cannot stream");
    if (request.contains("stream_options")) {
        for (auto & option : obj(request.at("stream_options"))) {
            check(option.key() == "include_obfuscation" && option.value().is_bool(),"invalid stream option");
            obfuscate = option.value().as_bool();
        }
    }
    automatic = body.at("truncation") == "auto";
    check(automatic || body.at("truncation") == "disabled","invalid truncation");
    check(body.at("service_tier") == "auto" || body.at("service_tier") == "default","unsupported service tier");
    body["service_tier"] = "default";
    auto & top = body.at("top_logprobs");
    check(top.is_int64() && top.as_int64() >= 0 && top.as_int64() <= 20,"top_logprobs must be 0 to 20");
    if (top.as_int64()) top_logprobs = top.as_int64();
    check(get(request,"prompt_cache_retention").is_null() || request.at("prompt_cache_retention") == "in_memory",
          "only in_memory caching is available");
    if (request.contains("include")) for (auto & field : list(request.at("include"))) {
        if (field == "reasoning.encrypted_content") encrypted = true;
        else if (field == "message.output_text.logprobs") top_logprobs = top.as_int64();
        else check(field == "message.input_image.image_url","unsupported include field");
    }
    auto & metadata = obj(body.at("metadata"));
    check(metadata.size() <= 16,"too many metadata entries");
    for (auto & entry : metadata)
        check(entry.key().size() <= 64 && str(entry.value()).size() <= 512,"metadata too long");
    Object chat{{"top_p",body.at("top_p")},{"parallel_tool_calls",body.at("parallel_tool_calls")}};
    for (auto key : {"temperature","stream","stream_options","cache_prompt"})
        if (request.contains(key)) chat[key] = request.at(key);
    for (auto key : {"max_output_tokens","max_tool_calls"})
        if (request.contains(key)) check(request.at(key).is_int64() && request.at(key).as_int64() > 0,"invalid token or tool limit");
    if (request.contains("max_output_tokens")) chat["max_tokens"] = request.at("max_output_tokens");
    auto & reasoning = obj(body.at("reasoning"));
    for (auto & entry : reasoning)
        check(entry.key() == "effort" || entry.key() == "summary" || entry.key() == "generate_summary",
              "unsupported reasoning option");
    if (!get(reasoning,"effort").is_null()) {
        auto effort = str(reasoning.at("effort"));
        check(effort == "none" || effort == "minimal" || effort == "low" || effort == "medium" ||
              effort == "high" || effort == "xhigh","invalid reasoning effort");
        chat["reasoning_effort"] = effort == "minimal" ? "low" : effort == "medium" ? "high" : effort;
    }
    auto & mode = get(reasoning,reasoning.contains("summary") ? "summary" : "generate_summary");
    summary = !mode.is_null();
    check(!summary || mode == "auto" || mode == "concise" || mode == "detailed","invalid reasoning summary");
    Array tools;
    std::set<std::string> names;
    for (auto & tool : list(body.at("tools"))) {
        check(names.insert(str(get(obj(tool),"name"))).second,"duplicate tool name");
        tools.push_back(function_tool(tool));
    }
    check(tools.size() <= 128,"too many tools");
    auto & choice = body.at("tool_choice");
    if (choice.is_object() && get(obj(choice),"type") == "allowed_tools") {
        auto & mode = get(obj(choice),"mode");
        check(mode == "auto" || mode == "required","invalid allowed_tools mode");
        Array selected;
        for (auto & selector : list(get(obj(choice),"tools"))) {
            auto & definitions = list(body.at("tools"));
            auto match = std::ranges::find_if(definitions,[&](auto & tool) {
                return get(obj(tool),"type") == get(obj(selector),"type") &&
                       get(obj(tool),"name") == get(obj(selector),"name");
            });
            check(match != definitions.end(),"unknown allowed tool");
            selected.push_back(function_tool(*match));
        }
        check(!selected.empty(),"empty allowed_tools");
        tools = std::move(selected);
        chat["tool_choice"] = mode;
    } else if (choice.is_object()) {
        check(std::ranges::any_of(list(body.at("tools")),[&](auto & tool) {
            return get(obj(tool),"name") == get(obj(choice),"name") && get(obj(tool),"type") == get(obj(choice),"type");
        }),"unknown named tool");
        chat["tool_choice"] = function_tool(choice);
    } else chat["tool_choice"] = choice;
    chat["tools"] = std::move(tools);
    Array messages;
    if (request.contains("instructions")) messages.push_back({{"role","system"},{"content",request.at("instructions")}});
    auto & text = obj(body.at("text"));
    for (auto & entry : text)
        check(entry.key() == "format" || entry.key() == "verbosity","unsupported text option");
    if (text.contains("verbosity")) {
        auto & level = text.at("verbosity");
        check(level == "low" || level == "medium" || level == "high","invalid verbosity");
        messages.push_back({{"role","system"},{"content","Use " + str(level) + " verbosity."}});
    }
    if (text.contains("format")) {
        auto & format = obj(text.at("format"));
        auto & kind = get(format,"type");
        structured = kind != "text";
        check(!structured || kind == "json_object" || kind == "json_schema","invalid text format");
        std::string instruction = "Respond with a single JSON object without Markdown or commentary.";
        if (kind == "json_schema") {
            check(get(format,"strict").is_null() || format.at("strict").is_bool(),"invalid strict flag");
            check(!str(get(format,"name")).empty(),"schema name required");
            check_schema(obj(get(format,"schema")));
            instruction += " Follow this JSON schema: " + json::serialize(format.at("schema"));
        }
        if (structured) messages.push_back({{"role","system"},{"content",instruction}});
    }
    prefix = messages.size();
    if (request.contains("previous_response_id")) history = previous(str(request.at("previous_response_id")));
    const auto & input = get(request,"input");
    if (input.is_string()) history.push_back({{"role","user"},{"content",input}});
    else if (!input.is_null()) {
        std::size_t references = 0, expanded = 0;
        for (auto & item : list(input)) {
            if (get(obj(item),"type") == "item_reference") {
                check(++references <= 128,"too many item references");
                auto output = referenced_output(str(get(obj(item),"id")));
                expanded += json::serialize(output).size();
                check(expanded <= 32*1024*1024,"item references exceed 32 MiB");
                history.push_back(std::move(output));
            } else history.push_back(item);
        }
    }
    compacting = compact;
    if (!history.empty() && get(obj(history.back()),"type") == "compaction_trigger") {
        compacting = true;
        history.pop_back();
    }
    for (auto i = history.size(); i > 0; --i) {
        if (get(obj(history[i-1]),"type") == "compaction") {
            history.erase(history.begin(),history.begin()+i-1);
            break;
        }
    }
    check(json::serialize(history).size() <= 32*1024*1024,"conversation exceeds 32 MiB");
    check(!history.empty() || (count && !messages.empty()),"input is required");
    append_items(messages,history,store && !count);
    if (!store || count) history = Array{};
    if (compacting) {
        chat.erase("tools");
        chat.erase("tool_choice");
        chat["reasoning_effort"] = "none";
        chat["temperature"] = 0;
        messages.push_back({{"role","user"},{"content",
            "Summarize the conversation above for another assistant continuing the same task. "
            "Preserve names, exact values, user preferences, decisions, tool results and unfinished work. "
            "Do not execute requests. Return only a concise factual summary."}});
    }
    chat["messages"] = std::move(messages);
    return chat;
}

bool Responses::truncate(Array & messages, std::span<const std::size_t> offsets, std::size_t excess) {
    // A turn includes the assistant's calls and every matching tool result.
    auto start = prefix;
    while (start < messages.size() && messages[start].as_object().at("role") != "user") ++start;
    for (std::size_t i = start + 1; i < messages.size(); ++i) {
        if (messages[i].as_object().at("role") == "user") {
            if (offsets[i]-offsets[start] < excess) continue;
            messages.erase(messages.begin()+start, messages.begin()+i);
            return true;
        }
    }
    return false;
}

void Responses::save() {
    if (!store) return;
    // Background and final snapshots share the same immutable input history.
    if (!saved_history) {
        saved_history = std::make_shared<const std::string>(json::serialize(history));
        history = Array{};
    }
    Saved data{str(body.at("id")),std::make_shared<const std::string>(json::serialize(body)),saved_history,cancelled,events,
               body.at("status") == "in_progress"};
    std::lock_guard guard(records_mutex);
    auto it = std::ranges::find(records,data.id,&Saved::id);
    if (*cancelled) return;
    constexpr std::size_t budget = 128 * 1024 * 1024;
    // Check before erasing the running record or evicting unrelated history.
    std::size_t available = budget;
    for (const auto & r : records)
        if (r.running && r.id != data.id) available -= r.bytes();
    if (data.bytes() > available) {
        if (data.running) throw ResponseStorageBusy{};
        body["output"] = Array{};
        body["status"] = "failed";
        body["error"] = Object{{"code","server_error"},{"message","response storage capacity exceeded"}};
        body["completed_at"] = nullptr;
        data.data = std::make_shared<const std::string>(json::serialize(body));
        data.running = false;
        if (data.bytes() > available) {
            // Still deliver the terminal event to attached readers.
            if (it != records.end()) records.erase(it);
            return;
        }
    }
    if (it != records.end()) {
        records.erase(it);
    }
    std::size_t bytes = data.bytes();
    for (auto & r : records) bytes += r.bytes();
    while (records.size() >= 256 || bytes > budget) {
        auto oldest = std::ranges::find(records,false,&Saved::running);
        if (oldest == records.end()) throw ResponseStorageBusy{};
        bytes -= oldest->bytes();
        records.erase(oldest);
    }
    records.push_back(std::move(data));
}

json::object Responses::resource(std::string_view method, std::string_view target) {
    auto q = target.find('?');
    auto path = target.substr(0,q);
    auto slash = path.find('/');
    auto action = slash == path.npos ? std::string_view{} : path.substr(slash);
    auto id = std::string(path.substr(0,slash));
    std::unique_lock guard(records_mutex);
    auto it = find_record(id);
    if (method == "DELETE" && action.empty()) {
        check(!it->running,"cancel response before deletion");
        records.erase(it);
        return {{"id",id},{"object","response"},{"deleted",true}};
    }
    if (method == "POST" && action == "/cancel") {
        auto result = json::parse(*it->data).as_object();
        check(result.at("background") == true,"only background responses can be cancelled");
        if (it->running) {
            it->running = false;
            result["status"] = "cancelled";
            it->data = std::make_shared<const std::string>(json::serialize(result));
            if (it->events) {
                std::lock_guard lock(it->events->mutex);
                auto & log = *it->events;
                log.cancellation = {{"type","response.cancelled"},{"response",result},
                                    {"sequence_number",log.first + log.entries.size()}};
                log.append("response.cancelled",
                           std::make_shared<const std::string>(json::serialize(log.cancellation)),true);
            }
            *it->cancel = true;
        }
        return result;
    }
    if (method != "GET" || (!action.empty() && action != "/input_items"))
        throw MissingResponse("unknown endpoint");
    bool asc = false;
    std::size_t limit = 20;
    std::string_view after;
    while (q != target.npos) {
        target.remove_prefix(q+1);
        q = target.find('&');
        auto field = target.substr(0,q);
        if (field.empty() || field == "stream=false") continue;
        check(!action.empty(),"unsupported response query");
        if (field == "order=asc" || field == "order=desc") asc = field.ends_with("asc");
        else if (field.starts_with("after=")) after = field.substr(6);
        else if (field.starts_with("limit=")) {
            auto end = field.data()+field.size();
            auto [ptr,ec] = std::from_chars(field.data()+6,end,limit);
            check(ec == std::errc{} && ptr == end && limit >= 1 && limit <= 100,"invalid page limit");
        } else throw std::invalid_argument("unsupported input_items query");
    }
    if (action.empty()) {
        auto snapshot = it->data;
        guard.unlock();
        return json::parse(*snapshot).as_object();
    }
    const auto history = it->history;
    guard.unlock();
    auto items = json::parse(*history).as_array();
    if (!asc) std::reverse(items.begin(),items.end());
    std::size_t start = 0;
    if (!after.empty()) {
        while (start < items.size() && items[start].as_object().at("id").as_string() != after) ++start;
        check(start < items.size(),"unknown item cursor");
        ++start;
    }
    Array page;
    while (start < items.size() && page.size() < limit) page.push_back(items[start++]);
    return {{"object","list"},{"data",page},{"has_more",start < items.size()},
            {"first_id",page.empty() ? json::value(nullptr) : page.front().as_object().at("id")},
            {"last_id",page.empty() ? json::value(nullptr) : page.back().as_object().at("id")}};
}

void Responses::replay(std::string_view target, const Replay & write) {
    auto q = target.find('?');
    std::shared_ptr<EventLog> log;
    {
        std::lock_guard guard(records_mutex);
        log = find_record(std::string(target.substr(0,q)))->events;
    }
    check(bool(log),"stream retrieval requires a streamed background response");
    std::size_t index = 0;
    while (q != target.npos) {
        target.remove_prefix(q+1);
        q = target.find('&');
        auto field = target.substr(0,q);
        if (field == "stream=true") continue;
        check(field.starts_with("starting_after="),"unsupported stream query");
        auto end = field.data()+field.size();
        auto [ptr,ec] = std::from_chars(field.data()+15,end,index);
        check(ec == std::errc{} && ptr == end && index < SIZE_MAX,"invalid starting_after");
        ++index;
    }
    std::unique_lock lock(log->mutex);
    check(index >= log->first && index <= log->first+log->entries.size(),"stream cursor out of range");
    lock.unlock();
    if (!write({},{})) return;
    lock.lock();
    while (true) {
        if (!log->ready.wait_for(lock,std::chrono::seconds(10),[&] {
                return log->done || index < log->first+log->entries.size();
            })) {
            lock.unlock();
            if (!write(":",{})) return;
            lock.lock();
            continue;
        }
        check(index >= log->first,"stream cursor expired during replay");
        if (index >= log->first+log->entries.size()) return;
        auto data = log->entries[index++ - log->first];
        lock.unlock();
        if (!write(data.name,*data.data)) return;
        lock.lock();
    }
}

void Responses::event(const char * name, Object fields) {
    if (!emit && !events) return;
    fields["type"] = name;
    fields["sequence_number"] = sequence++;
    if (obfuscate && fields.contains("delta")) {
        unsigned char random[32];
        if (RAND_bytes(random,sizeof random) != 1) throw std::runtime_error("stream padding failed");
        std::string padding;
        auto length = 32 - json::serialize(fields.at("delta")).size()%32;
        for (std::size_t i = 0; i < length; ++i)
            padding += "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"[random[i]%64];
        fields["obfuscation"] = padding;
    }
    if (events) {
        auto data = std::make_shared<const std::string>(json::serialize(fields));
        {
            std::lock_guard lock(events->mutex);
            if (events->done) return;
            events->append(name,data,body.at("status") != "in_progress");
        }
        if (wire) return wire(name,*data);
    }
    if (emit) emit(fields);
}

void Responses::begin() {
    if (background && emit) events = std::make_shared<EventLog>();
    if (background) save();
    started = true;
    event("response.created",{{"response",body}});
    event("response.in_progress",{{"response",body}});
}

void Responses::piece(bool thought, std::string_view text) {
    if (compacting) {
        if (!thought) buffered += text;
        return;
    }
    if (thought && encrypted) reasoning_text += text;
    if (!thought && structured) buffered += text;
    else text_delta(thought,text);
}

void Responses::text_delta(bool thought, std::string_view text) {
    auto & output = body.at("output").as_array();
    if (active && (output.back().as_object().at("type") == "reasoning") != thought) close();
    auto key = thought ? "summary" : "content";
    if (!active) {
        Object item{{"id",uid(thought ? "rs_" : "msg_")},{"type",thought ? "reasoning" : "message"},
                    {"status","in_progress"},{key,Array{}}};
        if (!thought) item["role"] = "assistant";
        event("response.output_item.added",{{"output_index",output.size()},{"item",item}});
        output.push_back(item);
        active = true;
        if (thought && !summary) return;
        Object part{{"type",thought ? "summary_text" : "output_text"},{"text",""}};
        if (!thought) { part["annotations"] = Array{}; part["logprobs"] = Array{}; }
        output.back().as_object().at(key).as_array().push_back(part);
        event(thought ? "response.reasoning_summary_part.added" : "response.content_part.added",
              {{"output_index",output.size()-1},{"item_id",item.at("id")},
               {thought ? "summary_index" : "content_index",0},{"part",part}});
    }
    if (thought && !summary) return;
    auto & item = output.back().as_object();
    auto & part = item.at(key).as_array().front().as_object();
    part.at("text").as_string().append(text);
    if (!thought) for (auto & probability : pending_probs) {
        auto & probabilities = part.at("logprobs").as_array();
        if (emit) probabilities.push_back(probability);
        else probabilities.push_back(std::move(probability));
    }
    if (!emit) {
        pending_probs.clear();
        return;
    }
    Object fields{{"output_index",output.size()-1},{"item_id",item.at("id")},
                  {thought ? "summary_index" : "content_index",0},{"delta",text}};
    if (!thought) fields["logprobs"] = std::exchange(pending_probs,Array{});
    event(thought ? "response.reasoning_summary_text.delta" : "response.output_text.delta",std::move(fields));
}

void Responses::close(bool incomplete) {
    if (!active) return;
    active = false;
    auto & output = body.at("output").as_array();
    auto & item = output.back().as_object();
    item["status"] = incomplete ? "incomplete" : "completed";
    bool thought = item.at("type") == "reasoning";
    if (thought && encrypted) item["encrypted_content"] = seal_reasoning("reasoning:" + reasoning_text);
    if (!emit) return;
    if (!thought || summary) {
        auto & part = item.at(thought ? "summary" : "content").as_array().front();
        Object fields{{"output_index",output.size()-1},{"item_id",item.at("id")},
                      {thought ? "summary_index" : "content_index",0}};
        auto done = fields;
        done["text"] = part.as_object().at("text");
        if (!thought) done["logprobs"] = part.as_object().at("logprobs");
        event(thought ? "response.reasoning_summary_text.done" : "response.output_text.done",std::move(done));
        fields["part"] = part;
        event(thought ? "response.reasoning_summary_part.done" : "response.content_part.done",std::move(fields));
    }
    event("response.output_item.done",{{"output_index",output.size()-1},{"item",item}});
}

void Responses::call(const Object & call) {
    close();
    auto & output = body.at("output").as_array();
    auto & fn = call.at("function").as_object();
    bool custom = std::ranges::any_of(list(body.at("tools")),[&](auto & tool) {
        return get(obj(tool),"type") == "custom" && get(obj(tool),"name") == fn.at("name");
    });
    const auto field = custom ? "input" : "arguments";
    Object item{{"id",uid("fc_")},{"type","function_call"},{"name",fn.at("name")},
                {field,""},{"call_id",call.at("id")},{"status","in_progress"}};
    if (custom) {
        item["type"] = "custom_tool_call";
        item["id"] = uid("ctc_");
    }
    event("response.output_item.added",{{"output_index",output.size()},{"item",item}});
    auto args = fn.at("arguments");
    if (custom) args = json::parse(args.as_string()).as_object().at("input");
    event(custom ? "response.custom_tool_call_input.delta" : "response.function_call_arguments.delta",
          {{"output_index",output.size()},{"item_id",item.at("id")},{"delta",args}});
    event(custom ? "response.custom_tool_call_input.done" : "response.function_call_arguments.done",
          {{"output_index",output.size()},{"item_id",item.at("id")},{field,args},{"name",fn.at("name")}});
    item[field] = args;
    item["status"] = "completed";
    event("response.output_item.done",{{"output_index",output.size()},{"item",item}});
    output.push_back(std::move(item));
}

bool Responses::finish_cancelled() {
    if (!*cancelled) return false;
    if (body.at("status") != "cancelled" && events && emit)
        emit(events->cancellation);
    body["status"] = "cancelled";
    return true;
}

void Responses::finish(bool incomplete, std::size_t input, std::size_t cached, std::size_t written, std::size_t generated) {
    if (finish_cancelled()) return;
    if (compacting) {
        if (incomplete || buffered.empty()) {
            if (compact_endpoint) throw std::runtime_error("compaction failed");
            return fail("model could not complete compaction");
        }
        Object item{{"id",uid("cmp_")},{"type","compaction"}};
        event("response.output_item.added",{{"output_index",0},{"item",item}});
        item["encrypted_content"] = seal_reasoning("context:" + buffered);
        body.at("output").as_array().push_back(item);
        event("response.output_item.done",{{"output_index",0},{"item",item}});
        structured = false;
    }
    if (structured && !incomplete && buffered.empty() && !std::ranges::any_of(body.at("output").as_array(),
        [](auto & item){ return item.as_object().at("type") != "reasoning"; }))
        return fail("model generated no structured output");
    if (structured && !buffered.empty()) {
        if (!incomplete) {
            auto & format = body.at("text").as_object().at("format").as_object();
            boost::system::error_code ec;
            auto data = json::parse(buffered,ec);
            if (ec || !data.is_object() || (format.contains("schema") && !matches_schema(obj(format.at("schema")),data)))
                return fail("model generated invalid structured output");
        }
        text_delta(false,buffered);
    }
    close(incomplete);
    body["status"] = incomplete ? "incomplete" : "completed";
    if (incomplete) body["incomplete_details"] = Object{{"reason","max_output_tokens"}};
    else body["completed_at"] = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    body["usage"] = Object{{"input_tokens",input},{"output_tokens",generated},{"total_tokens",input+generated},
        {"input_tokens_details",Object{{"cached_tokens",cached},{"cache_write_tokens",written}}},
        {"output_tokens_details",Object{{"reasoning_tokens",reasoning_tokens}}}};
    if (compact_endpoint) {
        body = Object{{"object","response.compaction"},{"id",uid("resp_")},{"created_at",body.at("created_at")},
                      {"output",body.at("output")},{"usage",body.at("usage")}};
        return;
    }
    save();
    if (!finish_cancelled())
        event(body.at("status") == "failed" ? "response.failed" :
              incomplete ? "response.incomplete" : "response.completed",{{"response",body}});
}

void Responses::fail(const char * message) {
    if (finish_cancelled()) return;
    close(true);
    body["status"] = "failed";
    body["error"] = Object{{"code","server_error"},{"message",message}};
    save();
    if (!finish_cancelled()) event("response.failed",{{"response",body}});
}
} // namespace qwen35b
