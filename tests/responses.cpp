#include "../src/responses.hpp"
#include "../src/response_schema.hpp"
#include <boost/json/src.hpp>
#include <iostream>
#include <future>

using namespace boost::json;
using qwen35b::Responses;

void expect(bool condition) {
    if (!condition) throw std::runtime_error("unexpected Responses result");
}

int main() try {
    auto schema = parse(R"({
      "type":"object","$defs":{"city":{"type":"string","enum":["Paris","Tokyo"]}},
      "properties":{"cities":{"type":"array","items":{"$ref":"#/$defs/city"},"minItems":1}},
      "required":["cities"],"additionalProperties":false
    })").as_object();
    qwen35b::check_schema(schema);
    expect(qwen35b::matches_schema(schema,parse(R"({"cities":["Paris"]})")));
    for (auto bad : {R"({"cities":[]})", R"({"cities":["Berlin"]})", R"({"cities":["Tokyo"],"x":1})", "{}"})
        expect(!qwen35b::matches_schema(schema,parse(bad)));

    Responses response;
    array events;
    response.emit = [&](const object & event) { events.push_back(event); };
    auto request = parse(R"({"model":"local","input":[
        {"role":"developer","content":"answer briefly"},
        {"role":"user","content":"first"},
        {"role":"assistant","content":"answer"},
        {"role":"user","content":"next"}],
        "stream":true,"stream_options":{"include_obfuscation":false},
        "instructions":"use JSON","truncation":"auto","text":{"format":{"type":"json_object"}}})").as_object();
    auto chat = response.prepare(request,"local",1,false);
    auto & messages = chat.at("messages").as_array();
    const std::size_t offsets[] = {0,5,10,15,20,25};
    expect(response.truncate(messages,offsets,8));
    expect(messages.size() == 4 && messages.back().as_object().at("content") == "next");
    response.begin();
    response.piece(false,"bad json");
    response.finish(false,10,0,10,2);
    expect(events.size() == 3 && events.back().as_object().at("type") == "response.failed");
    expect(response.body.at("output").as_array().empty());

    Responses other;
    request.erase("text");
    events.clear();
    other.emit = response.emit;
    other.prepare(request,"local",1,false);
    other.begin();
    other.piece(true,"private");
    other.piece(false,"hello");
    other.finish(true,10,2,8,3);
    expect(serialize(events).find("private") == std::string::npos);
    expect(serialize(events).find("obfuscation") == std::string::npos);
    expect(events.back().as_object().at("type") == "response.incomplete");
    auto & output = other.body.at("output").as_array();
    expect(output.front().as_object().at("status") == "completed");
    expect(output.back().as_object().at("status") == "incomplete");
    Responses next;
    array items{object{{"type","item_reference"},{"id",output.back().as_object().at("id")}}};
    auto replay = next.prepare({{"model","local"},{"input",items}},"local",1,false);
    expect(replay.at("messages").as_array().front().as_object().at("role") == "assistant");
    Responses job;
    auto options = job.prepare({{"model","local"},{"input","test"},{"background",true},
                                {"stream",true},{"cache_prompt",false}},"local",1,false);
    expect(options.at("cache_prompt") == false);
    array live, replayed;
    job.emit = [&](const object & e) { live.push_back(e); };
    job.begin();
    auto job_id = std::string(job.body.at("id").as_string());
    job.piece(false,"partial");
    auto cursor = live.size()-1;
    std::promise<void> connected;
    auto reader = std::async(std::launch::async,[&] {
        std::string terminal;
        Responses::replay(job_id+"?stream=true&starting_after="+std::to_string(cursor),
            [&](auto name,auto) {
                if (name.empty()) connected.set_value();
                else terminal = name;
                return true;
            });
        return terminal;
    });
    connected.get_future().get();
    for (int i=0; i<2; ++i)
        expect(Responses::resource("POST",job_id+"/cancel").at("status") == "cancelled");
    expect(reader.get()=="response.cancelled");
    job.piece(false,"late");
    job.fail("interrupted tool");
    job.finish(false,1,0,0,1);
    Responses::replay(job_id+"?stream=true",[&](auto name,auto data) {
        if (name.empty()) return true;
        auto e = parse(data);
        expect(e.as_object().at("type").as_string()==name);
        expect(e.as_object().at("sequence_number")==replayed.size());
        replayed.push_back(std::move(e));
        return true;
    });
    expect(live==replayed && live.size()==cursor+2);
    expect(live.back().as_object().at("type")=="response.cancelled");
    int resumed=0;
    Responses::replay(job_id+"?stream=true&starting_after="+std::to_string(cursor),
        [&](auto name,auto) { if (!name.empty()) ++resumed; return true; });
    expect(resumed==1);
    expect(Responses::resource("GET",job_id).at("status")=="cancelled");
    Responses background;
    background.prepare({{"model","local"},{"input","original"},{"background",true}},"local",1,false);
    background.begin();
    const auto id = std::string(background.body.at("id").as_string());
    const auto page = Responses::resource("GET",id+"/input_items");
    expect(page.at("data").as_array().front().as_object().at("content").as_array().front()
            .as_object().at("text") == "original");
    background.piece(false,"first answer");
    background.finish(false,10,0,10,2);
    expect(Responses::resource("GET",id).at("status") == "completed");
    expect(page == Responses::resource("GET",id+"/input_items"));
    Responses follow;
    auto continued = follow.prepare({{"model","local"},{"previous_response_id",id},{"store",false},
                                    {"input","again"}},"local",2,false);
    expect(continued.at("messages").as_array().size() == 3);
    expect(continued.at("messages").as_array().back().as_object().at("content") == "again");
    expect(Responses::resource("DELETE",id).at("deleted") == true);
    std::cout << "Responses schemas, truncation, failure, privacy, replay and incomplete events passed\n";
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
