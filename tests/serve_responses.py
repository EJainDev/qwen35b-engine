"""Exercise the real OpenAI SDK against the local Responses endpoint."""
import json
import time

from openai import BadRequestError, NotFoundError
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import TypeAdapter


def exercise_responses(client, model, image):
    api = client.responses
    base = dict(model=model, temperature=0, reasoning={"effort": "none"}, max_output_tokens=48)
    prompt = "What is the capital of France? Answer in one word."
    args = dict(**base, input=prompt, instructions="Answer concisely.", metadata={"test": "SDK"})
    first = api.create(**args)
    Response.model_validate(first.to_dict())
    assert first.status == "completed" and "Paris" in first.output_text, first
    assert first.metadata == args["metadata"]
    assert first.usage.total_tokens == first.usage.input_tokens + first.usage.output_tokens
    assert api.input_tokens.count(model=model, input=prompt, instructions=args["instructions"],
                                  reasoning=base["reasoning"]).input_tokens == first.usage.input_tokens
    assert api.retrieve(first.id).to_dict() == first.to_dict()
    with api.stream(**args, store=False) as stream:
        events = list(stream)
        last = stream.get_final_response()
    assert last.output_text == first.output_text
    assert last.usage.input_tokens_details.cached_tokens == first.usage.input_tokens
    assert [e.sequence_number for e in events] == list(range(len(events)))
    assert [e.type for e in events[:4]] == ["response.created", "response.in_progress",
                                            "response.output_item.added", "response.content_part.added"]
    assert [e.type for e in events[-4:]] == ["response.output_text.done", "response.content_part.done",
                                             "response.output_item.done", "response.completed"]
    assert "".join(e.delta for e in events if e.type == "response.output_text.delta") == first.output_text
    try:
        api.retrieve(last.id)
    except NotFoundError:
        pass
    else:
        raise AssertionError("store=false persisted")
    follow = api.create(**base, previous_response_id=first.id, input="Which country is that in?")
    assert follow.instructions is None and "France" in follow.output_text, follow
    items = api.input_items.list(follow.id, order="asc", limit=1)
    assert items.has_next_page() and items.data[0].content[0].text == prompt
    assert items.get_next_page().data[0].content[0].text == first.output_text
    compact = api.compact(model=model, input=[{"role": "user", "content": "My project code is MARIGOLD."},
                                               {"role": "assistant", "content": "I will remember MARIGOLD."}])
    assert compact.object == "response.compaction" and compact.output[0].encrypted_content
    recalled = api.create(**base, input=[*compact.output, {"role": "user", "content": "What is my project code?"}])
    assert "MARIGOLD" in recalled.output_text.upper(), recalled
    api.delete(first.id)
    try:
        api.retrieve(first.id)
    except NotFoundError:
        pass
    else:
        raise AssertionError("deleted response persisted")
    print("Responses SDK text, streaming, count, cache, storage, pagination and continuation", flush=True)
    adapter = TypeAdapter(ResponseStreamEvent)
    def checked(**options):
        events = list(api.create(**options, stream=True))
        for event in events:
            adapter.validate_python(event.to_dict())
        assert [e.sequence_number for e in events] == list(range(len(events)))
        return events
    short = checked(**dict(args, max_output_tokens=1, input="List numbers from 1 to 100."))
    assert short[-1].type == "response.incomplete"
    assert short[-1].response.incomplete_details.reason == "max_output_tokens"
    scored = checked(**args, include=["message.output_text.logprobs"], top_logprobs=3,
                     stream_options={"include_obfuscation": False})
    deltas = [e for e in scored if e.type == "response.output_text.delta"]
    assert all(not getattr(e, "obfuscation", None) for e in deltas)
    probabilities = scored[-1].response.output[0].content[0].logprobs
    assert probabilities and len(probabilities) == sum(len(e.logprobs) for e in deltas)
    assert all(p.logprob <= 0 and len(p.top_logprobs) == 3 for p in probabilities)
    assert bytes(b for p in probabilities for b in p.bytes).decode() == scored[-1].response.output_text
    thinking = checked(**dict(args, reasoning={"effort": "high", "summary": "auto"}, store=False,
                              include=["reasoning.encrypted_content"],
                              input="What is 2+2?", max_output_tokens=256))
    assert thinking[-1].response.usage.output_tokens_details.reasoning_tokens > 0
    assert any(e.type == "response.reasoning_summary_text.delta" for e in thinking)
    history = thinking[-1].response.output
    assert history[0].encrypted_content
    replay = [{"role": "user", "content": "What is 2+2?"}, *history, {"role": "user", "content": "And plus one?"}]
    assert api.input_tokens.count(model=model, input=replay).input_tokens > 0
    history[0].encrypted_content = "xxxx" + history[0].encrypted_content[4:]
    try:
        api.input_tokens.count(model=model, input=replay)
    except BadRequestError:
        pass
    else:
        raise AssertionError("accepted modified ciphertext")
    tool = {"type": "function", "name": "get_weather", "description": "Look up current weather in a city.",
            "strict": True, "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                           "required": ["city"], "additionalProperties": False}}
    weather = dict(base, tools=[tool], input="Use get_weather to check the weather in Paris.",
                   tool_choice={"type": "function", "name": "get_weather"}, parallel_tool_calls=False,
                   max_output_tokens=128)
    events = checked(**weather)
    result = events[-1].response
    assert result.status == "completed", result
    call, = [item for item in result.output if item.type == "function_call"]
    assert call.call_id != call.id and call.name == tool["name"]
    assert call.arguments == "".join(e.delta for e in events if e.type == "response.function_call_arguments.delta")
    assert json.loads(call.arguments) == {"city": "Paris"}
    output = {"type": "function_call_output", "call_id": call.call_id,
              "output": [{"type": "input_text", "text": '{"temperature_c": 17}'}]}
    for options in [dict(input=[output], previous_response_id=result.id),
                    dict(input=[{"role": "user", "content": weather["input"]}, *result.output, output])]:
        answer = api.create(**base, tools=[tool], **options)
        assert "17" in answer.output_text, answer
    pair = api.create(**dict(weather, tool_choice="required", parallel_tool_calls=True, max_output_tokens=512,
                             reasoning={"effort": "high"},
                             input="Call get_weather twice, for Paris and Tokyo, in parallel."))
    calls = [item for item in pair.output if item.type == "function_call"]
    assert len(calls) == 2 and len({item.call_id for item in calls}) == 2, pair
    results = [{"type": "function_call_output", "call_id": item.call_id, "output": "sunny"}
               for item in reversed(calls)]
    assert api.input_tokens.count(model=model, previous_response_id=pair.id, input=results).input_tokens > 0
    print("Responses SDK truncation, reasoning, tool events and both replay paths", flush=True)
    custom = {"type": "custom", "name": "echo_text", "description": "Echo the exact input text."}
    events = checked(**dict(weather, tools=[custom], input="Use echo_text with the input hello.",
                            tool_choice={"type": "allowed_tools", "mode": "required",
                                         "tools": [{"type": "custom", "name": "echo_text"}]}))
    custom_call, = [e.item for e in events if e.type == "response.output_item.done"
                    and e.item.type == "custom_tool_call"]
    assert custom_call.input.strip() == "hello", custom_call
    assert api.input_tokens.count(model=model, previous_response_id=events[-1].response.id,
                                  input=[{"type": "custom_tool_call_output", "call_id": custom_call.call_id,
                                          "output": "hello"}]).input_tokens > 0
    with api.create(**args, background=True, stream=True) as job_stream:
        created = next(job_stream)
        assert created.type == "response.created"
    resumed = list(api.retrieve(created.response.id, stream=True, starting_after=created.sequence_number))
    assert resumed[0].sequence_number == 1 and resumed[-1].type == "response.completed"
    assert "Paris" in resumed[-1].response.output_text
    print("Responses SDK encrypted reasoning, allowed custom tools and stream resumption", flush=True)
    schema = {"type": "object", "properties": {"city": {"type": "string"}},
              "required": ["city"], "additionalProperties": False}
    structured = api.create(**base, input=prompt, text={"format": {"name": "city", "type": "json_schema",
                                                                  "strict": True, "schema": schema}})
    assert structured.status == "completed" and json.loads(structured.output_text)["city"] == "Paris", structured
    vision = api.create(**base, input=[{"role": "user", "content": [
        {"type": "input_image", "image_url": image, "detail": "auto"},
        {"type": "input_text", "text": "What color is this image? Answer in one word."}]}])
    assert "red" in vision.output_text.lower(), vision
    for bad in [dict(input=[output]), dict(max_output_tokens=0), dict(input=[{"type": "unknown"}]),
                dict(tool_choice="required"), dict(input=[{"role": "user"}]), dict(background=True, store=False),
                dict(tools=[{"type": "web_search"}]), dict(extra_body={"bogus": 1})]:
        try:
            api.create(**dict(args, stream=True, **bad))
        except BadRequestError:
            pass
        else:
            raise AssertionError(bad)
    job = api.create(**args, background=True)
    for _ in range(100):
        job = api.retrieve(job.id)
        if job.status != "in_progress":
            break
        time.sleep(.1)
    assert job.status == "completed" and "Paris" in job.output_text
    job = api.create(**dict(args, background=True, input="Count from 1 to 500.", max_output_tokens=512))
    assert api.cancel(job.id).status == "cancelled"
    assert api.retrieve(job.id).status == "cancelled"
    print("Responses SDK structured text, vision, errors, background and cancel", flush=True)
