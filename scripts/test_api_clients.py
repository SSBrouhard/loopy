#!/usr/bin/env python3
"""Check the local server with the official OpenAI and Anthropic Python clients."""

import argparse
import os

import anthropic
import openai


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="local Loopy port")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    key = os.environ.get("LOOPY_API_KEY") or "not-needed"
    client = openai.OpenAI(base_url=base + "/v1", api_key=key, max_retries=0)
    claude = anthropic.Anthropic(base_url=base, api_key=key, max_retries=0)
    model = client.models.list().data[0].id
    assert client.models.retrieve(model).id == model
    print(f"Checking {model} with openai {openai.__version__} and anthropic {anthropic.__version__}")

    messages = [{"role": "user", "content": "What is 7 times 8? Reply with just the number."}]
    for endpoint, payload in [
        (client.chat.completions, {"messages": messages, "max_completion_tokens": 16}),
        (client.completions, {"prompt": "Seven times eight is", "max_tokens": 16}),
    ]:
        reply = endpoint.create(model=model, temperature=0, **payload)
        assert reply.model == model and reply._request_id
        assert reply.choices[0].finish_reason and reply.usage.prompt_tokens > 0
        with endpoint.create(
            model=model, temperature=0, stream=True, stream_options={"include_usage": True}, **payload
        ) as stream:
            chunks = list(stream)
        assert chunks[-2].choices[0].finish_reason
        assert chunks[-1].choices == [] and all(chunk.usage is None for chunk in chunks[:-1])
        assert chunks[-1].usage.prompt_tokens == reply.usage.prompt_tokens
        assert chunks[-1].usage.total_tokens == (
            chunks[-1].usage.prompt_tokens + chunks[-1].usage.completion_tokens
        )
        print(f"{reply.object} JSON and streaming passed")

    msg = claude.messages.create(model=model, messages=messages, max_tokens=16)
    assert msg._request_id and msg.stop_reason and msg.usage.input_tokens > 0
    with claude.messages.stream(
        model=model, messages=messages, max_tokens=16
    ) as stream:
        streamed = stream.get_final_message()
    assert streamed.stop_reason and streamed.usage.input_tokens == msg.usage.input_tokens
    print("Anthropic Messages JSON and streaming passed")

    try:
        client.completions.create(model=model, prompt=["first", "second"], max_tokens=1)
    except openai.BadRequestError as error:
        assert error.param == "prompt" and error.code == "unsupported_batch" and error.request_id
    else:
        raise AssertionError("Multiple prompts were silently accepted")

    try:
        claude.messages.create(model=model + "-missing", messages=messages, max_tokens=1)
    except anthropic.NotFoundError as error:
        assert error.request_id and error.response.json()["request_id"] == error.request_id
    else:
        raise AssertionError("Unknown model was silently accepted")
    print("SDK error handling passed")


if __name__ == "__main__":
    main()
