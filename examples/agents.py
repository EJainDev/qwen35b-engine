"""Send one to four independent tasks to a running local Qwen4 server."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os

from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", help="One quoted task per agent")
    parser.add_argument("--port", default=os.getenv("QWEN35B_PORT", "8080"), type=int)
    parser.add_argument("--follow-up", help="Ask each agent a second question in its own conversation")
    parser.add_argument("--limit", type=int, default=512, help="Output token budget per turn")
    args = parser.parse_args()
    if len(args.tasks) > 4 or args.limit < 1:
        parser.error("provide one to four tasks and a positive output budget")

    with OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="local", timeout=2400) as client:
        def ask(index, task):
            options = dict(model="Qwen4-35B-A3B", extra_headers={"X-Qwen-Agent": str(index)},
                           max_output_tokens=args.limit, reasoning={"effort": "none"})
            reply = client.responses.create(input=task, **options)
            answers = [reply.output_text]
            if args.follow_up:
                reply = client.responses.create(input=args.follow_up, previous_response_id=reply.id, **options)
                answers.append(reply.output_text)
            return answers

        with ThreadPoolExecutor(len(args.tasks)) as pool:
            pending = {pool.submit(ask, i, task): i for i, task in enumerate(args.tasks)}
            for job in as_completed(pending):
                print(f"Agent {pending[job]}", *job.result(), sep="\n\n", end="\n\n", flush=True)


if __name__ == "__main__":
    main()
