import argparse
import json
import os
import subprocess
import sys

# ↑↑ These imports are all you need. You won't need any new ones.
from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    # ── Parse the -p flag from the command line ──
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # ──────────────────────────────────────────────
    # STEP 1: Initialize the conversation history
    # ──────────────────────────────────────────────
    #
    # Right now the user's prompt is sent inline to the API call below.
    # For the agent loop, you need a persistent list that survives
    # across iterations. Start it here with the user's prompt:
    #
    messages = [{"role": "user", "content": args.p}]
    #
    # Every time Claude responds or a tool runs, you'll append to this list.

    # ──────────────────────────────────────────────
    # STEP 2: The agent loop (replace everything below with a loop)
    # ──────────────────────────────────────────────
    #
    # Currently you make ONE API call, handle ONE tool call, then exit.
    # You need to wrap this in a `while True:` loop that:
    #
    #   1. Calls the API with the full `messages` list (not just the prompt)
    #   2. Appends Claude's response to `messages`
    #   3. If Claude returned tool_calls → execute them, append results to
    #      `messages`, and LOOP BACK to step 1
    #   4. If Claude returned NO tool_calls → print the final answer and break
    #
    # The tools definition stays the same — you just reuse it each iteration.

    # ── Current: single API call ──
    #
    # HINT: In your loop, change `messages=[{"role": "user", "content": args.p}]`
    # to `messages=messages` so you send the full conversation history.
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,  # ← should be `messages=messages`
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "description": "Read and return the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read",
                                }
                            },
                            "required": ["file_path"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write content to a file",
                        "parameters": {
                            "type": "object",
                            "required": ["file_path", "content"],
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to write",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file",
                                },
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "The shell command to execute",
                                },
                            },
                        },
                    },
                },
            ],
        )

        # ── Check we got a response ──
        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        # ──────────────────────────────────────────────
        # STEP 3: Append Claude's response to messages
        # ──────────────────────────────────────────────
        #
        # Before checking for tool calls, you need to save Claude's response
        # into the conversation history. The OpenAI SDK gives you the message
        # object at `chat.choices[0].message`. You can append it directly:
        #
        messages.append(chat.choices[0].message)
        #
        # This preserves tool_calls, content, and all fields the SDK returns.

        # ── Current: check if Claude wants to use a tool ──
        if (
            chat.choices[0].message.tool_calls
            and len(chat.choices[0].message.tool_calls) > 0
        ):
            # ──────────────────────────────────────────────
            # STEP 4: Execute tool calls & append results
            # ──────────────────────────────────────────────
            #
            # Currently you only handle the FIRST tool call and print its result.
            # For the loop you need to:
            #
            #   a. Loop over ALL tool_calls (there could be more than one)
            #   b. Execute each one (read the file, etc.)
            #   c. DO NOT print the result — instead append a tool result message:
            #
            #   d. After appending results, the loop goes back to step 1 (API call)

            for tool_call in chat.choices[0].message.tool_calls:
                if tool_call.function.name == "Read":
                    tool_args = json.loads(tool_call.function.arguments)
                    with open(tool_args["file_path"], "r") as f:
                        file_contents = (
                            f.read()
                        )  # ← DON'T print — append to messages instead
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": file_contents,
                            }
                        )
                elif tool_call.function.name == "Write":
                    tool_args = json.loads(tool_call.function.arguments)
                    with open(tool_args["file_path"], "w") as f:
                        f.write(tool_args["content"])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": "File written successfully",
                        }
                    )
                elif tool_call.function.name == "Bash":
                    tool_args = json.loads(tool_call.function.arguments)
                    result = subprocess.run(
                        tool_args["command"], shell=True, capture_output=True, text=True
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result.stdout + result.stderr,
                        }
                    )

        else:
            # ──────────────────────────────────────────────
            # STEP 5: Claude is done — print final answer
            # ──────────────────────────────────────────────
            #
            # This is the exit condition. Claude responded without tool calls,
            # meaning it has the final answer. Print it and break the loop.
            print(chat.choices[0].message.content)
            break

    # Debug info goes to stderr so it doesn't pollute the test output.
    print("Logs from your program will appear here!", file=sys.stderr)


if __name__ == "__main__":
    main()
