# ─────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────
import argparse        # Parse command-line flags like `-p "my prompt"`
import json            # Parse the JSON strings Claude sends as tool arguments
import os              # Read environment variables (API key, base URL)
import subprocess      # Run shell commands when Claude uses the Bash tool
import sys             # Access stderr for debug logging

from openai import OpenAI   # The OpenAI Python SDK (works with any OpenAI-compatible API)

# ─────────────────────────────────────────────────────
# GLOBAL CONFIG
# ─────────────────────────────────────────────────────
# Read the API key from the environment.
# CodeCrafters sets this automatically in its test environment.
API_KEY = os.getenv("OPENROUTER_API_KEY")

# The API endpoint. We use OpenRouter as a proxy to reach Claude.
# If the env var isn't set, defaults to OpenRouter's URL.
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    # ─────────────────────────────────────────────────────
    # 1. PARSE COMMAND-LINE ARGUMENTS
    # ─────────────────────────────────────────────────────
    # CodeCrafters runs our program like this:
    #   ./your_program.sh -p "Read README.md and tell me the expiry period"
    # We need to extract the string after `-p`.
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", required=True)  # The user's prompt
    args = parser.parse_args()

    # Safety check — fail early if the API key is missing.
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    # Create the API client.
    # Even though we're talking to Claude, we use the OpenAI SDK because
    # OpenRouter speaks the OpenAI-compatible protocol.
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # ─────────────────────────────────────────────────────
    # 2. INITIALIZE THE CONVERSATION HISTORY
    # ─────────────────────────────────────────────────────
    # `messages` is a list that grows over time. It starts with just the
    # user's prompt, and we'll keep appending Claude's replies and tool
    # results to it. This is the "memory" of the agent.
    messages = [{"role": "user", "content": args.p}]

    # ─────────────────────────────────────────────────────
    # 3. THE AGENT LOOP
    # ─────────────────────────────────────────────────────
    # This loop runs until Claude says it's done (no more tool calls).
    # Each iteration:
    #   A) Send the full conversation to Claude
    #   B) Claude responds — either with text OR with tool calls
    #   C) If tool calls → run them, feed results back, repeat
    #   D) If plain text → that's the final answer, print & exit
    while True:

        # ── A) CALL THE API ──────────────────────────────
        # We send Claude the entire conversation so far (user prompt +
        # all previous assistant/tool exchanges) plus the list of tools
        # it's allowed to use.
        response = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,   # ← full conversation history, not just the prompt
            tools=[
                # ── Tool 1: Read ─────────────────────────
                # Tells Claude: "You can call a function named Read that takes a file_path."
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
                # ── Tool 2: Write ────────────────────────
                # Tells Claude: "You can call a function named Write that takes a file_path and content."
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
                # ── Tool 3: Bash ─────────────────────────
                # Tells Claude: "You can call a function named Bash that takes a command string."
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

        # Fail fast if the API returned nothing useful.
        if not response.choices or len(response.choices) == 0:
            raise RuntimeError("no choices in response")

        # ── B) SAVE CLAUDE'S RESPONSE ────────────────────
        # Grab Claude's reply (the first/only choice) and add it to
        # the conversation history. This preserves everything: text
        # content, tool_calls, and metadata.
        assistant_message = response.choices[0].message
        messages.append(assistant_message)

        # ── C) CHECK: DID CLAUDE WANT TO USE A TOOL? ─────
        # Claude sets `tool_calls` to a non-empty list when it wants
        # to call one or more functions. If it's empty/None, we're done.
        if assistant_message.tool_calls and len(assistant_message.tool_calls) > 0:

            # ── D) EXECUTE EACH TOOL CALL ────────────────
            # Claude might request multiple tools in one response.
            # We loop over all of them, run each one, and record the result.
            for tool_call in assistant_message.tool_calls:

                # Parse the JSON argument string Claude sent us.
                # Example: '{"file_path": "README.md"}' → {"file_path": "README.md"}
                tool_args = json.loads(tool_call.function.arguments)

                # Dispatch to the right handler based on the tool name.
                if tool_call.function.name == "Read":
                    # Open the file and read its contents.
                    with open(tool_args["file_path"], "r") as f:
                        file_contents = f.read()
                    # Feed the file contents back to Claude as a tool result.
                    messages.append({
                        "role": "tool",                        # Tells API: "This is a tool response"
                        "tool_call_id": tool_call.id,          # Links back to Claude's original request
                        "content": file_contents,              # The actual file text
                    })

                elif tool_call.function.name == "Write":
                    # Open the file in write mode and write the content.
                    with open(tool_args["file_path"], "w") as f:
                        f.write(tool_args["content"])
                    # Tell Claude it succeeded (no need to echo the content back).
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": "File written successfully",
                    })

                elif tool_call.function.name == "Bash":
                    # Run the shell command.
                    #   shell=True  → lets Claude run pipes, redirects, etc.
                    #   capture_output=True → grab stdout and stderr
                    #   text=True → return strings instead of bytes
                    result = subprocess.run(
                        tool_args["command"],
                        shell=True,
                        capture_output=True,
                        text=True,
                    )
                    # Send both stdout and stderr back to Claude.
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result.stdout + result.stderr,
                    })

            # After processing all tool calls, the loop repeats from the top.
            # Claude now sees the tool results and decides what to do next.

        else:
            # ── E) CLAUDE IS DONE — NO MORE TOOL CALLS ───
            # Claude responded with plain text and no tool_calls.
            # This is the final answer — print it and exit the loop.
            print(assistant_message.content)
            break

    # Debug logging goes to stderr so it doesn't mix with the final answer on stdout.
    print("Agent loop completed.", file=sys.stderr)


if __name__ == "__main__":
    main()
