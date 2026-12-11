"""Run one model call through the Claude Code CLI, on the user's own subscription.

For local experiments only. The service itself calls the API with a key.

The call sends only our system prompt and our message: no tools, no project
files, no settings, no saved session. Two things still differ from the API
route, so compare replies only with replies from the same route:
- The JSON shape is enforced with a tool call, not with the API's output format.
- The CLI sets its own output limit, so a max_tokens argument has no effect.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# Marks model names in file names and tables, so the two routes never mix.
SUFFIX = "@sub"
_TIMEOUT_SECONDS = 600


def find_cli() -> str:
    """Return the CLI path: CLAUDE_CLI, or the newest one in the VS Code extension."""
    override = os.environ.get("CLAUDE_CLI")
    if override:
        return override
    found = list(Path.home().glob(".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude*"))
    if not found:
        raise RuntimeError("Claude Code CLI not found. Set CLAUDE_CLI to its path.")
    return str(max(found, key=lambda path: path.stat().st_mtime))


def complete_json_with_usage(messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, dict[str, int]]:
    """Drop-in for app.llm.complete_json_with_usage. Expects one system and one user message."""
    (system,), (user,) = (
        [m["content"] for m in messages if m["role"] == role] for role in ("system", "user")
    )
    # Without these variables the CLI uses the saved subscription sign-in, never an
    # API key, and does not take settings from a Claude Code session it runs in.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC"))}
    with tempfile.TemporaryDirectory() as folder:
        system_file = Path(folder, "system.txt")
        system_file.write_text(system, encoding="utf-8")
        command = [
            find_cli(), "--print", "--output-format", "json",
            "--model", kwargs["model"].split("/")[-1],
            "--effort", kwargs.get("reasoning_effort", "low"),
            "--system-prompt-file", str(system_file),
            "--json-schema", json.dumps(kwargs["response_format"]["json_schema"]["schema"]),
            "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
        ]  # fmt: skip
        done = subprocess.run(
            command, input=user, capture_output=True, encoding="utf-8",
            cwd=folder, env=env, timeout=_TIMEOUT_SECONDS,
        )  # fmt: skip
    try:
        result = json.loads(done.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"CLI exit {done.returncode}: {(done.stderr or done.stdout)[:300]}") from None
    if result.get("is_error") or not result.get("structured_output"):
        raise RuntimeError(f"CLI: {result.get('subtype')}: {str(result.get('result'))[:300]}")
    models = set(result.get("modelUsage", {}))
    if models != {command[command.index("--model") + 1]}:
        raise RuntimeError(f"CLI used other models: {', '.join(sorted(models))}")
    usage = result["usage"]
    prompt = sum(
        usage.get(name, 0) for name in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return json.dumps(result["structured_output"]), {
        "promptTokens": prompt,
        "completionTokens": usage["output_tokens"],
        "totalTokens": prompt + usage["output_tokens"],
        "seconds": round(result["duration_ms"] / 1000),
        "turns": result["num_turns"],
    }
