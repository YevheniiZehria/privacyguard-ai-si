"""PrivacyGuard CLI agent: OpenAI-compatible tool-calling loop over the local MCP server.

Privacy guarantees enforced on THIS side as well:
  * File paths are replaced by aliases (FILE_1, FILE_2, ...) before the LLM sees them.
  * Every tool result passes a guard (allow-listed keys + CNP/e-mail/IBAN pattern scan)
    before it is appended to the conversation.

Examples:
  python -m agent.cli_agent --provider ollama synthetic_data/*.png
  python -m agent.cli_agent --provider gemini --dir synthetic_data "Anonymize all documents and link them"
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from agent.orchestrator import (ALLOWED_KEYS, FIELD_VOCAB, IMAGE_EXTS, LEAK_PATTERNS, PROVIDERS,  # noqa: F401
                                ROOT, SYSTEM_PROMPT, AgentOrchestrator, LLMConfigError, MCPBackend, Stats,
                                chat_with_retry, clean_schema, escalation_args, make_llm, privacy_guard,
                                to_openai_tools, tool_payload)
from agent.tts_notifier import announce

__all__ = ["ALLOWED_KEYS", "FIELD_VOCAB", "IMAGE_EXTS", "LEAK_PATTERNS", "PROVIDERS", "SYSTEM_PROMPT", "Stats",
           "chat_with_retry", "clean_schema", "escalation_args", "privacy_guard", "to_openai_tools", "tool_payload",
           "run_agent", "collect_files", "main"]          # re-exported from agent.orchestrator for old imports


async def run_agent(task: str, files: list[str], provider: str, model: str | None, max_steps: int,
                    tts: bool, verbose: bool, llm: Any = None,
                    on_event: Callable[[dict], None] | None = None) -> int:
    """Run the agent. ``on_event`` (optional) receives id-only progress events, e.g. for the web UI."""
    def emit(event: dict) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:   # a broken observer must never break the agent
                pass

    if llm is None:
        try:
            llm, model = make_llm(provider, model)
        except LLMConfigError as exc:
            print("LLM_BASE_URL / LLM_MODEL / LLM_API_KEY missing — see .env.example", file=sys.stderr)
            emit({"type": "error", "message": str(exc)})
            return 2
    else:
        from agent.orchestrator import resolve_provider
        model = model or resolve_provider(provider, model)[2]
    aliases = {f"FILE_{i + 1}": str(Path(f).resolve()) for i, f in enumerate(files)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "server.mcp_server"], cwd=str(ROOT),
                                   env={"PYTHONIOENCODING": "utf-8"})
    async with Client(params) as mcp_client:
        orch = AgentOrchestrator(llm, model, MCPBackend(mcp_client), provider=provider, max_steps=max_steps,
                                 verbose=verbose, on_event=on_event)
        stats = await orch.run_batch(task, aliases)
    emit({"type": "done", "stats": dict(stats)})
    announce(stats, enabled=tts)
    return 0 if stats["status"] == "completed" else 1


def collect_files(paths: list[str], directory: str | None) -> list[str]:
    out: list[str] = []
    for p in paths:
        out += [g for g in glob.glob(p)] or ([p] if Path(p).suffix else [])
    if directory:
        out += sorted(str(f) for f in Path(directory).iterdir() if f.suffix.lower() in IMAGE_EXTS)
    return list(dict.fromkeys(out))


def main() -> None:
    ap = argparse.ArgumentParser(description="PrivacyGuard autonomous anonymization agent")
    ap.add_argument("items", nargs="*", help="Files/globs to process; a non-path argument is used as the task text")
    ap.add_argument("--dir", help="Process every image/PDF in this folder")
    ap.add_argument("--provider", default="env", choices=["env", *PROVIDERS],
                    help="'env' uses LLM_BASE_URL/LLM_MODEL/LLM_API_KEY from .env")
    ap.add_argument("--model", help="Override the model name")
    ap.add_argument("--max-steps", type=int, default=int(os.getenv("MAX_STEPS", "25")))
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()

    task_words = [i for i in a.items if not Path(i).suffix and not glob.glob(i)]
    task = " ".join(task_words) or "Anonymize every input document, verify each redaction and link related documents."
    files = collect_files([i for i in a.items if i not in task_words], a.dir)
    if not files:
        ap.error("no input files")
    t0 = time.time()
    code = asyncio.run(run_agent(task, files, a.provider, a.model, a.max_steps, not a.no_tts, a.verbose))
    print(f"Done in {time.time() - t0:.1f}s")
    sys.exit(code)


if __name__ == "__main__":
    main()
