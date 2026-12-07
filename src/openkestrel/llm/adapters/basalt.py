"""Public Basalt OpenAI-compatible serving adapter for OpenKestrel."""
from __future__ import annotations

from typing import Sequence

from openkestrel.llm.core import Plan
from openkestrel.plugins import FrontierPlugin, plan_uses_frontier, require_frontier_authorization


def server_args(
    plan: Plan,
    host_args: Sequence[str] = (),
    plugin: FrontierPlugin | None = None,
) -> list[str]:
    if plan_uses_frontier(plan.settings):
        authorized = require_frontier_authorization(plan.settings, plugin)
        return list(authorized.server_args(plan, list(host_args)))
    s = dict(plan.settings)
    args = ["--model", plan.artifact] + list(host_args)
    if "context_length" in s:
        args += ["--context-length", str(int(s["context_length"]))]
    if s.get("chat_sessions", True):
        args += ["--chat-sessions"]
    if "kv_cache_dtype" in s:
        args += ["--kv-cache-dtype", str(s["kv_cache_dtype"])]
    return args
