"""Public Ollama adapter helpers for OpenKestrel."""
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
    return ["run", plan.artifact] + list(host_args)
