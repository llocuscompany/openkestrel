"""Shared plan types, deterministic digests, and workload windows."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

WORKLOADS: dict[str, tuple[int, int]] = {
    "short": (128, 128),
    "medium": (2048, 256),
    "long": (16384, 256),
}
REQUESTS = 8
QUALITY_TOKENS = 16384
QUALITY_WINDOW = 1024


def digest_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class Plan:
    engine: str
    artifact: str
    artifact_id: str
    settings: dict[str, Any] = field(default_factory=dict)
    baseline: bool = False
    label: str = ""

    @property
    def id(self) -> str:
        return digest_json(asdict(self))[:20]


class Session(Protocol):
    diagnostics: list[dict[str, Any]]

    def generate(
        self, prompt_ids: list[int], new_tokens: int, stop: bool = False
    ) -> tuple[list[int], float]: ...

    def close(self) -> None: ...


def prompt_windows(
    ids: list[int], roundtrips: Any = lambda window: True
) -> dict[str, list[list[int]]]:
    """Consecutive, distinct token windows so no engine answers from a cached prefix."""
    prompts: dict[str, list[list[int]]] = {}
    start = 0
    for name, (size, _) in WORKLOADS.items():
        if not size:
            continue
        windows: list[list[int]] = []
        while len(windows) < REQUESTS and start + size <= len(ids):
            window = ids[start : start + size]
            start += size
            if roundtrips(window):
                windows.append(window)
        if windows:
            prompts[name] = windows
    return prompts
