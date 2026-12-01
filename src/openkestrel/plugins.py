"""Clean plugin SPI (`openkestrel.plugins`) for optional commercial frontier plugins."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Protocol, Sequence, runtime_checkable

ENTRY_POINT_GROUP = "openkestrel.plugins"

# Plan settings keys reserved exclusively for licensed frontier plugins.
RESERVED_FRONTIER_KEYS: frozenset[str] = frozenset({"subq", "prompt_filter", "frontier"})


class LicenseRequiredError(PermissionError):
    """Raised when a frontier feature is requested without a valid compiled license."""


@dataclass(frozen=True)
class PluginStatus:
    name: str
    version: str
    licensed: bool
    tier: str = ""
    sub: str = ""
    features: tuple[str, ...] = ()
    exp: int = 0
    machine: str = ""
    error: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "licensed": self.licensed,
            "tier": self.tier,
            "sub": self.sub,
            "features": list(self.features),
            "exp": self.exp,
            "machine": self.machine,
            "error": self.error,
            "details": dict(self.details),
        }


@runtime_checkable
class FrontierPlugin(Protocol):
    """Contract implemented by optional compiled frontier optimization plugins."""

    name: str
    version: str

    def status(self) -> PluginStatus:
        """Return live cryptographically verified license status."""
        ...

    def verify_token(self, token: str) -> PluginStatus:
        """Cryptographically verify a candidate token without persisting it."""
        ...

    def candidates(
        self,
        model: str,
        engine: str,
        context_length: int,
        prompt_tokens: int,
        base_plans: Sequence[Any],
    ) -> list[Any]:
        """Return additional frontier candidate plans permitted by the active license."""
        ...

    def server_args(self, plan: Any, host_args: Sequence[str] = ()) -> list[str]:
        """Return engine CLI args for a frontier plan after verifying feature entitlement."""
        ...

    def plan_env(self, plan: Any) -> dict[str, str]:
        """Return engine environment variables for a frontier plan after verifying entitlement."""
        ...

    def open_filter(self, plan: Any, env: dict[str, str]) -> Any:
        """Launch an isolated prompt filter worker after verifying feature entitlement."""
        ...

    def serving_recipe(self, plan: Any) -> dict[str, Any]:
        """Return a production serving recipe (requires paid tier; eval tier rejected)."""
        ...


def discover_plugins() -> list[FrontierPlugin]:
    """Load installed plugins from the `openkestrel.plugins` entry-point group."""
    loaded: list[FrontierPlugin] = []
    eps = entry_points(group=ENTRY_POINT_GROUP)
    for ep in eps:
        factory = ep.load()
        plugin = factory() if callable(factory) else factory
        loaded.append(plugin)
    return loaded


def get_frontier_plugin() -> FrontierPlugin | None:
    """Return the first installed FrontierPlugin, or None if none is installed."""
    plugins = discover_plugins()
    return plugins[0] if plugins else None


def plan_uses_frontier(settings: dict[str, Any]) -> bool:
    return any(k in settings and settings[k] is not None for k in RESERVED_FRONTIER_KEYS)


def require_frontier_authorization(
    settings: dict[str, Any],
    plugin: FrontierPlugin | None,
) -> FrontierPlugin:
    """Reject plans carrying reserved frontier settings unless an active licensed plugin owns them."""
    if not plan_uses_frontier(settings):
        raise ValueError("Plan does not request frontier settings.")
    if plugin is None:
        raise LicenseRequiredError(
            "Plan requests frontier optimization settings "
            f"({sorted(k for k in RESERVED_FRONTIER_KEYS if settings.get(k) is not None)}), "
            "but no licensed frontier plugin is installed."
        )
    st = plugin.status()
    if not st.licensed:
        raise LicenseRequiredError(st.error or "Active frontier plugin is not licensed.")
    return plugin
