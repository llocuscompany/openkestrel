"""Open-source inference engine adapters for OpenKestrel."""
from . import basalt, llamacpp, ollama, sglang, trtllm, vllm

SUPPORTED_ENGINES: tuple[str, ...] = ("vllm", "sglang", "ollama", "trtllm", "llamacpp", "basalt")

__all__ = ["SUPPORTED_ENGINES", "basalt", "llamacpp", "ollama", "sglang", "trtllm", "vllm"]
