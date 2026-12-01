"""Public serving engine adapters for OpenKestrel."""

SUPPORTED_ENGINES = ("vllm", "sglang", "ollama", "trtllm")
__all__ = ["SUPPORTED_ENGINES"]
