"""Client-side license token storage and non-authoritative display helpers.

IMPORTANT SECURITY NOTE:
This open-source module ONLY manages local token storage (`license.json` with 0600
permissions and O_NOFOLLOW) and non-authoritative metadata display for the CLI.
It NEVER unlocks or authorizes any commercial feature. Any installed frontier
plugin independently enforces its own compiled cryptographic verification.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
import secrets
from pathlib import Path
from typing import Any

MAX_TOKEN_LEN = 4096
_B64URL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def config_dir() -> Path:
    """Resolve Kestrel configuration directory (matches compiled plugin lookup order)."""
    kh = os.environ.get("KESTREL_HOME", "").strip()
    if kh:
        return Path(kh)
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg) / "kestrel"
    return Path.home() / ".config" / "kestrel"


def license_path() -> Path:
    return config_dir() / "license.json"


def _read_regular_text(path: Path, max_bytes: int = 8192) -> str | None:
    """Read a regular file safely with O_NOFOLLOW (never follows symlinks)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < 0 or st.st_size > max_bytes:
            return None
        chunks: list[bytes] = []
        remaining = st.st_size
        while remaining > 0:
            data = os.read(fd, remaining)
            if not data:
                break
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks).decode("utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None
    finally:
        os.close(fd)


def machine_id() -> str:
    """Stable 32-hex machine identifier: SHA-256('kestrel:' + raw_id)[:32]."""
    raw: str | None = None
    for candidate in (Path("/etc/machine-id"), Path("/var/lib/dbus/machine-id")):
        text = _read_regular_text(candidate, max_bytes=256)
        if text and text.strip():
            raw = text.strip()
            break
    if not raw:
        fallback = config_dir() / "machine-id"
        text = _read_regular_text(fallback, max_bytes=256)
        if text and text.strip():
            raw = text.strip()
    if not raw:
        raise RuntimeError("Could not determine machine-id from /etc/machine-id or config dir.")
    return hashlib.sha256(f"kestrel:{raw}".encode("utf-8")).hexdigest()[:32]


def validate_token_syntax(token: str) -> str:
    """Validate syntactic structure kf1.<b64url_payload>.<b64url_sig> (non-cryptographic)."""
    tok = token.strip()
    if not tok or len(tok) > MAX_TOKEN_LEN:
        raise ValueError("Token is empty or exceeds maximum length.")
    parts = tok.split(".")
    if len(parts) != 3 or parts[0] != "kf1":
        raise ValueError("Malformed token: expected format 'kf1.<payload>.<signature>'.")
    if not parts[1] or not parts[2]:
        raise ValueError("Malformed token: empty payload or signature segment.")
    if not _B64URL_RE.match(parts[1]) or not _B64URL_RE.match(parts[2]):
        raise ValueError("Malformed token: invalid base64url characters.")
    if len(parts[2]) != 86:
        raise ValueError("Malformed token: invalid Ed25519 signature length.")
    return tok


def inspect_token_unverified(token: str) -> dict[str, Any]:
    """Decode token payload strictly for CLI display. NEVER use for access control."""
    tok = validate_token_syntax(token)
    payload_b64 = tok.split(".")[1]
    pad = "=" * (-len(payload_b64) % 4)
    raw = base64.urlsafe_b64decode(payload_b64 + pad)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Malformed token payload.")
    return data


def read_stored_token() -> tuple[str | None, str]:
    """Return (token, source) from env or license.json without following symlinks."""
    env_tok = os.environ.get("KESTREL_LICENSE_TOKEN", "").strip()
    if env_tok:
        return env_tok, "env:KESTREL_LICENSE_TOKEN"
    cfg = config_dir()
    if cfg.is_symlink():
        return None, "symlink_rejected"
    path = cfg / "license.json"
    text = _read_regular_text(path, max_bytes=8192)
    if text is None:
        return None, "none"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, "invalid_file"
    if not isinstance(obj, dict) or not isinstance(obj.get("token"), str):
        return None, "invalid_file"
    return obj["token"], str(path)


def save_token(token: str) -> Path:
    """Persist token atomically to license.json with 0600 permissions and symlink checks."""
    tok = validate_token_syntax(token)
    cfg = config_dir()
    if cfg.is_symlink():
        raise PermissionError(f"Refusing to write through symlinked config directory: {cfg}")
    cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(cfg, 0o700)
    except OSError:
        pass

    dest = cfg / "license.json"
    if dest.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlinked license file: {dest}")

    tmp = cfg / f".license.{secrets.token_hex(8)}.tmp"
    payload = (json.dumps({"token": tok}, separators=(",", ":")) + "\n").encode("utf-8")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(str(tmp), flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, payload)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        if dest.is_symlink():
            raise PermissionError(f"Refusing to replace symlinked license file: {dest}")
        os.replace(str(tmp), str(dest))
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return dest


def remove_token() -> bool:
    """Remove stored license.json safely (refusing symlinked config dir or file)."""
    cfg = config_dir()
    if cfg.is_symlink():
        raise PermissionError(f"Refusing to access symlinked config directory: {cfg}")
    dest = cfg / "license.json"
    if dest.is_symlink():
        raise PermissionError(f"Refusing to remove symlinked license file: {dest}")
    if not dest.exists():
        return False
    dest.unlink()
    return True
