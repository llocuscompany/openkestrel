"""Salted hashed API key management, network exposure, runtime TLS, and cloud auto-detect.

Security invariants:
- Raw API keys are NEVER stored on disk — only salted PBKDF2-HMAC-SHA256 digests.
- Key store is written with 0600 permissions and symlink checks.
- Default bind address is localhost (127.0.0.1); public exposure requires TLS unless explicitly overridden.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PBKDF2_ITERATIONS = 200_000


def kestrel_home(override: Path | None = None) -> Path:
    if override is not None:
        return override
    env_home = os.environ.get("KESTREL_HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".kestrel"


def _ensure_safe_dir(path: Path) -> None:
    if path.is_symlink():
        raise RuntimeError(f"Refusing to follow symlinked config directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_private_json(path: Path, payload: Any) -> None:
    _ensure_safe_dir(path.parent)
    if path.is_symlink():
        raise RuntimeError(f"Refusing to overwrite symlinked file: {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp, path)


def parse_duration_seconds(spec: str | None) -> float | None:
    if not spec:
        return None
    s = spec.strip().lower()
    if s in ("never", "none", "0"):
        return None
    unit = s[-1]
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}.get(unit)
    if mult is not None:
        return float(s[:-1]) * mult
    return float(s) * 86400.0


def _hash_secret(raw_key: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        raw_key.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


@dataclass(frozen=True)
class AuthDecision:
    allowed: bool
    status_code: int
    key_id: str | None
    key_name: str | None
    error: str | None = None


class KeyStore:
    """Salted PBKDF2-HMAC-SHA256 API key store with scope, expiry, and sliding-window RPM limiting."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (kestrel_home() / "keys.json")
        self._lock = threading.Lock()
        self._rpm_windows: dict[str, deque[float]] = {}

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        if self.path.is_symlink():
            raise RuntimeError(f"Refusing to read symlinked key store: {self.path}")
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return list(data.get("keys", []))

    def _save(self, keys: list[dict[str, Any]]) -> None:
        _write_private_json(self.path, {"schema": "openkestrel-keys-v1", "keys": keys})

    def has_active_keys(self) -> bool:
        now = time.time()
        for rec in self._load():
            if rec.get("revoked"):
                continue
            exp = rec.get("expires_at")
            if exp is not None and now > float(exp):
                continue
            return True
        return False

    def create_key(
        self,
        *,
        name: str = "default",
        scope: Sequence[str] = (),
        rate_limit_rpm: int | None = None,
        expires_in_s: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        key_id = "kid_" + secrets.token_hex(6)
        raw_key = "ksk_" + secrets.token_urlsafe(32)
        salt_hex = secrets.token_hex(16)
        now = time.time()
        rec = {
            "id": key_id,
            "name": name,
            "prefix": raw_key[:10],
            "alg": "pbkdf2_hmac_sha256",
            "iterations": PBKDF2_ITERATIONS,
            "salt": salt_hex,
            "hash": _hash_secret(raw_key, salt_hex),
            "scope": [m.strip() for m in scope if m.strip()],
            "rate_limit_rpm": int(rate_limit_rpm) if rate_limit_rpm is not None else None,
            "created_at": now,
            "expires_at": (now + float(expires_in_s)) if expires_in_s is not None else None,
            "revoked": False,
        }
        with self._lock:
            keys = self._load()
            keys.append(rec)
            self._save(keys)
        return raw_key, {k: v for k, v in rec.items() if k not in ("salt", "hash")}

    def list_keys(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        now = time.time()
        for rec in self._load():
            exp = rec.get("expires_at")
            expired = exp is not None and now > float(exp)
            out.append({
                "id": rec["id"],
                "name": rec.get("name", ""),
                "prefix": rec.get("prefix", ""),
                "scope": rec.get("scope", []),
                "rate_limit_rpm": rec.get("rate_limit_rpm"),
                "created_at": rec.get("created_at"),
                "expires_at": exp,
                "revoked": bool(rec.get("revoked", False)),
                "expired": expired,
            })
        return out

    def revoke_key(self, key_id: str) -> bool:
        with self._lock:
            keys = self._load()
            found = False
            for rec in keys:
                if rec.get("id") == key_id or rec.get("name") == key_id:
                    rec["revoked"] = True
                    found = True
            if found:
                self._save(keys)
            return found

    def renew_key(self, key_id: str, *, expires_in_s: float | None = 30 * 86400.0) -> tuple[str, dict[str, Any]]:
        with self._lock:
            keys = self._load()
            for rec in keys:
                if rec.get("id") == key_id or rec.get("name") == key_id:
                    raw_key = "ksk_" + secrets.token_urlsafe(32)
                    salt_hex = secrets.token_hex(16)
                    now = time.time()
                    rec["prefix"] = raw_key[:10]
                    rec["salt"] = salt_hex
                    rec["hash"] = _hash_secret(raw_key, salt_hex)
                    rec["revoked"] = False
                    rec["renewed_at"] = now
                    rec["expires_at"] = (now + float(expires_in_s)) if expires_in_s is not None else None
                    self._save(keys)
                    return raw_key, {k: v for k, v in rec.items() if k not in ("salt", "hash")}
        raise KeyError(f"API key not found: {key_id}")

    def verify(
        self,
        raw_key: str | None,
        *,
        model: str | None = None,
        require_auth: bool = False,
    ) -> AuthDecision:
        keys = self._load()
        if not keys and not require_auth:
            return AuthDecision(allowed=True, status_code=200, key_id="anonymous", key_name="local")
        if not raw_key:
            return AuthDecision(allowed=False, status_code=401, key_id=None, key_name=None, error="Missing API key")
        now = time.time()
        for rec in keys:
            cand = _hash_secret(raw_key, rec["salt"])
            if not hmac.compare_digest(cand, rec["hash"]):
                continue
            if rec.get("revoked"):
                return AuthDecision(allowed=False, status_code=401, key_id=rec["id"], key_name=rec.get("name"), error="API key revoked")
            exp = rec.get("expires_at")
            if exp is not None and now > float(exp):
                return AuthDecision(allowed=False, status_code=401, key_id=rec["id"], key_name=rec.get("name"), error="API key expired")
            scope = rec.get("scope") or []
            if model and scope and "*" not in scope and model not in scope:
                return AuthDecision(
                    allowed=False,
                    status_code=403,
                    key_id=rec["id"],
                    key_name=rec.get("name"),
                    error=f"API key not scoped for model {model!r}",
                )
            rpm = rec.get("rate_limit_rpm")
            if rpm is not None and int(rpm) > 0:
                with self._lock:
                    q = self._rpm_windows.setdefault(rec["id"], deque())
                    cutoff = now - 60.0
                    while q and q[0] < cutoff:
                        q.popleft()
                    if len(q) >= int(rpm):
                        return AuthDecision(
                            allowed=False,
                            status_code=429,
                            key_id=rec["id"],
                            key_name=rec.get("name"),
                            error=f"Rate limit exceeded ({rpm} req/min)",
                        )
                    q.append(now)
            return AuthDecision(allowed=True, status_code=200, key_id=rec["id"], key_name=rec.get("name"))
        return AuthDecision(allowed=False, status_code=401, key_id=None, key_name=None, error="Invalid API key")


def detect_vpn_interfaces() -> list[dict[str, str]]:
    """Detect active Tailscale, WireGuard, or ZeroTier interfaces if present."""
    found: list[dict[str, str]] = []
    ip_bin = shutil.which("ip")
    if ip_bin:
        try:
            out = subprocess.check_output([ip_bin, "-o", "-4", "addr", "show"], text=True, timeout=3)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) < 4:
                    continue
                iface = parts[1]
                ip_addr = parts[3].split("/")[0]
                if iface.startswith("tailscale") or ip_addr.startswith("100."):
                    found.append({"provider": "tailscale", "interface": iface, "ip": ip_addr})
                elif iface.startswith("wg"):
                    found.append({"provider": "wireguard", "interface": iface, "ip": ip_addr})
                elif iface.startswith("zt"):
                    found.append({"provider": "zerotier", "interface": iface, "ip": ip_addr})
        except Exception:
            pass
    return found


def detect_cloud_environment(env: Mapping[str, str] | None = None, port: int = 8000, use_tls: bool = False) -> dict[str, Any]:
    """Auto-detect AWS, GCP, Azure, RunPod, Vast.ai, Lambda, CoreWeave, Modal, or Docker."""
    e = os.environ if env is None else env
    scheme = "https" if use_tls else "http"
    provider = "local"
    url_hint = f"{scheme}://127.0.0.1:{port}"
    in_docker = Path("/.dockerenv").exists()

    if e.get("RUNPOD_POD_ID"):
        provider = "runpod"
        url_hint = f"https://{e['RUNPOD_POD_ID']}-{port}.proxy.runpod.net"
    elif e.get("VAST_CONTAINERLABEL") or e.get("VAST_TCP_PORT_8000"):
        provider = "vast.ai"
        pub_ip = e.get("PUBLIC_IPADDR", "0.0.0.0")
        pub_port = e.get(f"VAST_TCP_PORT_{port}", str(port))
        url_hint = f"{scheme}://{pub_ip}:{pub_port}"
    elif e.get("MODAL_TASK_ID") or e.get("MODAL_ENVIRONMENT"):
        provider = "modal"
        url_hint = f"{scheme}://127.0.0.1:{port}"
    elif e.get("LAMBDA_INSTANCE_ID") or e.get("LAMBDA_CLOUD"):
        provider = "lambda"
    elif e.get("COREWEAVE_REGION") or e.get("CW_CLUSTER"):
        provider = "coreweave"
    elif e.get("AWS_EXECUTION_ENV") or e.get("AWS_REGION") or e.get("EC2_INSTANCE_ID"):
        provider = "aws"
    elif e.get("GOOGLE_CLOUD_PROJECT") or e.get("GCE_METADATA_HOST"):
        provider = "gcp"
    elif e.get("AZURE_CLIENT_ID") or e.get("WEBSITE_SITE_NAME"):
        provider = "azure"
    elif in_docker:
        provider = "docker"

    # Best-effort non-loopback LAN IP
    lan_ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
    except OSError:
        pass

    if provider in ("aws", "gcp", "azure", "lambda", "coreweave", "docker") and lan_ip != "127.0.0.1":
        url_hint = f"{scheme}://{lan_ip}:{port}"

    return {
        "provider": provider,
        "in_docker": in_docker,
        "lan_ip": lan_ip,
        "vpn_interfaces": detect_vpn_interfaces(),
        "reachable_url": url_hint,
    }


def generate_self_signed_tls(
    tls_dir: Path,
    *,
    common_name: str = "localhost",
    days: int = 365,
) -> tuple[Path, Path]:
    """Generate a runtime self-signed TLS cert/key pair via openssl under ~/.kestrel/tls/."""
    _ensure_safe_dir(tls_dir)
    cert_path = tls_dir / "server-cert.crt"
    key_path = tls_dir / "server-priv.rsa"
    openssl = shutil.which("openssl")
    if not openssl:
        raise RuntimeError("openssl binary is required to generate self-signed TLS certificates.")
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            str(days),
            "-nodes",
            "-subj",
            f"/CN={common_name}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    os.chmod(key_path, 0o600)
    return cert_path, key_path


def configure_exposure(
    *,
    mode: str = "localhost",
    port: int = 8000,
    cert: str | None = None,
    key: str | None = None,
    self_signed: bool = False,
    home: Path | None = None,
) -> dict[str, Any]:
    """Configure gateway bind host, TLS, and compute reachable URL."""
    base = kestrel_home(home)
    vpns = detect_vpn_interfaces()
    m = mode.lower().strip()
    if m == "localhost":
        bind_host = "127.0.0.1"
    elif m == "vpn":
        bind_host = vpns[0]["ip"] if vpns else "0.0.0.0"
    elif m == "public":
        bind_host = "0.0.0.0"
    else:
        raise ValueError(f"Unsupported exposure mode {mode!r}; expected localhost, vpn, or public")

    cert_path = cert
    key_path = key
    if (m == "public" or self_signed) and not (cert_path and key_path):
        c, k = generate_self_signed_tls(base / "tls", common_name=bind_host)
        cert_path, key_path = str(c), str(k)

    use_tls = bool(cert_path and key_path)
    cloud = detect_cloud_environment(port=port, use_tls=use_tls)
    scheme = "https" if use_tls else "http"
    if m == "localhost":
        reachable = f"{scheme}://127.0.0.1:{port}"
    elif m == "vpn" and vpns:
        reachable = f"{scheme}://{vpns[0]['ip']}:{port}"
    else:
        reachable = cloud["reachable_url"]

    cfg = {
        "schema": "openkestrel-exposure-v1",
        "mode": m,
        "bind_host": bind_host,
        "port": int(port),
        "tls": use_tls,
        "cert_path": cert_path,
        "key_path": key_path,
        "cloud": cloud,
        "reachable_url": reachable,
    }
    _write_private_json(base / "exposure.json", cfg)
    return cfg
