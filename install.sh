#!/usr/bin/env bash
# OpenKestrel zero-dependency one-line appliance installer (Linux + macOS 14+ Apple Silicon)
# Requires ONLY an NVIDIA driver on Linux (no host Python, conda, or CUDA toolkit needed).
# Permanent invariant: Zero Weight Mutation — Kestrel never modifies or re-quantizes weights.
# Supply-chain safety: zero telemetry; pins immutable v0.3.0 release wheel with SHA-256 verification.
set -euo pipefail

KESTREL_VERSION="0.3.0"
KESTREL_RELEASE_TAG="${KESTREL_INSTALL_REF:-v${KESTREL_VERSION}}"
KESTREL_WHEEL_NAME="openkestrel-${KESTREL_VERSION}-py3-none-any.whl"
KESTREL_WHEEL_URL="https://github.com/llocuscompany/openkestrel/releases/download/v${KESTREL_VERSION}/${KESTREL_WHEEL_NAME}"
KESTREL_WHEEL_SHA256="a10ed3e0c50d2db8b329bca2335b68ac319d913e2959a279346afe20f4b41223"

KESTREL_HOME="${KESTREL_HOME:-$HOME/.kestrel}"
KESTREL_BIN="$KESTREL_HOME/bin"
KESTREL_VENV="$KESTREL_HOME/venv"
KESTREL_INSTALL_SOURCE="${KESTREL_INSTALL_SOURCE:-}"
KESTREL_SKIP_ENGINE="${KESTREL_SKIP_ENGINE:-0}"
LOCAL_BIN="$HOME/.local/bin"

mkdir -p "$KESTREL_BIN" "$LOCAL_BIN"

log() { printf "[kestrel-install] %s\n" "$*"; }

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual=""
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    actual="$("$KESTREL_VENV/bin/python" -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$file")"
  fi
  if [ "$actual" != "$expected" ]; then
    log "ERROR: SHA-256 mismatch for $file (expected $expected, got $actual). Aborting." >&2
    rm -f "$file"
    exit 1
  fi
  log "Verified SHA-256 ($actual) for $(basename "$file")."
}

# 1. Bootstrap standalone uv into ~/.kestrel/bin/uv (zero host Python required)
if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
elif [ -x "$KESTREL_BIN/uv" ]; then
  UV_BIN="$KESTREL_BIN/uv"
else
  log "Bootstrapping standalone uv into $KESTREL_BIN ..."
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$KESTREL_BIN" INSTALLER_NO_MODIFY_PATH=1 sh
  UV_BIN="$KESTREL_BIN/uv"
fi

# 2. Provision isolated managed Python 3.12 runtime under ~/.kestrel/venv
if [ ! -x "$KESTREL_VENV/bin/python" ]; then
  log "Provisioning isolated Python 3.12 venv at $KESTREL_VENV ..."
  "$UV_BIN" venv --managed-python --python 3.12 "$KESTREL_VENV"
fi

# 3. Install OpenKestrel CLI into the isolated venv (pinned release wheel + SHA-256 by default)
if [ -n "$KESTREL_INSTALL_SOURCE" ]; then
  log "Installing OpenKestrel from explicit KESTREL_INSTALL_SOURCE: $KESTREL_INSTALL_SOURCE ..."
  "$UV_BIN" pip install --python "$KESTREL_VENV/bin/python" "$KESTREL_INSTALL_SOURCE"
elif [ "$KESTREL_RELEASE_TAG" = "v${KESTREL_VERSION}" ]; then
  TMP_WHL="$(mktemp -d)/${KESTREL_WHEEL_NAME}"
  log "Downloading pinned OpenKestrel v${KESTREL_VERSION} wheel from GitHub Releases ..."
  curl -fsSL "$KESTREL_WHEEL_URL" -o "$TMP_WHL"
  verify_sha256 "$TMP_WHL" "$KESTREL_WHEEL_SHA256"
  "$UV_BIN" pip install --python "$KESTREL_VENV/bin/python" "$TMP_WHL"
  rm -rf "$(dirname "$TMP_WHL")"
else
  log "Installing OpenKestrel from pinned ref: $KESTREL_RELEASE_TAG ..."
  "$UV_BIN" pip install --python "$KESTREL_VENV/bin/python" "git+https://github.com/llocuscompany/openkestrel.git@${KESTREL_RELEASE_TAG}"
fi

ln -sf "$KESTREL_VENV/bin/kestrel" "$KESTREL_BIN/kestrel"
ln -sf "$KESTREL_VENV/bin/kestrel" "$LOCAL_BIN/kestrel"

# 4. Detect OS / arch / NVIDIA driver and install matched inference engine wheels
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [ "$KESTREL_SKIP_ENGINE" = "1" ]; then
  log "Skipping engine wheel install (KESTREL_SKIP_ENGINE=1)."
elif [ "$OS_NAME" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
  DRIVER_VER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
  DRIVER_MAJOR="${DRIVER_VER%%.*}"
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
  log "Detected GPU: $GPU_NAME | NVIDIA Driver: $DRIVER_VER"

  # Bare Linux containers often lack gcc/libc6-dev needed by Triton's runtime C launcher.
  # Install ziglang into the isolated venv (zero root/apt required) and expose ~/.kestrel/bin/cc.
  if ! command -v gcc >/dev/null 2>&1 && ! command -v cc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1; then
    log "No host C compiler detected (bare container): installing user-space ziglang CC shim for Triton ..."
    "$UV_BIN" pip install --python "$KESTREL_VENV/bin/python" ziglang
    cat > "$KESTREL_BIN/cc" <<CCEOF
#!/usr/bin/env sh
exec "$KESTREL_VENV/bin/python" -m ziglang cc "\$@"
CCEOF
    chmod +x "$KESTREL_BIN/cc"
  fi

  if [ "${DRIVER_MAJOR:-0}" -ge 580 ]; then
    log "Driver >= 580 (CUDA 13.0+): installing prebuilt CUDA 13 vLLM wheels (--torch-backend=auto) ..."
    "$UV_BIN" pip install --python "$KESTREL_VENV/bin/python" --torch-backend=auto vllm
  elif [ "${DRIVER_MAJOR:-0}" -ge 535 ]; then
    log "Driver $DRIVER_VER (535-579, CUDA 12.2-12.9): pinning CUDA 12.9 wheels (vllm==0.32.0) ..."
    "$UV_BIN" pip install --python "$KESTREL_VENV/bin/python" --torch-backend=cu129 "vllm==0.32.0"
  else
    log "WARNING: NVIDIA driver $DRIVER_VER is < 535. Upgrade driver to >= 535 (or >= 580 for CUDA 13)."
    log "Run 'kestrel doctor' for upgrade details; llama.cpp CPU fallback remains available."
  fi
elif [ "$OS_NAME" = "Darwin" ] && [ "$ARCH_NAME" = "arm64" ]; then
  log "Detected macOS Apple Silicon (arm64): ready for llama-server / optional vllm-metal."
else
  log "No NVIDIA GPU detected: CPU llama-server fallback will auto-bootstrap on first 'kestrel serve'."
fi

log "Installed kestrel -> $KESTREL_BIN/kestrel (and $LOCAL_BIN/kestrel)"
log "Ensure PATH includes: export PATH=\"$KESTREL_BIN:$LOCAL_BIN:\$PATH\""
"$KESTREL_BIN/kestrel" doctor || true
