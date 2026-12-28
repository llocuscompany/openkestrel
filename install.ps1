# OpenKestrel zero-dependency Windows / WSL2 appliance installer
# Requires no host Python or conda; bootstraps standalone uv + managed Python under $HOME\.kestrel
$ErrorActionPreference = "Stop"

$KestrelHome = if ($env:KESTREL_HOME) { $env:KESTREL_HOME } else { Join-Path $HOME ".kestrel" }
$KestrelBin  = Join-Path $KestrelHome "bin"
$KestrelVenv = Join-Path $KestrelHome "venv"
$InstallSrc  = if ($env:KESTREL_INSTALL_SOURCE) { $env:KESTREL_INSTALL_SOURCE } else { "openkestrel" }

New-Item -ItemType Directory -Force -Path $KestrelBin | Out-Null

$UvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($UvCmd) {
  $UvBin = $UvCmd.Source
} elseif (Test-Path (Join-Path $KestrelBin "uv.exe")) {
  $UvBin = Join-Path $KestrelBin "uv.exe"
} else {
  Write-Host "[kestrel-install] Bootstrapping standalone uv into $KestrelBin ..."
  $env:UV_INSTALL_DIR = $KestrelBin
  $env:INSTALLER_NO_MODIFY_PATH = "1"
  irm https://astral.sh/uv/install.ps1 | iex
  $UvBin = Join-Path $KestrelBin "uv.exe"
}

$PyBin = Join-Path $KestrelVenv "Scripts\python.exe"
if (-not (Test-Path $PyBin)) {
  Write-Host "[kestrel-install] Provisioning isolated Python 3.12 venv at $KestrelVenv ..."
  & $UvBin venv --managed-python --python 3.12 $KestrelVenv
}

Write-Host "[kestrel-install] Installing OpenKestrel from $InstallSrc ..."
& $UvBin pip install --python $PyBin $InstallSrc

$KestrelExe = Join-Path $KestrelVenv "Scripts\kestrel.exe"
Write-Host "[kestrel-install] Installed: $KestrelExe"
Write-Host "[kestrel-install] Note: For full NVIDIA CUDA serving on Windows, WSL2 (Ubuntu 24.04) or llama-server native fallback is supported."
& $KestrelExe doctor
