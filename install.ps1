# OpenKestrel zero-dependency Windows / WSL2 appliance installer
# Requires no host Python or conda; bootstraps standalone uv + managed Python under $HOME\.kestrel
# Supply-chain safety: zero telemetry; pins immutable v0.3.0 release wheel with SHA-256 verification.
$ErrorActionPreference = "Stop"

$KestrelVersion    = "0.3.0"
$KestrelRef        = if ($env:KESTREL_INSTALL_REF) { $env:KESTREL_INSTALL_REF } else { "v$KestrelVersion" }
$KestrelWheelName  = "openkestrel-$KestrelVersion-py3-none-any.whl"
$KestrelWheelUrl   = "https://github.com/llocuscompany/openkestrel/releases/download/v$KestrelVersion/$KestrelWheelName"
$KestrelWheelSha   = "a10ed3e0c50d2db8b329bca2335b68ac319d913e2959a279346afe20f4b41223"

$KestrelHome = if ($env:KESTREL_HOME) { $env:KESTREL_HOME } else { Join-Path $HOME ".kestrel" }
$KestrelBin  = Join-Path $KestrelHome "bin"
$KestrelVenv = Join-Path $KestrelHome "venv"
$InstallSrc  = $env:KESTREL_INSTALL_SOURCE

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

if ($InstallSrc) {
  Write-Host "[kestrel-install] Installing OpenKestrel from explicit KESTREL_INSTALL_SOURCE: $InstallSrc ..."
  & $UvBin pip install --python $PyBin $InstallSrc
} elseif ($KestrelRef -eq "v$KestrelVersion") {
  $TmpWhl = Join-Path ([System.IO.Path]::GetTempPath()) $KestrelWheelName
  Write-Host "[kestrel-install] Downloading pinned OpenKestrel v$KestrelVersion wheel from GitHub Releases ..."
  Invoke-WebRequest -Uri $KestrelWheelUrl -OutFile $TmpWhl
  $ActualSha = (Get-FileHash -Algorithm SHA256 -Path $TmpWhl).Hash.ToLower()
  if ($ActualSha -ne $KestrelWheelSha) {
    Remove-Item -Force $TmpWhl
    throw "SHA-256 mismatch for $KestrelWheelName (expected $KestrelWheelSha, got $ActualSha)"
  }
  Write-Host "[kestrel-install] Verified SHA-256 ($ActualSha) for $KestrelWheelName."
  & $UvBin pip install --python $PyBin $TmpWhl
  Remove-Item -Force $TmpWhl
} else {
  Write-Host "[kestrel-install] Installing OpenKestrel from pinned ref: $KestrelRef ..."
  & $UvBin pip install --python $PyBin "git+https://github.com/llocuscompany/openkestrel.git@$KestrelRef"
}

$KestrelExe = Join-Path $KestrelVenv "Scripts\kestrel.exe"
Write-Host "[kestrel-install] Installed: $KestrelExe"
Write-Host "[kestrel-install] Note: For full NVIDIA CUDA serving on Windows, WSL2 (Ubuntu 24.04) or llama-server native fallback is supported."
& $KestrelExe doctor
