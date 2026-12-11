<#
.SYNOPSIS
    Install and configure Qwen Computer Agent in this folder.

.DESCRIPTION
    Creates a project virtualenv, installs the core dependencies, optionally
    installs the local-model / UIA / wake-word extras, creates .env from
    .env.example when missing, optionally stores a Groq API key, and runs the
    environment check.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -Local

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install.ps1 -Local -Uia -Wake -StartAtLogin
#>
[CmdletBinding()]
param(
    [switch]$Local,
    [switch]$Uia,
    [switch]$Wake,
    [switch]$StartAtLogin,
    [switch]$SkipCheck
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "== $Message" -ForegroundColor Cyan
}

function Find-Python {
    $candidates = @("py -3.12", "python")
    foreach ($candidate in $candidates) {
        $parts = $candidate.Split(" ")
        $exe = $parts[0]
        $args = @()
        if ($parts.Length -gt 1) { $args = $parts[1..($parts.Length - 1)] }
        try {
            $version = & $exe @args -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and $version -eq "3.12") {
                return @{ Exe = $exe; Prefix = $args }
            }
        } catch { }
    }
    return $null
}

function Set-DotEnvValue([string]$Path, [string]$Key, [string]$Value) {
    $lines = @()
    if (Test-Path $Path) { $lines = Get-Content -LiteralPath $Path }
    $found = $false
    $updated = foreach ($line in $lines) {
        if ($line -match "^\s*#?\s*$([regex]::Escape($Key))=") {
            $found = $true
            "$Key=$Value"
        } else {
            $line
        }
    }
    if (-not $found) { $updated += "$Key=$Value" }
    Set-Content -LiteralPath $Path -Value $updated -Encoding UTF8
}

Write-Step "Checking Python 3.12"
$python = Find-Python
if ($null -eq $python) {
    throw "Python 3.12 was not found. Install it from https://www.python.org/downloads/ and tick 'Add python.exe to PATH'."
}
Write-Host "Using $($python.Exe) $($python.Prefix -join ' ')"

Write-Step "Creating .venv"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $python.Exe @($python.Prefix) -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtualenv." }
}
$venvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"

Write-Step "Installing core requirements"
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Core dependency installation failed." }

$extras = @()
if ($Local) { $extras += "requirements-local.txt" }
if ($Uia) { $extras += "requirements-uia.txt" }
if ($Wake) { $extras += "requirements-wake.txt" }
foreach ($extra in $extras) {
    if (Test-Path $extra) {
        Write-Step "Installing $extra"
        & $venvPython -m pip install -r $extra
        if ($LASTEXITCODE -ne 0) { throw "$extra installation failed." }
    } else {
        Write-Warning "$extra is not present; skipping."
    }
}

Write-Step "Configuration"
if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Host "Created .env from .env.example."
    } else {
        New-Item -ItemType File ".env" | Out-Null
    }
}

$currentKey = ""
if (Test-Path ".env") {
    $match = Get-Content ".env" | Where-Object { $_ -match "^\s*GROQ_API_KEY=(.+)$" }
    if ($match) { $currentKey = ($match -replace "^\s*GROQ_API_KEY=", "").Trim() }
}
if ([string]::IsNullOrWhiteSpace($currentKey)) {
    Write-Host "A Groq API key is required for planning, cloud vision and Whisper."
    $secure = Read-Host "Paste the Groq API key (leave blank to edit .env later)" -AsSecureString
    if ($secure.Length -gt 0) {
        $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try {
            $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
            Set-DotEnvValue ".env" "GROQ_API_KEY" $plain
            Write-Host "Stored GROQ_API_KEY in .env (not echoed)."
        } finally {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
        }
    }
}

if (-not $SkipCheck) {
    Write-Step "Running the environment check"
    & $venvPython agent_step28.py --check
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "The environment check reported a problem. Review the output above."
    }
}

if ($StartAtLogin) {
    Write-Step "Installing the startup shortcut"
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectDir "start-at-login.ps1")
    if ($LASTEXITCODE -ne 0) { throw "The startup shortcut could not be created." }
}

Write-Host ""
Write-Host "Done. Start the agent with:" -ForegroundColor Green
Write-Host "  .\run-agent.bat            (visible console)"
Write-Host "  wscript .\run-agent-silent.vbs   (no console window)"
