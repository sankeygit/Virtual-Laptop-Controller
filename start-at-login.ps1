<#
.SYNOPSIS
    Add or remove the Qwen Computer Agent startup shortcut.

.DESCRIPTION
    Creates a shortcut in the current user's Startup folder that runs
    run-agent-silent.vbs, so the agent starts at login without a console
    window. Run with -Remove to delete it.
#>
[CmdletBinding()]
param(
    [switch]$Remove
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$StartupDir = [Environment]::GetFolderPath("Startup")
$ShortcutPath = Join-Path $StartupDir "Qwen Computer Agent.lnk"
$Launcher = Join-Path $ProjectDir "run-agent-silent.vbs"

if ($Remove) {
    if (Test-Path $ShortcutPath) {
        Remove-Item -LiteralPath $ShortcutPath -Force
        Write-Host "Removed $ShortcutPath"
    } else {
        Write-Host "No startup shortcut was present."
    }
    return
}

if (-not (Test-Path $Launcher)) {
    throw "run-agent-silent.vbs was not found next to this script."
}

$wscript = Join-Path $env:SystemRoot "System32\wscript.exe"
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($ShortcutPath)
$shortcut.TargetPath = $wscript
$shortcut.Arguments = "`"$Launcher`""
$shortcut.WorkingDirectory = $ProjectDir
$shortcut.WindowStyle = 7
$shortcut.Description = "Start Qwen Computer Agent at login"
$shortcut.Save()

Write-Host "Created $ShortcutPath"
Write-Host "Remove it later with: powershell -ExecutionPolicy Bypass -File .\start-at-login.ps1 -Remove"
