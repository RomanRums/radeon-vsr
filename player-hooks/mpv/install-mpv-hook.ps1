<#
.SYNOPSIS
    1-Click Native YUV Hook Installer for mpv (ArtCNN GLSL + libplacebo OLED ITM)
.DESCRIPTION
    1. Downloads official MIT ArtCNN_C4F32_DN.glsl into %APPDATA%\mpv\shaders\.
    2. Safely appends/updates the # BEGIN RADEON-VSR block in %APPDATA%\mpv\mpv.conf.
    3. Ensures "mpv.exe" is in %LOCALAPPDATA%\RadeonVSR\config.toml wgc_excluded_processes
       so Layer B Smart-WGC never duplicates processing over mpv's raw YUV pipeline.
#>
[CmdletBinding()]
param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

$mpvDir = Join-Path $env:APPDATA "mpv"
$shadersDir = Join-Path $mpvDir "shaders"
$mpvConf = Join-Path $mpvDir "mpv.conf"
$shaderDst = Join-Path $shadersDir "ArtCNN_C4F32_DN.glsl"
$shaderUrl = "https://raw.githubusercontent.com/Artoriuz/ArtCNN/main/GLSL/ArtCNN_C4F32_DN.glsl"

$beginMarker = "# BEGIN RADEON-VSR"
$endMarker = "# END RADEON-VSR"

function Remove-RadeonVsrBlock([string]$Text) {
    $pattern = "(?ms)\r?\n?$([regex]::Escape($beginMarker)).*?$([regex]::Escape($endMarker))\r?\n?"
    return [regex]::Replace($Text, $pattern, "`r`n").Trim()
}

if ($Uninstall) {
    if (Test-Path $mpvConf) {
        $existing = Get-Content -Raw -Path $mpvConf
        $cleaned = Remove-RadeonVsrBlock $existing
        Set-Content -Path $mpvConf -Value ($cleaned + "`r`n") -Encoding UTF8
        Write-Host "[Radeon VSR] Removed mpv.conf Radeon VSR block." -ForegroundColor Yellow
    }
    exit 0
}

New-Item -ItemType Directory -Force -Path $shadersDir | Out-Null

if (-not (Test-Path $shaderDst)) {
    Write-Host "[Radeon VSR] Downloading ArtCNN_C4F32_DN.glsl (MIT)..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $shaderUrl -OutFile $shaderDst -UseBasicParsing
}
Write-Host "[Radeon VSR] Shader ready: $shaderDst" -ForegroundColor Green

$profileText = Get-Content -Raw -Path (Join-Path $PSScriptRoot "mpv-radeon-vsr.conf")
$block = "$beginMarker`r`n$($profileText.Trim())`r`n$endMarker`r`n"

$existingConf = if (Test-Path $mpvConf) { Get-Content -Raw -Path $mpvConf } else { "" }
$cleanedConf = Remove-RadeonVsrBlock $existingConf
$finalConf = if ([string]::IsNullOrWhiteSpace($cleanedConf)) { $block } else { "$cleanedConf`r`n`r`n$block" }
Set-Content -Path $mpvConf -Value $finalConf -Encoding UTF8
Write-Host "[Radeon VSR] Updated $mpvConf" -ForegroundColor Green

# Ensure mpv.exe is excluded from Layer B WGC in %LOCALAPPDATA%\RadeonVSR\config.toml
$cfgPath = Join-Path $env:LOCALAPPDATA "RadeonVSR\config.toml"
if (Test-Path $cfgPath) {
    $cfg = Get-Content -Raw -Path $cfgPath
    if ($cfg -notmatch '"mpv\.exe"') {
        $cfg = $cfg -replace '(wgc_excluded_processes\s*=\s*\[)', '$1"mpv.exe", '
        Set-Content -Path $cfgPath -Value $cfg -Encoding UTF8
        Write-Host "[Radeon VSR] Added mpv.exe to wgc_excluded_processes in $cfgPath" -ForegroundColor Green
    } else {
        Write-Host "[Radeon VSR] mpv.exe is already excluded from WGC in $cfgPath" -ForegroundColor DarkGray
    }
}

Write-Host "[Radeon VSR] Done! Launch mpv with any local file to use raw YUV ArtCNN + libplacebo OLED HDR." -ForegroundColor Cyan
