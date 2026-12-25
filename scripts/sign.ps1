<#
.SYNOPSIS
    Signs Radeon VSR binaries, Sparse MSIX package, and installer with SHA-256 + RFC 3161 timestamp.
.EXAMPLE
    .\scripts\sign.ps1
    .\scripts\sign.ps1 target\release\radeon-vsr.exe installer\RadeonVSR_Sparse.msix
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Targets,
    [string]$PublisherName = "RadeonVSR Local Publisher",
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"

function Find-SignTool {
    $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $kits = "C:\Program Files (x86)\Windows Kits\10\bin"
    if (Test-Path $kits) {
        $verDirs = Get-ChildItem $kits -Directory |
            Where-Object { $_.Name -like "10.*" } |
            Sort-Object Name -Descending
        foreach ($d in $verDirs) {
            $cand = Join-Path $d.FullName "x64\signtool.exe"
            if (Test-Path $cand) { return $cand }
        }
    }
    throw "Windows SDK signtool.exe not found!"
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if (-not $Targets -or $Targets.Count -eq 0) {
    $defaults = @(
        (Join-Path $repoRoot "target\release\radeon-vsr.exe"),
        (Join-Path $repoRoot "installer\RadeonVSR_Sparse.msix"),
        (Join-Path $repoRoot "installer\Output\RadeonVSR-Setup.exe")
    )
    $Targets = $defaults | Where-Object { Test-Path $_ }
}

if (-not $Targets -or $Targets.Count -eq 0) {
    throw "No target files found to sign. Build release binary / Sparse MSIX first."
}

$signtool = Find-SignTool
Write-Host "[Sign] Using $signtool" -ForegroundColor DarkGray

foreach ($file in $Targets) {
    $full = (Resolve-Path $file).Path
    Write-Host "[Sign] Signing $full ..." -ForegroundColor Cyan
    & $signtool sign /n $PublisherName /fd SHA256 /tr $TimestampUrl /td SHA256 $full
    if ($LASTEXITCODE -ne 0) {
        throw "signtool failed for $full (exit code $LASTEXITCODE). Did you run setup-local-signing.ps1 as Admin?"
    }
    $sig = Get-AuthenticodeSignature -FilePath $full
    Write-Host "[Sign] Verified: $($sig.Status) | Algo=$($sig.SignerCertificate.SignatureAlgorithm.FriendlyName)" -ForegroundColor Green
    if ($sig.Status -ne "Valid") {
        throw "Authenticode signature status is $($sig.Status) (expected Valid)!"
    }
}
