#Requires -RunAsAdministrator
<#
.SYNOPSIS
    One-time local Code Signing certificate setup for Radeon VSR on Windows 11.
.DESCRIPTION
    Creates a 4096-bit RSA SHA-256 Code Signing certificate ("CN=RadeonVSR Local Publisher")
    in Cert:\CurrentUser\My and imports its public .cer into ALL THREE required machine stores:
      - Cert:\LocalMachine\Root
      - Cert:\LocalMachine\TrustedPublisher
      - Cert:\LocalMachine\TrustedPeople  (MANDATORY for Sparse MSIX Add-AppxPackage!)
    Private key stays in Windows CNG store; .pfx is never written or committed.
#>
[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$subject = "CN=RadeonVSR Local Publisher"
$cerPath = Join-Path $PSScriptRoot "..\installer\RadeonVSR_Local.cer"

$existing = Get-ChildItem "Cert:\CurrentUser\My" |
    Where-Object { $_.Subject -eq $subject -and $_.HasPrivateKey -and $_.NotAfter -gt (Get-Date) } |
    Sort-Object NotAfter -Descending |
    Select-Object -First 1

if ($existing -and -not $Force) {
    Write-Host "[Signing] Reusing existing valid certificate: $($existing.Thumbprint)" -ForegroundColor Cyan
    $cert = $existing
} else {
    Write-Host "[Signing] Creating 4096-bit RSA SHA-256 CodeSigningCert ($subject)..." -ForegroundColor Cyan
    $cert = New-SelfSignedCertificate `
        -Type CodeSigningCert `
        -Subject $subject `
        -FriendlyName "Radeon VSR Local Publisher" `
        -KeyAlgorithm RSA `
        -KeyLength 4096 `
        -HashAlgorithm SHA256 `
        -CertStoreLocation "Cert:\CurrentUser\My" `
        -NotAfter (Get-Date).AddYears(5)
    Write-Host "[Signing] Created certificate: $($cert.Thumbprint)" -ForegroundColor Green
}

New-Item -ItemType Directory -Force -Path (Split-Path $cerPath -Parent) | Out-Null
Export-Certificate -Cert $cert -FilePath $cerPath -Force | Out-Null

foreach ($store in @(
    "Cert:\LocalMachine\Root",
    "Cert:\LocalMachine\TrustedPublisher",
    "Cert:\LocalMachine\TrustedPeople"
)) {
    Import-Certificate -FilePath $cerPath -CertStoreLocation $store | Out-Null
    Write-Host "[Signing] Imported public cert into $store" -ForegroundColor Green
}

Write-Host "[Signing] Ready! Run .\scripts\sign.ps1 to sign radeon-vsr.exe, RadeonVSR_Sparse.msix, and setup." -ForegroundColor Cyan
