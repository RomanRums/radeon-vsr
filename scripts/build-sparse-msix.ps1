<#
.SYNOPSIS
    Generates Sparse MSIX logo PNG assets and packs installer/RadeonVSR_Sparse.msix via Windows SDK makeappx.exe.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

function Find-MakeAppx {
    $cmd = Get-Command makeappx.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $kits = "C:\Program Files (x86)\Windows Kits\10\bin"
    if (Test-Path $kits) {
        $verDirs = Get-ChildItem $kits -Directory |
            Where-Object { $_.Name -like "10.*" } |
            Sort-Object Name -Descending
        foreach ($d in $verDirs) {
            $cand = Join-Path $d.FullName "x64\makeappx.exe"
            if (Test-Path $cand) { return $cand }
        }
    }
    throw "Windows SDK makeappx.exe not found!"
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$msixDir = Join-Path $repoRoot "installer\sparse-msix"
$assetsDir = Join-Path $msixDir "Assets"
$outMsix = Join-Path $repoRoot "installer\RadeonVSR_Sparse.msix"

New-Item -ItemType Directory -Force -Path $assetsDir | Out-Null

# Generate crisp procedural AMD-Red diamond badge PNG assets via .NET System.Drawing
Add-Type -AssemblyName System.Drawing

function Write-BadgePng([string]$Path, [int]$Size) {
    $bmp = New-Object System.Drawing.Bitmap($Size, $Size, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.Clear([System.Drawing.Color]::FromArgb(255, 18, 19, 22))

    $pad = [int]([Math]::Round($Size * 0.12))
    $bgBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 237, 28, 36))
    $g.FillRectangle($bgBrush, $pad, $pad, $Size - 2 * $pad, $Size - 2 * $pad)

    $cx = [float]($Size / 2.0)
    $cy = [float]($Size / 2.0)
    $rOuter = [float]($Size * 0.24)
    $rInner = [float]($Size * 0.11)
    $ptsOuter = [System.Drawing.PointF[]]@(
        [System.Drawing.PointF]::new($cx, [float]($cy - $rOuter)),
        [System.Drawing.PointF]::new([float]($cx + $rOuter), $cy),
        [System.Drawing.PointF]::new($cx, [float]($cy + $rOuter)),
        [System.Drawing.PointF]::new([float]($cx - $rOuter), $cy)
    )
    $ptsInner = [System.Drawing.PointF[]]@(
        [System.Drawing.PointF]::new($cx, [float]($cy - $rInner)),
        [System.Drawing.PointF]::new([float]($cx + $rInner), $cy),
        [System.Drawing.PointF]::new($cx, [float]($cy + $rInner)),
        [System.Drawing.PointF]::new([float]($cx - $rInner), $cy)
    )
    $whiteBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(255, 245, 247, 250))
    $g.FillPolygon($whiteBrush, $ptsOuter)
    $g.FillPolygon($bgBrush, $ptsInner)

    $bmp.Save($Path, [System.Drawing.Imaging.ImageFormat]::Png)
    $whiteBrush.Dispose()
    $bgBrush.Dispose()
    $g.Dispose()
    $bmp.Dispose()
}

Write-BadgePng (Join-Path $assetsDir "StoreLogo.png") 50
Write-BadgePng (Join-Path $assetsDir "Square44x44Logo.png") 44
Write-BadgePng (Join-Path $assetsDir "Square150x150Logo.png") 150

$makeappx = Find-MakeAppx
Write-Host "[MSIX] Packing $outMsix with $makeappx ..." -ForegroundColor Cyan
& $makeappx pack /d $msixDir /p $outMsix /nv /o
if ($LASTEXITCODE -ne 0) {
    throw "makeappx.exe failed with exit code $LASTEXITCODE"
}
Write-Host "[MSIX] Packed successfully: $outMsix ($((Get-Item $outMsix).Length) bytes)" -ForegroundColor Green
