<#
.SYNOPSIS
  Encodes the generative track textures (SeedVR2 / SDXL, picked by hand) to the game's DDS format.
.DESCRIPTION
  Input:  work\remote\gen\final.json (hash, size, archive paths) and work\remote\gen\out\<hash>.png (RGBA),
          both made on the lab by finish.py and fetched with Receive-LabDir.
  Output: work\gen-tracks\data\tracks\... Each file keeps the DXT format of the original and has a full mip
          chain if the original had mips. Nothing under assets\ or in the game is touched.
  -Apply  puts the encoded files into assets\data (install.ps1 packs from there). The files they replace go to
          work\gen-tracks-before first, once, so -Revert can bring them back.
  Re-runs only encode what is missing or older than its picture.
#>
param([switch]$Apply, [switch]$Revert)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'   # texconv inherits it
$base = Join-Path $WorkDir 'remote\gen'; $out = Join-Path $WorkDir 'gen-tracks'; $before = Join-Path $WorkDir 'gen-tracks-before'
$orig = Join-Path $WorkDir 'original'
$items = Get-Content (Join-Path $base 'final.json') -Raw | ConvertFrom-Json

function Copy-Tree([string]$From, [string]$To) {
    foreach ($i in $items) { foreach ($p in $i.paths) {
        $s = Join-Path $From $p; $d = Join-Path $To $p
        if (Test-Path $s) { New-Item -ItemType Directory -Force (Split-Path $d) | Out-Null; Copy-Item $s $d -Force }
    } }
}
if ($Revert) {
    if (-not (Test-Path $before)) { throw 'nothing to bring back' }
    # a texture the mod did not have before must go again
    foreach ($i in $items) { foreach ($p in $i.paths) { if (-not (Test-Path (Join-Path $before $p)) -and (Test-Path (Join-Path $AssetsDir $p))) { Remove-Item (Join-Path $AssetsDir $p) } } }
    Copy-Tree $before $AssetsDir; Write-Host 'earlier textures are back in assets\ (run install.ps1 -Part world)'; return
}

$n = 0; $done = 0; $bytes = [long]0; $was = [long]0; $t0 = Get-Date
$tmpDir = Join-Path $base 'enc'; New-Item -ItemType Directory -Force $tmpDir | Out-Null
foreach ($i in $items) {
    $png = Join-Path $base "out\$($i.hash).png"
    if (-not (Test-Path $png)) { throw "missing $png" }
    $made = @{}
    foreach ($p in $i.paths) {
        $dst = Join-Path $out $p
        if (-not (Test-Path $dst) -or (Get-Item $dst).LastWriteTime -lt (Get-Item $png).LastWriteTime) {
            $f = Get-DdsFormat (Get-OriginalFile $p $orig); $key = "$($f.Format) $($f.Mips -gt 1)"
            if (-not $made[$key]) {
                $tmp = Join-Path $tmpDir "$($i.hash).png"; Copy-Item $png $tmp -Force
                Convert-PngToDds $tmp $dst $f.Format $(if ($f.Mips -gt 1) { 0 } else { 1 })
                Remove-Item $tmp; $made[$key] = $dst; $n++
            } else { New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null; Copy-Item $made[$key] $dst -Force }
        }
        $bytes += (Get-Item $dst).Length; $a = Join-Path $AssetsDir $p; if (Test-Path $a) { $was += (Get-Item $a).Length }
    }
    $done++; if ($done % 100 -eq 0) { Write-Host ("{0} of {1}, {2:N0} s" -f $done, $items.Count, ((Get-Date) - $t0).TotalSeconds) }
}
Write-Host ("encoded {0} textures; all files {1:N0} MB, the installed ones {2:N0} MB" -f $n, ($bytes / 1MB), ($was / 1MB))

if ($Apply) {
    if (-not (Test-Path $before)) { Copy-Tree $AssetsDir $before }
    Copy-Tree $out $AssetsDir; Write-Host 'new textures are in assets\ (run install.ps1 -Part world)'
}
