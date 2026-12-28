<#
.SYNOPSIS
  Writes the list of the track textures the mod has so far (work\installed-tracks.csv) and copies it to the lab: world\ground\all_prepare.py starts from it.
.DESCRIPTION
  One line per texture under assets\data\tracks: path, key (first 12 digits of the MD5 of the game's own file; many tracks share pictures),
  width and height the new picture should get (those of the first upscale, chosen by python -m fo2.allocate) and the DXT format.
#>
param([switch]$NoUpload)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
$orig = Join-Path $WorkDir 'original'; $file = Join-Path $WorkDir 'installed-tracks.csv'
$rows = foreach ($f in Get-ChildItem (Join-Path $AssetsDir 'data\tracks') -Recurse -Filter *.dds) {
    $p = $f.FullName.Substring($AssetsDir.Length + 1).Replace('\', '/'); $d = Get-DdsFormat $f.FullName
    [pscustomobject]@{ Path = $p; Hash = (Get-FileHash (Get-OriginalFile $p $orig) -Algorithm MD5).Hash.Substring(0, 12); W = $d.Width; H = $d.Height; F = $d.FourCC }
}
$rows | Export-Csv $file -NoTypeInformation -Encoding UTF8; Write-Host "$(@($rows).Count) textures -> $file"
if (-not $NoUpload) { . "$PSScriptRoot\lab.ps1"; Invoke-Lab 'mkdir -p ~/fo2work/gen/all'; scp -q $file "${Lab}:fo2work/gen/all/" }
