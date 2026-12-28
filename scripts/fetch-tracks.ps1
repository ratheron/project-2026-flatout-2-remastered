<#
.SYNOPSIS
  Extracts what the coverage analysis needs for every track layout and copies
  it to the lab: geometry\track_geom.w32 and data\splines.ai per layout, and the
  area texture folders (data\tracks\<area>\textures).
.DESCRIPTION
  Files come from zoom_platform.bfs when it has them (it overrides data.bfs),
  else from data.bfs. Lab layout: ~/fo2work/tracks/<area>/<track>/<layout>/ and
  ~/fo2work/textures/<area>/.
#>
param([switch]$NoUpload)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\lab.ps1"
$orig = Join-Path $WorkDir 'original'
$data = & $BfsTool list -f v2a -q --raw (Join-Path $GameDir 'data.bfs')
$zoom = & $BfsTool list -f v2a -q --raw (Join-Path $GameDir 'zoom_platform.bfs')

$want = ($data + $zoom) | Sort-Object -Unique | Where-Object {
    $_ -match '^data/tracks/(?!garagetest)[^/]+/[^/]+/[a-z]/(geometry/track_geom\.w32|data/splines\.ai)$'
}
foreach ($p in $want) { Get-OriginalFile $p $orig | Out-Null }
Write-Host "layout files: $($want.Count)"

# Texture folders: one extract per folder and archive (filters don't recurse).
$areas = $want | ForEach-Object { ($_ -split '/')[2] } | Sort-Object -Unique
foreach ($area in $areas) {
    $dir = "data/tracks/$area/textures"
    $target = Join-Path $orig $dir
    $expected = ($data + $zoom) | Where-Object { $_ -like "$dir/*" } | Sort-Object -Unique
    $have = if (Test-Path $target) { (Get-ChildItem $target -File).Count } else { 0 }
    if ($have -lt $expected.Count) {
        & $BfsTool extract -f v2a -q (Join-Path $GameDir 'data.bfs') $orig "$dir/*"
        if ($zoom -like "$dir/*") { & $BfsTool extract -f v2a -q (Join-Path $GameDir 'zoom_platform.bfs') $orig "$dir/*" }
    }
    Write-Host "$dir : $((Get-ChildItem $target -File).Count) files"
}

if (-not $NoUpload) {
    Send-LabDir (Join-Path $orig 'data\tracks') 'fo2work/tracks-src'
    Invoke-Lab @'
cd ~/fo2work
for d in tracks-src/*/textures; do a=$(basename $(dirname $d)); mkdir -p textures/$a; cp -u $d/* textures/$a/; done
for f in tracks-src/*/*/*/geometry/track_geom.w32; do l=$(dirname $(dirname $f)); mkdir -p tracks/${l#tracks-src/}; cp -u $f tracks/${l#tracks-src/}/; done
for f in tracks-src/*/*/*/data/splines.ai; do l=$(dirname $(dirname $f)); mkdir -p tracks/${l#tracks-src/}; cp -u $f tracks/${l#tracks-src/}/; done
ls -d tracks/*/*/* | wc -l
'@
}
