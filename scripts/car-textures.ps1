<#
.SYNOPSIS
  Encodes the generative car textures (SDXL over SeedVR2, both kept) to the game's DDS format.
.DESCRIPTION
  Input:  work\remote\cars26\{sdxl,seedvr2}\<car>-<skin>.png (RGBA, 4096), made on the lab by cars-all.sh;
          -Fetch gets them from there.
  Output: work\remote\gen-cars\data\cars\... in the DXT format of the original, with all mips.
          Nothing under assets\ or in the game is touched.
  Sizes:  skin1-5 are the players' cars, skinai1 only the opponents' (tested in the game), so they can differ.
          One 4096 livery takes 21 MB of the game's 2 GB, a 2048 one 5 MB. Shared textures keep their size.
  -Seed   liveries that take the SeedVR2 picture instead (names like car_43-skin1, wildcards allowed);
          docs\car-textures.json, if there is one, holds a lasting list of them ("seedvr2": [names]).
  -Only   limits the run to these liveries (for tests).
  -Apply  puts the encoded files into assets\data (install.ps1 packs from there). The files they replace go to
          work\remote\gen-cars-before first, once per file, so -Revert can bring them back.
  Re-runs only encode what is missing, older than its picture or of another size.
#>
param([int]$Player = 4096, [int]$Ai = 2048, [int]$Damaged = 2048, [string[]]$Seed = @(), [string[]]$Only = @('*'),
      [switch]$Fetch, [switch]$Apply, [switch]$Revert)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'   # texconv inherits it
$base = Join-Path $WorkDir 'remote\cars26'; $out = Join-Path $WorkDir 'remote\gen-cars'; $before = Join-Path $WorkDir 'remote\gen-cars-before'
$orig = Join-Path $WorkDir 'original'

if ($Fetch) {
    . "$PSScriptRoot\lab.ps1"
    foreach ($m in 'sdxl', 'seedvr2') { Receive-LabDir "~/fo2work/cars26/done/$m" (Join-Path $base $m) }
}
# car_10-skin1_damaged -> data/cars/car_10/skin1_damaged.dds, shared-tire_01 -> data/cars/shared/tire_01.dds
$items = foreach ($f in Get-ChildItem (Join-Path $base 'sdxl') -Filter *.png | Sort-Object Name) {
    $n = $f.BaseName; if (-not @($Only | Where-Object { $n -like $_ }).Count) { continue }
    $dir, $file = $n -split '-', 2
    [pscustomobject]@{ Name = $n; Path = "data/cars/$dir/$file.dds"; Shared = $dir -eq 'shared' }
}
function Copy-One([string]$s, [string]$d) { New-Item -ItemType Directory -Force (Split-Path $d) | Out-Null; Copy-Item $s $d -Force }
if ($Revert) {
    $r = 0
    foreach ($i in $items) {
        $b = Join-Path $before $i.Path; $a = Join-Path $AssetsDir $i.Path
        if (Test-Path $b) { Copy-One $b $a; $r++ } elseif ((Test-Path "$b.none") -and (Test-Path $a)) { Remove-Item $a; $r++ }
    }
    Write-Host "$r earlier textures are back in assets\ (run install.ps1 -Part cars)"; return
}

$list = Join-Path $RepoDir 'docs\car-textures.json'
if (Test-Path $list) { $Seed += @((Get-Content $list -Raw | ConvertFrom-Json).seedvr2) }
$n = 0; $bytes = [long]0; $was = [long]0; $t0 = Get-Date; $k = 0
$tmpDir = Join-Path $base 'enc'; New-Item -ItemType Directory -Force $tmpDir | Out-Null
foreach ($i in $items) {
    $model = if (@($Seed | Where-Object { $_ -and $i.Name -like $_ }).Count) { 'seedvr2' } else { 'sdxl' }
    $png = Join-Path $base "$model\$($i.Name).png"; if (-not (Test-Path $png)) { throw "missing $png" }
    $dst = Join-Path $out $i.Path; $mark = "$dst.txt"      # which picture and size the file was made from
    $size = if ($i.Shared) { 0 } elseif ($i.Name -like '*_damaged') { $Damaged } elseif ($i.Name -like '*-skinai*') { $Ai } else { $Player }
    $want = "$model $size"
    if (-not (Test-Path $dst) -or -not (Test-Path $mark) -or (Get-Content $mark) -ne $want -or (Get-Item $dst).LastWriteTime -lt (Get-Item $png).LastWriteTime) {
        $f = Get-DdsFormat (Get-OriginalFile $i.Path $orig)
        $tmp = Join-Path $tmpDir "$($i.Name).png"; Copy-Item $png $tmp -Force
        Convert-PngToDds $tmp $dst $f.Format $(if ($f.Mips -gt 1) { 0 } else { 1 }) $size $size
        Remove-Item $tmp; Set-Content $mark $want; $n++
    }
    $bytes += (Get-Item $dst).Length; $a = Join-Path $AssetsDir $i.Path; if (Test-Path $a) { $was += (Get-Item $a).Length }
    $k++; if ($k % 50 -eq 0) { Write-Host ("{0} of {1}, {2:N0} s" -f $k, @($items).Count, ((Get-Date) - $t0).TotalSeconds) }
}
Write-Host ("encoded {0} textures; all {1} files {2:N0} MB, the installed ones {3:N0} MB" -f $n, @($items).Count, ($bytes / 1MB), ($was / 1MB))

if ($Apply) {
    foreach ($i in $items) {
        $b = Join-Path $before $i.Path; $a = Join-Path $AssetsDir $i.Path
        # kept once per file; ".none" = the mod did not have this one before
        if (-not (Test-Path $b) -and -not (Test-Path "$b.none")) {
            if (Test-Path $a) { Copy-One $a $b } else { New-Item -ItemType Directory -Force (Split-Path $b) | Out-Null; Set-Content "$b.none" '' }
        }
        Copy-One (Join-Path $out $i.Path) $a
    }
    Write-Host 'new textures are in assets\ (run install.ps1 -Part cars)'
}
