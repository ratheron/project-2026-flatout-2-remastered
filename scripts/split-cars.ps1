<#
.SYNOPSIS
  Makes the pictures of the cars for the split-screen menu (plugin fo2_split) and packs them into work\split-cars\fo2_split.bfs.
.DESCRIPTION
  One picture per car and paint, rendered with Blender from the original game's own menu models and paints
  (python\fo2\carpics.py), never from the car textures of this mod: the plugin has to fit the plain game too.
  Pictures that are there already are kept, so it can be stopped and started again. workshop.ps1 puts the archive into
  the package. Its size has to be in fo2_split.cpp (PICTURES): that is how the plugin knows the right one.
  -Cars '1,25' or '1:2': only these cars or paints, and no packing. -Gpu renders on the graphics card.
  -Threads: how many processor threads may work, at low priority.
#>
param([string]$Cars, [switch]$Gpu, [int]$Samples = 48, [int]$Threads = 3, [int]$Width = 1024, [int]$Height = 512, [string]$Dir)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
if (-not $Dir) { $Dir = Join-Path $WorkDir 'split-cars' }
$src = Join-Path $Dir 'original'; $fix = Join-Path $Dir 'fixed'; $png = Join-Path $Dir 'png'; $out = Join-Path $Dir 'pictures'
New-Item -ItemType Directory -Force $src, $fix, $png, $out | Out-Null

# the original files; their DDS headers have a wrong size in one field, which the game does not mind but others do
if (-not (Test-Path "$src\data\menu\cars\car_1")) {
    foreach ($what in 'data/menu/cars/*', 'data/menu/cars/*/*', 'data/cars/shared/*') { & $BfsTool extract -f v2a -q (Join-Path $GameDir 'data.bfs') $src $what; if ($LASTEXITCODE) { throw "bfstool failed ($LASTEXITCODE)" } }
}
foreach ($d in @(Get-ChildItem $src -Recurse -Directory | Where-Object { Test-Path "$($_.FullName)\*.dds" })) {
    $rel = $d.FullName.Substring($src.Length); $to = "$png$rel"; if (Test-Path $to) { continue }
    New-Item -ItemType Directory -Force "$fix$rel", $to | Out-Null
    foreach ($f in Get-ChildItem $d.FullName -Filter *.dds) { $b = [IO.File]::ReadAllBytes($f.FullName); [BitConverter]::GetBytes(32).CopyTo($b, 0x4c); [IO.File]::WriteAllBytes("$fix$rel\$($f.Name)", $b) }
    & $Texconv -nologo -y -ft png -f R8G8B8A8_UNORM -m 1 -nogpu -o $to "$fix$rel\*.dds" | Out-Null
    if ($LASTEXITCODE) { throw "texconv failed in $rel" }
}

# every car a player can choose has five paints; the others (35 to 39) are for the stunts
$all = @(Get-ChildItem "$src\data\menu\cars" -Directory | Where-Object { @(Get-ChildItem $_.FullName -Filter 'skin*.dds').Count -eq 5 } | ForEach-Object { [int]($_.Name -replace '\D') } | Sort-Object)
$jobs = if ($Cars) { $Cars -split '[; ]+' | ForEach-Object { if ($_ -match ':') { $_ } else { $_ -split ',' | ForEach-Object { "${_}:1,2,3,4,5" } } } } else { $all | ForEach-Object { "${_}:1,2,3,4,5" } }
$jobs = @($jobs | Where-Object { $c, $p = $_ -split ':'; @($p -split ',' | Where-Object { -not (Test-Path "$out\car_${c}_$_.png") }) })
if ($jobs) {
    $env:FO2_GPU = if ($Gpu) { '1' } else { $null }
    $log = Join-Path $Dir 'render.log'
    $arg = @('-b', '-t', "$Threads", '-P', "`"$RepoDir\python\fo2\carpics.py`"", '--', "`"$src`"", "`"$png`"", "`"$out`"", "$Width", "$Height", "$Samples") + $jobs
    $p = Start-Process $Blender -ArgumentList $arg -PassThru -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    $null = $p.Handle; $p.PriorityClass = 'BelowNormal'; "$($p.Id)" | Set-Content (Join-Path $Dir 'blender.pid'); $p.WaitForExit()
    Select-String -Path $log -Pattern '^car \d|^renders on|^no picture|Error' | ForEach-Object Line
    if ($p.ExitCode) { throw "Blender failed ($($p.ExitCode)), see $log" }
}
if ($Cars) { return }

$missing = foreach ($c in $all) { foreach ($n in 1..5) { if (-not (Test-Path "$out\car_${c}_$n.png")) { "car_${c}_$n" } } }
if ($missing) { throw "pictures are missing: $($missing -join ' ')" }
$stage = Join-Path $Dir 'stage'; if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
$to = New-Item -ItemType Directory -Force (Join-Path $stage 'data\menu\split')
& $Texconv -nologo -y -ft dds -f BC3_UNORM -m 0 -sepalpha -nogpu -o $to.FullName "$out\car_*.png" | Out-Null
if ($LASTEXITCODE) { throw 'texconv failed' }
$bfs = Join-Path $Dir 'fo2_split.bfs'
& $BfsTool archive -f v2a --file-version 05050420 --filter fo2 --copy-filter none -l 9 -q $bfs $stage
if ($LASTEXITCODE -or -not (Test-Path $bfs)) { throw "bfstool failed ($LASTEXITCODE)" }
Add-BfsPadding $bfs
$size = (Get-Item $bfs).Length; $cpp = Join-Path $RepoDir 'plugin\fo2_split.cpp'
'{0}: {1} pictures, {2:N1} MB' -f $bfs, @(Get-ChildItem $to -Filter *.dds).Count, ($size / 1MB)
if ([IO.File]::ReadAllText($cpp) -notmatch "PICTURES = $size;") { Write-Host "fo2_split.cpp needs: PICTURES = $size" -ForegroundColor Yellow }
