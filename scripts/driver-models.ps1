<#
.SYNOPSIS
  Builds the nine driver models and their skins (code in drivers\) and puts them into assets\. The whole way: docs\drivers.md.
.DESCRIPTION
  Work folder: work\drivers. What has to be there first (docs\drivers.md says how it is made):
    pictures\<name>\   body_front, body_back, body_left, head_front, head_left, head_back, head_34, head_low, head_rear (.png)
    cache\             face points, masks, mattes, surface normals and enlarged pictures (drivers\tools\detect.sh, lab.sh, bodyup.sh)
    hands\             hands_male.npz, hands_female.npz (drivers\hands), cuff_sofia.npz (drivers\sofia\cuff.py)
    kit\current\       two of the earlier models as a starting shape (python -m fo2.heads), male_2.bgm and female_3.bgm with their .png
  Steps:
    -Lay     lays out one tree per character in work\drivers\build\<name>: shared tools, own tools, kit, pictures
    (none)   lays out, builds every character (drivers\<name>\driver.py is his configuration), joins, writes the skins
    -Only    only these characters; the join needs all nine built once
    -Apply   copies the result into assets\data; -Revert brings back what was there before
  The game loads one model per gender for everybody. So male.bgm / female.bgm hold all characters of a gender: each one's
  u coordinates are moved by his number, the skin carries the number in one corner, and pro_skin.sha draws only the matching
  one. The plugin fo2_drivers.asi loads the own models (<skin>.bgm) instead, which are finer. One skin serves both.
  Found by testing: the game draws only the first surface of a driver, up to 65,535 points and 65,535 triangles.
#>
param([switch]$Lay, [switch]$Apply, [switch]$Revert, [switch]$NoBuild, [string[]]$Only, [int]$Size = 2048, [int]$Jobs = 1)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
$src = Join-Path $RepoDir 'drivers'; $w = Join-Path $WorkDir 'drivers'; $build = Join-Path $w 'build'; $out = Join-Path $w 'out'; $before = Join-Path $w 'before'
$skins = [ordered]@{ playerman = 'male_1'; jack = 'male_2'; jason = 'male_3'; ray = 'male_4'; frank = 'male_5'; playerwoman = 'female_1'; sofia = 'female_2'; katie = 'female_3'; sally = 'female_4' }
$files = @('data\shader\pro_skin.sha', 'data\drivers\ragdoll\male.bgm', 'data\drivers\ragdoll\female.bgm') + @($skins.Values | ForEach-Object { "data\drivers\ragdoll\$_.bgm"; "data\drivers\ragdoll\$_.dds" })
if ($Revert) {
    if (-not (Test-Path $before)) { throw 'nothing to bring back' }
    foreach ($f in $files) { $b = Join-Path $before $f; $t = Join-Path $AssetsDir $f; if (Test-Path $b) { Copy-Item $b $t -Force } elseif (Test-Path $t) { Remove-Item $t } }
    Write-Host 'assets\ has the drivers from before again'; return
}
function New-Folder([string]$Path) { New-Item -ItemType Directory -Force $Path | Out-Null }
function Add-Junction([string]$Path, [string]$To) { if (-not (Test-Path $Path)) { New-Item -ItemType Junction -Path $Path -Target $To | Out-Null } }

# the kit: our Python part, the game's smoothed bodies (the reference for proportions, hands and bone weights) and its bones
$kit = Join-Path $w 'kit'; foreach ($d in $kit, "$w\cache", "$w\hands", $build) { New-Folder $d }
Copy-Item "$src\kit\*.py" $kit
foreach ($f in 'bgm.py', 'w32.py') { [IO.File]::WriteAllText("$kit\$f", [IO.File]::ReadAllText((Join-Path $RepoDir "python\fo2\$f")).Replace('from fo2.w32', 'from w32')) }
if (-not (Test-Path "$kit\base_male.bgm")) {
    $o = Join-Path $WorkDir 'original'; foreach ($g in 'male', 'female') { $null = Get-OriginalFile "data/drivers/ragdoll/$g.bgm" $o; Copy-Item (Get-OriginalFile "data/drivers/ragdoll/${g}_bones.ini" $o) $kit }
    $env:PYTHONPATH = "$RepoDir\python;$env:PYTHONPATH"; & $Python -B -m fo2.drivers --src "$o\data\drivers\ragdoll" --out "$w\smooth"; if ($LASTEXITCODE) { throw 'fo2.drivers failed' }
    foreach ($g in 'male', 'female') { Copy-Item (Get-ChildItem "$w\smooth" -Recurse -Filter "$g.bgm" | Select-Object -First 1).FullName "$kit\base_$g.bgm" }
}

$names = @($skins.Keys | Where-Object { -not $Only -or $Only -contains $_ })
foreach ($n in $names) {
    $t = Join-Path $build $n; New-Folder "$t\$n\work"; New-Folder "$t\tools"
    Copy-Item "$src\tools\*" "$t\tools" -Exclude 'build.py', 'pattern.py'; Copy-Item "$src\$n\tools\*.py" "$t\tools"; Get-ChildItem "$w\hands" -Filter *.npz | Copy-Item -Destination "$t\tools"
    Copy-Item "$src\$n\driver.py", "$src\tools\build.py" "$t\$n\work"
    # auto.py measures every other face as the difference from Jack's: his pictures, and his settings as they were at the start
    if ($n -ne 'jack') { New-Folder "$t\jack\work"; Copy-Item "$src\tools\pattern.py" "$t\jack\work\driver.py" }
    foreach ($p in @($n, 'jack' | Select-Object -Unique)) { if (Test-Path "$w\pictures\$p") { Copy-Item "$w\pictures\$p\*.png" "$t\$p" } }
    Add-Junction "$t\kit" $kit; Add-Junction "$t\tools\cache" "$w\cache"
}
if ($Lay) { Write-Host "laid out in ${build}: $($names -join ', ')"; return }

# --preview: the shipped drivers were made with it. It divides the body once instead of twice before the folds are cut in, and writes to work\, not model\
if (-not $NoBuild) {
    $env:OMP_NUM_THREADS = '3'; $env:OPENBLAS_NUM_THREADS = '3'
    for ($i = 0; $i -lt $names.Count; $i += $Jobs) {
        $now = @($names[$i..([Math]::Min($i + $Jobs, $names.Count) - 1)])
        $p = foreach ($n in $now) { $x = Start-Process $Python -ArgumentList '-B', 'build.py', '--preview' -WorkingDirectory "$build\$n\$n\work" -NoNewWindow -PassThru -RedirectStandardOutput "$build\$n\$n\work\build.log" -RedirectStandardError "$build\$n\$n\work\build.err"; $null = $x.Handle; $x }
        $p | Wait-Process
        foreach ($n in $now) { if (-not (Select-String 'kit.check \[\]' "$build\$n\$n\work\build.log" -Quiet)) { throw "$n is not built, see $build\$n\$n\work\build.err" }
            New-Folder "$build\$n\$n\model"; foreach ($e in 'npz', 'parts.npz', 'low.npz', 'png') { if (Test-Path "$build\$n\$n\work\$n.$e") { Copy-Item "$build\$n\$n\work\$n.$e" "$build\$n\$n\model" -Force } }; Write-Host "$n built" }
    }
}
# join
$j = Join-Path $build 'join'; New-Folder "$j\tools"; Copy-Item "$src\join\*.py" "$j\tools"; Add-Junction "$j\kit" $kit
$rag = Join-Path $out 'data\drivers\ragdoll'; New-Folder $rag; New-Folder (Join-Path $out 'data\shader')
& $Python -B "$j\tools\join.py" $build $rag; if ($LASTEXITCODE) { throw 'join.py failed' }
foreach ($n in $skins.Keys) { $s = $skins[$n]; $png = "$out\$s.png"; Copy-Item "$build\$n\$n\model\$n.png" $png -Force; Convert-PngToDds $png "$rag\$s.dds" 'BC3_UNORM' 0 $Size $Size 0.5; Remove-Item $png }
& $Python -B "$j\tools\shared.py" $rag number; if ($LASTEXITCODE) { throw 'shared.py could not write the numbers into the skins' }
# the game's own driver shader, only its pixel shader is ours
$sha = [IO.File]::ReadAllText((Get-OriginalFile 'data/shader/pro_skin.sha' (Join-Path $WorkDir 'original'))); $a = $sha.IndexOf('pixelshader pSdr'); $b = $sha.IndexOf('Technique T0')
if ($a -lt 0 -or $b -lt $a) { throw 'pro_skin.sha: pixel shader block not found' }
$ps = [IO.File]::ReadAllText((Join-Path $src 'pro_skin_ps.txt')).Replace("`r`n", "`n").TrimEnd().Replace("`n", "`r`n")
[IO.File]::WriteAllText((Join-Path $out 'data\shader\pro_skin.sha'), $sha.Substring(0, $a) + $ps + "`r`n`r`n" + $sha.Substring($b), [Text.Encoding]::ASCII)
if ($Apply) {
    foreach ($f in $files) {
        $t = Join-Path $AssetsDir $f; $b = Join-Path $before $f
        if ((Test-Path $t) -and -not (Test-Path $b)) { New-Folder (Split-Path $b); Copy-Item $t $b }
        New-Folder (Split-Path $t); Copy-Item (Join-Path $out $f) $t -Force
    }
    Write-Host 'the new drivers are in assets\, install.ps1 -Part drivers packs them'
}
