<#
.SYNOPSIS
  Encodes the World pictures that are not plain ground textures: skies, panoramas behind the tracks, window panes, props, plants and lawns.
.DESCRIPTION
  Input:  $Root\png\<path of the texture without data/ and .dds, "/" as "~">.png (RGBA), made on the lab by world\sky and world\leaves
          and fetched with -Fetch; the lawns come from world\lawn (work\lawn).
          Skies come ready encoded as $Root\dds\<same name>.dds (world\sky\bc1.py: DXT1 with dithering, texconv's shows bands).
  Output: $Root\stage\data\... (World) and $Root\stage-cars\data\... (the glass, which belongs to Cars). Format of the original (DXT1 / DXT3 / DXT5); mips if the original has them. Nothing under assets\ or in the game is touched.
  Skies      four side faces at 4096, the face straight above at 2048: the race cameras hardly ever see it (it starts 35 to 45 degrees above the horizon).
             A sky takes 32 MB of the game's 2 GB with five faces at 4096, 24 MB with the top at 2048, 8 MB with everything at 2048.
  -CloudBase width of the lower cloud picture (soft shading only).
  -BackSize  width of a panorama (4096: 21 MB with the mips it then needs, 2048: 4 MB without).
  -Apply     puts the encoded files into assets\data (install.ps1 -Part world packs them; the car glass goes with -Part cars).
             The files they replace go to $Root\before first, once per file, so -Revert can bring them back.
  -Only      limits the run to these paths (wildcards allowed), e.g. 'data/global/skybox/*'.
#>
param([int]$CloudBase = 1024, [int]$BackSize = 4096, [string[]]$Only = @('*'), [string]$Root, [switch]$Fetch, [switch]$Apply, [switch]$Revert)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
[Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'   # texconv inherits it
if (-not $Root) { $Root = Join-Path $WorkDir 'world-fixes' }
$png = Join-Path $Root 'png'; $out = Join-Path $Root 'stage'; $before = Join-Path $Root 'before'; $orig = Join-Path $Root 'orig'
if ($Fetch) { . "$PSScriptRoot\lab.ps1"; Receive-LabDir '~/fo2work/world26/final' $png; Receive-LabDir '~/fo2work/world26/dds' (Join-Path $Root 'dds') }
$items = foreach ($f in @(Get-ChildItem (Join-Path $Root 'dds') -Filter *.dds -EA SilentlyContinue) + @(Get-ChildItem $png -Filter *.png | Where-Object { -not (Test-Path (Join-Path $Root "dds\$($_.BaseName).dds")) }) | Sort-Object BaseName) { $p = 'data/' + $f.BaseName.Replace('~', '/') + '.dds'; if (@($Only | Where-Object { $p -like $_ }).Count) { [pscustomobject]@{ Png = $f; Path = $p } } }
function Get-StagePath([string]$p) { Join-Path $(if ($p -like 'data/cars/*') { "$Root\stage-cars" } else { $out }) $p }      # another part of the mod, kept apart
function Copy-One([string]$s, [string]$d) { New-Item -ItemType Directory -Force (Split-Path $d) | Out-Null; Copy-Item $s $d -Force }
if ($Revert) {
    $r = 0
    foreach ($i in $items) { $b = Join-Path $before $i.Path; $a = Join-Path $AssetsDir $i.Path
        if (Test-Path $b) { Copy-One $b $a; $r++ } elseif ((Test-Path "$b.none") -and (Test-Path $a)) { Remove-Item $a; $r++ } }
    Write-Host "$r earlier textures are back in assets\ (run install.ps1 -Part world,cars)"; return
}
$tmpDir = Join-Path $Root 'enc'; New-Item -ItemType Directory -Force $tmpDir | Out-Null; $n = 0; $done = @{}; $bytes = [long]0; $was = [long]0; $first = [long]0
foreach ($i in $items) {
    $dst = Get-StagePath $i.Path; $mark = "$dst.txt"; $o = Get-OriginalFile $i.Path $orig;
    if ($i.Png.Extension -eq '.dds') { if (-not (Test-Path $dst) -or -not (Test-Path $mark) -or (Get-Content $mark) -ne 'ready' -or (Get-Item $dst).LastWriteTime -lt $i.Png.LastWriteTime) { Copy-One $i.Png.FullName $dst; (Get-Item $dst).LastWriteTime = Get-Date; Set-Content $mark 'ready'; $n++ } }
    else {
    $f = Get-DdsFormat $o
    $img = [IO.File]::OpenRead($i.Png.FullName); $h = New-Object byte[] 24; [void]$img.Read($h, 0, 24); $img.Close()      # size from the PNG header
    $w = [int]$h[18] * 256 + $h[19]; $ht = [int]$h[22] * 256 + $h[23]; $mips = $f.Mips -gt 1
    if ($i.Path -like '*_clouds_bottom.dds') { $s = [Math]::Min($CloudBase, $w) } elseif ($i.Path -like '*_background*') { $s = [Math]::Min($BackSize, $w); if ($s -gt 2048) { $mips = $true } } else { $s = $w }
    $hh = [int]($ht * $s / $w); 
    $want = "$s $hh $mips"
    if (-not (Test-Path $dst) -or -not (Test-Path $mark) -or (Get-Content $mark) -ne $want -or (Get-Item $dst).LastWriteTime -lt $i.Png.LastWriteTime) {
        $same = "$((Get-FileHash $i.Png.FullName -Algorithm MD5).Hash) $want $($f.Format)"      # many tracks share a sky under different names
        if ($done[$same]) { Copy-One $done[$same] $dst }
        else { $tmp = Join-Path $tmpDir $i.Png.Name; Copy-Item $i.Png.FullName $tmp -Force; Convert-PngToDds $tmp $dst $f.Format $(if ($mips) { 0 } else { 1 }) $s $hh; Remove-Item $tmp; $done[$same] = $dst }
        (Get-Item $dst).LastWriteTime = Get-Date; Set-Content $mark $want; $n++
    } }
    $bytes += (Get-Item $dst).Length; $first += (Get-Item $o).Length; $a = Join-Path $AssetsDir $i.Path; if (Test-Path $a) { $was += (Get-Item $a).Length }
}
Write-Host ("encoded {0} textures; all {1} files {2:N0} MB, in assets now {3:N0} MB, the game's own {4:N0} MB" -f $n, @($items).Count, ($bytes / 1MB), ($was / 1MB), ($first / 1MB))
if ($Apply) {
    foreach ($i in $items) { $b = Join-Path $before $i.Path; $a = Join-Path $AssetsDir $i.Path
        if (-not (Test-Path $b) -and -not (Test-Path "$b.none")) { if (Test-Path $a) { Copy-One $a $b } else { New-Item -ItemType Directory -Force (Split-Path $b) | Out-Null; Set-Content "$b.none" '' } }
        Copy-One (Get-StagePath $i.Path) $a }
    Write-Host 'new textures are in assets\ (run install.ps1 -Part world,cars)'
}
