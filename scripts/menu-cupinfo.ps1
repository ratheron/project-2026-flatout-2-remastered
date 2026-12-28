<#
.SYNOPSIS
  Cup-info screen (careercupinfomenu) for 21:9, 16:10 and 4:3: the six race tiles where they sit at 16:9.
.DESCRIPTION
  Zoom lays the menus out on the 640x480 grid spread over the full screen width and narrows element
  widths per aspect ratio in its own copies of the menu scripts (data/scripts/16_9, 16_10, 21_9 in
  zoom_platform.bfs). In its 21:9 cup-info script the trophy backdrop ends up about 43 grid units
  (340 px at 5120 wide) right of the track picture, and at every size other than 16:9 the tiles land
  elsewhere on the redrawn background than at 16:9, off the band drawn for them.
  At 4:3 the game's first script is used (data/scripts itself, target 4_3); its upper tile stuck out of the band.
  This writes data/scripts/<zoom>/careercupinfomenu.bed for each target in docs/menu-backgrounds.json
  (cupinfo.targets) from Zoom's 16:9 script: every tile (window, track picture, completed shade and
  text, trophy backdrop, trophy, the current race's frame and its slide) at the same place and pixel
  size on the background canvas as at 16:9. The background is a centred crop of the canvas
  (python/fo2/menu_backgrounds.py), so the tiles stay on the band at every size. Nothing else of the script
  changes; Zoom's own target script may differ from its 16:9 one only in the lines rewritten here.
  The new places fit the large picture, which only the plugin fo2_menu.asi shows (it sets
  FO2_PICTURES); without it the game stretches the 4:3 one, and Zoom's own script is used as it is.
  So the file holds both.
  The Menu part (docs/parts.json) packs the result; it loads after zoom_platform.bfs and wins.
#>
param([string]$Config = (Join-Path (Split-Path $PSScriptRoot) 'docs\menu-backgrounds.json'))
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$cfg = Get-Content $Config -Raw | ConvertFrom-Json
$ci = $cfg.cupinfo
$CW = [double]$cfg.canvas[0]; $CH = [double]$cfg.canvas[1]
$inv = [Globalization.CultureInfo]::InvariantCulture
$zoomDir = Join-Path $WorkDir 'originals-zoom'
function Get-Script([string]$Zoom) { ($ci.script -f $(if ($Zoom -eq '4_3') { '' } else { $Zoom })).Replace('//', '/') }      # 4:3 has no folder of its own
function Read-Script([string]$Zoom) { [IO.File]::ReadAllText((Get-OriginalFile (Get-Script $Zoom) $zoomDir), [Text.Encoding]::ASCII) }
function Get-CropWidth([string]$Suffix) {
    $v = @($cfg.variants | Where-Object { $_.suffix -eq $Suffix })[0]
    if (-not $v) { throw "no variant '$Suffix' in $Config" }
    [math]::Round($CH * $v.aspect[0] / $v.aspect[1])
}

$base = Read-Script $ci.base
$w0 = Get-CropWidth $ci.base_suffix; $u0 = $w0 / 640; $ox0 = ($CW - $w0) / 2

# Zoom's 16:9 values (grid units, children relative to their tile window) -> pixels on the canvas.
# Each entry: the exact text in Zoom's 16:9 script, and its numbers in 16:9 grid units.
$child = @(
    @{ old = 'POS(182-26*3/4,0),Size=SIZE(52*3/4,47)';  fmt = 'POS({0},0),Size=SIZE({1},47)';  v = @((182 - 26 * 3 / 4), (52 * 3 / 4)); n = 1 }   # trophy backdrop
    @{ old = 'POS(195-30*3/4,11),Size=SIZE(24*3/4,26)'; fmt = 'POS({0},11),Size=SIZE({1},26)'; v = @((195 - 30 * 3 / 4), (24 * 3 / 4)); n = 1 }   # trophy
    @{ old = 'POS(0+26*3/4,0),Size=SIZE(193*3/4,47)';   fmt = 'POS({0},0),Size=SIZE({1},47)';  v = @((26 * 3 / 4), (193 * 3 / 4));     n = 2 }   # picture, completed shade
    @{ old = 'POS((96+26)*3/4,15)';                     fmt = 'POS({0},15)';                   v = @(((96 + 26) * 3 / 4));             n = 1 }   # "completed" text
    @{ old = 'image_selected=Frame{Position=POS(-1,-1),Size=SIZE(193,47)'; fmt = 'image_selected=Frame{{Position=POS({0},-1),Size=SIZE({1},47)'; v = @(-1, 193); n = 1 }   # current race frame
    @{ old = 'POS(w.position[1]+40,w.position[2])';     fmt = 'POS(w.position[1]+{0},w.position[2])'; v = @(40); n = 1 }                     # its slide
)
$posBlock = [regex]'(?s)local positions=\{(.*?)\}'

foreach ($t in $ci.targets.PSObject.Properties) {
    $zoom = $t.Name; $w = Get-CropWidth $t.Value; $u = $w / 640; $ox = ($CW - $w) / 2
    $f = { param($x) ([double]$x).ToString('0.###', $inv) }
    $s = $base; $touched = @()
    foreach ($c in $child) {
        $count = ([regex]::Matches($s, [regex]::Escape($c.old))).Count
        if ($count -ne $c.n) { throw "Zoom's $($ci.base) script: '$($c.old)' found $count times, expected $($c.n)" }
        $vals = @($c.v | ForEach-Object { & $f ($_ * $u0 / $u) })
        $s = $s.Replace($c.old, ($c.fmt -f $vals))
    }
    $m = $posBlock.Match($s); if (-not $m.Success) { throw "Zoom's $($ci.base) script: no 'local positions' table" }
    $rows = [regex]::Matches($m.Groups[1].Value, 'POS\((\d+),(\d+)\)')
    if ($rows.Count -ne 6) { throw "Zoom's $($ci.base) script: $($rows.Count) tile positions, expected 6" }
    $block = $m.Groups[1].Value
    foreach ($r in $rows) {
        $x = [double]$r.Groups[1].Value
        $block = $block.Replace($r.Value, ('POS({0},{1})' -f (& $f ((($x * $u0) + $ox0 - $ox) / $u)), $r.Groups[2].Value))
    }
    $s = $s.Substring(0, $m.Groups[1].Index) + $block + $s.Substring($m.Groups[1].Index + $m.Groups[1].Length)

    # Zoom's own script for this size may differ from its 16:9 one only where this rewrote lines
    $a = $base -split "`r`n"; $b = (Read-Script $zoom) -split "`r`n"; $n = $s -split "`r`n"
    if ($a.Count -ne $b.Count -or $a.Count -ne $n.Count) { throw "Zoom's $zoom script has $($b.Count) lines, its $($ci.base) one $($a.Count)" }
    for ($i = 0; $i -lt $a.Count; $i++) {
        if ($a[$i] -ne $b[$i] -and $a[$i] -eq $n[$i]) { throw "Zoom's $zoom script differs from $($ci.base) at line $($i + 1), which this does not rewrite" }
        if ($a[$i] -ne $n[$i]) { $touched += $i + 1 }
    }
    $out = Join-Path $AssetsDir ('data\' + (Get-Script $zoom).Substring(5).Replace('/', '\'))
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    $both = "if FO2_PICTURES and FO2_PICTURES.next_race_bg then`r`n`r`n$s`r`n`r`nelse    -- Zoom's own`r`n`r`n$(Read-Script $zoom)`r`n`r`nend`r`n"
    [IO.File]::WriteAllText($out, $both, [Text.Encoding]::ASCII)
    "  {0} ({1} wide): lines {2} -> {3}" -f $zoom, $w, ($touched -join ','), $out
}
