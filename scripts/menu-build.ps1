<#
.SYNOPSIS
  Menu backgrounds and the Workshop package of the Menu part in one go: menu-build.ps1 -Pictures <folder>, back: menu-build.ps1 -Back next_race_bg
.DESCRIPTION
  -Pictures: clean 5120x2160 PNGs named after their screen (generic6_bg.png: start and loading screen, next_race_bg.png:
  next race, cup standings, multiplayer; the names in assets\data\menu\backgrounds; an ending like _a_clean_5120x2160
  is left out). They go to backgrounds\new\ and are used instead of the first ones, which stay as they are. -Back <name> takes
  a new one out again (it is kept in work\menu-backgrounds-out\; everything in assets\data would be packed). Overlays (logo, chevrons, bars) are laid over them again, so logo and
  loading bar keep their places at every screen shape.
  Then python\fo2\menu_backgrounds.py builds the screens and workshop.ps1 the package (work\workshop\flatout2026_menu).
  -NoPackage leaves that out. Nothing is installed or uploaded.
#>
param([string]$Pictures, [string[]]$Back, [switch]$NoPackage)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
Add-Type -AssemblyName System.Drawing
$cfg = [IO.File]::ReadAllText((Join-Path $RepoDir 'docs\menu-backgrounds.json')) | ConvertFrom-Json
$names = @($cfg.screens.PSObject.Properties.Name | ForEach-Object { if ($cfg.sources.$_) { $cfg.sources.$_ } else { $_ } } | Select-Object -Unique)
if ($Pictures) {
    $new = @(Get-ChildItem $Pictures -Filter *.png | ForEach-Object { @{ file = $_.FullName; name = $_.BaseName -replace '_[^_]+_clean_\d+x\d+$', '' } } | Where-Object { $names -contains $_.name })
    if (-not $new) { throw "no picture in $Pictures is named after a screen: $($names -join ', ')" }
    $twice = @($new | Group-Object { $_.name } | Where-Object Count -gt 1); if ($twice) { throw "more than one picture for $($twice.Name -join ', ')" }
    foreach ($n in $new) { $b = [Drawing.Image]::FromFile($n.file); $s = "$($b.Width)x$($b.Height)"; $b.Dispose(); if ($s -ne ($cfg.canvas -join 'x')) { throw "$($n.file) is $s, not $($cfg.canvas -join 'x')" } }
    foreach ($n in $new) { $to = Join-Path $AssetsDir ($cfg.instead -replace '\{name\}', $n.name); New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null; Copy-Item $n.file $to -Force; "new: $($n.name)" }
}
foreach ($n in $Back) {
    $f = Join-Path $AssetsDir ($cfg.instead -replace '\{name\}', $n); if (-not (Test-Path $f)) { throw "no new picture for $n" }
    $o = Join-Path $WorkDir 'menu-backgrounds-out'; New-Item -ItemType Directory -Force $o | Out-Null; Move-Item $f $o -Force; "back to the one before: $n"
}
& $Python (Join-Path $RepoDir 'python\fo2\menu_backgrounds.py'); if ($LASTEXITCODE) { throw "menu_backgrounds.py failed ($LASTEXITCODE)" }
if (-not $NoPackage) { & "$PSScriptRoot\workshop.ps1" -Item flatout2026_menu }
