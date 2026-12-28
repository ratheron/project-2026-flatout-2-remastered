<#
.SYNOPSIS
  The menus' track pictures from captures of the game (menus\track-shots), for the Menu part.
.DESCRIPTION
  python\fo2\track_pictures.py makes loading screens, tournament and event pictures and the atlases of the small
  pictures from -Captures (<id>.bgr of shot.asi); this packs the atlases as DDS (DXT5 with mipmaps, like the other
  menu graphics) and lays everything into -Out: data\menu\ and mods\flatout2026_menu\menu-pictures\.
  -Out is a staging folder by default (work\track-pictures\out), so the pictures can be looked at first;
  -Out assets puts them into the mod.
  -Originals: refs\ of menus\track-shots. -Only: shots or atlases with these beginnings.
#>
param([Parameter(Mandatory)][string]$Captures, [Parameter(Mandatory)][string]$Originals, [string]$Out, [string[]]$Only, [switch]$NoMatch)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
Add-Type -AssemblyName System.Drawing
$work = Join-Path $WorkDir 'track-pictures'; if (-not $Out) { $Out = Join-Path $work 'out' } elseif ($Out -eq 'assets') { $Out = $AssetsDir }
$atl = Join-Path $work 'original'; New-Item -ItemType Directory -Force $atl | Out-Null
$game = Join-Path $WorkDir 'original\data\menu'
$spec = [IO.File]::ReadAllText((Join-Path $RepoDir 'docs\track-tiles.json')) | ConvertFrom-Json
foreach ($n in $spec.atlases.PSObject.Properties.Name) { if (-not (Test-Path (Join-Path $atl "$n.png"))) { [void](Convert-DdsToPng (Join-Path $game "$n.dds") (Join-Path $atl $n)) } }
$env:PYTHONPATH = Join-Path $RepoDir 'python'
$a = @('-m', 'fo2.track_pictures', $Captures, '--originals', $Originals, '--atlases', $atl, '--out', $work) + $(if ($NoMatch) { '--no-match' }) + $(if ($Only) { @('--only') + $Only })
& $Python @a; if ($LASTEXITCODE) { throw "track_pictures.py failed ($LASTEXITCODE)" }
$menu = Join-Path $Out 'data\menu'; $big = Join-Path $Out 'mods\flatout2026_menu\menu-pictures'; New-Item -ItemType Directory -Force $menu, $big | Out-Null
Get-ChildItem (Join-Path $work 'data\menu') -Filter *.tga | Move-Item -Destination $menu -Force
Get-ChildItem (Join-Path $work 'menu-pictures') -Filter *.jpg | Move-Item -Destination $big -Force
foreach ($p in Get-ChildItem (Join-Path $work 'atlas-png') -Filter *.png) {
    $b = [Drawing.Image]::FromFile($p.FullName); $w = $b.Width; $h = $b.Height; $b.Dispose()
    Convert-PngToDds $p.FullName (Join-Path $menu "$($p.BaseName).dds") 'BC3_UNORM' -Width $w -Height $h; Remove-Item $p.FullName
}
'{0} files, {1:N0} MB in {2}' -f (Get-ChildItem $Out -Recurse -File).Count, ((Get-ChildItem $Out -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), $Out
