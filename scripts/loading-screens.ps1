<#
.SYNOPSIS
  Builds the career loading screens (data/menu/loading_ai1-7*.tga).
.DESCRIPTION
  For each opponent: the cut-out full-body picture over the hand-made 21:9
  background, the head placed as in the original screens, then every size the
  game and Zoom use cut from the middle of that one picture (plain 4:3 scaled
  to the original 1024x768, _169, _1610, _219 at full resolution, _720 scaled).
  docs/loading-screens.json holds the sources, slots, framing and sizes.
  Output: assets\data\menu (or -OutDir); the composed pictures as PNG in
  work\loading-screens.
.PARAMETER Slot
  Only these slots (1-7).
.PARAMETER OutDir
  Write the .tga files here instead of assets\data\menu (for trials).
#>
param([int[]]$Slot = 1..7, [string]$OutDir)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\tga.ps1"
Add-Type -AssemblyName System.Drawing

$cfg = Get-Content (Join-Path $RepoDir 'docs\loading-screens.json') -Raw | ConvertFrom-Json
$heads = (Get-Content (Join-Path $RepoDir 'docs\menu-portraits.json') -Raw | ConvertFrom-Json).heads
if (-not $OutDir) { $OutDir = Join-Path $AssetsDir 'data\menu' }
$pngDir = Join-Path $WorkDir 'loading-screens'
New-Item -ItemType Directory -Force $OutDir, $pngDir | Out-Null

foreach ($n in $Slot) {
    $name = $cfg.slots[$n - 1]
    $bgs = @(Get-ChildItem (Join-Path $AssetsDir ($cfg.background.Replace('{n}', "$n").Replace('/', '\'))))
    if ($bgs.Count -ne 1) { throw "slot ${n}: expected one background, found $($bgs.Count)" }
    $src = [Drawing.Bitmap]::FromFile($bgs[0].FullName)
    $W = $src.Width; $H = $src.Height
    $canvas = New-Object Drawing.Bitmap $W, $H, ([Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $g = [Drawing.Graphics]::FromImage($canvas)
    $g.DrawImage($src, 0, 0, $W, $H); $src.Dispose()

    $dp = Join-Path $AssetsDir ($cfg.driver.Replace('{name}', $name).Replace('/', '\'))
    if (-not (Test-Path $dp)) { throw "slot ${n}: missing driver picture $dp" }
    $face = $heads.$name; if (-not $face) { throw "slot ${n}: no heads entry for $name in docs\menu-portraits.json" }
    $drv = [Drawing.Bitmap]::FromFile($dp)
    # the 4:3 middle of the background, and the face's place in it (eyes and mouth rows)
    $w43 = $H * 4 / 3; $x43 = ($W - $w43) / 2
    $s = ($cfg.frame.mouth - $cfg.frame.eyes) * $H / ($face.mouth - $face.eyes)
    $dx = $x43 + $cfg.frame.face_x * $w43 - $face.x * $s
    $dy = $cfg.frame.eyes * $H - $face.eyes * $s
    $g.InterpolationMode = 'HighQualityBicubic'; $g.PixelOffsetMode = 'HighQuality'; $g.CompositingQuality = 'HighQuality'
    $ia = New-Object Drawing.Imaging.ImageAttributes; $ia.SetWrapMode([Drawing.Drawing2D.WrapMode]::TileFlipXY)
    $dest = New-Object Drawing.Rectangle ([int][math]::Round($dx)), ([int][math]::Round($dy)), ([int][math]::Round($drv.Width * $s)), ([int][math]::Round($drv.Height * $s))
    $g.DrawImage($drv, $dest, 0, 0, $drv.Width, $drv.Height, [Drawing.GraphicsUnit]::Pixel, $ia)
    $g.Dispose(); $drv.Dispose()
    Write-Host ("  loading_ai{0} : {1}, scaled {2:N2}x" -f $n, $name, $s)
    $canvas.Save((Join-Path $pngDir "loading_ai$n.png"))

    foreach ($v in $cfg.variants) {
        $a = $v.aspect[0] / $v.aspect[1]
        if ($W / $H -ge $a) { $cw = [int][math]::Round($H * $a); $ch = $H } else { $cw = $W; $ch = [int][math]::Round($W / $a) }
        # sides that are multiples of 4: with others the game ends if the picture is smaller than the screen (install.ps1)
        if ($cw % 4) { $cw += 4 - $cw % 4 }; if ($ch % 4) { $ch += 4 - $ch % 4 }
        if ($cw -gt $W -or $ch -gt $H) { throw "slot ${n}: the background's sides must be multiples of 4 ($W x $H)" }
        $rect = New-Object Drawing.Rectangle ([int](($W - $cw) / 2)), ([int](($H - $ch) / 2)), $cw, $ch
        $crop = $canvas.Clone($rect, [Drawing.Imaging.PixelFormat]::Format24bppRgb)
        if ($v.size) { $r = Resize-Bitmap $crop $v.size[0] $v.size[1]; $crop.Dispose(); $crop = $r }
        ConvertTo-Tga $crop (Join-Path $OutDir "loading_ai$n$($v.suffix).tga")
        $crop.Dispose()
    }
    $canvas.Dispose()
}
Write-Host "loading screens written to $OutDir"
