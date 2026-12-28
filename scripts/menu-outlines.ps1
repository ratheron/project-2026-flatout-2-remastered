<#
.SYNOPSIS
  Gender choice: the drawn selection outlines, exactly over the figures at every screen shape.
.DESCRIPTION
  The game shows one of two outlines (male/female_gender_selection in data/menu/track_racing_1.dds)
  over gender_selection_bg, in frames placed by profilesmenu.bed. Each is drawn as a layer on
  the background canvas (docs/menu-backgrounds.json, outlines). This
  - cuts both out at full resolution into a new atlas (assets/data/menu/track_racing_1.dds),
  - writes track_racing_1.bed and profilesmenu.bed for the plain 4:3 game and for each of Zoom's
    folders: only the atlas size, the two rectangles and the two frames change. The frame covers the
    outline's box on the canvas; the background is a centred crop of it, so both line up.
  One layout unit is crop width / 640 pixels wide and canvas height / 480 pixels high.
  The Menu part (docs/parts.json) packs the result.
#>
param([string]$Config = (Join-Path (Split-Path $PSScriptRoot) 'docs\menu-backgrounds.json'))
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System; using System.Drawing; using System.Drawing.Imaging; using System.Runtime.InteropServices;
public static class Outline {
    static byte[] Read(Bitmap b) {
        var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        var p = new byte[b.Width * 4 * b.Height]; Marshal.Copy(d.Scan0, p, 0, p.Length); b.UnlockBits(d); return p;
    }
    // bounding box of the pixels with any alpha
    public static Rectangle Box(Bitmap b) {
        var p = Read(b); int w = b.Width, h = b.Height, x0 = w, y0 = h, x1 = -1, y1 = -1;
        for (int y = 0, i = 3; y < h; y++) for (int x = 0; x < w; x++, i += 4) if (p[i] != 0) {
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
        return x1 < 0 ? Rectangle.Empty : Rectangle.FromLTRB(x0, y0, x1 + 1, y1 + 1);
    }
    // copies src's box into the atlas pixels as they are
    public static void Copy(Bitmap src, Rectangle r, byte[] atlas, int aw, int ax, int ay) {
        var p = Read(src);
        for (int y = 0; y < r.Height; y++) Buffer.BlockCopy(p, ((r.Y + y) * src.Width + r.X) * 4, atlas, ((ay + y) * aw + ax) * 4, r.Width * 4);
    }
    // invisible pixels get the glow's mean colour, so filtering does not pull a dark rim into the edge
    public static void Fill(byte[] a) {
        double b = 0, g = 0, r = 0, n = 0;
        for (int i = 0; i < a.Length; i += 4) { double w = a[i + 3]; b += a[i] * w; g += a[i + 1] * w; r += a[i + 2] * w; n += w; }
        for (int i = 0; i < a.Length; i += 4) if (a[i + 3] == 0) { a[i] = (byte)(b / n); a[i + 1] = (byte)(g / n); a[i + 2] = (byte)(r / n); }
    }
    public static Bitmap ToBitmap(byte[] a, int w, int h) {
        var b = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        var d = b.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        Marshal.Copy(a, 0, d.Scan0, a.Length); b.UnlockBits(d); return b;
    }
}
'@

$cfg = Get-Content $Config -Raw | ConvertFrom-Json
$oc = $cfg.outlines
$CW = [int]$cfg.canvas[0]; $CH = [int]$cfg.canvas[1]; $A = [int]$oc.atlas
$f = { param($x) ([double]$x).ToString('0.####', [Globalization.CultureInfo]::InvariantCulture) }

# the atlas: both boxes side by side, on DXT block borders, a transparent margin around each
$pad = 8; $x = $pad
$atlas = New-Object byte[] ($A * $A * 4)
$items = foreach ($o in $oc.items) {
    $p = Join-Path $AssetsDir ($cfg.layers.Replace('{layer}', $o.layer).Replace('/', '\'))
    $b = [Drawing.Bitmap]::FromFile($p)
    if ($b.Width -ne $CW -or $b.Height -ne $CH) { throw "$p is $($b.Width)x$($b.Height), expected ${CW}x$CH" }
    $r = [Outline]::Box($b); if ($r.IsEmpty) { throw "$p is empty" }
    $l = ($r.Left -band -bnot 3); $t = ($r.Top -band -bnot 3)
    $r = [Drawing.Rectangle]::FromLTRB($l, $t, [math]::Min($CW, ($r.Right + 3) -band -bnot 3), [math]::Min($CH, ($r.Bottom + 3) -band -bnot 3))
    if ($x + $r.Width + $pad -gt $A -or $r.Height + 2 * $pad -gt $A) { throw "the outlines do not fit into ${A}x$A" }
    [Outline]::Copy($b, $r, $atlas, $A, $x, $pad); $b.Dispose()
    "  {0}: {1}x{2} at {3},{4} on the canvas" -f $o.layer, $r.Width, $r.Height, $r.X, $r.Y | Write-Host
    [pscustomobject]@{ Cfg = $o; Box = $r; AX = $x; AY = $pad }
    $x += $r.Width + 2 * $pad
}
[Outline]::Fill($atlas)
$tmp = Join-Path $WorkDir 'menu-outlines'; New-Item -ItemType Directory -Force $tmp | Out-Null
$png = Join-Path $tmp 'track_racing_1.png'
$b = [Outline]::ToBitmap($atlas, $A, $A); $b.Save($png); $b.Dispose()
Convert-PngToDds $png (Join-Path $AssetsDir 'data\menu\track_racing_1.dds') 'BC3_UNORM'

# the scripts, per screen shape ('' = the game's own 4:3 files)
foreach ($t in $oc.targets.PSObject.Properties) {
    $v = @($cfg.variants | Where-Object { $_.suffix -eq $t.Value })[0]
    $w = [math]::Round($CH * $v.aspect[0] / $v.aspect[1]); $ox = ($CW - $w) / 2; $ux = $w / 640; $uy = $CH / 480
    $sub = if ($t.Name -eq '4_3') { '' } else { "$($t.Name)/" }
    $dir = Join-Path $WorkDir $(if ($sub) { 'originals-zoom' } else { 'originals' })
    foreach ($file in "data/menu/${sub}track_racing_1.bed", "data/scripts/${sub}profilesmenu.bed") {
        $s = [IO.File]::ReadAllText((Get-OriginalFile $file $dir), [Text.Encoding]::GetEncoding(28591))
        $rules = @()
        if ($file -like '*track_racing_1.bed') {
            $rules += , @('(?m)^track_racing_1_size\s*=\s*\{[^}]*\}', "track_racing_1_size = { $(& $f ($A / $ux)), $(& $f ($A / $uy)) }")
            foreach ($i in $items) {
                $rules += , @("\b$($i.Cfg.resource)\s*=\s*\{[^}]*\}", ("{0} = {{ {1}, {2}, {3}, {4} }}" -f $i.Cfg.resource, (& $f ($i.AX / $ux)), (& $f ($i.AY / $uy)), (& $f ($i.Box.Width / $ux)), (& $f ($i.Box.Height / $uy))))
            }
        } else {
            foreach ($i in $items) {
                $rules += , @("Frame\{Name=`"$($i.Cfg.frame)`",Position=POS\([^,]*,\d+\),Size=SIZE\([^,]*,\d+\)\}", ("Frame{{Name=`"{0}`",Position=POS({1},{2}),Size=SIZE({3},{4})}}" -f $i.Cfg.frame, (& $f (($i.Box.X - $ox) / $ux)), (& $f ($i.Box.Y / $uy)), (& $f ($i.Box.Width / $ux)), (& $f ($i.Box.Height / $uy))))
            }
        }
        foreach ($rule in $rules) {
            $n = [regex]::Matches($s, $rule[0]).Count
            if ($n -ne 1) { throw "${file}: '$($rule[0])' found $n times, expected once" }
            $s = [regex]::Replace($s, $rule[0], $rule[1].Replace('$', '$$'))
        }
        $out = Join-Path $AssetsDir $file.Replace('/', '\')
        New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
        [IO.File]::WriteAllText($out, $s, [Text.Encoding]::GetEncoding(28591))
        "  $file"
    }
}
