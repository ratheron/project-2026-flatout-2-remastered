<#
.SYNOPSIS
  Draws the Workshop preview of the Menu part over in-game screenshots.
.DESCRIPTION
  -Style panel (the default): a menu screen of the mod (assets\workshop\flatout2026_menu\screenshot.png) with the
  title at the bottom, and at the right, on the panel of the other previews, three pieces of the 4K menus: pictures
  (tile1..3.png, 16:9 pieces of further screenshots).
  -Style before: the same screen twice, left as the game has it (before.png), right with the mod (screenshot.png),
  the hazard tape between them.
  Writes <Out>.jpg (1600x900, for Steam) and <Out>.png (for the Mod Manager: 16:9, under 1 MB).
  -Cut: for each small picture the part of its screenshot, 'x,y,width,height' in parts of the screen (0..1), chosen so that
  text is whole or not in it at all; without it the whole screenshot is used. -Main: the same for the large picture
  (and before.png), for a screen whose bottom row would stick out behind the title.
  -Mark writes NOT FINAL across a corner, for drafts.
#>
param([ValidateSet('panel', 'before')][string]$Style = 'panel', [string]$Dir, [string]$Out, [string]$Mark, [string[]]$Cut = @(), [string]$Main)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
if (-not $Dir) { $Dir = Join-Path $AssetsDir 'workshop\flatout2026_menu' }
if (-not $Out) { $Out = Join-Path $Dir 'preview' }
Add-Type -AssemblyName System.Drawing
if (-not ('MenuArt' -as [type])) { Add-Type -ReferencedAssemblies System.Drawing @"
using System; using System.Drawing; using System.Drawing.Drawing2D;
public static class MenuArt {
    static readonly Color Hi = Color.FromArgb(255, 205, 50), Lo = Color.FromArgb(240, 120, 10), Ink = Color.FromArgb(18, 16, 14), Panelc = Color.FromArgb(18, 18, 19), Line = Color.FromArgb(225, 225, 220);
    static GraphicsPath Word(string text, float size, float cx, float cy) {
        var q = new GraphicsPath(FillMode.Winding); using (var f = new FontFamily("Bahnschrift Condensed")) q.AddString(text, f, (int)FontStyle.Bold, size, new PointF(0, 0), StringFormat.GenericTypographic);
        var r = q.GetBounds(); using (var m = new Matrix()) { m.Translate(cx, cy); m.Shear(-0.2f, 0); m.Translate(-r.X - r.Width / 2, -r.Y - r.Height / 2); q.Transform(m); } return q;
    }
    static GraphicsPath Slant(float cx, float cy, float w, float h) { float s = h * 0.24f / 2; var p = new GraphicsPath(); p.AddPolygon(new[] { new PointF(cx - w / 2 + s, cy - h / 2), new PointF(cx + w / 2 + s, cy - h / 2), new PointF(cx + w / 2 - s, cy + h / 2), new PointF(cx - w / 2 - s, cy + h / 2) }); return p; }
    static void Shadow(Graphics g, GraphicsPath p) { var st = g.Save(); g.TranslateTransform(0, 6); using (var b = new SolidBrush(Color.FromArgb(130, 0, 0, 0))) g.FillPath(b, p); g.Restore(st); }
    public static void Plate(Graphics g, string text, float cx, float cy, float w, float h, float size) {
        using (var p = Slant(cx, cy, w, h)) using (var q = Word(text, size, cx, cy)) using (var ink = new SolidBrush(Ink)) using (var pen = new Pen(Ink, 10) { LineJoin = LineJoin.Round }) using (var f = new LinearGradientBrush(new RectangleF(cx - w, cy - h / 2 - 1, w * 2, h + 2), Hi, Lo, 90f)) { Shadow(g, p); g.DrawPath(pen, p); g.FillPath(f, p); g.FillPath(ink, q); }
    }
    public static void Dark(Graphics g, string text, float cx, float cy, float w, float h, float size) {
        using (var p = Slant(cx, cy, w, h)) using (var q = Word(text, size, cx, cy)) using (var b = new SolidBrush(Panelc)) using (var t = new SolidBrush(Color.FromArgb(240, 238, 230))) { Shadow(g, p); g.FillPath(b, p); g.FillPath(t, q); }
    }
    // the picture fills the rectangle; what does not fit is cut evenly
    public static void Fill(Graphics g, Image im, float x, float y, float w, float h, float fx) {
        float k = Math.Max(w / im.Width, h / im.Height), sw = w / k, sh = h / k; g.DrawImage(im, new RectangleF(x, y, w, h), new RectangleF((im.Width - sw) * fx, (im.Height - sh) / 2, sw, sh), GraphicsUnit.Pixel);
    }
    public static void Tile(Graphics g, Image im, float cx, float cy, float w, float h) {
        using (var p = Slant(cx, cy, w, h)) { Shadow(g, p); var st = g.Save(); g.SetClip(p); float s = h * 0.24f; Fill(g, im, cx - w / 2 - s / 2, cy - h / 2, w + s, h, 0.5f); g.Restore(st); using (var pen = new Pen(Line, 4) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p); }
    }
    // tape from (top, 0) to (bottom, H), its right edge there
    public static void Tape(Graphics g, int H, float top, float bottom, float tape) {
        var st = g.Save(); using (var p = new GraphicsPath()) { p.AddPolygon(new[] { new PointF(top - tape, 0), new PointF(top, 0), new PointF(bottom, H), new PointF(bottom - tape, H) }); g.SetClip(p); g.Clear(Hi);
            using (var b = new SolidBrush(Ink)) for (int y = -200; y < H + 200; y += 92) { float x0 = Math.Min(top, bottom) - tape - 30, x1 = Math.Max(top, bottom) + 30, d = (x1 - x0) * 1.1f; g.FillPolygon(b, new[] { new PointF(x0, y + d), new PointF(x1, y), new PointF(x1, y + 46), new PointF(x0, y + d + 46) }); } }
        g.Restore(st); using (var pen = new Pen(Ink, 6)) { g.DrawLine(pen, top - tape, 0, bottom - tape, H); g.DrawLine(pen, top, 0, bottom, H); }
    }
    public static void Panel(Graphics g, int W, int H, float top, float bottom) { using (var b = new SolidBrush(Panelc)) g.FillPolygon(b, new[] { new PointF(top, 0), new PointF(W, 0), new PointF(W, H), new PointF(bottom, H) }); }
    public static void Left(Graphics g, Image im, int W, int H, float top, float bottom) { var st = g.Save(); using (var p = new GraphicsPath()) { p.AddPolygon(new[] { new PointF(0, 0), new PointF(top, 0), new PointF(bottom, H), new PointF(0, H) }); g.SetClip(p); Fill(g, im, 0, 0, W, H, 0.5f); } g.Restore(st); }
    public static void Draft(Graphics g, string text, float x, float y) { using (var f = new Font("Arial", 22, FontStyle.Bold)) using (var b = new SolidBrush(Color.FromArgb(220, 200, 0, 0))) { var s = g.MeasureString(text, f); g.FillRectangle(b, x, y, s.Width + 12, s.Height + 6); g.DrawString(text, f, Brushes.White, x + 6, y + 3); } }
}
"@ }
$W = 1600; $H = 900
$img = New-Object Drawing.Bitmap $W, $H; $g = [Drawing.Graphics]::FromImage($img); $g.SmoothingMode = 'AntiAlias'; $g.PixelOffsetMode = 'HighQuality'; $g.InterpolationMode = 'HighQualityBicubic'
function Open-Part([string]$Name, [string]$Part) {
    $t = [Drawing.Bitmap]::FromFile((Join-Path $Dir $Name)); if (-not $Part) { return $t }
    $c = $Part -split ',' | ForEach-Object { [double]::Parse($_, [Globalization.CultureInfo]::InvariantCulture) }
    $t.Clone((New-Object Drawing.Rectangle ([int]($c[0] * $t.Width)), ([int]($c[1] * $t.Height)), ([int]($c[2] * $t.Width)), ([int]($c[3] * $t.Height))), 'Format32bppArgb'); $t.Dispose()
}
$shot = Open-Part 'screenshot.png' $Main
if ($Style -eq 'panel') {
    $g.Clear([Drawing.Color]::FromArgb(18, 18, 19)); [MenuArt]::Fill($g, $shot, 0, 0, 1290, $H, 0.12)
    [MenuArt]::Panel($g, $W, $H, 1286, 1210); [MenuArt]::Tape($g, $H, 1286, 1210, 36)
    foreach ($i in 0..2) { $t = Open-Part "tile$($i + 1).png" $Cut[$i]
        [MenuArt]::Tile($g, $t, (1431 - 24 * $i), (165 + 285 * $i), 250, 225); $t.Dispose() }
    [MenuArt]::Plate($g, '4K MENUS', 420, 812, 520, 104, 92); [MenuArt]::Dark($g, 'UP TO 5120 x 2160', 890, 812, 400, 74, 50)
} else {
    [MenuArt]::Fill($g, $shot, 0, 0, $W, $H, 0.5); $old = Open-Part 'before.png' $Main
    [MenuArt]::Left($g, $old, $W, $H, 850, 750); $old.Dispose(); [MenuArt]::Tape($g, $H, 868, 768, 36)
    [MenuArt]::Dark($g, 'BEFORE', 330, 812, 320, 90, 72); [MenuArt]::Plate($g, '4K MENUS', 1210, 812, 520, 104, 92)
}
if ($Mark) { [MenuArt]::Draft($g, $Mark, 14, 14) }
$shot.Dispose(); $g.Dispose()
$jpg = [Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq 'image/jpeg'
foreach ($q in 92, 88, 84, 80) { $ep = New-Object Drawing.Imaging.EncoderParameters 1; $ep.Param[0] = New-Object Drawing.Imaging.EncoderParameter ([Drawing.Imaging.Encoder]::Quality), ([long]$q); $img.Save("$Out.jpg", $jpg, $ep); if ((Get-Item "$Out.jpg").Length -lt 1000000) { break } }
foreach ($pw in 1024, 960, 896, 832, 768, 704) {
    $small = New-Object Drawing.Bitmap $pw, ([int]($pw * 9 / 16)), ([Drawing.Imaging.PixelFormat]::Format24bppRgb); $sg = [Drawing.Graphics]::FromImage($small); $sg.InterpolationMode = 'HighQualityBicubic'; $sg.PixelOffsetMode = 'HighQuality'; $sg.DrawImage($img, 0, 0, $small.Width, $small.Height); $sg.Dispose()
    $f = "$Out.png"; $small.Save($f, [Drawing.Imaging.ImageFormat]::Png); $small.Dispose(); if ((Get-Item $f).Length -lt 1000000) { break }
}
$img.Dispose()
Get-ChildItem "$Out.*" | ForEach-Object { '{0} {1:N0} KB' -f $_.Name, ($_.Length / 1KB) }
