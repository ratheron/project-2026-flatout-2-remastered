<#
.SYNOPSIS
  Draws the Workshop preview of the split-screen plugin over an in-game screenshot.
.DESCRIPTION
  assets\workshop\fo2_split\screenshot.png is a capture of a race with four players. The hazard tape lies on
  the lines between the views, a controller with the number of the player at the top of each view.
  -Style panel (the default) puts the controllers on a panel at the right like the two other previews, and
  the title on a band between the views.
  Writes preview.jpg (1600x900, for Steam) and preview.png (for the Mod Manager: 16:9, under 1 MB).
#>
param([ValidateSet('cross', 'panel')][string]$Style = 'panel', [string]$Shot, [string]$Out)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$dir = Join-Path $AssetsDir 'workshop\fo2_split'
if (-not $Shot) { $Shot = Join-Path $dir 'screenshot.png' }
if (-not $Out) { $Out = Join-Path $dir 'preview' }
Add-Type -AssemblyName System.Drawing
if (-not ('SplitArt' -as [type])) { Add-Type -ReferencedAssemblies System.Drawing @"
using System; using System.Collections.Generic; using System.Drawing; using System.Drawing.Drawing2D;
public static class SplitArt {
    static readonly Color Hi = Color.FromArgb(255, 205, 50), Lo = Color.FromArgb(240, 120, 10), Ink = Color.FromArgb(18, 16, 14), Line = Color.FromArgb(225, 225, 220), Orange = Color.FromArgb(250, 150, 25), Part = Color.FromArgb(30, 31, 34), Body = Color.FromArgb(58, 60, 64);
    static void Fill(Graphics g, GraphicsPath p, Color a, Color b, Color line, float lw) {
        var r = p.GetBounds(); using (var f = new LinearGradientBrush(new RectangleF(r.X, r.Y - 1, r.Width, r.Height + 2), a, b, 90f)) g.FillPath(f, p);
        using (var pen = new Pen(line, lw) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p);
    }
    static void Dot(Graphics g, double x, double y, double r, Color fill, Color line, float lw) {
        using (var b = new SolidBrush(fill)) g.FillEllipse(b, (float)(x - r), (float)(y - r), (float)(2 * r), (float)(2 * r));
        if (lw > 0) using (var p = new Pen(line, lw)) g.DrawEllipse(p, (float)(x - r), (float)(y - r), (float)(2 * r), (float)(2 * r));
    }
    // text, slanted, its middle at (cx, cy)
    static GraphicsPath Word(string text, float size, float cx, float cy) {
        var q = new GraphicsPath(FillMode.Winding); using (var f = new FontFamily("Bahnschrift Condensed")) q.AddString(text, f, (int)FontStyle.Bold, size, new PointF(0, 0), StringFormat.GenericTypographic);
        var r = q.GetBounds(); using (var m = new Matrix()) { m.Translate(cx, cy); m.Shear(-0.2f, 0); m.Translate(-r.X - r.Width / 2, -r.Y - r.Height / 2); q.Transform(m); } return q;
    }
    static void Shadow(Graphics g, GraphicsPath p, float dy) { var st = g.Save(); g.TranslateTransform(0, dy); using (var b = new SolidBrush(Color.FromArgb(130, 0, 0, 0))) g.FillPath(b, p); g.Restore(st); }
    static GraphicsPath Slant(float cx, float cy, float w, float h, float s) { var p = new GraphicsPath(); p.AddPolygon(new[] { new PointF(cx - w / 2 + s, cy - h / 2), new PointF(cx + w / 2 + s, cy - h / 2), new PointF(cx + w / 2 - s, cy + h / 2), new PointF(cx - w / 2 - s, cy + h / 2) }); return p; }
    public static void Plate(Graphics g, string text, float cx, float cy, float w, float h, float size) {
        using (var p = Slant(cx, cy, w, h, h * 0.24f)) using (var q = Word(text, size, cx, cy)) using (var ink = new SolidBrush(Ink)) {
            Shadow(g, p, 6); using (var pen = new Pen(Ink, 10) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p); Fill(g, p, Hi, Lo, Ink, 1); g.FillPath(ink, q); }
    }
    public static void Dark(Graphics g, string text, float cx, float cy, float w, float h, float size) {
        using (var p = Slant(cx, cy, w, h, h * 0.24f)) using (var q = Word(text, size, cx, cy)) using (var b = new SolidBrush(Color.FromArgb(18, 18, 19))) using (var t = new SolidBrush(Color.FromArgb(240, 238, 230))) { Shadow(g, p, 5); g.FillPath(b, p); g.FillPath(t, q); }
    }
    public static void Pad(Graphics g, float cx, float cy, float k, string number) {
        var st = g.Save(); g.TranslateTransform(cx, cy); g.ScaleTransform(k, k);
        var half = new[] { 62,-88, 80,-104, 120,-112, 150,-100, 190,-84, 206,-30, 222,40, 236,100, 232,150, 196,156, 160,160, 140,110, 112,78, 100,66, 80,62, 60,62 };
        var r = new List<PointF>(); for (int i = 0; i < half.Length; i += 2) r.Add(new PointF(half[i], half[i + 1]));
        var l = new List<PointF>(r); l.Reverse(); for (int i = 0; i < l.Count; i++) l[i] = new PointF(-l[i].X, l[i].Y);
        using (var p = new GraphicsPath()) { p.AddBeziers(r.ToArray()); p.AddLine(r[r.Count - 1], l[0]); p.AddBeziers(l.ToArray()); p.CloseFigure();
            using (var pen = new Pen(Ink, 20) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p); Fill(g, p, Color.FromArgb(92, 95, 100), Color.FromArgb(40, 41, 45), Line, 6); }
        Dot(g, -128, -42, 33, Part, Line, 4); Dot(g, -128, -42, 19, Body, Line, 2);
        foreach (var q in new[] { new[] { 0, -27 }, new[] { 27, 0 }, new[] { 0, 27 }, new[] { -27, 0 } }) Dot(g, 132 + q[0], -42 + q[1], 12, Part, Line, 4);
        using (var q = Word(number, 150, 0, -10)) { using (var pen = new Pen(Ink, 18) { LineJoin = LineJoin.Round }) g.DrawPath(pen, q); var r2 = q.GetBounds(); using (var f = new LinearGradientBrush(new RectangleF(r2.X, r2.Y - 1, r2.Width, r2.Height + 2), Hi, Lo, 90f)) g.FillPath(f, q); }
        g.Restore(st);
    }
    static void Stripes(Graphics g, Region where, int W, int H) {
        var st = g.Save(); g.SetClip(where, CombineMode.Replace); g.Clear(Hi); using (var b = new SolidBrush(Ink)) for (int x = -H; x < W + H; x += 92) g.FillPolygon(b, new[] { new PointF(x, H), new PointF(x + 46, H), new PointF(x + 46 + H * 0.8f, 0), new PointF(x + H * 0.8f, 0) }); g.Restore(st);
    }
    // the tape on the lines between the four views
    public static void Cross(Graphics g, int W, int H, float tape) {
        var v = new RectangleF(W / 2f - tape / 2, 0, tape, H); var h = new RectangleF(0, H / 2f - tape / 2, W, tape);
        using (var b = new SolidBrush(Ink)) { g.FillRectangle(b, v.X - 5, 0, v.Width + 10, H); g.FillRectangle(b, 0, h.Y - 5, W, h.Height + 10); }
        using (var r = new Region(v)) { r.Union(h); Stripes(g, r, W, H); }
    }
    public static void Band(Graphics g, float w, float y, float h) {
        using (var b = new SolidBrush(Ink)) g.FillRectangle(b, 0, y, w, h); using (var r = new Region(new RectangleF(0, y + 10, w, h - 20))) Stripes(g, r, (int)w, 900);
    }
    public static void Panel(Graphics g, int W, int H, float top, float bottom, float tape) {
        using (var b = new SolidBrush(Color.FromArgb(18, 18, 19))) g.FillPolygon(b, new[] { new PointF(top, 0), new PointF(W, 0), new PointF(W, H), new PointF(bottom, H) });
        var st = g.Save(); using (var p = new GraphicsPath()) { p.AddPolygon(new[] { new PointF(top - tape, 0), new PointF(top, 0), new PointF(bottom, H), new PointF(bottom - tape, H) }); g.SetClip(p);
            g.Clear(Hi); using (var b = new SolidBrush(Ink)) for (int y = -200; y < H + 200; y += 92) g.FillPolygon(b, new[] { new PointF(bottom - 60, y + 80), new PointF(top + 40, y - 40), new PointF(top + 40, y + 6), new PointF(bottom - 60, y + 126) }); }
        g.Restore(st); using (var pen = new Pen(Ink, 5)) { g.DrawLine(pen, top - tape, 0, bottom - tape, H); g.DrawLine(pen, top, 0, bottom, H); }
    }
}
"@ }
$W = 1600; $H = 900
$src = [Drawing.Bitmap]::FromFile($Shot)
$img = New-Object Drawing.Bitmap $W, $H; $g = [Drawing.Graphics]::FromImage($img); $g.SmoothingMode = 'AntiAlias'; $g.PixelOffsetMode = 'HighQuality'; $g.InterpolationMode = 'HighQualityBicubic'
if ($Style -eq 'cross') {
    $g.DrawImage($src, (New-Object Drawing.RectangleF 0, 0, $W, $H), (New-Object Drawing.RectangleF 0, 0, $src.Width, $src.Height), [Drawing.GraphicsUnit]::Pixel)
    [SplitArt]::Cross($g, $W, $H, 26)
    [SplitArt]::Plate($g, 'SPLIT SCREEN', 800, 434, 560, 104, 88)
    [SplitArt]::Dark($g, '2 - 4 PLAYERS', 800, 512, 330, 50, 40)
    $n = 0; foreach ($y in 385, 835) { foreach ($x in 700, 1500) { $n++; $px = if ($x -gt 800) { 1212 } else { 398 }; $py = if ($y -gt 450) { 533 } else { 72 }; [SplitArt]::Pad($g, $px, $py, 0.4, "$n") } }
} else {
    # Each view from the start of POSITION to its right edge, so that nothing of the game's display is cut off. The title
    # has a band of its own between the two rows.
    $g.Clear([Drawing.Color]::FromArgb(18, 18, 19)); $k = 0.725; $vh = 540 * $k; $band = $H - 2 * $vh; $u = $src.Width / 1920; $x1 = 848 * $k + 10; $wAll = $x1 + 852 * $k
    foreach ($i in 0..3) { $c = $i % 2; $r = [math]::Floor($i / 2); $from = (100, 1068)[$c]; $wide = (848, 852)[$c]
        $g.DrawImage($src, (New-Object Drawing.RectangleF ($c * $x1), ($r * ($vh + $band)), ($wide * $k), $vh), (New-Object Drawing.RectangleF ($from * $u), ($r * 540 * $u), ($wide * $u), (540 * $u)), [Drawing.GraphicsUnit]::Pixel) }
    [SplitArt]::Band($g, $wAll + 30, $vh, $band)
    [SplitArt]::Panel($g, $W, $H, 1300, 1265, 36)
    [SplitArt]::Plate($g, 'SPLIT SCREEN', 420, 450, 580, 92, 84)
    [SplitArt]::Dark($g, '2 - 4 PLAYERS', 965, 450, 400, 101, 58)
    foreach ($i in 0..3) { [SplitArt]::Pad($g, (1449 - 4 * $i), (120 + 220 * $i), 0.52, "$($i + 1)") }
}
$src.Dispose(); $g.Dispose()
$jpg = [Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq 'image/jpeg'
$ep = New-Object Drawing.Imaging.EncoderParameters 1; $ep.Param[0] = New-Object Drawing.Imaging.EncoderParameter ([Drawing.Imaging.Encoder]::Quality), ([long]90)
$img.Save("$Out.jpg", $jpg, $ep)
foreach ($pw in 1024, 960, 896, 832, 768) {
    $small = New-Object Drawing.Bitmap $pw, ([int]($pw * 9 / 16)), ([Drawing.Imaging.PixelFormat]::Format24bppRgb); $sg = [Drawing.Graphics]::FromImage($small); $sg.InterpolationMode = 'HighQualityBicubic'; $sg.PixelOffsetMode = 'HighQuality'; $sg.DrawImage($img, 0, 0, $small.Width, $small.Height); $sg.Dispose()
    $f = "$Out.png"; $small.Save($f, [Drawing.Imaging.ImageFormat]::Png); $small.Dispose(); if ((Get-Item $f).Length -lt 1000000) { break }
}
$img.Dispose()
Get-ChildItem "$Out.*" | ForEach-Object { '{0} {1:N0} KB' -f $_.Name, ($_.Length / 1KB) }
