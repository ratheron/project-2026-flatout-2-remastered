<#
.SYNOPSIS
  Draws the Workshop preview of the Free-Look Camera over an in-game screenshot.
.DESCRIPTION
  assets\workshop\fo2_freelook\screenshot.png is a 1920x1080 capture, screenshot.csv the car matrix
  and the camera's world, view and projection matrices read just before and just after it (one
  line each). From them the ring of arrows is laid on the road around the car, in the right
  perspective. The controller and the mouse go on a panel that covers the speedometer.
  Writes preview.jpg (1600x900, for Steam) and preview.png (for the Mod Manager: 16:9, under 1 MB).
#>
param([double]$Back = 1.0, [double]$Ground = 0.0, [double]$Radius = 2.95)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$dir = Join-Path $AssetsDir 'workshop\fo2_freelook'
Add-Type -AssemblyName System.Drawing
if (-not ('PreviewArt' -as [type])) { Add-Type -ReferencedAssemblies System.Drawing @"
using System; using System.Collections.Generic; using System.Drawing; using System.Drawing.Drawing2D;
public static class PreviewArt {
    static readonly Color Hi = Color.FromArgb(255, 205, 50), Lo = Color.FromArgb(240, 120, 10), Side = Color.FromArgb(120, 48, 0), Ink = Color.FromArgb(18, 16, 14);
    public static double[] Car, View, Proj; public static double Ox, Oy, Ground;     // crop offset, road height under the car's origin
    static PointF P(double x, double y, double z) {                                  // car axes (right, up, forward) -> picture
        var p = new double[4]; for (int j = 0; j < 3; j++) p[j] = Car[12 + j] + x * Car[j] + y * Car[4 + j] + z * Car[8 + j]; p[3] = 1;
        foreach (var m in new[] { View, Proj }) { var q = new double[4]; for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) q[j] += p[k] * m[k * 4 + j]; p = q; }
        return new PointF((float)((p[0] / p[3] + 1) * 960 - Ox), (float)((1 - p[1] / p[3]) * 540 - Oy));
    }
    static GraphicsPath Poly(List<PointF> p) { var g = new GraphicsPath(); g.AddPolygon(p.ToArray()); return g; }
    // one arrow bent around the car, from angle a to b (degrees, 0 = ahead), at height h over the road
    static GraphicsPath Bent(double r, double w, double a, double b, double head, double h) {
        var o = new List<PointF>(); var n = new List<PointF>(); double s = Math.Sign(b - a), e = b - s * head;
        for (int i = 0; i <= 60; i++) { double t = (a + (e - a) * i / 60) * Math.PI / 180;
            o.Add(P((r + w / 2) * Math.Sin(t), Ground + h, (r + w / 2) * Math.Cos(t))); n.Add(P((r - w / 2) * Math.Sin(t), Ground + h, (r - w / 2) * Math.Cos(t))); }
        double te = e * Math.PI / 180, tb = b * Math.PI / 180;
        o.Add(P((r + w * 1.08) * Math.Sin(te), Ground + h, (r + w * 1.08) * Math.Cos(te))); o.Add(P(r * Math.Sin(tb), Ground + h, r * Math.Cos(tb))); o.Add(P((r - w * 1.08) * Math.Sin(te), Ground + h, (r - w * 1.08) * Math.Cos(te)));
        n.Reverse(); o.AddRange(n); return Poly(o);
    }
    static void Fill(Graphics g, GraphicsPath p, float line) {
        var b = p.GetBounds(); using (var pen = new Pen(Ink, line * 2) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p);
        using (var f = new LinearGradientBrush(new RectangleF(b.X, b.Y - 1, b.Width, b.Height + 2), Hi, Lo, 90f)) g.FillPath(f, p);
    }
    public static void Ring(Graphics g, double r, double w, PointF[] car) {
        var st = g.Save(); var hide = new GraphicsPath(); hide.AddPolygon(car); g.SetClip(hide, CombineMode.Exclude);
        foreach (var a in new[] { -18.0, 162.0 }) {
            using (var p = Bent(r, w, a, a + 150, 27, 0)) using (var b = new SolidBrush(Color.FromArgb(110, 0, 0, 0))) { g.TranslateTransform(0, 10); g.FillPath(b, p); g.TranslateTransform(0, -10); }
            for (int i = 0; i <= 6; i++) using (var p = Bent(r, w, a, a + 150, 27, 0.02 * i)) { using (var pen = new Pen(Ink, 9) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p); }
            for (int i = 0; i <= 6; i++) using (var p = Bent(r, w, a, a + 150, 27, 0.02 * i)) using (var b = new SolidBrush(Side)) g.FillPath(b, p);
            using (var p = Bent(r, w, a, a + 150, 27, 0.14)) Fill(g, p, 1.5f);
        }
        g.Restore(st);
    }
    // straight arrow from the centre outwards: starts d0, tip d1
    static void Arrow(Graphics g, double cx, double cy, double deg, double d0, double d1, double w) {
        double head = w * 1.25; var st = g.Save(); g.TranslateTransform((float)cx, (float)cy); g.RotateTransform((float)deg);
        var p = new List<PointF>(); Action<double, double> add = (x, y) => p.Add(new PointF((float)x, (float)y));
        add(d0, -w / 2); add(d1 - head, -w / 2); add(d1 - head, -w * 1.15); add(d1, 0); add(d1 - head, w * 1.15); add(d1 - head, w / 2); add(d0, w / 2);
        using (var q = Poly(p)) { using (var pen = new Pen(Ink, 9) { LineJoin = LineJoin.Round }) g.DrawPath(pen, q); using (var b = new SolidBrush(Color.FromArgb(250, 150, 25))) g.FillPath(b, q); }
        g.Restore(st);
    }
    static void Dot(Graphics g, double x, double y, double r, Color fill, Color line, float lw) {
        using (var b = new SolidBrush(fill)) g.FillEllipse(b, (float)(x - r), (float)(y - r), (float)(2 * r), (float)(2 * r));
        if (lw > 0) using (var p = new Pen(line, lw)) g.DrawEllipse(p, (float)(x - r), (float)(y - r), (float)(2 * r), (float)(2 * r));
    }
    static readonly Color Body = Color.FromArgb(58, 60, 64), Part = Color.FromArgb(30, 31, 34), Line = Color.FromArgb(225, 225, 220);
    static void Shape(Graphics g, GraphicsPath p) {
        var b = p.GetBounds(); using (var f = new LinearGradientBrush(new RectangleF(b.X, b.Y - 1, b.Width, b.Height + 2), Color.FromArgb(92, 95, 100), Color.FromArgb(40, 41, 45), 90f)) g.FillPath(f, p);
        using (var pen = new Pen(Line, 5) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p);
    }
    public static void Pad(Graphics g, float cx, float cy, float k) {
        var st = g.Save(); g.TranslateTransform(cx, cy); g.ScaleTransform(k, k);
        var half = new[] { 62,-88, 80,-104, 120,-112, 150,-100, 190,-84, 206,-30, 222,40, 236,100, 232,150, 196,156, 160,160, 140,110, 112,78, 100,66, 80,62, 60,62 };
        var r = new List<PointF>(); for (int i = 0; i < half.Length; i += 2) r.Add(new PointF(half[i], half[i + 1]));
        var l = new List<PointF>(r); l.Reverse(); for (int i = 0; i < l.Count; i++) l[i] = new PointF(-l[i].X, l[i].Y);
        using (var p = new GraphicsPath()) { p.AddBeziers(r.ToArray()); p.AddLine(r[r.Count - 1], l[0]); p.AddBeziers(l.ToArray()); p.CloseFigure(); Shape(g, p); }
        Dot(g, -118, -38, 31, Part, Line, 3); Dot(g, -118, -38, 19, Body, Line, 2);
        using (var b = new SolidBrush(Part)) using (var pen = new Pen(Line, 3)) using (var d = new GraphicsPath()) {
            d.AddPolygon(new[] { new Point(-67,-2), new Point(-49,-2), new Point(-49,14), new Point(-33,14), new Point(-33,32), new Point(-49,32), new Point(-49,48), new Point(-67,48), new Point(-67,32), new Point(-83,32), new Point(-83,14), new Point(-67,14) }); g.FillPath(b, d); g.DrawPath(pen, d); }
        foreach (var q in new[] { new[] { 0, -25 }, new[] { 25, 0 }, new[] { 0, 25 }, new[] { -25, 0 } }) Dot(g, 128 + q[0], -42 + q[1], 11, Part, Line, 3);
        Dot(g, 0, -52, 13, Part, Line, 3); Dot(g, -36, -46, 6, Part, Line, 2); Dot(g, 36, -46, 6, Part, Line, 2);
        Dot(g, 60, 24, 32, Part, Line, 3);
        for (int a = 0; a < 360; a += 90) Arrow(g, 60, 24, a, 36, 82, 22);
        Dot(g, 60, 24, 24, Color.FromArgb(250, 150, 25), Ink, 5); Dot(g, 60, 24, 14, Color.FromArgb(255, 190, 70), Ink, 0);
        g.Restore(st);
    }
    public static void Mouse(Graphics g, float cx, float cy, float k) {
        var st = g.Save(); g.TranslateTransform(cx, cy); g.ScaleTransform(k, k);
        using (var p = new GraphicsPath()) {
            p.AddBezier(-58, -10, -58, -70, -36, -96, 0, -96); p.AddBezier(0, -96, 36, -96, 58, -70, 58, -10); p.AddBezier(58, -10, 62, 60, 40, 100, 0, 100); p.AddBezier(0, 100, -40, 100, -62, 60, -58, -10); p.CloseFigure(); Shape(g, p); }
        using (var pen = new Pen(Line, 4)) { g.DrawBezier(pen, -58, -14, -30, -2, 30, -2, 58, -14); g.DrawLine(pen, 0, -94, 0, -5); }
        using (var p = new GraphicsPath()) { p.AddArc(-10, -70, 20, 20, 180, 180); p.AddArc(-10, -44, 20, 20, 0, 180); p.CloseFigure(); using (var b = new SolidBrush(Part)) g.FillPath(b, p); using (var pen = new Pen(Line, 3)) g.DrawPath(pen, p); }
        Arrow(g, 0, 0, 0, 78, 150, 28); Arrow(g, 0, 0, 180, 78, 150, 28); Arrow(g, 0, 0, 90, 116, 172, 28); Arrow(g, 0, 0, 270, 112, 168, 28);
        g.Restore(st);
    }
    // slanted panel on the right with a hazard-tape edge, like the game's menus
    public static void Panel(Graphics g, int W, int H, float top, float bottom, float tape) {
        using (var b = new SolidBrush(Color.FromArgb(18, 18, 19))) g.FillPolygon(b, new[] { new PointF(top, 0), new PointF(W, 0), new PointF(W, H), new PointF(bottom, H) });
        var st = g.Save(); using (var p = new GraphicsPath()) { p.AddPolygon(new[] { new PointF(top - tape, 0), new PointF(top, 0), new PointF(bottom, H), new PointF(bottom - tape, H) }); g.SetClip(p);
            g.Clear(Color.FromArgb(250, 190, 20)); using (var b = new SolidBrush(Ink)) for (int y = -200; y < H + 200; y += 92) g.FillPolygon(b, new[] { new PointF(bottom - 60, y + 80), new PointF(top + 40, y - 40), new PointF(top + 40, y + 6), new PointF(bottom - 60, y + 126) }); }
        g.Restore(st); using (var pen = new Pen(Ink, 5)) { g.DrawLine(pen, top - tape, 0, bottom - tape, H); g.DrawLine(pen, top, 0, bottom, H); }
    }
}
"@ }
$inv = [Globalization.CultureInfo]::InvariantCulture
$s = Get-Content (Join-Path $dir 'screenshot.csv') | ForEach-Object { , [double[]]($_.Split(',') | ForEach-Object { [double]::Parse($_, $inv) }) }
# the picture on screen is a little older than the numbers read before it: go back by -Back of the step between them
$v = New-Object double[] 64; for ($i = 0; $i -lt 64; $i++) { $v[$i] = $s[0][$i] - $Back * ($s[1][$i] - $s[0][$i]) }
[PreviewArt]::Car = $v[0..15]; [PreviewArt]::View = $v[32..47]; [PreviewArt]::Proj = $v[48..63]
$X = 320; $Y = 150; $W = 1600; $H = 900; [PreviewArt]::Ox = $X; [PreviewArt]::Oy = $Y; [PreviewArt]::Ground = $Ground
$src = [Drawing.Bitmap]::FromFile((Join-Path $dir 'screenshot.png'))
$img = New-Object Drawing.Bitmap $W, $H; $g = [Drawing.Graphics]::FromImage($img); $g.SmoothingMode = 'AntiAlias'; $g.PixelOffsetMode = 'HighQuality'; $g.InterpolationMode = 'HighQualityBicubic'
$g.DrawImage($src, (New-Object Drawing.Rectangle 0, 0, $W, $H), (New-Object Drawing.Rectangle $X, $Y, $W, $H), [Drawing.GraphicsUnit]::Pixel); $src.Dispose()
# outline of the car in the screenshot: the ring goes behind it
$car = 678,612, 690,580, 842,492, 848,455, 862,455, 895,430, 955,383, 1010,372, 1040,352, 1190,380, 1197,440, 1166,470, 1163,510, 1145,535, 1120,530, 1002,650, 992,705, 950,747, 925,740, 885,766, 745,712, 690,650
$pts = for ($i = 0; $i -lt $car.Count; $i += 2) { New-Object Drawing.PointF ($car[$i] - $X), ($car[$i + 1] - $Y) }
[PreviewArt]::Ring($g, $Radius, 0.44, [Drawing.PointF[]]$pts)
[PreviewArt]::Panel($g, $W, $H, 1245, 1165, 36)
[PreviewArt]::Pad($g, 1416, 235, 0.73)
[PreviewArt]::Mouse($g, 1392, 640, 0.95)
$g.Dispose()
$jpg = [Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq 'image/jpeg'
$ep = New-Object Drawing.Imaging.EncoderParameters 1; $ep.Param[0] = New-Object Drawing.Imaging.EncoderParameter ([Drawing.Imaging.Encoder]::Quality), ([long]90)
$img.Save((Join-Path $dir 'preview.jpg'), $jpg, $ep)
foreach ($pw in 1024, 960, 896, 832, 768) {
    $small = New-Object Drawing.Bitmap $pw, ([int]($pw * 9 / 16)), ([Drawing.Imaging.PixelFormat]::Format24bppRgb); $sg = [Drawing.Graphics]::FromImage($small); $sg.InterpolationMode = 'HighQualityBicubic'; $sg.PixelOffsetMode = 'HighQuality'; $sg.DrawImage($img, 0, 0, $small.Width, $small.Height); $sg.Dispose()
    $f = Join-Path $dir 'preview.png'; $small.Save($f, [Drawing.Imaging.ImageFormat]::Png); $small.Dispose(); if ((Get-Item $f).Length -lt 1MB) { break }
}
$img.Dispose()
Get-ChildItem $dir -Filter 'preview.*' | ForEach-Object { '{0} {1:N0} KB' -f $_.Name, ($_.Length / 1KB) }
