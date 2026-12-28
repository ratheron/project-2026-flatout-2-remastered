<#
.SYNOPSIS
  Draws the Workshop preview of the online plugin over an in-game screenshot.
.DESCRIPTION
  assets\workshop\fo2_steam\screenshot.png is a 1920x1080 capture of an online race with four
  players on the start line. The tags cover the game's own name tags; the panel on the right
  covers the speedometer. Writes preview.jpg (1600x900, for Steam) and preview.png (for the Mod
  Manager: 16:9, under 1 MB). Same look as workshop-preview.ps1.
#>
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$dir = Join-Path $AssetsDir 'workshop\fo2_steam'
Add-Type -AssemblyName System.Drawing
if (-not ('OnlineArt' -as [type])) { Add-Type -ReferencedAssemblies System.Drawing @"
using System; using System.Collections.Generic; using System.Drawing; using System.Drawing.Drawing2D;
public static class OnlineArt {
    static readonly Color Hi = Color.FromArgb(255, 205, 50), Lo = Color.FromArgb(240, 120, 10), Ink = Color.FromArgb(18, 16, 14), Line = Color.FromArgb(225, 225, 220), Orange = Color.FromArgb(250, 150, 25);
    static void Metal(Graphics g, GraphicsPath p, float lw) { Fill(g, p, Color.FromArgb(92, 95, 100), Color.FromArgb(40, 41, 45), Line, lw); }
    static void Fill(Graphics g, GraphicsPath p, Color a, Color b, Color line, float lw) {
        var r = p.GetBounds(); using (var f = new LinearGradientBrush(new RectangleF(r.X, r.Y - 1, r.Width, r.Height + 2), a, b, 90f)) g.FillPath(f, p);
        using (var pen = new Pen(line, lw) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p);
    }
    // name tag: slanted plate with its point at (tx, ty); dir 1 = the plate is above the point, -1 = below it
    public static void Tag(Graphics g, string text, float cx, float tx, float ty, int dir) {
        const float w = 176, h = 46, tip = 20, s = 12; float y0 = dir > 0 ? ty - tip - h : ty + tip, y1 = y0 + h, e = dir > 0 ? y1 : y0;
        var p = new GraphicsPath(); PointF a = new PointF(cx - w / 2 + s, y0), b = new PointF(cx + w / 2 + s, y0), c = new PointF(cx + w / 2 - s, y1), d = new PointF(cx - w / 2 - s, y1), t = new PointF(tx, ty);
        if (dir > 0) p.AddPolygon(new[] { a, b, c, new PointF(tx + 15, e), t, new PointF(tx - 15, e), d }); else p.AddPolygon(new[] { a, new PointF(tx - 15, e), t, new PointF(tx + 15, e), b, c, d });
        var st = g.Save(); g.TranslateTransform(0, 6); using (var sh = new SolidBrush(Color.FromArgb(120, 0, 0, 0))) g.FillPath(sh, p); g.Restore(st);
        using (var pen = new Pen(Ink, 9) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p); Fill(g, p, Hi, Lo, Ink, 1);
        using (var f = new FontFamily("Bahnschrift Condensed")) using (var q = new GraphicsPath(FillMode.Winding)) using (var ink = new SolidBrush(Ink)) {
            q.AddString(text, f, (int)FontStyle.Bold, 37, new PointF(0, 0), StringFormat.GenericTypographic); var r = q.GetBounds();
            using (var m = new Matrix()) { m.Translate(cx, (y0 + y1) / 2); m.Shear(-0.2f, 0); m.Translate(-r.X - r.Width / 2, -r.Y - r.Height / 2); q.Transform(m); } g.FillPath(ink, q); }
        p.Dispose();
    }
    public static void Tower(Graphics g, float cx, float cy, float k) {
        var st = g.Save(); g.TranslateTransform(cx, cy); g.ScaleTransform(k, k);
        using (var dark = new Pen(Ink, 24) { StartCap = LineCap.Round, EndCap = LineCap.Round }) using (var pen = new Pen(Orange, 14) { StartCap = LineCap.Round, EndCap = LineCap.Round })
            foreach (var r in new[] { 42f, 78f, 114f }) foreach (var a in new[] { -36f, 144f }) { g.DrawArc(dark, -r, -62 - r, 2 * r, 2 * r, a, 72); g.DrawArc(pen, -r, -62 - r, 2 * r, 2 * r, a, 72); }
        using (var pen = new Pen(Line, 9) { StartCap = LineCap.Round, EndCap = LineCap.Round, LineJoin = LineJoin.Round }) {
            g.DrawLines(pen, new[] { new PointF(-52, 112), new PointF(0, -50), new PointF(52, 112) });
            g.DrawLines(pen, new[] { new PointF(-16, 0), new PointF(28, 38), new PointF(-40, 76), new PointF(52, 112) }); g.DrawLines(pen, new[] { new PointF(16, 0), new PointF(-28, 38), new PointF(40, 76), new PointF(-52, 112) }); }
        using (var b = new SolidBrush(Orange)) g.FillEllipse(b, -17, -79, 34, 34); using (var pen = new Pen(Ink, 5)) g.DrawEllipse(pen, -17, -79, 34, 34);
        g.Restore(st);
    }
    static void Bust(Graphics g, float x, float y, float k, bool orange) {
        var st = g.Save(); g.TranslateTransform(x, y); g.ScaleTransform(k, k);
        using (var body = new GraphicsPath()) using (var head = new GraphicsPath()) {
            body.AddBezier(-62, 78, -62, 22, -34, 4, 0, 4); body.AddBezier(0, 4, 34, 4, 62, 22, 62, 78); body.CloseFigure(); head.AddEllipse(-34, -76, 68, 72);
            foreach (var p in new[] { body, head }) { using (var pen = new Pen(Color.FromArgb(18, 18, 19), 18) { LineJoin = LineJoin.Round }) g.DrawPath(pen, p); }
            foreach (var p in new[] { body, head }) if (orange) Fill(g, p, Hi, Lo, Line, 5); else Metal(g, p, 5); }
        g.Restore(st);
    }
    public static void Friends(Graphics g, float cx, float cy, float k) { Bust(g, cx - 82 * k, cy - 6 * k, 0.82f * k, false); Bust(g, cx + 82 * k, cy - 6 * k, 0.82f * k, false); Bust(g, cx, cy + 6 * k, k, true); }
    public static void Globe(Graphics g, float cx, float cy, float k) {
        var st = g.Save(); g.TranslateTransform(cx, cy); g.ScaleTransform(k, k); const float R = 98;
        using (var p = new GraphicsPath()) { p.AddEllipse(-R, -R, 2 * R, 2 * R); Metal(g, p, 5); g.SetClip(p); }
        using (var pen = new Pen(Color.FromArgb(170, 225, 225, 220), 3.5f)) { g.DrawEllipse(pen, -R * 0.42f, -R, R * 0.84f, 2 * R); g.DrawEllipse(pen, -R * 0.8f, -R, R * 1.6f, 2 * R); g.DrawLine(pen, 0, -R, 0, R); g.DrawLine(pen, -R, 0, R, 0); g.DrawLine(pen, -R, -R * 0.5f, R, -R * 0.5f); g.DrawLine(pen, -R, R * 0.5f, R, R * 0.5f); }
        g.ResetClip(); var q = new[] { new PointF(-58, 34), new PointF(6, -56), new PointF(64, 30) };
        foreach (var w in new[] { 17f, 9f }) using (var pen = new Pen(w > 10 ? Ink : Orange, w) { StartCap = LineCap.Round, EndCap = LineCap.Round }) { g.DrawBezier(pen, q[0], new PointF(-60, -20), new PointF(-30, -56), q[1]); g.DrawBezier(pen, q[1], new PointF(40, -54), new PointF(66, -20), q[2]); g.DrawBezier(pen, q[0], new PointF(-26, 66), new PointF(34, 66), q[2]); }
        foreach (var d in q) { using (var b = new SolidBrush(Hi)) g.FillEllipse(b, d.X - 15, d.Y - 15, 30, 30); using (var pen = new Pen(Ink, 5)) g.DrawEllipse(pen, d.X - 15, d.Y - 15, 30, 30); }
        g.Restore(st);
    }
    public static void Panel(Graphics g, int W, int H, float top, float bottom, float tape) {
        using (var b = new SolidBrush(Color.FromArgb(18, 18, 19))) g.FillPolygon(b, new[] { new PointF(top, 0), new PointF(W, 0), new PointF(W, H), new PointF(bottom, H) });
        var st = g.Save(); using (var p = new GraphicsPath()) { p.AddPolygon(new[] { new PointF(top - tape, 0), new PointF(top, 0), new PointF(bottom, H), new PointF(bottom - tape, H) }); g.SetClip(p);
            g.Clear(Hi); using (var b = new SolidBrush(Ink)) for (int y = -200; y < H + 200; y += 92) g.FillPolygon(b, new[] { new PointF(bottom - 60, y + 80), new PointF(top + 40, y - 40), new PointF(top + 40, y + 6), new PointF(bottom - 60, y + 126) }); }
        g.Restore(st); using (var pen = new Pen(Ink, 5)) { g.DrawLine(pen, top - tape, 0, bottom - tape, H); g.DrawLine(pen, top, 0, bottom, H); }
    }
}
"@ }
$X = 275; $Y = 150; $CW = 1400; $CH = 787.5; $W = 1600; $H = 900; $k = $W / $CW      # the part of the screenshot without the game's displays
$src = [Drawing.Bitmap]::FromFile((Join-Path $dir 'screenshot.png'))
$img = New-Object Drawing.Bitmap $W, $H; $g = [Drawing.Graphics]::FromImage($img); $g.SmoothingMode = 'AntiAlias'; $g.PixelOffsetMode = 'HighQuality'; $g.InterpolationMode = 'HighQualityBicubic'
$g.DrawImage($src, (New-Object Drawing.RectangleF 0, 0, $W, $H), (New-Object Drawing.RectangleF $X, $Y, $CW, $CH), [Drawing.GraphicsUnit]::Pixel); $src.Dispose()
[OnlineArt]::Panel($g, $W, $H, 1290, 1210, 36)
# text, centre of the plate, point on the car (all in the screenshot), above or below
foreach ($t in @('PLAYER 3', 978, 992, 306, 1), @('PLAYER 4', 1206, 1222, 354, 1), @('PLAYER 2', 596, 640, 352, 1), @('PLAYER 1', 846, 846, 712, -1)) {
    [OnlineArt]::Tag($g, $t[0], ($t[1] - $X) * $k, ($t[2] - $X) * $k, ($t[3] - $Y) * $k, $t[4]) }
[OnlineArt]::Tower($g, 1448, 190, 1.0)
[OnlineArt]::Friends($g, 1430, 470, 0.92)
[OnlineArt]::Globe($g, 1412, 735, 1.0)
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
