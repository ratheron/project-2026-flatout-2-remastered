<#
.SYNOPSIS
  Draws docs\header.png, the picture at the top of the README (2560x640, transparent corners, no game images).
.EXAMPLE
  .\scripts\header.ps1                      # writes docs\header.png
.EXAMPLE
  .\scripts\header.ps1 -Out D:\test.png
#>
param([string]$Out = "$PSScriptRoot\..\docs\header.png")
$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Drawing
if (-not ('Header' -as [type])) { Add-Type -ReferencedAssemblies System.Drawing @"
using System; using System.Drawing; using System.Drawing.Drawing2D; using System.Drawing.Imaging;
public static class Header {
    const float Lean = 0.2f;      // everything leans like the letters: x per y
    static readonly Color Hi = Color.FromArgb(255, 205, 50), Lo = Color.FromArgb(240, 120, 10), Ink = Color.FromArgb(18, 16, 14), Dark = Color.FromArgb(29, 29, 32), Pale = Color.FromArgb(240, 238, 230), Grey = Color.FromArgb(186, 184, 178);
    static PointF P(float x, float y) { return new PointF(x, y); }
    static GraphicsPath Poly(params PointF[] p) { var q = new GraphicsPath(); q.AddPolygon(p); return q; }
    static Color Mix(Color c, float a) { return Color.FromArgb((int)(Dark.R + (c.R - Dark.R) * a), (int)(Dark.G + (c.G - Dark.G) * a), (int)(Dark.B + (c.B - Dark.B) * a)); }
    // leaning box; x0 and x1 are its edges at half height
    static GraphicsPath Box(float x0, float x1, float y0, float y1) { float s = (y1 - y0) * Lean / 2; return Poly(P(x0 + s, y0), P(x1 + s, y0), P(x1 - s, y1), P(x0 - s, y1)); }
    // text with its left edge at x (at half height) and the middle of its capitals at cy
    static GraphicsPath Word(string text, string font, FontStyle style, float size, float x, float cy) {
        var q = new GraphicsPath(FillMode.Winding); using (var f = new FontFamily(font)) using (var cap = new GraphicsPath()) { q.AddString(text, f, (int)style, size, P(0, 0), StringFormat.GenericTypographic); cap.AddString("H", f, (int)style, size, P(0, 0), StringFormat.GenericTypographic); RectangleF r = q.GetBounds(), c = cap.GetBounds();
            using (var m = new Matrix()) { m.Translate(x, cy); m.Shear(-Lean, 0); m.Translate(-r.X, -c.Y - c.Height / 2); q.Transform(m); } }
        return q;
    }
    // print of a tyre: four rows of blocks from a to b, some of them worn
    static void Track(Graphics g, PointF a, PointF b, float w, int seed) {
        var rnd = new Random(seed); var st = g.Save(); float dx = b.X - a.X, dy = b.Y - a.Y, len = (float)Math.Sqrt(dx * dx + dy * dy); g.TranslateTransform(a.X, a.Y); g.RotateTransform((float)(Math.Atan2(dy, dx) * 180 / Math.PI));
        float u = w / 8, step = u * 1.9f; for (float x = 0; x < len; x += step) for (int r = 0; r < 4; r++) {
            float y = -w / 2 + r * 2 * u + u * 0.12f, h = u * 1.76f, k = (r < 2 ? 1 : -1) * u * 1.1f, o = r % 3 == 0 ? 0 : step / 2, l = u * 1.35f; int c = 42 + rnd.Next(14); if (rnd.Next(9) == 0) continue;
            using (var p = Poly(P(x + o, y), P(x + o + l, y), P(x + o + l + k, y + h), P(x + o + k, y + h))) using (var br = new SolidBrush(Color.FromArgb(c, c, c + 1))) g.FillPath(br, p); }
        g.Restore(st);
    }
    public static void Draw(string file) {
        const int W = 2560, H = 640; using (var big = new Bitmap(W * 2, H * 2, PixelFormat.Format32bppPArgb)) {
            using (var g = Graphics.FromImage(big)) {
                g.SmoothingMode = SmoothingMode.AntiAlias; g.PixelOffsetMode = PixelOffsetMode.HighQuality; g.ScaleTransform(2, 2); g.Clear(Color.Transparent);
                using (var slab = Box(H * Lean / 2, W - H * Lean / 2, 0, H)) {
                    using (var b = new SolidBrush(Dark)) g.FillPath(b, slab); g.SetClip(slab);
                    Track(g, P(1500, 760), P(2420, -160), 190, 5); Track(g, P(1960, 760), P(2880, -160), 190, 8);
                    // hazard tape along the lower edge
                    float y = H - 58; var st = g.Save(); g.SetClip(new RectangleF(0, y, W, 58), CombineMode.Intersect); using (var b = new SolidBrush(Hi)) g.FillRectangle(b, 0, y, W, 58);
                    using (var b = new SolidBrush(Ink)) for (float x = -100; x < W + 100; x += 140) g.FillPolygon(b, new[] { P(x, H), P(x + 70, H), P(x + 128, y), P(x + 58, y) }); g.Restore(st);
                    using (var b = new SolidBrush(Ink)) g.FillRectangle(b, 0, y - 10, W, 10);
                    // arrows, brighter in the direction of travel
                    for (int i = 0; i < 4; i++) { float x = 1856 + i * 128, t = 86, y0 = 118, y1 = 462, m = (y0 + y1) / 2, d = 120, a = new[] { 0.2f, 0.4f, 0.68f, 1f }[i]; using (var p = Poly(P(x, y0), P(x + t, y0), P(x + t + d, m), P(x + t, y1), P(x, y1), P(x + d, m))) using (var f = new LinearGradientBrush(new RectangleF(x, y0 - 1, 400, y1 - y0 + 2), Mix(Hi, a), Mix(Lo, a), 90f)) g.FillPath(f, p); }
                }
                g.ResetClip();
                using (var p = Box(134, 1774, 52, 324)) using (var q = Word("PROJECT 2026", "Bahnschrift Condensed", FontStyle.Bold, 322, 214, 188)) using (var pen = new Pen(Ink, 16) { LineJoin = LineJoin.Round }) using (var f = new LinearGradientBrush(new RectangleF(0, 51, W, 274), Hi, Lo, 90f)) using (var ink = new SolidBrush(Ink)) { g.DrawPath(pen, p); g.FillPath(f, p); g.FillPath(ink, q); }
                using (var q = Word("FLATOUT 2 REMASTERED", "Bahnschrift Condensed", FontStyle.Bold, 150, 90, 408)) using (var b = new SolidBrush(Pale)) g.FillPath(b, q);
                using (var q = Word("4K world, cars, drivers and menus. Online and split screen.", "Bahnschrift SemiCondensed", FontStyle.Regular, 66, 69, 515)) using (var b = new SolidBrush(Grey)) g.FillPath(b, q);
            }
            using (var img = new Bitmap(W, H, PixelFormat.Format32bppArgb)) { using (var g = Graphics.FromImage(img)) { g.InterpolationMode = InterpolationMode.HighQualityBicubic; g.PixelOffsetMode = PixelOffsetMode.HighQuality; using (var ia = new ImageAttributes()) { ia.SetWrapMode(WrapMode.TileFlipXY); g.DrawImage(big, new Rectangle(0, 0, W, H), 0, 0, W * 2, H * 2, GraphicsUnit.Pixel, ia); } } img.Save(file, ImageFormat.Png); }
        }
    }
}
"@ }
$Out = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out); [Header]::Draw($Out)
"$Out $([int]((Get-Item $Out).Length / 1KB)) KB"
