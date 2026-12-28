<#
.SYNOPSIS
  Builds every picture of the drivers the game shows from hand-made pictures.
.DESCRIPTION
  Sources (shipped in the mod as they are): cut-out full-body pictures
  assets/data/drivers/portraits/<name>_<pick>.png (1:2). The square headshots
  for icons and HUD are cut from the game ones around the face (heads in
  docs/menu-portraits.json, which also says which character goes where).
  - Cup and tournament screens: each opponent as a full-body picture, two per
    atlas (data/menu/character_images*.dds, slots as in the game's .bed files),
    and a greyed copy for opponents not yet unlocked (character_images_locked*).
  - Career main menu: the same figure standing in front of the car with a floor
    shadow (data/menu/ai*_poses.dds).
  - Standings and reward screens: the game's slanted icon frames with the cut-out
    head over the frame's fill (data/menu/character_images_small.dds).
  - Race HUD: the face beside an opponent's damage bar, written into the HUD atlas
    data/global/overlay/ai_damage_meter.dds (the World build's file; only the face
    slots are replaced, so running this again gives the same result).
  The .bed files give positions in a virtual 512x512 space while the game's
  own atlases are 1024x1024, so a larger atlas should scale; -Size sets it
  (default 2048; the locked copies are half of it, as in the game).
  Steps: each picture is resized into its slot; the colour under transparent
  texels is filled from the visible ones (push-pull), so mips do not pull a
  dark fringe into the outline; the locked copy is the greyscale the game's
  locked atlases use (0.94 x luma + 11, fitted to them). Encoded as DXT3 with
  all mips, like the originals, into assets\data\menu; PNGs in work\menu-portraits.
  -PosesOnly builds only the career figures (after changing the shadow, say).
#>
param([int]$Size = 2048, [switch]$PosesOnly)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
public static class MenuPortraitOps {
    static byte[] Get(Bitmap b) {
        var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
        var a = new byte[b.Width * b.Height * 4];
        for (int y = 0; y < b.Height; y++) Marshal.Copy(d.Scan0 + y * d.Stride, a, y * b.Width * 4, b.Width * 4);
        b.UnlockBits(d); return a;
    }
    static void Put(Bitmap b, byte[] a) {
        var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);
        for (int y = 0; y < b.Height; y++) Marshal.Copy(a, y * b.Width * 4, d.Scan0 + y * d.Stride, b.Width * 4);
        b.UnlockBits(d);
    }
    // Colour of texels with alpha < thr from the visible ones around them (push-pull over a pyramid).
    public static void Bleed(Bitmap b, int thr) {
        int w = b.Width, h = b.Height; var px = Get(b);
        var cs = new System.Collections.Generic.List<float[]>(); var ws = new System.Collections.Generic.List<float[]>();
        var sz = new System.Collections.Generic.List<int[]>();
        var c0 = new float[w * h * 3]; var w0 = new float[w * h];
        for (int i = 0; i < w * h; i++) {
            float k = px[i * 4 + 3] >= thr ? 1f : 0f; w0[i] = k;
            for (int ch = 0; ch < 3; ch++) c0[i * 3 + ch] = px[i * 4 + ch] * k;
        }
        cs.Add(c0); ws.Add(w0); sz.Add(new[] { w, h });
        while (sz[sz.Count - 1][0] > 1 || sz[sz.Count - 1][1] > 1) {
            int pw = sz[sz.Count - 1][0], ph = sz[sz.Count - 1][1], nw = Math.Max(1, (pw + 1) / 2), nh = Math.Max(1, (ph + 1) / 2);
            float[] pc = cs[cs.Count - 1], pwt = ws[ws.Count - 1]; var nc = new float[nw * nh * 3]; var nwt = new float[nw * nh];
            for (int y = 0; y < ph; y++) for (int x = 0; x < pw; x++) {
                int s = y * pw + x, t = (y / 2) * nw + x / 2; nwt[t] += pwt[s];
                for (int ch = 0; ch < 3; ch++) nc[t * 3 + ch] += pc[s * 3 + ch];
            }
            cs.Add(nc); ws.Add(nwt); sz.Add(new[] { nw, nh });
        }
        // normalise every level, then fill the empty texels of each level from the next coarser one
        for (int l = cs.Count - 1; l >= 0; l--) {
            int lw = sz[l][0], lh = sz[l][1]; float[] c = cs[l], wt = ws[l];
            for (int y = 0; y < lh; y++) for (int x = 0; x < lw; x++) {
                int i = y * lw + x;
                if (wt[i] > 0) { for (int ch = 0; ch < 3; ch++) c[i * 3 + ch] /= wt[i]; wt[i] = 1; }
                else if (l + 1 < cs.Count) { int j = (y / 2) * sz[l + 1][0] + x / 2; for (int ch = 0; ch < 3; ch++) c[i * 3 + ch] = cs[l + 1][j * 3 + ch]; }
            }
        }
        for (int i = 0; i < w * h; i++) if (px[i * 4 + 3] < thr) for (int ch = 0; ch < 3; ch++) px[i * 4 + ch] = (byte)Math.Max(0, Math.Min(255, Math.Round(c0[i * 3 + ch])));
        Put(b, px);
    }
    public static void Grey(Bitmap b, double k, double off) {
        var px = Get(b);
        for (int i = 0; i < px.Length; i += 4) {
            double l = 0.114 * px[i] + 0.587 * px[i + 1] + 0.299 * px[i + 2];  // BGRA
            byte g = (byte)Math.Max(0, Math.Min(255, Math.Round(k * l + off)));
            px[i] = g; px[i + 1] = g; px[i + 2] = g;
        }
        Put(b, px);
    }
    // Bounding box {x0, y0, x1, y1} of the texels with alpha >= thr.
    public static int[] AlphaBox(Bitmap b, int thr) {
        var px = Get(b); int x0 = b.Width, y0 = b.Height, x1 = -1, y1 = -1;
        for (int y = 0; y < b.Height; y++) for (int x = 0; x < b.Width; x++) if (px[(y * b.Width + x) * 4 + 3] >= thr) {
            if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
        return new[] { x0, y0, x1, y1 };
    }
    // Distance (chamfer, in texels) from every texel to the nearest one with alpha >= half.
    static float[] Distance(float[] a, int w, int h) {
        var d = new float[w * h]; const float D1 = 1f, D2 = 1.4142f, INF = 1e9f;
        for (int i = 0; i < w * h; i++) d[i] = a[i] >= 0.5f ? 0 : INF;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int i = y * w + x; float v = d[i];
            if (x > 0) v = Math.Min(v, d[i - 1] + D1);
            if (y > 0) { v = Math.Min(v, d[i - w] + D1); if (x > 0) v = Math.Min(v, d[i - w - 1] + D2); if (x < w - 1) v = Math.Min(v, d[i - w + 1] + D2); }
            d[i] = v; }
        for (int y = h - 1; y >= 0; y--) for (int x = w - 1; x >= 0; x--) { int i = y * w + x; float v = d[i];
            if (x < w - 1) v = Math.Min(v, d[i + 1] + D1);
            if (y < h - 1) { v = Math.Min(v, d[i + w] + D1); if (x < w - 1) v = Math.Min(v, d[i + w + 1] + D2); if (x > 0) v = Math.Min(v, d[i + w - 1] + D2); }
            d[i] = v; }
        return d;
    }
    // Rebuilds a framed icon at (rx, ry) in atlas around face (a cut-out head, an image of the
    // icon's size). The game's icon is a black frame (border texels wide, measured from its
    // transparent surroundings) around a translucent black fill (fillAlpha) with the old face on
    // top: the frame stays black with its own alpha, everything inside it becomes the plain fill
    // (so no trace of the old face is left), and the new head is laid over the fill.
    public static void FillIcon(Bitmap atlas, Bitmap face, int rx, int ry, double border, double fillAlpha) {
        int w = face.Width, h = face.Height, aw = atlas.Width; var ap = Get(atlas); var fp = Get(face);
        // outside the icon: alpha below half the fill's (the fill itself is translucent)
        var outside = new float[w * h]; int thr = (int)(fillAlpha * 255 / 2);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) outside[y * w + x] = ap[((ry + y) * aw + rx + x) * 4 + 3] < thr ? 1f : 0f;
        var d = Distance(outside, w, h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int ai = ((ry + y) * aw + rx + x) * 4, fi = (y * w + x) * 4;
            if (outside[y * w + x] > 0) continue;
            double e = Math.Max(0, Math.Min(1, (d[y * w + x] - border) / 1.5)), t = e * e * (3 - 2 * e);
            double bA = ap[ai + 3] / 255.0 * (1 - t) + fillAlpha * t;        // frame or fill, both black
            double fa = fp[fi + 3] / 255.0 * t, A = fa + bA * (1 - fa);
            for (int ch = 0; ch < 3; ch++) ap[ai + ch] = (byte)Math.Round(A > 0 ? fp[fi + ch] * fa / A : 0);
            ap[ai + 3] = (byte)Math.Round(255 * A);
        }
        Put(atlas, ap);
    }
    static float[] Blur(float[] a, int w, int h, double sx, double sy) {    // gaussian, nothing outside the picture
        var t = new float[w * h]; var o = new float[w * h];
        for (int pass = 0; pass < 2; pass++) {
            double s = pass == 0 ? sx : sy; int r = Math.Max(1, (int)Math.Ceiling(3 * s)); var k = new double[r + 1]; double sum = 0;
            for (int i = 0; i <= r; i++) { k[i] = Math.Exp(-i * i / (2 * s * s)); sum += i == 0 ? k[i] : 2 * k[i]; }
            var src = pass == 0 ? a : t; var dst = pass == 0 ? t : o; int step = pass == 0 ? 1 : w;
            for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                double v = 0; int at = y * w + x, p = pass == 0 ? x : y, max = pass == 0 ? w : h;
                for (int i = -r; i <= r; i++) if (p + i >= 0 && p + i < max) v += k[Math.Abs(i)] * src[at + i * step];
                dst[at] = (float)(v / sum);
            }
        }
        return o;
    }
    // Puts the shadow the figure itself casts on the floor behind it in b: its outline laid down from the
    // soles to the right (lean) and back (depth), both as fractions of its height; sharp and dark (near)
    // at the feet, soft (blur) and lighter (far) towards the head, plus a dark line of contact under the
    // soles. Figure rows top..feet; the floor runs through the soles of both feet.
    public static void Shadow(Bitmap b, double top, double feet, double lean, double depth, double near, double far, double blur, double contact) {
        int w = b.Width, h = b.Height; var px = Get(b); double H = feet - top;
        var a = new float[w * h]; for (int i = 0; i < w * h; i++) a[i] = px[i * 4 + 3] / 255f;
        // the soles: the lowest row of every column that reaches the feet, split at the widest gap (or the middle)
        var low = new int[w]; int x0 = -1, x1 = -1;
        for (int x = 0; x < w; x++) {
            low[x] = -1; for (int y = Math.Min(h - 1, (int)feet + 2); y > feet - 0.07 * H; y--) if (a[y * w + x] > 0.5f) { low[x] = y; break; }
            if (low[x] >= 0) { if (x0 < 0) x0 = x; x1 = x; }
        }
        int gap = 0, cut = (x0 + x1) / 2;
        for (int x = x0, run = 0; x <= x1; x++) { run = low[x] < 0 ? run + 1 : 0; if (run > gap) { gap = run; cut = x - run / 2; } }
        int lx = x0, rx = x1, ly = -1, ry = -1;
        for (int x = x0; x <= x1; x++) if (x < cut) ly = Math.Max(ly, low[x]); else ry = Math.Max(ry, low[x]);
        double ls = 0, ln = 0, rs = 0, rn = 0; double tol = 0.006 * H;          // middle of each sole
        for (int x = x0; x <= x1; x++) if (low[x] >= 0) { if (x < cut) { if (low[x] > ly - tol) { ls += x; ln++; } } else if (low[x] > ry - tol) { rs += x; rn++; } }
        double m = ln > 0 && rn > 0 && rs / rn - ls / ln > 0.04 * H ? (double)(ry - ly) / (rs / rn - ls / ln) : 0;
        double b0 = m != 0 ? ly - m * ls / ln : Math.Max(ly, ry);
        var cast = new float[w * h]; var touch = new float[w * h]; var high = new float[w * h];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            double up = (b0 + m * x - y) / (depth + m * lean);                   // height of the point that shades this one
            high[y * w + x] = (float)Math.Max(0, Math.Min(1, up / H));
            if (up > -2 && up < H * 1.05) {
                double v = 0; int cnt = 0, half = (int)Math.Ceiling(0.5 / depth);
                for (int i = -half; i <= half; i++) {
                    double u = up + i; double sx = x - u * lean; int ix = (int)Math.Floor(sx), iy = (int)Math.Round(b0 + m * sx - u); cnt++;
                    if (ix >= 0 && ix + 1 < w && iy >= 0 && iy < h) { double f = sx - ix; v += a[iy * w + ix] * (1 - f) + a[iy * w + ix + 1] * f; }
                }
                cast[y * w + x] = (float)(v / cnt);
            }
            double d = b0 + m * x - y; if (d < 0.012 * H && d > -0.01 * H) touch[y * w + x] = a[y * w + x];
        }
        double B = blur * H; var sharp = Blur(cast, w, h, 0.18 * B, 0.09 * B); var soft = Blur(cast, w, h, B, 0.4 * B); var line = Blur(touch, w, h, 0.35 * B, 0.17 * B);
        for (int i = 0; i < w * h; i++) {
            double t = Math.Sqrt(high[i]), sa = (sharp[i] * (1 - t) + soft[i] * t) * (near + (far - near) * high[i]);
            sa = 1 - (1 - sa) * (1 - Math.Min(1, 1.6 * line[i]) * contact);
            double af = a[i], Ao = af + sa * (1 - af);
            for (int ch = 0; ch < 3; ch++) px[i * 4 + ch] = (byte)Math.Round(255 * Math.Max(0, Math.Min(1, Ao > 0 ? px[i * 4 + ch] / 255.0 * af / Ao : 0)));
            px[i * 4 + 3] = (byte)Math.Round(255 * Ao);
        }
        Put(b, px);
    }
}
'@

function New-Canvas([int]$W, [int]$H) {
    $b = New-Object Drawing.Bitmap $W, $H, ([Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [Drawing.Graphics]::FromImage($b); $g.Clear([Drawing.Color]::Transparent); $g.Dispose(); $b
}
function Draw-Into($Dst, $Src, [int]$X, [int]$Y, [int]$W, [int]$H) {
    $g = [Drawing.Graphics]::FromImage($Dst)
    $g.CompositingMode = 'SourceCopy'; $g.InterpolationMode = 'HighQualityBicubic'; $g.PixelOffsetMode = 'HighQuality'; $g.SmoothingMode = 'None'
    $ia = New-Object Drawing.Imaging.ImageAttributes; $ia.SetWrapMode([Drawing.Drawing2D.WrapMode]::TileFlipXY)
    $g.DrawImage($Src, (New-Object Drawing.Rectangle $X, $Y, $W, $H), 0, 0, $Src.Width, $Src.Height, [Drawing.GraphicsUnit]::Pixel, $ia)
    $ia.Dispose(); $g.Dispose()
}

$cfg = Get-Content (Join-Path $RepoDir 'docs\menu-portraits.json') -Raw | ConvertFrom-Json
$pics = Join-Path $AssetsDir 'data\drivers\portraits'
$work = Join-Path $WorkDir 'menu-portraits'

# The square headshot of a character, cut 1:1 from the full-body game picture: headshot.size
# eye-to-mouth distances wide, the eyes at headshot.eyes of its height, the face in the middle
# (transparent where the square reaches past the picture).
function Get-Headshot([string]$Name) {
    $h = $cfg.heads.$Name; if (-not $h) { throw "no heads entry for $Name in docs\menu-portraits.json" }
    $f = Join-Path $pics "${Name}_game.png"; if (-not (Test-Path $f)) { throw "missing picture: $f" }
    $side = [int][math]::Round($cfg.headshot.size * ($h.mouth - $h.eyes))
    $x0 = [int][math]::Round($h.x - $side / 2); $y0 = [int][math]::Round($h.eyes - $cfg.headshot.eyes * $side)
    $src = [Drawing.Bitmap]::FromFile($f)
    $b = New-Canvas $side $side
    $g = [Drawing.Graphics]::FromImage($b); $g.CompositingMode = 'SourceCopy'
    $g.InterpolationMode = 'NearestNeighbor'; $g.PixelOffsetMode = 'Half'
    $g.DrawImage($src, (New-Object Drawing.Rectangle (-$x0), (-$y0), $src.Width, $src.Height))
    $g.Dispose(); $src.Dispose()
    $b
}
$out = Join-Path $AssetsDir 'data\menu'
New-Item -ItemType Directory -Force $work, $out | Out-Null
foreach ($p in $cfg.atlases.PSObject.Properties) {
    if ($PosesOnly) { break }
    $atlas = $p.Name
    $locked = $atlas -replace '^character_images', 'character_images_locked'
    $full = New-Canvas $Size $Size
    $slots = @($p.Value)
    for ($i = 0; $i -lt $slots.Count; $i++) {
        if (-not $slots[$i]) { continue }
        $pick = $cfg.pick.($slots[$i]); if (-not $pick) { throw "no pick for $($slots[$i]) in docs\menu-portraits.json" }
        $f = Join-Path $pics "$($slots[$i])_$pick.png"
        if (-not (Test-Path $f)) { throw "missing picture: $f" }
        $src = [Drawing.Bitmap]::FromFile($f)
        if ([math]::Abs($src.Width * 2 - $src.Height) -gt 2) { Write-Warning "$f is $($src.Width)x$($src.Height), not 1:2: stretched into the slot" }
        Draw-Into $full $src ($i * $Size / 2) 0 ($Size / 2) $Size
        $src.Dispose()
        Write-Host "  $atlas slot $i : $($slots[$i])_$pick"
    }
    $half = New-Canvas ($Size / 2) ($Size / 2)
    Draw-Into $half $full 0 0 ($Size / 2) ($Size / 2)
    [MenuPortraitOps]::Bleed($full, 32)
    [MenuPortraitOps]::Grey($half, 0.936, 11.0)
    [MenuPortraitOps]::Bleed($half, 32)
    foreach ($e in @(@($atlas, $full), @($locked, $half))) {
        $png = Join-Path $work "$($e[0]).png"
        $e[1].Save($png, [Drawing.Imaging.ImageFormat]::Png); $e[1].Dispose()
        Convert-PngToDds $png (Join-Path $out "$($e[0]).dds") 'BC2_UNORM'
    }
}

# Career main menu: the same figures smaller, standing on the floor of the
# screen with a shadow at the feet (data/menu/ai*_poses).
# Placement in the game's own 1024-high atlases: each figure keeps the height,
# foot line and centre the original figure had.
$k = $Size / 1024; $sh = $cfg.shadow
foreach ($p in $cfg.poses.PSObject.Properties) {
    $def = $p.Value
    $atlasBmp = New-Canvas ([int]($def.width * $k)) $Size
    foreach ($s in @($def.slots)) {
        $pick = $cfg.pick.($s.name); $f = Join-Path $pics "$($s.name)_$pick.png"
        if (-not (Test-Path $f)) { throw "missing picture: $f" }
        $x0 = [int]($s.x[0] * $k); $sw = [int]($s.x[1] * $k) - $x0
        $slot = New-Canvas $sw $Size
        $src = [Drawing.Bitmap]::FromFile($f); $bb = [MenuPortraitOps]::AlphaBox($src, 128)
        $sc = $s.height * $k / ($bb[3] - $bb[1] + 1)
        $dx = $s.cx * $k - $x0 - $sc * ($bb[0] + $bb[2] + 1) / 2; $dy = $s.feet * $k - $sc * ($bb[3] + 1)
        Draw-Into $slot $src ([int]$dx) ([int]$dy) ([int]($sc * $src.Width)) ([int]($sc * $src.Height))
        $src.Dispose()
        [MenuPortraitOps]::Shadow($slot, (($s.feet - $s.height) * $k), ($s.feet * $k), $sh.lean, $sh.depth, $sh.near, $sh.far, $sh.blur, $sh.contact)
        $g = [Drawing.Graphics]::FromImage($atlasBmp); $g.CompositingMode = 'SourceCopy'
        $g.DrawImageUnscaled($slot, $x0, 0); $g.Dispose(); $slot.Dispose()
        Write-Host "  $($p.Name) : $($s.name)_$pick"
    }
    [MenuPortraitOps]::Bleed($atlasBmp, 1)
    $png = Join-Path $work "$($p.Name).png"
    $atlasBmp.Save($png, [Drawing.Imaging.ImageFormat]::Png); $atlasBmp.Dispose()
    Convert-PngToDds $png (Join-Path $out "$($p.Name).dds") 'BC2_UNORM'
}
if ($PosesOnly) { return }

# Career main menu: the signature under each figure (data/menu/ai_signatures). The
# the drawn atlas has the game's layout, scaled (2048x4096 for the .bed's 256x512):
# packed as it is, with mips.
$sg = $cfg.signatures
$f = Join-Path $AssetsDir (($sg.source -replace '\{style\}', $sg.style) -replace '/', '\')
if (-not (Test-Path $f)) { throw "missing signatures: $f" }
$src = [Drawing.Bitmap]::FromFile($f)
if ($src.Width * $sg.bed[1] -ne $src.Height * $sg.bed[0]) { throw "$f is $($src.Width)x$($src.Height), not the .bed's $($sg.bed[0]):$($sg.bed[1])" }
$atlasBmp = New-Canvas $src.Width $src.Height; Draw-Into $atlasBmp $src 0 0 $src.Width $src.Height; $src.Dispose()
[MenuPortraitOps]::Bleed($atlasBmp, 1)
$png = Join-Path $work "$($sg.atlas).png"
$atlasBmp.Save($png, [Drawing.Imaging.ImageFormat]::Png); $atlasBmp.Dispose()
Convert-PngToDds $png (Join-Path $out "$($sg.atlas).dds") 'BC2_UNORM'
Write-Host "  $($sg.atlas) : $($sg.style)"

# Standings and reward screens: small slanted icons (data/menu/character_images_small,
# also the two players). The frames, their fill, the empty icon and the rest of the
# atlas are the game's own, scaled up; over the fill inside each frame goes the
# cut-out game headshot.
$sm = $cfg.small
$origDir = Join-Path $WorkDir 'originals'
$o = Get-OriginalFile "data/menu/$($sm.atlas).dds" $origDir
$base = Convert-DdsToPng $o (Join-Path $work "$($sm.atlas)_orig")
$ob = [Drawing.Bitmap]::FromFile($base)
$ku = $Size / 1024 * 2                      # texels per .bed unit (the game's atlas: 2)
$atlasBmp = New-Canvas ([int]($sm.bed[0] * $ku)) ([int]($sm.bed[1] * $ku))
Draw-Into $atlasBmp $ob 0 0 $atlasBmp.Width $atlasBmp.Height; $ob.Dispose()
foreach ($s in @($sm.slots)) {
    $iw = [int]($sm.size[0] * $ku); $ih = [int]($sm.size[1] * $ku)
    $head = Get-Headshot $s[0]
    # the icon is crop.width headshots wide: the whole headshot, scaled, centred plus crop.shift
    # icon widths to the right, its top at crop.top.
    $hq = $head.Height
    $s2 = $iw / ($sm.crop.width * $hq)
    $face = New-Canvas $iw $ih
    Draw-Into $face $head ([int](($iw - $s2 * $hq) / 2 + $sm.crop.shift * $iw)) ([int](-$sm.crop.top * $head.Height * $s2)) ([int]($s2 * $head.Width)) ([int]($s2 * $head.Height))
    $head.Dispose()
    [MenuPortraitOps]::FillIcon($atlasBmp, $face, [int]($s[1] * $ku), [int]($s[2] * $ku), $sm.border * $ku / 2, $sm.fill_alpha)
    $face.Dispose()
    Write-Host "  $($sm.atlas) : $($s[0])_game"
}
$png = Join-Path $work "$($sm.atlas).png"
$atlasBmp.Save($png, [Drawing.Imaging.ImageFormat]::Png); $atlasBmp.Dispose()
Convert-PngToDds $png (Join-Path $out "$($sm.atlas).dds") 'BC2_UNORM'

# Race HUD: the face slots of the damage meter atlas get the cut-out game headshots,
# scaled to the slot's height (crop.height of the headshot from crop.top), centred,
# clipped to the slot plus half a .bed unit left and right and a whole unit above and
# below: half the gaps between the slots (1 and 2 units), where the World build's old faces
# spill over and the game's filtering samples past the slot's edge. Everything else in
# the atlas stays as the World build made it.
$fc = $cfg.faces
$ff = Join-Path $AssetsDir ($fc.file -replace '/', '\')
# the World build's file, kept before the first replacement (delete it after rebuilding the HUD)
$world = Join-Path $work 'ai_damage_meter_world.dds'
if (-not (Test-Path $world)) {
    if (-not (Test-Path $ff)) { throw "missing $ff (built by the World part)" }
    Copy-Item $ff $world
}
$fmt = Get-DdsFormat $world
$inPng = Convert-DdsToPng $world (Join-Path $work 'ai_damage_meter_in')
$tmp = [Drawing.Bitmap]::FromFile($inPng); $atlasBmp = New-Canvas $tmp.Width $tmp.Height
Draw-Into $atlasBmp $tmp 0 0 $tmp.Width $tmp.Height; $tmp.Dispose()
$ku = $atlasBmp.Width / $fc.bed[0]
foreach ($s in @($fc.slots)) {
    $rect = New-Object Drawing.Rectangle ([int]($s[1] * $ku)), ([int]($s[2] * $ku)), ([int]($s[3] * $ku)), ([int]($s[4] * $ku))
    $src = Get-Headshot $s[0]
    $s2 = $rect.Height / ($fc.crop.height * $src.Height)
    $g = [Drawing.Graphics]::FromImage($atlasBmp)
    $mx = [int]($ku / 2); $my = [int]$ku
    $clip = New-Object Drawing.Rectangle ($rect.X - $mx), ($rect.Y - $my), ($rect.Width + 2 * $mx), ($rect.Height + 2 * $my)
    $g.SetClip($clip); $g.Clear([Drawing.Color]::Transparent)
    $g.CompositingMode = 'SourceOver'; $g.InterpolationMode = 'HighQualityBicubic'; $g.PixelOffsetMode = 'HighQuality'
    $g.DrawImage($src, (New-Object Drawing.Rectangle ([int]($rect.X + ($rect.Width - $s2 * $src.Height) / 2)), ([int]($rect.Y - $fc.crop.top * $src.Height * $s2)), ([int]($s2 * $src.Width)), ([int]($s2 * $src.Height))))
    $g.Dispose(); $src.Dispose()
    Write-Host "  ai_damage_meter : $($s[0])_game"
}
[MenuPortraitOps]::Bleed($atlasBmp, 1)
$png = Join-Path $work 'ai_damage_meter.png'
$atlasBmp.Save($png, [Drawing.Imaging.ImageFormat]::Png); $atlasBmp.Dispose()
Convert-PngToDds $png $ff $fmt.Format
Write-Host "menu portraits ($Size, locked $($Size / 2)), poses, standings icons written to $out; HUD faces to $ff"
