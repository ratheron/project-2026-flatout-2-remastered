<#
.SYNOPSIS
  Small menu graphics (icons, bars, tutorial pictures, car pictures, maps) for the Menu part.
.DESCRIPTION
  Every PNG in -Source (upscaled 4x, same name and layout as the game's atlas) becomes
  assets\data\menu\<name>.dds. The .bed next to each atlas in the game gives the size and the
  rectangles in layout units, not in pixels, so a bigger picture needs no other change.
  - Atlases without transparency stay DXT1. The others become DXT5: the same size as the game's
    DXT3, but soft edges and shadows keep their steps (DXT3 has 16 levels of alpha).
  - $Half: shown on every screen and never unloaded, so at half size (4 pixels per layout unit;
    a 4K screen has 4.5).
  - $Plain: plain dark boxes and bars nobody has to redraw, enlarged 4x from the game's own file.
  musicbar (the box with the song title) is drawn by the game itself, one layout unit per pixel, so a bigger
  picture would only be a bigger box. The sharp one is musicbar_4k.dds (python/fo2/music_bar.py); only
  fo2_menu.asi uses it, without the plugin the game's own box stays.
  Existing results newer than their source are kept (-Force makes all).
#>
param([string]$Source = (Join-Path (Split-Path $PSScriptRoot) 'assets\todo-small-graphics\output'), [string[]]$Name = '*', [switch]$Force, [string]$Python = 'python')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\dds.ps1"
Add-Type -AssemblyName System.Drawing
if (-not ('Fo2Alpha' -as [type])) {
    Add-Type -ReferencedAssemblies System.Drawing @'
using System; using System.Collections.Generic; using System.Drawing; using System.Drawing.Imaging; using System.Runtime.InteropServices;
public static class Fo2Alpha {
    public static bool Any(string file) {
        using (var b = new Bitmap(file)) {
            var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
            var p = new byte[b.Width * 4 * b.Height]; Marshal.Copy(d.Scan0, p, 0, p.Length); b.UnlockBits(d);
            for (int i = 3; i < p.Length; i += 4) if (p[i] < 250) return true;
            return false;
        }
    }
    // Continues the colours at the edges into the transparent pixels: each is filled from the
    // nearest coarser level of a half-size pyramid that has any colour. Alpha stays.
    public static void Fill(string file, string to) {
        using (var src = new Bitmap(file)) using (var b = src.Clone(new Rectangle(0, 0, src.Width, src.Height), PixelFormat.Format32bppArgb)) {
            int W = b.Width, H = b.Height; var d = b.LockBits(new Rectangle(0, 0, W, H), ImageLockMode.ReadWrite, PixelFormat.Format32bppArgb);
            var p = new byte[W * 4 * H]; Marshal.Copy(d.Scan0, p, 0, p.Length);
            var L = new List<float[]>(); var S = new List<int[]>(); var v = new float[p.Length];
            for (int i = 0; i < p.Length; i += 4) if (p[i + 3] >= 32) { float a = p[i + 3] / 255f; v[i] = p[i] * a; v[i + 1] = p[i + 1] * a; v[i + 2] = p[i + 2] * a; v[i + 3] = a; }
            L.Add(v); S.Add(new[] { W, H }); int w = W, h = H;
            while (w > 1 || h > 1) {
                int nw = Math.Max(1, w / 2), nh = Math.Max(1, h / 2); var o = L[L.Count - 1]; var c = new float[nw * nh * 4];
                for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { int q = (Math.Min(y / 2, nh - 1) * nw + Math.Min(x / 2, nw - 1)) * 4, i = (y * w + x) * 4; for (int k = 0; k < 4; k++) c[q + k] += o[i + k]; }
                L.Add(c); S.Add(new[] { nw, nh }); w = nw; h = nh;
            }
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                int i = (y * W + x) * 4; if (p[i + 3] >= 32) continue;
                for (int l = 1; l < L.Count; l++) {
                    int q = (Math.Min(y >> l, S[l][1] - 1) * S[l][0] + Math.Min(x >> l, S[l][0] - 1)) * 4; float a = L[l][q + 3];
                    if (a > 0) { for (int k = 0; k < 3; k++) p[i + k] = (byte)Math.Min(255, L[l][q + k] / a + .5f); break; }
                }
            }
            Marshal.Copy(p, 0, d.Scan0, p.Length); b.UnlockBits(d); b.Save(to, ImageFormat.Png);
        }
    }
}
'@
}
$Half = 'menu_icons_normal', 'menu_icons_normal_2', 'menu_icons_glow', 'menu_icons_glow_2'
$Plain = 'backdrops1', 'backdrops2', 'backdrops3', 'big_box', 'cup_menu_bars', 'keyboard', 'loading_bar', 'loading_elements', 'profile_elements'

$orig = Join-Path $WorkDir 'original\data\menu'
$out = Join-Path $AssetsDir 'data\menu'
$tmp = Join-Path $WorkDir 'tmp\menu-graphics'; New-Item -ItemType Directory -Force $tmp | Out-Null

$jobs = @(Get-ChildItem $Source -Filter *.png | ForEach-Object { @{ Name = $_.BaseName; Png = $_.FullName } }) + @($Plain | ForEach-Object { @{ Name = $_; Png = $null } })
$made = 0; $bytes = 0
foreach ($j in $jobs) {
    $n = $j.Name; if (-not @($Name | Where-Object { $n -like $_ })) { continue }
    $game = Join-Path $orig "$n.dds"; if (-not (Test-Path $game)) { throw "the game has no data\menu\$n.dds" }
    $dst = Join-Path $out "$n.dds"
    $from = if ($j.Png) { $j.Png } else { $game }
    if (-not $Force -and (Test-Path $dst) -and (Get-Item $dst).LastWriteTime -gt (Get-Item $from).LastWriteTime) { continue }
    $d = Get-DdsFormat $game; $w = $d.Width * 4; $h = $d.Height * 4
    $png = Join-Path $tmp "$n.png"
    if ($j.Png) {
        Copy-Item $j.Png $png -Force
        $b = [Drawing.Image]::FromFile($png); $bw = $b.Width; $bh = $b.Height; $b.Dispose()
        if ($bw * $d.Height -ne $bh * $d.Width) { throw "$n is ${bw}x${bh}, the game's is $($d.Width)x$($d.Height): other shape" }
        $w = $bw; $h = $bh
    } else { [void](Convert-DdsToPng $game (Join-Path $tmp $n)) }
    if ($n -in $Half) { $w /= 2; $h /= 2 }
    $fmt = if ([Fo2Alpha]::Any($png)) { 'BC3_UNORM' } else { 'BC1_UNORM' }
    if ($fmt -eq 'BC3_UNORM') { $raw = Join-Path $tmp "$n.raw.png"; Move-Item $png $raw -Force; [Fo2Alpha]::Fill($raw, $png); Remove-Item $raw }   # no dark rims when shown smaller
    Convert-PngToDds $png $dst $fmt -Width $w -Height $h
    Remove-Item $png
    $made++; $bytes += (Get-Item $dst).Length
    '{0,-30} {1}x{2} {3}' -f $n, $w, $h, $fmt
}
$game = Join-Path $orig 'musicbar.dds'; $dst = Join-Path $out 'musicbar_4k.dds'
if (@($Name | Where-Object { 'musicbar_4k' -like $_ }) -and ($Force -or -not (Test-Path $dst))) {
    $png = Join-Path $tmp 'musicbar_4k.png'; & $Python (Join-Path (Split-Path $PSScriptRoot) 'python\fo2\music_bar.py') $game $png; if ($LASTEXITCODE) { throw 'music_bar.py failed' }
    Convert-PngToDds $png $dst BC3_UNORM -Width 2048 -Height 256; Remove-Item $png; $made++; $bytes += (Get-Item $dst).Length
}
"$made made, $([math]::Round($bytes / 1MB)) MB"
