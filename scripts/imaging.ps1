# Fast per-pixel helpers (C#), for images too large for PowerShell loops.
Add-Type -AssemblyName System.Drawing
if (-not ('Fo2Img' -as [type])) {
    Add-Type -ReferencedAssemblies System.Drawing -TypeDefinition @'
using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;

public static class Fo2Img {
    static byte[] Read(Bitmap b, PixelFormat f, out int stride) {
        var r = new Rectangle(0, 0, b.Width, b.Height);
        var d = b.LockBits(r, ImageLockMode.ReadOnly, f);
        stride = d.Stride;
        var a = new byte[d.Stride * b.Height];
        Marshal.Copy(d.Scan0, a, 0, a.Length);
        b.UnlockBits(d);
        return a;
    }
    static void Write(Bitmap b, PixelFormat f, byte[] a) {
        var r = new Rectangle(0, 0, b.Width, b.Height);
        var d = b.LockBits(r, ImageLockMode.WriteOnly, f);
        Marshal.Copy(a, 0, d.Scan0, a.Length);
        b.UnlockBits(d);
    }

    // True if any pixel is not fully opaque.
    public static bool HasAlpha(Bitmap src) {
        int s; var a = Read(src, PixelFormat.Format32bppArgb, out s);
        for (int y = 0; y < src.Height; y++)
            for (int x = 0; x < src.Width; x++)
                if (a[y * s + x * 4 + 3] != 255) return true;
        return false;
    }

    // Alpha channel as an opaque greyscale RGB image.
    public static Bitmap AlphaToGray(Bitmap src) {
        int w = src.Width, h = src.Height, s;
        var a = Read(src, PixelFormat.Format32bppArgb, out s);
        var dst = new Bitmap(w, h, PixelFormat.Format24bppRgb);
        var r = new Rectangle(0, 0, w, h);
        var d = dst.LockBits(r, ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        var o = new byte[d.Stride * h];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                byte v = a[y * s + x * 4 + 3];
                int i = y * d.Stride + x * 3;
                o[i] = v; o[i + 1] = v; o[i + 2] = v;
            }
        Marshal.Copy(o, 0, d.Scan0, o.Length);
        dst.UnlockBits(d);
        return dst;
    }

    // Replace dst's alpha with gray's luminance (same size required).
    public static void SetAlphaFromGray(Bitmap dst, Bitmap gray) {
        if (dst.Width != gray.Width || dst.Height != gray.Height) throw new ArgumentException("size mismatch");
        int ds, gs;
        var a = Read(dst, PixelFormat.Format32bppArgb, out ds);
        var g = Read(gray, PixelFormat.Format24bppRgb, out gs);
        for (int y = 0; y < dst.Height; y++)
            for (int x = 0; x < dst.Width; x++) {
                int gi = y * gs + x * 3;
                a[y * ds + x * 4 + 3] = (byte)((g[gi] + g[gi + 1] + g[gi + 2] + 1) / 3);
            }
        Write(dst, PixelFormat.Format32bppArgb, a);
    }
}
'@
}
