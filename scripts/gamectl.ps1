<#
.SYNOPSIS
  Helpers to drive the running game from scripts: screen capture, key presses
  (hardware scan codes via SendInput, which DirectInput/SDL games accept),
  window focus, and process memory read/write.
  Dot-source this file.
#>
Add-Type -AssemblyName System.Drawing, System.Windows.Forms
if (-not ('Fo2Ctl' -as [type])) {
Add-Type -ReferencedAssemblies System.Drawing, System.Windows.Forms @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Runtime.InteropServices;
using System.Threading;

public static class Fo2Ctl {
    [StructLayout(LayoutKind.Sequential)] struct KEYBDINPUT { public ushort wVk, wScan; public uint dwFlags, time; public IntPtr dwExtraInfo; }
    [StructLayout(LayoutKind.Sequential)] struct MOUSEINPUT { public int dx, dy; public uint mouseData, dwFlags, time; public IntPtr dwExtraInfo; }
    [StructLayout(LayoutKind.Explicit)] struct INPUTUNION { [FieldOffset(0)] public MOUSEINPUT mi; [FieldOffset(0)] public KEYBDINPUT ki; }
    [StructLayout(LayoutKind.Sequential)] struct INPUT { public uint type; public INPUTUNION u; }
    [DllImport("user32.dll")] static extern uint SendInput(uint n, INPUT[] inputs, int size);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int cmd);

    const uint KEYUP = 0x2, SCANCODE = 0x8, EXTENDED = 0x1;

    // scan: hardware scan code; values > 0xFF are extended keys (0xE0 prefix), e.g. arrows 0xE048.
    public static void KeyEvent(int scan, bool up) {
        var i = new INPUT { type = 1 };
        i.u.ki.wScan = (ushort)(scan & 0xFF);
        i.u.ki.dwFlags = SCANCODE | (up ? KEYUP : 0) | (scan > 0xFF ? EXTENDED : 0);
        SendInput(1, new[] { i }, Marshal.SizeOf(typeof(INPUT)));
    }
    public static void Tap(int scan, int holdMs) { KeyEvent(scan, false); Thread.Sleep(holdMs); KeyEvent(scan, true); }

    [DllImport("user32.dll")] static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] static extern void mouse_event(uint f, int dx, int dy, uint d, IntPtr e);
    public static void Click(int x, int y) {
        SetCursorPos(x, y); Thread.Sleep(80);
        mouse_event(0x2, 0, 0, 0, IntPtr.Zero); Thread.Sleep(60); mouse_event(0x4, 0, 0, 0, IntPtr.Zero);
    }

    [DllImport("user32.dll")] static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("user32.dll")] static extern bool GetClientRect(IntPtr h, out RECT r);
    [StructLayout(LayoutKind.Sequential)] struct RECT { public int L, T, R, B; }
    // The game's own window only, never the desktop or what lies over it.
    public static Bitmap Capture() {
        var p = Process.GetProcessesByName("FlatOut2");
        RECT r; if (p.Length == 0 || !GetClientRect(p[0].MainWindowHandle, out r) || r.R < 16) throw new Exception("no FlatOut 2 window");
        var bmp = new Bitmap(r.R, r.B);
        using (var g = Graphics.FromImage(bmp)) { var dc = g.GetHdc(); PrintWindow(p[0].MainWindowHandle, dc, 3); g.ReleaseHdc(dc); }
        return bmp;
    }

    // --- process memory ---
    [DllImport("kernel32.dll")] public static extern IntPtr OpenProcess(uint access, bool inherit, int pid);
    [DllImport("kernel32.dll")] public static extern bool ReadProcessMemory(IntPtr h, IntPtr addr, byte[] buf, int size, out IntPtr read);
    [DllImport("kernel32.dll")] public static extern bool WriteProcessMemory(IntPtr h, IntPtr addr, byte[] buf, int size, out IntPtr written);
    [DllImport("kernel32.dll")] static extern int VirtualQueryEx(IntPtr h, IntPtr addr, out MBI info, int len);
    [StructLayout(LayoutKind.Sequential)] struct MBI { public IntPtr Base, AllocBase; public uint AllocProtect; public IntPtr Size; public uint State, Protect, Type; }

    public static byte[] Read(IntPtr h, long addr, int n) {
        var b = new byte[n]; IntPtr r; ReadProcessMemory(h, (IntPtr)addr, b, n, out r); return b;
    }
    public static float[] ReadFloats(IntPtr h, long addr, int n) {
        var b = Read(h, addr, n * 4); var f = new float[n]; Buffer.BlockCopy(b, 0, f, 0, n * 4); return f;
    }
    public static void WriteFloats(IntPtr h, long addr, float[] f) {
        var b = new byte[f.Length * 4]; Buffer.BlockCopy(f, 0, b, 0, b.Length); IntPtr w; WriteProcessMemory(h, (IntPtr)addr, b, b.Length, out w);
    }

    // Scans writable memory for 4x4 float matrices (16-byte aligned).
    // kind 0: world matrix, rows 0-2 orthonormal, w column (0,0,0,1), translation within r of (x,y,z)
    // kind 1: view matrix, 3x3 orthonormal, w column (0,0,0,1), camera position -t*R^T within r of (x,y,z)
    // kind 2: perspective projection, m[11]=1, m[15]=0, off-diagonals of the 2x2 block 0, m[5]/m[0] = aspect +-0.05
    public static List<long> FindMatrices(IntPtr h, int kind, float x, float y, float z, float r, float aspect) {
        var hits = new List<long>(); long addr = 0x10000; MBI m;
        float[] f = new float[16];
        while (addr < 0x7FFF0000L && VirtualQueryEx(h, (IntPtr)addr, out m, Marshal.SizeOf(typeof(MBI))) != 0) {
            long size = (long)m.Size;
            bool rw = m.State == 0x1000 && (m.Protect & 0x04) != 0 && (m.Protect & 0x100) == 0;
            if (rw && size < (256L << 20)) {
                var buf = new byte[size]; IntPtr rd;
                if (ReadProcessMemory(h, m.Base, buf, (int)size, out rd)) {
                    for (int i = 0; i + 64 <= (int)rd; i += 16) {
                        if (kind == 2) {
                            if (BitConverter.ToSingle(buf, i + 44) != 1f || BitConverter.ToSingle(buf, i + 60) != 0f) continue;
                        } else {
                            if (BitConverter.ToSingle(buf, i + 60) != 1f || BitConverter.ToSingle(buf, i + 12) != 0f) continue;
                        }
                        Buffer.BlockCopy(buf, i, f, 0, 64);
                        if (Check(f, kind, x, y, z, r, aspect)) hits.Add((long)m.Base + i);
                    }
                }
            }
            addr = (long)m.Base + size;
        }
        return hits;
    }
    static bool Near(float a, float b, float t) { return Math.Abs(a - b) <= t; }
    static bool Check(float[] f, int kind, float x, float y, float z, float r, float aspect) {
        if (kind == 2) {
            if (!(f[0] > 0.2f && f[5] > 0.2f && f[0] < 10f)) return false;
            if (f[1] != 0f || f[4] != 0f || f[2] != 0f || f[6] != 0f) return false;
            return Near(f[5] / f[0], aspect, 0.05f);
        }
        if (f[7] != 0f || f[11] != 0f) return false;
        for (int a = 0; a < 3; a++) {
            float n = f[a*4]*f[a*4] + f[a*4+1]*f[a*4+1] + f[a*4+2]*f[a*4+2];
            if (!Near(n, 1f, 0.01f)) return false;
            for (int b = a + 1; b < 3; b++) {
                float d = f[a*4]*f[b*4] + f[a*4+1]*f[b*4+1] + f[a*4+2]*f[b*4+2];
                if (!Near(d, 0f, 0.01f)) return false;
            }
        }
        float px, py, pz;
        if (kind == 0) { px = f[12]; py = f[13]; pz = f[14]; }
        else { // view = [R | 0; t 1], camera = -t * R^T
            px = -(f[12]*f[0] + f[13]*f[1] + f[14]*f[2]);
            py = -(f[12]*f[4] + f[13]*f[5] + f[14]*f[6]);
            pz = -(f[12]*f[8] + f[13]*f[9] + f[14]*f[10]);
        }
        float dx = px - x, dy = py - y, dz = pz - z;
        return dx*dx + dy*dy + dz*dz <= r*r;
    }

    // Addresses (4-byte aligned) of committed, writable memory holding three consecutive
    // floats within tol of (x, y, z).
    public static List<long> FindVec3(IntPtr h, float x, float y, float z, float tol) {
        var hits = new List<long>(); long addr = 0x10000; MBI m;
        while (addr < 0x7FFF0000L && VirtualQueryEx(h, (IntPtr)addr, out m, Marshal.SizeOf(typeof(MBI))) != 0) {
            long size = (long)m.Size;
            bool rw = m.State == 0x1000 && (m.Protect & 0x04) != 0 && (m.Protect & 0x100) == 0; // MEM_COMMIT, PAGE_READWRITE, not guard
            if (rw && size < (256L << 20)) {
                var buf = new byte[size]; IntPtr r;
                if (ReadProcessMemory(h, m.Base, buf, (int)size, out r)) {
                    for (int i = 0; i + 12 <= (int)r; i += 4) {
                        // written as !(<=) so NaN never matches
                        if (!(Math.Abs(BitConverter.ToSingle(buf, i) - x) <= tol)) continue;
                        if (!(Math.Abs(BitConverter.ToSingle(buf, i + 4) - y) <= tol)) continue;
                        if (!(Math.Abs(BitConverter.ToSingle(buf, i + 8) - z) <= tol)) continue;
                        hits.Add((long)m.Base + i);
                    }
                }
            }
            addr = (long)m.Base + size;
        }
        return hits;
    }
}
'@
}

# Scan codes used by the game's default keyboard layout.
$Sc = @{ Up = 0xE048; Down = 0xE050; Left = 0xE04B; Right = 0xE04D; Enter = 0x1C; Esc = 0x01; Space = 0x39; F12 = 0x58 }

# Finds the player car's 4x4 world matrix (row-major: right, up, forward, position)
# on the heap: an exact copy of the position at $PosAddr preceded by three unit rows.
# The address changes per race; returns 0 if not found.
function Find-CarMatrix([IntPtr]$Handle, [long]$PosAddr = 0x008DAA98) {
    $pos = [Fo2Ctl]::ReadFloats($Handle, $PosAddr, 3)
    foreach ($a in [Fo2Ctl]::FindVec3($Handle, $pos[0], $pos[1], $pos[2], 0.05)) {
        $m = [Fo2Ctl]::ReadFloats($Handle, $a - 48, 12)
        $ok = $true
        foreach ($r in 0, 4, 8) { $n = [math]::Sqrt($m[$r] * $m[$r] + $m[$r + 1] * $m[$r + 1] + $m[$r + 2] * $m[$r + 2]); if ([math]::Abs($n - 1) -gt 0.02) { $ok = $false } }
        if ($ok) { return $a - 48 }
    }
    0
}

function Get-GameProcess { Get-Process FlatOut2 -ErrorAction SilentlyContinue | Select-Object -First 1 }

function Set-GameFocus {
    $p = Get-GameProcess
    if (-not $p) { throw 'FlatOut2.exe is not running' }
    [void][Fo2Ctl]::SetForegroundWindow($p.MainWindowHandle)
    Start-Sleep -Milliseconds 300
}

# Saves a screen capture; -Width scales it down (for quick looks).
function Save-Screen([string]$Path, [int]$Width = 0) {
    $bmp = [Fo2Ctl]::Capture()
    if ($Width -and $Width -lt $bmp.Width) {
        $h = [int]($bmp.Height * $Width / $bmp.Width)
        $s = New-Object Drawing.Bitmap $bmp, $Width, $h; $bmp.Dispose(); $bmp = $s
    }
    $bmp.Save($Path, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
}

# --- menu screen recognition ---------------------------------------------------
# A screen is identified by two small greyscale fingerprints in 960x540 layout
# coordinates: the title bar text (top left, e.g. "HAUPTMENÜ") and the label of
# the selected item (bottom centre, e.g. "EINZELRENNEN"). References are crops
# of screenshots in $MenuRefDir named <screen>.png (any width, 16:9).
$MenuRefDir = Join-Path (Split-Path $PSScriptRoot) 'work\menu-refs'
$MenuRegions = @{ title = @(40, 42, 210, 30); label = @(330, 452, 300, 32) }

function Get-Fingerprint([Drawing.Bitmap]$Bmp, [string]$Region) {
    $r = $MenuRegions[$Region]; $s = $Bmp.Width / 960.0
    $w = [int]($r[2] / 3); $h = [int]($r[3] / 3)
    $small = New-Object Drawing.Bitmap $w, $h
    $g = [Drawing.Graphics]::FromImage($small)
    $g.InterpolationMode = 'HighQualityBilinear'
    $g.DrawImage($Bmp, (New-Object Drawing.Rectangle 0, 0, $w, $h),
        (New-Object Drawing.Rectangle ([int]($r[0] * $s)), ([int]($r[1] * $s)), ([int]($r[2] * $s)), ([int]($r[3] * $s))), 'Pixel')
    $g.Dispose()
    $v = New-Object double[] ($w * $h)
    for ($y = 0; $y -lt $h; $y++) { for ($x = 0; $x -lt $w; $x++) { $c = $small.GetPixel($x, $y); $v[$y * $w + $x] = 0.3 * $c.R + 0.59 * $c.G + 0.11 * $c.B } }
    $small.Dispose()
    , $v
}

$script:MenuRefs = $null
function Get-MenuScreen([string]$Region = 'title', [double]$MaxDiff = 10) {
    if ($null -eq $script:MenuRefs) {
        $script:MenuRefs = @{}
        foreach ($f in Get-ChildItem $MenuRefDir -Filter *.png -ErrorAction SilentlyContinue) {
            $b = [Drawing.Bitmap]::FromFile($f.FullName)
            $script:MenuRefs[$f.BaseName] = @{ title = (Get-Fingerprint $b 'title'); label = (Get-Fingerprint $b 'label') }
            $b.Dispose()
        }
    }
    $bmp = [Fo2Ctl]::Capture(); $fp = Get-Fingerprint $bmp $Region; $bmp.Dispose()
    $best = $null; $bestD = [double]::MaxValue
    foreach ($k in $script:MenuRefs.Keys) {
        $ref = $script:MenuRefs[$k][$Region]; $d = 0.0
        for ($i = 0; $i -lt $fp.Length; $i++) { $d += [math]::Abs($fp[$i] - $ref[$i]) }
        $d /= $fp.Length
        if ($d -lt $bestD) { $bestD = $d; $best = $k }
    }
    if ($bestD -le $MaxDiff) { $best } else { '' }
}

function Send-Key([string]$Name, [int]$HoldMs = 80, [int]$Times = 1, [int]$GapMs = 250) {
    for ($i = 0; $i -lt $Times; $i++) { [Fo2Ctl]::Tap($Sc[$Name], $HoldMs); Start-Sleep -Milliseconds $GapMs }
}
