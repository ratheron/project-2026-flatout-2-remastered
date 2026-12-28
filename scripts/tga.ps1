# Minimal TGA <-> System.Drawing.Bitmap conversion (uncompressed true-color only,
# which is what FlatOut 2 ships for its menu backgrounds).
Add-Type -AssemblyName System.Drawing

function Get-PixelFormat([int]$Bpp) {
    if ($Bpp -eq 32) { [Drawing.Imaging.PixelFormat]::Format32bppArgb }
    else { [Drawing.Imaging.PixelFormat]::Format24bppRgb }
}

function ConvertFrom-Tga {
    param([Parameter(Mandatory)][string]$Path)
    $b = [IO.File]::ReadAllBytes($Path)
    if ($b[1] -ne 0 -or $b[2] -ne 2) { throw "$Path : only uncompressed true-color TGA (type 2) is supported, got type $($b[2])" }
    $w = [BitConverter]::ToUInt16($b, 12)
    $h = [BitConverter]::ToUInt16($b, 14)
    $bpp = $b[16]
    if ($bpp -ne 24 -and $bpp -ne 32) { throw "$Path : unsupported bit depth $bpp" }
    $topDown = ($b[17] -band 0x20) -ne 0
    $off = 18 + $b[0]
    $rowBytes = $w * $bpp / 8

    $fmt = Get-PixelFormat $bpp
    $bmp = New-Object Drawing.Bitmap $w, $h, $fmt
    $data = $bmp.LockBits((New-Object Drawing.Rectangle 0, 0, $w, $h), 'WriteOnly', $fmt)
    try {
        for ($y = 0; $y -lt $h; $y++) {
            $src = if ($topDown) { $y } else { $h - 1 - $y }
            $dst = [IntPtr]($data.Scan0.ToInt64() + [int64]$y * $data.Stride)
            [Runtime.InteropServices.Marshal]::Copy($b, $off + $src * $rowBytes, $dst, $rowBytes)
        }
    } finally { $bmp.UnlockBits($data) }
    $bmp
}

function ConvertTo-Tga {
    param(
        [Parameter(Mandatory)][Drawing.Bitmap]$Bitmap,
        [Parameter(Mandatory)][string]$Path,
        [ValidateSet(24, 32)][int]$Bpp = 24
    )
    $w = $Bitmap.Width; $h = $Bitmap.Height
    $rowBytes = $w * $Bpp / 8
    $out = New-Object byte[] (18 + $rowBytes * $h)
    $out[2] = 2
    [BitConverter]::GetBytes([uint16]$w).CopyTo($out, 12)
    [BitConverter]::GetBytes([uint16]$h).CopyTo($out, 14)
    $out[16] = $Bpp
    $out[17] = if ($Bpp -eq 32) { 8 } else { 0 }   # bottom-up, like the originals

    $fmt = Get-PixelFormat $Bpp
    $data = $Bitmap.LockBits((New-Object Drawing.Rectangle 0, 0, $w, $h), 'ReadOnly', $fmt)
    try {
        for ($y = 0; $y -lt $h; $y++) {
            $src = [IntPtr]($data.Scan0.ToInt64() + [int64]$y * $data.Stride)
            [Runtime.InteropServices.Marshal]::Copy($src, $out, 18 + ($h - 1 - $y) * $rowBytes, $rowBytes)
        }
    } finally { $Bitmap.UnlockBits($data) }
    New-Item -ItemType Directory -Force (Split-Path $Path) | Out-Null
    [IO.File]::WriteAllBytes($Path, $out)
}

function Resize-Bitmap {
    param([Parameter(Mandatory)][Drawing.Bitmap]$Bitmap, [int]$Width, [int]$Height)
    $r = New-Object Drawing.Bitmap $Width, $Height, $Bitmap.PixelFormat
    $g = [Drawing.Graphics]::FromImage($r)
    $g.InterpolationMode = 'HighQualityBicubic'
    $g.PixelOffsetMode = 'HighQuality'
    # mirrored edges: without them the bicubic filter reads transparent pixels past the border
    # and the outermost row and column come out darker
    $ia = New-Object Drawing.Imaging.ImageAttributes; $ia.SetWrapMode([Drawing.Drawing2D.WrapMode]::TileFlipXY)
    $g.DrawImage($Bitmap, (New-Object Drawing.Rectangle 0, 0, $Width, $Height), 0, 0, $Bitmap.Width, $Bitmap.Height, [Drawing.GraphicsUnit]::Pixel, $ia)
    $g.Dispose(); $ia.Dispose()
    $r
}
