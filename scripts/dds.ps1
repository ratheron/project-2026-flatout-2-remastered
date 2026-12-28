# DDS helpers around Microsoft texconv. Needs $Texconv (config.ps1).

function Get-DdsFormat([string]$Path) {
    $b = [IO.File]::ReadAllBytes($Path)
    $fourcc = [Text.Encoding]::ASCII.GetString($b, 84, 4)
    $fmt = switch ($fourcc) { 'DXT1' { 'BC1_UNORM' } 'DXT3' { 'BC2_UNORM' } 'DXT5' { 'BC3_UNORM' }
                              default { throw "$Path : unsupported DDS format '$fourcc'" } }
    @{ Width = [BitConverter]::ToInt32($b, 16); Height = [BitConverter]::ToInt32($b, 12)
       Mips = [Math]::Max(1, [BitConverter]::ToInt32($b, 28)); Format = $fmt; FourCC = $fourcc }
}

# Decodes the top mip of $Src to "$Base.png" (RGBA).
function Convert-DdsToPng([string]$Src, [string]$Base) {
    # Bugbear's DDS files store DDS_PIXELFORMAT.dwSize as 24 instead of 32;
    # the game ignores it but texconv refuses the file, so fix a copy.
    $bytes = [IO.File]::ReadAllBytes($Src)
    [BitConverter]::GetBytes([uint32]32).CopyTo($bytes, 76)
    [IO.File]::WriteAllBytes("$Base.dds", $bytes)
    & $Texconv -nologo -y -ft png -o (Split-Path $Base) "$Base.dds" | Out-Null
    if ($LASTEXITCODE) { throw "texconv decode failed for $Src" }
    Remove-Item "$Base.dds"
    "$Base.png"
}

# Encodes $Png to $Dst as $Format with $Mips mip levels (0 = full chain),
# using the legacy (DX9) DDS header the game can read.
# -srgb: PNGs written by .NET carry gAMA/sRGB chunks, so texconv treats them as
# sRGB and, for a plain UNORM target, converts to linear: mid-tones lose about
# half their brightness (cream 120 -> 58). Marking input and output as sRGB
# keeps the values as they are; the DX9 header has no sRGB flag anyway.
# -sepalpha: filter colour and alpha independently for mips and resizing. In
# FO2 alpha is often not coverage but a specular or dirt mask; without it,
# texconv weights colour by alpha and mip 1 comes out up to 30% darker where
# alpha is low (black blotches on canal roads at 4K).
# -Coverage 0.5: for cut-out textures (alpha test at this value), every mip keeps
# as much of its area above the threshold as the top level has.
function Convert-PngToDds([string]$Png, [string]$Dst, [string]$Format, [int]$Mips = 0, [int]$Width = 0, [int]$Height = 0, [double]$Coverage = 0, [string[]]$Extra = @()) {
    $size = if ($Width -and $Height) { @('-w', $Width, '-h', $Height, '-if', 'CUBIC') } else { @() }
    $cov = if ($Coverage -gt 0) { @('-keepcoverage', $Coverage.ToString([Globalization.CultureInfo]::InvariantCulture)) } else { @() }
    & $Texconv -nologo -y -dx9 -srgb -sepalpha @cov @Extra -f $Format -m $Mips @size -o (Split-Path $Png) $Png | Out-Null
    if ($LASTEXITCODE) { throw "texconv encode failed for $Png" }
    New-Item -ItemType Directory -Force (Split-Path $Dst) | Out-Null
    Move-Item ([IO.Path]::ChangeExtension($Png, 'DDS')) $Dst -Force
}
