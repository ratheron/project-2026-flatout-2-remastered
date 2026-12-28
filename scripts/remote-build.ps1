<#
.SYNOPSIS
  Upscales a list of textures on the Linux GPU workstation and writes them to
  assets\ in their original format.
.DESCRIPTION
  -List is a CSV with columns Path, Scale, Model, Pad (wrap|reflect):
    Path   archive path, e.g. data/cars/car_1/skin1.dds
    Scale  1-4 (1 = skip)
    Model  .safetensors name in ~/fo2work/models on the lab, or ncnn:<name>
    Pad    wrap for tiling textures, reflect otherwise
  Stages (each can be skipped, so a long run can be resumed):
    1 prepare: extract originals, decode to RGBA PNG (identical sources share
      one key), write manifest.json
    2 send + run on the lab: python -m fo2.upscale (skips finished outputs)
    3 fetch results and encode: DDS keeps its DXT format with a full mip chain
      (if the original had mips); TGA keeps its bit depth
  -MaxSize/-MaxSizeMatch: DDS files whose path matches the regex are encoded at
  most MaxSize pixels wide (downsampled from the upscale; the PNG stays cached),
  e.g. -MaxSize 2048 -MaxSizeMatch 'cars/car_\d+/skin\d(_damaged)?\.dds$'.
  -Force re-encodes even if the DDS is newer than the PNG.
#>
param(
    [Parameter(Mandatory)][string]$List,
    [string]$Name = [IO.Path]::GetFileNameWithoutExtension($List),
    [ValidateSet('all', 'prepare', 'run', 'encode')][string]$Stage = 'all',
    [string]$AssetsOut = '',
    [int]$MaxSize = 0,
    [string]$MaxSizeMatch = '',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
. "$PSScriptRoot\tga.ps1"
. "$PSScriptRoot\imaging.ps1"
. "$PSScriptRoot\dds.ps1"
. "$PSScriptRoot\lab.ps1"
if (-not $AssetsOut) { $AssetsOut = $AssetsDir }

$base = Join-Path $WorkDir "remote\$Name"
$inDir = Join-Path $base 'in'; $outDir = Join-Path $base 'out'
$remote = "fo2work/batch/$Name"
$origDir = Join-Path $WorkDir 'original'
$rows = Import-Csv $List | Where-Object { [int]$_.Scale -gt 1 }

# Optional column Grain (1 = restore fine grain the model removes, see
# fo2.upscale.restore_grain); part of the key, so it never reuses a plain result.
# Optional column Cutout (1 = alpha is coverage, so colour under transparent
# texels may be replaced, see fo2.upscale.bleed); also part of the key.
function Test-Flag($Row, [string]$Col) { $Row.PSObject.Properties[$Col] -and $Row.$Col -eq '1' }
function Test-Grain($Row) { Test-Flag $Row 'Grain' }
function Get-Key([string]$Hash, $Row) {
    $g = if (Test-Grain $Row) { '_g' } else { '' }
    $c = if (Test-Flag $Row 'Cutout') { '_c' } else { '' }
    '{0}_{1}x_{2}{3}{4}' -f $Hash.Substring(0, 12), $Row.Scale, ($Row.Model -replace '[^\w.-]', '_'), $g, $c
}

if ($Stage -in 'all', 'prepare') {
    New-Item -ItemType Directory -Force $inDir | Out-Null
    $manifest = @{}; $map = @()
    $i = 0
    foreach ($r in $rows) {
        $i++
        $src = Get-OriginalFile $r.Path $origDir
        $hash = (Get-FileHash $src -Algorithm MD5).Hash
        $key = Get-Key $hash $r
        $png = Join-Path $inDir "$key.png"
        $ext = [IO.Path]::GetExtension($r.Path).ToLower()
        if (-not (Test-Path $png)) {
            $stem = Join-Path $inDir "${key}_src"
            if ($ext -eq '.dds') { Move-Item (Convert-DdsToPng $src $stem) $png -Force }
            else { $bmp = ConvertFrom-Tga $src; $bmp.Save($png, [Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose() }
        }
        if (-not $manifest.ContainsKey($key)) {
            $manifest[$key] = [ordered]@{ key = $key; scale = [int]$r.Scale; model = $r.Model; pad = $r.Pad; alpha = $true; grain = [bool](Test-Grain $r); cutout = [bool](Test-Flag $r 'Cutout') }
        }
        $map += [pscustomobject]@{ Path = $r.Path; Key = $key }
        if ($i % 100 -eq 0) { Write-Host "prepared $i / $($rows.Count)" }
    }
    @($manifest.Values) | ConvertTo-Json -Depth 3 | Set-Content (Join-Path $base 'manifest.json') -Encoding ASCII
    $map | Export-Csv (Join-Path $base 'map.csv') -NoTypeInformation
    Write-Host "prepared $($rows.Count) textures as $($manifest.Count) unique images"
}

if ($Stage -in 'all', 'run') {
    Send-LabDir $inDir "$remote/in"
    scp -q (Join-Path $base 'manifest.json') "${Lab}:$remote/manifest.json"
    # Detached from ssh (nohup), so a dropped connection doesn't kill the GPU job;
    # poll its log until it writes the exit code.
    Invoke-Lab @"
if pgrep -f 'fo2.upscale --manifest .*$remote/manifest.json' > /dev/null; then echo 'job already running, attaching'; exit 0; fi
rm -f ~/$remote/exit
nohup bash -c 'export PATH=`$HOME/.pixi/bin:`$PATH; cd ~/$LabRepo; pixi run python -m fo2.upscale --manifest ~/$remote/manifest.json --indir ~/$remote/in --outdir ~/$remote/out; echo `$? > ~/$remote/exit' > ~/$remote/log 2>&1 < /dev/null &
"@
    $last = ''
    while ($true) {
        Start-Sleep -Seconds 30
        $state = ssh -o BatchMode=yes $Lab "cat ~/$remote/exit 2>/dev/null; grep -E '^\[' ~/$remote/log | tail -1"
        $line = @($state)[-1]
        if ($line -and $line -ne $last) { Write-Host $line; $last = $line }
        $code = @($state)[0]
        if ($code -match '^\d+$') {
            if ([int]$code) { ssh -o BatchMode=yes $Lab "tail -20 ~/$remote/log"; throw "upscale failed on the lab (exit $code)" }
            break
        }
    }
}

if ($Stage -in 'all', 'encode') {
    Receive-LabDir "$remote/out" $outDir
    $map = Import-Csv (Join-Path $base 'map.csv')
    $n = 0
    foreach ($m in $map) {
        $png = Join-Path $outDir "$($m.Key).png"
        if (-not (Test-Path $png)) { Write-Warning "missing output for $($m.Path)"; continue }
        $dst = Join-Path $AssetsOut $m.Path
        if (-not $Force -and (Test-Path $dst) -and (Get-Item $dst).LastWriteTime -gt (Get-Item $png).LastWriteTime) { continue }
        $src = Get-OriginalFile $m.Path $origDir
        New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
        if ([IO.Path]::GetExtension($m.Path).ToLower() -eq '.dds') {
            $info = Get-DdsFormat $src
            $mips = if ($info.Mips -gt 1) { 0 } else { 1 }
            $tmp = Join-Path $base ("enc_" + [IO.Path]::GetFileName($png))
            Copy-Item $png $tmp -Force
            $w = 0; $h = 0
            if ($MaxSize -and $MaxSizeMatch -and $m.Path -match $MaxSizeMatch) {
                $img = [Drawing.Image]::FromFile($png); $pw = $img.Width; $ph = $img.Height; $img.Dispose()
                if ($pw -gt $MaxSize) { $w = $MaxSize; $h = [int]($ph * $MaxSize / $pw) }
            }
            Convert-PngToDds $tmp $dst $info.Format $mips $w $h
            Remove-Item $tmp
        } else {
            $hdr = [IO.File]::ReadAllBytes($src)
            $bpp = $hdr[16]
            $bmp = New-Object Drawing.Bitmap $png
            ConvertTo-Tga $bmp $dst ([Math]::Max(24, $bpp))
            $bmp.Dispose()
        }
        $n++
        if ($n % 50 -eq 0) { Write-Host "encoded $n" }
    }
    Write-Host "encoded $n textures into $AssetsOut"
}
