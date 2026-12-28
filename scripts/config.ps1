# Settings and small helpers for all scripts here (dot-source this file).
# What differs from PC to PC comes from an environment variable or from scripts\local.ps1, which stays out of Git:
# copy local.example.ps1 to local.ps1 and change it. The values below are only the defaults.
$GameDir = if ($env:FO2_DIR) { $env:FO2_DIR } else { "${env:ProgramFiles(x86)}\Steam\steamapps\common\FlatOut 2" }
$Texconv = if ($env:TEXCONV_EXE) { $env:TEXCONV_EXE } else { 'texconv.exe' }      # DirectXTex: github.com/microsoft/DirectXTex
$Blender = if ($env:BLENDER_EXE) { $env:BLENDER_EXE } else { 'blender.exe' }     # 4.5
$Python  = if ($env:PYTHON) { $env:PYTHON } else { 'python.exe' }                # 3.12 with numpy, scipy, Pillow, opencv
$Lab     = if ($env:FO2_LAB) { $env:FO2_LAB } else { 'gpu-pc' }                  # ssh name of the Linux PC with the graphics card
$LabRepo = 'repos/project-2026-flatout-2-remastered'               # this repo there, below the home folder
$Creator = 'you'                                                                 # name in a package's mod-info.json
if (Test-Path "$PSScriptRoot\local.ps1") { . "$PSScriptRoot\local.ps1" }

$BfsTool   = Join-Path $GameDir 'mods\bfstool.exe'      # comes with the Steam version of the game
$RepoDir   = Split-Path $PSScriptRoot
$WorkDir   = Join-Path $RepoDir 'work'                  # extracted originals and everything in between (not in Git)
$AssetsDir = Join-Path $RepoDir 'assets'                # finished files, laid out like the game's archive (not in Git)

# Fills an archive up to full 4,096 bytes. An exact multiple of 131,072 bytes stops the game at the start with
# "BFS: Fatal read I/O error (38)", so that size gets 4,096 more.
function Add-BfsPadding([string]$Path) {
    $fs = [IO.File]::Open($Path, 'Append'); $pad = [int]((4096 - $fs.Length % 4096) % 4096)
    if (($fs.Length + $pad) % 131072 -eq 0) { $pad += 4096 }
    $fs.Write((New-Object byte[] $pad), 0, $pad); $fs.Close()
}

# Extracts a game file into $Dir (once) and returns its path. zoom_platform.bfs
# is loaded after data.bfs and replaces some of its files, so prefer it.
$script:ZoomFiles = $null
function Get-OriginalFile([string]$Path, [string]$Dir) {
    $p = Join-Path $Dir $Path
    if (Test-Path $p) { return $p }
    if ($null -eq $script:ZoomFiles) {
        $script:ZoomFiles = @{}
        & $BfsTool list -f v2a -q --raw (Join-Path $GameDir 'zoom_platform.bfs') | ForEach-Object { $script:ZoomFiles[$_] = 1 }
    }
    $bfs = if ($script:ZoomFiles.ContainsKey($Path)) { 'zoom_platform.bfs' } else { 'data.bfs' }
    & $BfsTool extract -f v2a -q (Join-Path $GameDir $bfs) $Dir $Path
    if ($LASTEXITCODE -or -not (Test-Path $p)) { throw "could not extract $Path from $bfs" }
    $p
}
