<#
.SYNOPSIS
  Gets the finished pictures and models from the packages on the Steam Workshop, so that you can change some of them and pack again.
.DESCRIPTION
  First subscribe to the package on Steam (links in README.md) and wait for the download. This script then unpacks it to where
  install.ps1 packs from: the archive to assets\data\, the large menu pictures and the folder source beside it to assets\mods\<folder>\, the title picture
  to assets\workshop\<folder>\. Item numbers are in docs\workshop.json. Nothing is changed on Steam or in the game.
    .\scripts\get-packages.ps1 -Part cars      # get it
    ... change files below assets\ ...
    .\scripts\install.ps1 -Part cars           # pack it again, into the game (-To <folder>: only pack)
  -Part   only these packages: world, cars, drivers, menu, or split (the car pictures of Split Screen, which stay one archive).
          Without it: all that are there.
  -Force  replaces files you have changed as well. Without it they stay and are named. What this script unpacked before and
          nobody has touched since is always brought up to date.
  -From   takes the packages from this folder (<folder>\<package folder>\) instead of Steam's.
#>
param([string[]]$Part, [switch]$Force, [string]$From)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
if (-not (Test-Path $BfsTool)) { throw "$BfsTool not found: set the game's folder in scripts\local.ps1 (example: local.example.ps1)" }
$items = @((Get-Content (Join-Path $RepoDir 'docs\workshop.json') -Raw | ConvertFrom-Json).items | Where-Object { $_.part -or $_.archive })
if ($Part) {
    foreach ($x in $Part) { if (-not ($items | Where-Object { $_.dir -eq $x -or $_.dir -like "*_$x" })) { throw "no package '$x' with files to unpack in docs\workshop.json" } }
    $items = @($items | Where-Object { $d = $_.dir; @($Part | Where-Object { $d -eq $_ -or $d -like "*_$_" }).Count })
}
$content = Join-Path (Split-Path (Split-Path $GameDir)) 'workshop\content\2990'      # <library>\steamapps\workshop
$utf8 = New-Object Text.UTF8Encoding $false
$packages = Join-Path $WorkDir 'packages'; New-Item -ItemType Directory -Force $packages | Out-Null
$missing = @()

# Steam's own folder first; mods\<folder> is a link to it, or a copy made by hand
function Find-Package($it) {
    $places = if ($From) { Join-Path $From $it.dir } else { (Join-Path $content $it.id), (Join-Path $GameDir "mods\$($it.dir)") }
    foreach ($p in $places) { if (Test-Path -LiteralPath (Join-Path $p "$($it.dir).bfs")) { return $p } }
}

# Moves (or copies) $Source to assets\$Rel. $known: size, time and hash of what this script wrote there last time.
function Update-File([string]$Source, [string]$Rel, [switch]$Copy) {
    $to = Join-Path $AssetsDir $Rel; $had = Test-Path -LiteralPath $to
    $hash = (Get-FileHash -LiteralPath $Source -Algorithm MD5).Hash
    if ($had) {
        $f = Get-Item -LiteralPath $to; $now = (Get-FileHash -LiteralPath $to -Algorithm MD5).Hash
        if ($now -eq $hash) { $script:count.same++; $known[$Rel] = $Rel, $hash; return }
        if (-not $Force -and -not ($known[$Rel] -and $known[$Rel][1] -eq $now)) { $script:kept += $Rel; return }
    } else { New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null }
    if ($Copy) { Copy-Item -LiteralPath $Source $to -Force } else { Move-Item -LiteralPath $Source $to -Force }
    $known[$Rel] = $Rel, $hash
    if ($had) { $script:count.changed++ } else { $script:count.new++ }
}

foreach ($it in $items) {
    $src = Find-Package $it
    if (-not $src) { $missing += $it; continue }
    $bfs = Join-Path $src "$($it.dir).bfs"; $record = Join-Path $packages "$($it.dir).tsv"
    $known = @{}; if (Test-Path $record) { foreach ($l in [IO.File]::ReadAllLines($record)) { $v = $l.Split("`t"); $known[$v[0]] = $v } }
    $script:count = @{ new = 0; changed = 0; same = 0 }; $script:kept = @()
    Write-Host "$($it.name): from $src"

    if ($it.archive) {
        # the plugin knows this archive by its size, so it stays whole; workshop.ps1 takes it from here
        $to = Join-Path $RepoDir $it.archive
        if ((Test-Path $to) -and -not $Force -and (Get-FileHash $to).Hash -ne (Get-FileHash -LiteralPath $bfs).Hash) { Write-Warning "$($it.archive) is another one and stays (-Force replaces it)" }
        else { New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null; Copy-Item -LiteralPath $bfs $to -Force; Write-Host "  -> $($it.archive)" }
    } else {
        # the list has one line per file: | packing | size | packed size | ... | name |
        $size = [long]0; foreach ($l in & $BfsTool list -f v2a -q $bfs) { $c = $l.Trim('|').Split('|'); if ($c.Count -eq 6 -and $c[1].Trim() -match '^\d+$') { $size += [long]$c[1] } }
        $free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($WorkDir))).AvailableFreeSpace
        if ($free -lt $size + 1GB) { throw ('{0} needs {1:N1} GB unpacked, only {2:N1} GB are free' -f $it.name, ($size / 1GB), ($free / 1GB)) }
        $tmp = Join-Path $packages "$($it.dir)-unpacked"; if (Test-Path $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
        & $BfsTool extract -f v2a -q $bfs $tmp; if ($LASTEXITCODE) { throw "bfstool failed ($LASTEXITCODE)" }
        $tmp = (Get-Item -LiteralPath $tmp).FullName
        foreach ($f in @(Get-ChildItem -LiteralPath $tmp -Recurse -File)) { Update-File $f.FullName $f.FullName.Substring($tmp.Length + 1) }
        Remove-Item -LiteralPath $tmp -Recurse -Force
        foreach ($sub in 'menu-pictures', 'source') {
            $dir = Join-Path $src $sub; if (-not (Test-Path -LiteralPath $dir)) { continue }; $dir = (Get-Item -LiteralPath $dir).FullName
            foreach ($f in Get-ChildItem -LiteralPath $dir -Recurse -File) { Update-File $f.FullName "mods\$($it.dir)\$sub\$($f.FullName.Substring($dir.Length + 1))" -Copy }
        }
    }
    $p = Join-Path $src 'preview.png'; if (Test-Path -LiteralPath $p) { Update-File $p "workshop\$($it.dir)\preview.png" -Copy }

    [IO.File]::WriteAllLines($record, [string[]]@($known.Keys | Sort-Object | ForEach-Object { $known[$_] -join "`t" }), $utf8)
    Write-Host ('  {0} new, {1} brought up to date, {2} the same' -f $count.new, $count.changed, $count.same)
    if ($kept) {
        Write-Warning "$($kept.Count) files in assets\ are your own and stay (-Force replaces them):"
        $kept | Select-Object -First 20 | ForEach-Object { Write-Host "    $_" }; if ($kept.Count -gt 20) { Write-Host "    ... and $($kept.Count - 20) more" }
    }
}

foreach ($it in $missing) {
    if ($From) { Write-Warning "$($it.name): no $($it.dir)\$($it.dir).bfs in $From" }
    else { Write-Warning "$($it.name) is not on this PC. Subscribe and wait for the download: https://steamcommunity.com/sharedfiles/filedetails/?id=$($it.id)" }
}
if ($missing.Count -and $Part) { exit 1 }
