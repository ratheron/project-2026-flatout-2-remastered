<#
.SYNOPSIS
  Builds a Steam Workshop item from docs\workshop.json into work\workshop\<dir>\.
.DESCRIPTION
  Collects the item's files and writes mod-info.json and a tiny <dir>.bfs with nothing but a note
  in it: the Mod Manager puts mods\<dir>\<dir>.bfs into the game's list when somebody ticks the
  mod, and the archive has to exist then. An item with "archive" in the list brings that one instead.
  An item that is one of the mod's parts ("part": true, docs\parts.json) gets the part's archive, packed
  by install.ps1 -To (only if its files changed; the game stays as it is), and the files beside it
  (assets\mods\<dir>\). preview.png comes from assets\workshop\<dir>\ (16:9,
  under 1 MB, the Mod Manager's limits); a preview.jpg beside it is what Steam's page shows instead.
  Also writes work\workshop\<dir>.vdf for steamcmd. Nothing is uploaded: the script prints the
  command, and steamcmd asks for the password itself. New items are private (-Visibility 2)
  until that is changed on the item's page; an item that is already on Steam keeps its setting
  unless -Visibility is given.
#>
param([Parameter(Mandatory)][string]$Item, [ValidateSet('0', '1', '2', '3')][string]$Visibility, [string]$Note = '', [string]$Archive)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$it = (Get-Content (Join-Path $RepoDir 'docs\workshop.json') -Raw | ConvertFrom-Json).items | Where-Object { $_.dir -eq $Item }
if (-not $it) { throw "no item $Item in docs\workshop.json" }
$utf8 = New-Object Text.UTF8Encoding $false
$root = Join-Path $WorkDir 'workshop'; $dir = Join-Path $root $it.dir
if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
New-Item -ItemType Directory -Force $dir | Out-Null

foreach ($f in $it.files) {
    $src = Join-Path $RepoDir $f; if (-not (Test-Path $src)) { throw "$f is missing (plugins: plugin\build.ps1)" }
    $to = Join-Path $dir (Split-Path $f -Leaf)
    if ($f -match '\.(cmd|txt|ps1)$') { [IO.File]::WriteAllText($to, ([IO.File]::ReadAllText($src) -replace "`r?`n", "`r`n"), $utf8) } else { Copy-Item $src $to }
}
$info = [ordered]@{ name = $it.name; version = $it.version; creators = $Creator; description = $it.summary; dir_name = $it.dir; tags = @($(if ($it.part) { 'Replacement' } else { 'Plugin' })) }
[IO.File]::WriteAllText((Join-Path $dir 'mod-info.json'), ($info | ConvertTo-Json), $utf8)

$bfs = Join-Path $dir "$($it.dir).bfs"
if ($Archive) {
    # a finished archive: exactly the file that was tested in the game (a hard link where possible, some are above 2 GB)
    $src = (Get-Item $Archive).FullName
    if ((Get-Item $src).Length % 131072 -eq 0) { throw "$src : the game stops at an archive whose size is a multiple of 131072" }
    try { New-Item -ItemType HardLink -Path $bfs -Target $src | Out-Null } catch { Copy-Item $src $bfs }
    $beside = Join-Path $AssetsDir "mods\$($it.dir)"; if (Test-Path $beside) { Get-ChildItem $beside | Copy-Item -Destination $dir -Recurse }
} elseif ($it.part) {
    $packed = Join-Path $root 'parts'; & "$PSScriptRoot\install.ps1" -Part $it.dir -To $packed
    Get-ChildItem (Join-Path $packed $it.dir) | Where-Object Name -ne 'mod-info.json' | Copy-Item -Destination $dir -Recurse
    if (-not (Test-Path $bfs)) { throw "$bfs is missing" }
} elseif ($it.archive) {
    $src = Join-Path $RepoDir $it.archive; if (-not (Test-Path $src)) { throw "$($it.archive) is missing (scripts\split-cars.ps1)" }
    Copy-Item $src $bfs
} else {
    $stage = Join-Path $root 'stage'; if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory -Force (Join-Path $stage 'data') | Out-Null
    [IO.File]::WriteAllText((Join-Path $stage "data\$($it.dir).txt"), "$($it.name): the plugin is next to this archive, run install.cmd there.`r`n", $utf8)
    & $BfsTool archive -f v2a --file-version 05050420 --filter fo2 --copy-filter none -l 9 -q $bfs $stage
    if ($LASTEXITCODE -or -not (Test-Path $bfs)) { throw "bfstool failed ($LASTEXITCODE)" }
    Remove-Item -Recurse -Force $stage
    Add-BfsPadding $bfs
}

$preview = Join-Path $AssetsDir "workshop\$($it.dir)\preview.png"; $ready = Test-Path $preview
if ($ready) {
    Add-Type -AssemblyName System.Drawing
    $b = [Drawing.Image]::FromFile($preview); $ratio = $b.Width / $b.Height; $b.Dispose()
    if ((Get-Item $preview).Length -ge 1MB -or [math]::Abs($ratio - 16 / 9) -gt 0.01) { throw 'preview.png must be 16:9 and under 1 MB' }
    Copy-Item $preview (Join-Path $dir 'preview.png')
}
$vis = if ($Visibility) { $Visibility } elseif ($it.id -eq '0') { '2' } else { $null }
$q = { param($s) $s.Replace('\', '\\').Replace('"', '\"') }
$v = [ordered]@{ appid = '2990'; publishedfileid = $it.id; contentfolder = $dir }
if ($ready) { $big = [IO.Path]::ChangeExtension($preview, '.jpg'); $v.previewfile = if (Test-Path $big) { $big } else { Join-Path $dir 'preview.png' } }
if ($null -ne $vis) { $v.visibility = $vis }
$v.title = $it.name; $v.description = [IO.File]::ReadAllText((Join-Path $RepoDir $it.text)).Replace("`r`n", "`n").Trim(); $v.changenote = $Note
$vdf = Join-Path $root "$($it.dir).vdf"
[IO.File]::WriteAllText($vdf, "`"workshopitem`"`n{`n" + (($v.Keys | ForEach-Object { "`t`"$_`"`t`"$(& $q $v[$_])`"" }) -join "`n") + "`n}`n", $utf8)

Get-ChildItem $dir -File | ForEach-Object { '{0,13:N0}  {1}' -f $_.Length, $_.Name }
Get-ChildItem $dir -Directory | ForEach-Object { $s = Get-ChildItem $_.FullName -Recurse -File | Measure-Object Length -Sum; '{0,13:N0}  {1}\ ({2} files)' -f $s.Sum, $_.Name, $s.Count }
if (-not $ready) { Write-Host "Still missing: $preview" -ForegroundColor Yellow }
Write-Host "To upload: steamcmd +login <your Steam name> +workshop_build_item `"$vdf`" +quit"
