<#
.SYNOPSIS
  Packs assets\data\* into the mod's parts: one Mod Manager mod per part.
.DESCRIPTION
  docs\parts.json lists the parts (mod folder, title, path patterns). Every file
  under assets\data goes to the first part with a matching pattern; a file no part
  takes stops the install. Each part is mods\<dir>\ with mod-info.json (written if
  missing) and <dir>.bfs, packed from a staging folder of hard links in work\ (no
  copies):
    - zlib level 9 for every file (like zoom_platform.bfs does for big textures)
    - zero-padded to 4096 bytes: the game rounds reads up to 2048 and fails with
      "BFS: Fatal I/O error (998)" if that runs past EOF
    - under 4 GB (BFS offsets are 32 bit)
    - no menu background above 3.75 MiB: the game reads data/menu/*.tga into a buffer of that size and
      stops with the same error (998). Loading screens (loading_*) are read another way, any size.
    - loading screens (loading_*.tga) only with sides that are multiples of 4: the game shrinks them to the
      size of the screen and makes DXT1 of them. A picture that is smaller than the screen and has other
      sides gives no texture, and the game ends (0x552862). A larger one does no harm.
    - no loading_default*.tga: ours for 16:9 is 1520x855 and ended the game when the main menu opened, on
      every 16:9 screen from 1600x900 up. The plugin loads the large ones from menu-pictures; without it the
      game shows its own.
  The raw pictures under assets\data (.png, .svg, ...) are packed as well, on purpose,
  although the game reads none of them.
  Files in assets\mods\<dir>\ go next to the part's archive (not into it): the large
  pictures of the menu plugin (menu-pictures\). Pictures there without a source are removed.
  Only parts whose files changed (path, size, time) since they were last packed are
  packed again, all at once. -Force packs every part; -Part limits the run to the
  parts named (folder name, or its end: drivers, cars, world, menu).
  The game's `filesystem` list gets one line per part, the same lines the Mod
  Manager writes for the mods ticked in it; the lines of the earlier single mod
  (mods\flatout2026\...) and of parts that a packed part replaces (parts.json) are removed. Backup of the list before the first change:
  filesystem.flatout2026.bak.
  -To <folder> only packs, into <folder>\<part>\, and leaves the game alone (workshop.ps1).
#>
param([switch]$Force, [string[]]$Part, [string]$To)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$ModsDir = if ($To) { $To } else { Join-Path $GameDir 'mods' }
if (-not $To -and (Get-Process FlatOut2 -ErrorAction SilentlyContinue | Where-Object { -not $_.Path -or $_.Path -like "$GameDir\*" })) { throw 'FlatOut 2 is running and holds the archives open: quit it first.' }
Add-Type -Namespace Fo2 -Name Link -MemberDefinition '[DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)] public static extern bool CreateHardLink(string newFile, string existingFile, IntPtr sa);'

$allParts = @((Get-Content (Join-Path $RepoDir 'docs\parts.json') -Raw | ConvertFrom-Json).parts)
$parts = $allParts
if ($Part) {
    $parts = @($allParts | Where-Object { $d = $_.dir; @($Part | Where-Object { $d -eq $_ -or $d -like "*_$_" }).Count })
    if (-not $parts) { throw "no part named $($Part -join ', ') in docs\parts.json" }
}

# every file -> its part (first matching pattern)
# The raw pictures (PNG, SVG, ...) are packed too, on purpose: they travel with the mod.
$files = @{}; foreach ($p in $allParts) { $files[$p.dir] = @{} }
$sources = @(Join-Path $AssetsDir 'data')
foreach ($src in $sources) {
    if (-not (Test-Path $src)) { continue }
    Get-ChildItem $src -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($src.Length + 1).Replace('\', '/')
        if ($rel -like 'menu/loading_default*.tga') { return }      # only beside the archive (menu-pictures), see the top
        $owner = $null
        foreach ($p in $allParts) { foreach ($pat in $p.paths) { if ($rel -like $pat) { $owner = $p.dir; break } }; if ($owner) { break } }
        if (-not $owner) { throw "no part in docs\parts.json takes data/$rel" }
        $files[$owner][$rel] = $_
    }
}

$state = Join-Path $WorkDir $(if ($To) { 'parts-to' } else { 'parts' }); New-Item -ItemType Directory -Force $state | Out-Null
$jobs = @()
foreach ($p in $parts) {
    $dir = $p.dir; $modDir = Join-Path $ModsDir $dir; $bfs = Join-Path $modDir "$dir.bfs"
    $list = $files[$dir]
    if (-not $list.Count) { Write-Host "$dir : no files, skipped"; continue }
    $large = @($list.Keys | Where-Object { $_ -match '^menu/(?!loading_)[^/]+\.tga$' -and $list[$_].Length -gt 0x3C0000 - 2048 } | Sort-Object)
    if ($large) { throw "$dir : menu backgrounds above the game's buffer of 3.75 MiB, the game would stop: $($large -join ', '). python/fo2/menu_backgrounds.py writes smaller ones." }
    $odd = @($list.Keys | Where-Object { $_ -match '^(data/)?menu/loading_[^/]*\.tga$' } | Where-Object { $fs = [IO.File]::OpenRead($list[$_].FullName); $h = New-Object byte[] 18; [void]$fs.Read($h, 0, 18); $fs.Close(); ([BitConverter]::ToUInt16($h, 12) % 4) -or ([BitConverter]::ToUInt16($h, 14) % 4) })
    if ($odd) { throw "$dir : loading screens with sides that are no multiples of 4, the game can end: $($odd -join ', ')" }
    $manifest = ($list.Keys | Sort-Object | ForEach-Object { $f = $list[$_]; "$_`t$($f.Length)`t$($f.LastWriteTimeUtc.Ticks)`t$($f.FullName)" }) -join "`n"
    $mf = Join-Path $state "$dir.txt"
    if (-not $Force -and (Test-Path $bfs) -and (Test-Path $mf) -and ([IO.File]::ReadAllText($mf) -eq $manifest)) { Write-Host "$dir : unchanged ($($list.Count) files)"; continue }

    New-Item -ItemType Directory -Force $modDir | Out-Null
    $mi = Join-Path $modDir 'mod-info.json'
    if (-not (Test-Path $mi)) {
        $info = [ordered]@{ name = $p.name; version = '0.1'; creators = $Creator; description = $p.description; dir_name = $dir; tags = @('Replacement') }
        [IO.File]::WriteAllText($mi, ($info | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
    }
    # staging folder data\... of hard links to the sources (copies where a link fails, e.g. across drives)
    $stage = Join-Path $WorkDir "pack-$dir"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    foreach ($rel in $list.Keys) {
        $t = Join-Path $stage ("data\" + $rel.Replace('/', '\'))
        $td = Split-Path $t; if (-not (Test-Path $td)) { New-Item -ItemType Directory -Force $td | Out-Null }
        if (-not [Fo2.Link]::CreateHardLink($t, $list[$rel].FullName, [IntPtr]::Zero)) { Copy-Item $list[$rel].FullName $t }
    }
    $new = "$bfs.new"; if (Test-Path $new) { Remove-Item $new }
    # --file-version is the header's raw bytes as hex: 05050420 => 0x20040505, same as data.bfs
    # --filter fo2 compresses like data.bfs: menu backgrounds (data/menu/*.tga) stay stored, because
    # the menu reads them raw into its buffer and shows garbage (or crashes) on a zlib copy
    $log = Join-Path $state "$dir.log"
    $proc = Start-Process -FilePath $BfsTool -PassThru -NoNewWindow -RedirectStandardOutput $log -RedirectStandardError "$log.err" `
        -ArgumentList @('archive', '-f', 'v2a', '--file-version', '05050420', '--filter', 'fo2', '--copy-filter', 'none', '-l', '9', '-q', "`"$new`"", "`"$stage`"")
    $null = $proc.Handle   # keeps ExitCode readable after the process ends
    $jobs += [pscustomobject]@{ Dir = $dir; Proc = $proc; New = $new; Bfs = $bfs; Stage = $stage; Manifest = $manifest; Mf = $mf; Count = $list.Count }
    Write-Host "$dir : packing $($list.Count) files"
}

$failed = @()
foreach ($j in $jobs) {
    $j.Proc.WaitForExit()
    if ($j.Proc.ExitCode -or -not (Test-Path $j.New)) { $failed += "$($j.Dir) (bfstool exit $($j.Proc.ExitCode), see work\parts\$($j.Dir).log)"; continue }
    $len = (Get-Item $j.New).Length
    if ($len -ge 4GB) { Remove-Item $j.New; $failed += "$($j.Dir) ($([math]::Round($len / 1GB, 2)) GB: BFS offsets are 32 bit, max 4 GB)"; continue }
    Add-BfsPadding $j.New
    Move-Item $j.New $j.Bfs -Force
    [IO.File]::WriteAllText($j.Mf, $j.Manifest)
    Remove-Item -Recurse -Force $j.Stage
    Write-Host ("{0} : {1} files, {2:N0} MB" -f $j.Dir, $j.Count, ((Get-Item $j.Bfs).Length / 1MB))
}

# files that go next to a part's archive (assets\mods\<dir>\): the menu plugin's pictures
foreach ($p in $(if ($To) { $parts } else { $allParts })) {
    $modDir = Join-Path $ModsDir $p.dir
    if (-not (Test-Path (Join-Path $modDir "$($p.dir).bfs"))) { continue }
    $beside = Join-Path $AssetsDir "mods\$($p.dir)"
    $have = @{}
    if (Test-Path $beside) {
        $new = 0
        foreach ($f in Get-ChildItem $beside -Recurse -File) {
            $rel = $f.FullName.Substring($beside.Length + 1); $have[$rel] = $true
            $t = Join-Path $modDir $rel
            if (-not (Test-Path $t) -or (Get-FileHash $t).Hash -ne (Get-FileHash $f.FullName).Hash) {
                New-Item -ItemType Directory -Force (Split-Path $t) | Out-Null; Copy-Item $f.FullName $t -Force; $new++
            }
        }
        if ($new) { Write-Host "$($p.dir) : $new files next to the archive" }
    }
    $pics = Join-Path $modDir 'menu-pictures'
    if (Test-Path $pics) { Get-ChildItem $pics -File | Where-Object { -not $have["menu-pictures\$($_.Name)"] } | ForEach-Object { Remove-Item $_.FullName; Write-Host "$($p.dir) : $($_.Name) removed (no source)" } }
    $list = Join-Path $modDir 'fo2_menu.txt'; if (Test-Path $list) { Remove-Item $list }   # the list of earlier versions of the plugin
}

if ($failed) { throw "failed: $($failed -join '; ')" }
if ($To) { return }

# the game's filesystem list: every part that has an archive, none of the earlier single mod
$fsFile = Join-Path $GameDir 'filesystem'
$lines = @(Get-Content $fsFile)
$want = @($lines | Where-Object { $_ -notlike 'mods\flatout2026\*' })
foreach ($p in $allParts) {
    if (-not (Test-Path (Join-Path $GameDir "mods\$($p.dir)\$($p.dir).bfs"))) { continue }
    foreach ($o in @($p.replaces | Where-Object { $_ })) { $want = @($want | Where-Object { $_ -notlike "mods\$o\*" }) }
}
foreach ($p in $allParts) {
    $line = "mods\$($p.dir)\$($p.dir).bfs"
    if ((Test-Path (Join-Path $GameDir $line)) -and $want -notcontains $line) { $want += $line }
}
if (($want -join "`n") -ne ($lines -join "`n")) {
    $bak = Join-Path $GameDir 'filesystem.flatout2026.bak'
    if (-not (Test-Path $bak)) { Copy-Item $fsFile $bak }
    [IO.File]::WriteAllText($fsFile, ($want -join "`n"))   # same format as the game's: LF, no final newline
    Write-Host "filesystem: $($want -join ', ')"
}
if (Test-Path (Join-Path $GameDir 'mods\flatout2026')) {
    Write-Host 'The earlier single mod (mods\flatout2026) is no longer in the filesystem list; its folder can be deleted.'
}
Write-Host 'Packed. Tick the parts in the Mod Manager (it rewrites the filesystem list from what is ticked).'
