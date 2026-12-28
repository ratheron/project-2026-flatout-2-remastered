<#
.SYNOPSIS
  Installs the FlatOut 2 plugins (*.asi) that lie next to this script, or removes them (-Remove).
.DESCRIPTION
  Copies them next to FlatOut2.exe and sets [Plugins] LoadPlugins = 1 in dxwrapper.ini, which
  comes with the Steam version and loads them. -Remove deletes only these plugins (and their
  logs), and leaves one that another mod in the game's mods folder brings too;
  LoadPlugins goes back to 0 only if no plugin is left.
  The game folder is found from where this folder lies (the Workshop folder is in the same
  Steam library as the game), else through Steam's list of libraries; or name it with -Game.
#>
param([string]$Game, [switch]$Remove)
$ErrorActionPreference = 'Stop'

function Find-Game {
    for ($d = $PSScriptRoot; $d; $d = Split-Path $d) {
        foreach ($g in $d, (Join-Path $d 'common\FlatOut 2')) { if (Test-Path -LiteralPath (Join-Path $g 'FlatOut2.exe')) { return $g } }
    }
    foreach ($k in 'HKCU:\SOFTWARE\Valve\Steam', 'HKLM:\SOFTWARE\WOW6432Node\Valve\Steam', 'HKLM:\SOFTWARE\Valve\Steam') {
        $p = Get-ItemProperty $k -ErrorAction SilentlyContinue
        foreach ($s in $p.SteamPath, $p.InstallPath) {
            if (-not $s) { continue }
            $vdf = Join-Path $s 'steamapps\libraryfolders.vdf'; $libs = @($s)
            if (Test-Path -LiteralPath $vdf) { $libs += [regex]::Matches([IO.File]::ReadAllText($vdf), '"path"\s+"([^"]+)"') | ForEach-Object { $_.Groups[1].Value.Replace('\\', '\') } }
            foreach ($l in $libs) { $g = Join-Path $l 'steamapps\common\FlatOut 2'; if (Test-Path -LiteralPath (Join-Path $g 'FlatOut2.exe') -ErrorAction SilentlyContinue) { return $g } }
        }
    }
}

try {
    if (-not $Game) { $Game = Find-Game }
    if (-not $Game -or -not (Test-Path -LiteralPath (Join-Path $Game 'FlatOut2.exe'))) { throw 'FlatOut 2 was not found. Please install by hand, see readme.txt.' }
    if (Get-Process FlatOut2 -ErrorAction SilentlyContinue) { throw 'FlatOut 2 is running. Close it and try again.' }
    $ini = Join-Path $Game 'dxwrapper.ini'
    if (-not (Test-Path -LiteralPath $ini)) { throw "There is no dxwrapper.ini in $Game. The plugin needs the Steam version of FlatOut 2." }
    $mine = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.asi' -File)
    if (-not $mine) { throw 'The plugin (.asi) is missing next to this script.' }

    # this mod's own folder below mods has the name in its mod-info.json, wherever this script lies
    $info = Join-Path $PSScriptRoot 'mod-info.json'; $own = ''
    if (Test-Path -LiteralPath $info) { try { $own = (Get-Content -LiteralPath $info -Raw | ConvertFrom-Json).dir_name } catch { } }
    if (-not $own) { $own = Split-Path $PSScriptRoot -Leaf }

    $on = 1
    foreach ($a in $mine) {
        $to = Join-Path $Game $a.Name
        $others = @(Get-ChildItem -Path (Join-Path $Game "mods\*\$($a.Name)") -ErrorAction SilentlyContinue | Where-Object { $_.Directory.Name -ne $own })
        if ($Remove -and $others) { Write-Host "Left      $to ($($others[0].Directory.Name) needs it too)" }
        elseif ($Remove) {
            foreach ($f in $to, "$to.old", [IO.Path]::ChangeExtension($to, '.log')) { if (Test-Path -LiteralPath $f) { Remove-Item -LiteralPath $f } }
            Write-Host "Removed   $to"
        } else { Copy-Item -LiteralPath $a.FullName $to -Force; Write-Host "Installed $to" }
    }
    if ($Remove) {
        $left = @($Game, (Join-Path $Game 'scripts'), (Join-Path $Game 'plugins') | Where-Object { Test-Path -LiteralPath $_ } | ForEach-Object { Get-ChildItem -LiteralPath $_ -Filter '*.asi' -File })
        if (-not $left) { $on = 0 }
    }
    # change that one number, leave every other byte of the file alone
    $enc = [Text.Encoding]::GetEncoding(28591); $text = [IO.File]::ReadAllText($ini, $enc)
    $rx = [regex]'(?im)(^[ \t]*\[Plugins\][^\[]*?^[ \t]*LoadPlugins[ \t]*=[ \t]*)\d+'
    if (-not $rx.IsMatch($text)) { throw '[Plugins] LoadPlugins was not found in dxwrapper.ini. Please see readme.txt.' }
    $new = $rx.Replace($text, ('${1}' + $on), 1)
    if ($new -cne $text) { [IO.File]::WriteAllText($ini, $new, $enc) }
    Write-Host ''; Write-Host $(if ($Remove) { 'Done.' } else { 'Done. Start the game as usual.' }) -ForegroundColor Green
} catch {
    Write-Host ''; Write-Host "Not done: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.Exception -is [UnauthorizedAccessException]) { Write-Host 'Right-click the file and choose "Run as administrator".' }
    exit 1
}
