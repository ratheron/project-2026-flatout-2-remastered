<#
.SYNOPSIS
  Builds the plugins (32-bit DLLs named .asi) with MinGW-w64 i686:
  fo2_drivers.asi, fo2_freelook.asi, fo2_menu.asi, fo2_reflections.asi, fo2_split.asi and fo2_steam.asi from the .cpp files of the same name.
.DESCRIPTION
  Needs a 32-bit MinGW-w64 g++ (e.g. the i686 build from https://winlibs.com).
  Point -Gpp at its g++.exe, or put it on PATH, or set $env:MINGW_GPP.
  Output: plugin\build\<name>.asi (an .asi is just a DLL the loader renames).
  -Name builds one of them (fo2_drivers, fo2_freelook, fo2_menu, fo2_reflections, fo2_split or fo2_steam).
#>
param([string]$Gpp = $env:MINGW_GPP, [string]$Name)
$ErrorActionPreference = 'Stop'
if (-not $Gpp) { $c = Get-Command 'g++' -ErrorAction SilentlyContinue; if ($c) { $Gpp = $c.Source } }
if (-not $Gpp -or -not (Test-Path $Gpp)) {
    throw "MinGW-w64 i686 g++ not found. Pass -Gpp <path to g++.exe>, add it to PATH, or set MINGW_GPP. Get it from https://winlibs.com (i686 build)."
}
# verify it targets 32-bit x86
$machine = & $Gpp -dumpmachine
if ($machine -notmatch '^(i686|i386)') { throw "g++ target is '$machine', need a 32-bit i686 MinGW (FlatOut2.exe is 32-bit)." }

$outDir = Join-Path $PSScriptRoot 'build'
New-Item -ItemType Directory -Force $outDir | Out-Null
$names = if ($Name) { @($Name) } else { 'fo2_drivers', 'fo2_freelook', 'fo2_menu', 'fo2_reflections', 'fo2_split', 'fo2_steam' }
foreach ($n in $names) {
    $src = Join-Path $PSScriptRoot "$n.cpp"
    $out = Join-Path $outDir "$n.asi"
    & $Gpp -O2 -s -static -shared -o $out $src -lkernel32 -lws2_32 -lwinmm
    if ($LASTEXITCODE) { throw "g++ failed on $n.cpp ($LASTEXITCODE)" }
    $fi = Get-Item $out
    Write-Host ("built {0}  ({1:N0} bytes, target {2})" -f $out, $fi.Length, $machine)
}
