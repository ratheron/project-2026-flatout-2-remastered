# Packs a stage folder (with data\... in it) into one archive. usage: pack.ps1 -Stage <folder> -Out <file.bfs>
param([Parameter(Mandatory)][string]$Stage, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'; . "$PSScriptRoot\..\scripts\config.ps1"
if (Test-Path $Out) { Remove-Item $Out }
& $BfsTool archive -f v2a --file-version 05050420 --filter none --copy-filter none -q $Out $Stage; if ($LASTEXITCODE) { throw 'bfstool failed' }
Add-BfsPadding $Out; "$Out $((Get-Item $Out).Length)"
