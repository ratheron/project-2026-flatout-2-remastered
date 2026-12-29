<#
.SYNOPSIS
  Takes the track pictures of docs\track-shots.json in a test copy of the game: shoot.ps1 -Copy <folder> -Out <folder>
.DESCRIPTION
  The copy needs shot.asi, runs in a window of 5120x2160 (its frame may lie outside the screen, the picture comes from the
  game's own buffer) and has the same archives as the real game. For each level it starts a race alone against the clock
  (stunts: the stunt), then takes every shot of that level: shot.txt -> <id>.bgr. A shot that exists already is left out, so
  the run can be stopped and continued. Only cameras that passed the check (fits) are used, others with -Weak.
  -Level takes only the tracks with these numbers, -First begins with these, -Again also shots that exist already (they are replaced).
  -Wait: seconds between the start of the race and its first shot (Royal Flush turns its cards first).
  -All draws everything there is, for a camera at a place the game's own lists of visible things do not cover; use it with -Again and -Only.
  -Clip: nothing nearer than so many metres is drawn (a plant right in front of the camera); `clip` of a shot in the list does the same.
  The game has to be running with the menus loaded.
#>
param([Parameter(Mandatory)][string]$Copy, [Parameter(Mandatory)][string]$Out, [string[]]$Only, [int]$Samples = 16, [switch]$Weak, [int[]]$Level, [int[]]$First, [switch]$Again, [int]$Wait, [switch]$All, [double]$Clip, [int]$Minutes = 25)
$ErrorActionPreference = 'Stop'; $inv = [Globalization.CultureInfo]::InvariantCulture
$clock = [Diagnostics.Stopwatch]::StartNew(); New-Item -ItemType Directory -Force $Out | Out-Null
$list = ([IO.File]::ReadAllText((Join-Path $PSScriptRoot '..\..\docs\track-shots.json')) | ConvertFrom-Json).shots | Where-Object { $_.camera -and ($Weak -or $_.fits) -and (-not $Level -or $Level -contains $_.level) -and ($Again -or -not (Test-Path "$Out\$($_.id).bgr")) }
if ($Only) { $list = $list | Where-Object { $i = $_.id; $Only | Where-Object { $i -like $_ } } }
function Running { [bool](Get-Process FlatOut2 -EA SilentlyContinue | Where-Object { $_.Path -like "$Copy\*" }) }
function Wait-File([string]$F, [int]$S) { for ($k = 0; $k -lt $S * 5; $k++) { if (Test-Path $F) { return $true }; if (-not (Running)) { throw 'the game has ended' }; Start-Sleep -Milliseconds 200 }; $false }
function Lua([string]$T) { Remove-Item "$Copy\shot-menu.out" -EA SilentlyContinue; [IO.File]::WriteAllText("$Copy\shot-menu.new", $T); Move-Item "$Copy\shot-menu.new" "$Copy\shot-menu.lua" -Force; if (-not (Wait-File "$Copy\shot-menu.out" 40)) { throw 'no answer from the menus' }; Start-Sleep -Milliseconds 100; [IO.File]::ReadAllText("$Copy\shot-menu.out").Trim() }
function Said([string]$T) { @(Select-String -Path "$Copy\shot.log" -Pattern $T -EA SilentlyContinue).Count }
foreach ($g in $list | Group-Object level | Sort-Object { $i = [array]::IndexOf(@($First), [int]$_.Name); if ($i -lt 0) { 1000 + [int]$_.Name } else { $i } }) {
    if ($clock.Elapsed.TotalMinutes -gt $Minutes) { 'time is up, the rest next time'; break }
    $lead = $g.Group[0]; Remove-Item "$Copy\shot.txt", "$Copy\shot-quit.txt", "$Copy\shot-go.txt" -EA SilentlyContinue; "== level $($g.Name) $($lead.name): $($g.Count) shots"
    $mode = if ($null -ne $lead.start) { 'GM_SINGLE_RACE' } else { 'GM_TIME_ATTACK' }
    $was = (Said 'state 6'), (Said 'race runs'), (Said 'state 9')
    Set-Content "$Copy\shot-go.txt" '1' -Encoding ascii      # presses OK behind START RACE
    $r = Lua "GameFlow.ClearRace(); local p=db.GameFlow.PreRace; p.Mode=$mode; p.Car=1; p.CarSkin=1; p.Level=$($g.Name); Event:PostEvent(event(EVENT_RACE_BEGIN))"
    if ($r -ne 'ok') { Write-Host "   race not started: $r" -ForegroundColor Yellow; continue }
    # loaded: START RACE (state 6), or the race runs at once, as the stunts do
    for ($k = 0; $k -lt 450 -and (Said 'state 6') -le $was[0] -and (Said 'race runs') -le $was[1]; $k++) { if (-not (Running)) { throw 'the game has ended' }; Start-Sleep -Milliseconds 200 }
    for ($n = 0; $n -lt 60 -and (Said 'race runs') -le $was[1] -and (Said 'state 9') -le $was[2]; $n++) { Start-Sleep -Milliseconds 250 }      # a derby alone is over at once (state 9), but its scene stays
    if ((Said 'race runs') -le $was[1] -and (Said 'state 9') -le $was[2]) { Write-Host "   the race does not run after $([int]$clock.Elapsed.TotalSeconds) s; the game's last steps:" -ForegroundColor Yellow; Get-Content "$Copy\shot.log" -Tail 6 | ForEach-Object { "      $_" }; throw 'start the game again, the rest follows then' }
    "   runs after $([int]$clock.Elapsed.TotalSeconds) s"; Start-Sleep $Wait
    foreach ($s in $g.Group) {
        $m = @($s.camera | ForEach-Object { $_ }) | ForEach-Object { ([double]$_).ToString('R', $inv) }
        [IO.File]::WriteAllText("$Copy\shot.new", "$($s.id) $($m -join ' ') $(([double]$s.hfov_21_9).ToString('R', $inv)) $Samples $((@($s.centre) + $s.height | ForEach-Object { ([double]$_).ToString('R', $inv) }) -join ' ') $([int][bool]$All) $(([double]$(if ($Clip) { $Clip } elseif ($s.clip) { $s.clip } else { 0 })).ToString('R', $inv))`n"); Move-Item "$Copy\shot.new" "$Copy\shot.txt" -Force
        if (Wait-File "$Copy\$($s.id).bgr" 90) { Move-Item "$Copy\$($s.id).bgr" $Out -Force; "   $($s.id) after $([int]$clock.Elapsed.TotalSeconds) s" } else { Write-Host "   $($s.id): no picture" -ForegroundColor Yellow }
    }
    Remove-Item "$Copy\shot.txt" -EA SilentlyContinue; Set-Content "$Copy\shot-quit.txt" '1' -Encoding ascii; for ($k = 0; $k -lt 50 -and (Test-Path "$Copy\shot-quit.txt"); $k++) { Start-Sleep -Milliseconds 200 }; Start-Sleep 2; [void](Lua 'x = 1')      # the menus answer again
}
