<#
.SYNOPSIS
  Starts FlatOut 2 through Steam and drives the menus into a single race.
.DESCRIPTION
  Path (German UI, keyboard): intro/title/profile (Enter) -> Hauptmenü ->
  Einzelspieler -> Einzelrennen -> area (Right x -Area) -> track (Right x
  -Track) -> car (Right x -Car) -> "Rennen starten".
  Every step waits until the expected screen is recognised (title bar
  fingerprint, see Get-MenuScreen in gamectl.ps1) before pressing a key, and
  the Einzelspieler menu is only confirmed once "Einzelrennen" is selected.
  On an unexpected screen (career, multiplayer) it backs out with Esc and
  stops, so the career save is never entered. Screenshots of every step go to
  -Shots. Areas from the first: 0 Wald, 1 Felder, 2 Wüste, 3 Kanal, 4 Stadt,
  then the race tracks; tracks and cars count from the first entry.
#>
param(
    [int]$Area = 4,
    [int]$Track = 0,
    [int]$Car = 0,
    [string]$Shots = (Join-Path $env:TEMP 'fo2-start'),
    [switch]$NoLaunch
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\gamectl.ps1"
New-Item -ItemType Directory -Force $Shots | Out-Null
$step = 0
function Shot([string]$Name) {
    $script:step++
    Save-Screen (Join-Path $Shots ('{0:00}-{1}.png' -f $script:step, $Name)) 960
}
function Wait-Screen([string]$Name, [int]$Seconds = 20) {
    $t = [Diagnostics.Stopwatch]::StartNew()
    while ($t.Elapsed.TotalSeconds -lt $Seconds) {
        $s = Get-MenuScreen
        if ($s -eq $Name) { Start-Sleep -Milliseconds 700; return }
        if ($s -in 'career', 'multiplayer') { Stop-Menu "unexpected screen '$s'" }
        Start-Sleep -Milliseconds 500
    }
    Shot "timeout-$Name"
    throw "screen '$Name' not reached (now: '$(Get-MenuScreen)')"
}
function Stop-Menu([string]$Why) {
    Shot 'abort'
    Set-GameFocus
    Send-Key Esc -Times 2 -GapMs 1500
    throw "stopped: $Why"
}
function Key([string]$K, [int]$Times = 1) { Set-GameFocus; Send-Key $K -Times $Times -GapMs 600; Start-Sleep -Milliseconds 400 }

if (-not $NoLaunch) {
    if (Get-GameProcess) { throw 'FlatOut 2 is already running' }
    # -applaunch skips the dialog that asks how to start the game
    Start-Process (Get-ItemProperty 'HKCU:\SOFTWARE\Valve\Steam').SteamExe -ArgumentList '-applaunch 2990'
    for ($i = 0; $i -lt 60 -and -not (Get-GameProcess); $i++) { Start-Sleep 1 }
    if (-not (Get-GameProcess)) { throw 'game did not start' }
    Start-Sleep 8
    # intros, title, profile: Enter until the main menu shows
    $t = [Diagnostics.Stopwatch]::StartNew()
    while ((Get-MenuScreen) -ne 'mainmenu') {
        if ($t.Elapsed.TotalSeconds -gt 120) { Shot 'no-mainmenu'; throw 'main menu not reached' }
        Key Enter
        Start-Sleep 2
    }
}
Wait-Screen 'mainmenu'; Shot 'mainmenu'
Key Enter; Wait-Screen 'singleplayer'
Key Right
# the label animates in: allow a few looks before giving up
$sel = ''
for ($i = 0; $i -lt 6 -and $sel -ne 'singlerace-selected'; $i++) { Start-Sleep -Milliseconds 700; $sel = Get-MenuScreen 'label' 18 }
if ($sel -ne 'singlerace-selected') { Stop-Menu "Einzelrennen not selected (label: '$sel')" }
Shot 'singlerace'
Key Enter; Wait-Screen 'racetype'
if ($Area) { Key Right -Times $Area }
Shot 'area'
Key Enter; Wait-Screen 'tracks'
if ($Track) { Key Right -Times $Track }
Shot 'track'
Key Enter; Wait-Screen 'cars'
if ($Car) { Key Right -Times $Car }
Shot 'car'
Key Enter
# race loading: wait until the player position is valid and steady
$p = Get-GameProcess
$h = [Fo2Ctl]::OpenProcess(0x0410, $false, $p.Id)
$last = ''; $ok = $false
for ($i = 0; $i -lt 60 -and -not $ok; $i++) {
    Start-Sleep 2
    $v = [Fo2Ctl]::ReadFloats($h, 0x008DAA98, 3)
    $key = ($v | ForEach-Object { [math]::Round($_, 1) }) -join ','
    $ok = ($v[0] -ne 0 -or $v[2] -ne 0) -and $key -eq $last
    $last = $key
}
if (-not $ok) { Shot 'no-race'; throw 'race did not load' }
Start-Sleep 2
Shot 'ready'
Key Enter                                          # Rennen starten
Start-Sleep 3
$p = Get-GameProcess
Shot 'race'
'race started: virtual {0:N0} MB, private {1:N0} MB, peak virtual {2:N0} MB' -f ($p.VirtualMemorySize64 / 1MB), ($p.PrivateMemorySize64 / 1MB), ($p.PeakVirtualMemorySize64 / 1MB)
