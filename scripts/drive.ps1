<#
.SYNOPSIS
  Drives the player car along the track's centre line and captures screenshots.
.DESCRIPTION
  Run with the game focused and a race running (after the countdown).
  The car position is read from game memory ($PosAddr, a static address in
  FlatOut2.exe that mirrors the player car position); the heading is estimated
  from successive positions. Steering is bang-bang on the arrow keys towards a
  look-ahead point on the centre line between AIBorderLineLeft/Right of
  splines.ai. Every -CaptureEvery metres of progress the screen is captured
  (downscaled) to -Out with a CSV log of positions.
#>
param(
    [string]$Track = 'city/city1/a',
    [string]$Out = (Join-Path $PSScriptRoot '..\work\drive'),
    [double]$Laps = 1.0,
    [double]$CaptureEvery = 15,
    [int]$CaptureWidth = 1280,
    [double]$LookAhead = 15,        # minimum look-ahead in metres
    [double]$MaxSpeed = 20,         # m/s (72 km/h)
    [double]$CurveSpeed = 11,       # m/s (40 km/h) when the heading error exceeds 20 deg
    [double]$Damping = 0.3,         # seconds: steering error is reduced by yaw rate x this
    [double]$MaxSeconds = 600,
    [long]$PosAddr = 0x008DAA98,
    # camera block (FlatOut2.exe globals): world matrix, then view (+0x40), projection (+0x80);
    # D3D row-vector convention, rows = right, up, forward, position
    [long]$CamAddr = 0x008E5EC0,
    # +1 if pressing Left increases Atan2(dz, dx) (counter-clockwise from +y); see calibration
    [int]$SteerSign = 1
)
$ErrorActionPreference = 'Stop'
[Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
. "$PSScriptRoot\gamectl.ps1"
. "$PSScriptRoot\config.ps1"

# --- centre line --------------------------------------------------------------
function Get-SplinePoints([string]$Text, [string]$Name) {
    $m = [regex]::Match($Text, "\[`"$Name`"\]\s*=\s*\{.*?ControlPoints\s*=\s*\{(.*?)\n\t\t\}", 'Singleline')
    if (-not $m.Success) { throw "spline $Name not found" }
    [regex]::Matches($m.Groups[1].Value, '\{\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*\}') |
        ForEach-Object { , @([double]$_.Groups[1].Value, [double]$_.Groups[3].Value) }   # x, z
}
# Closed Catmull-Rom through the control points, sampled about every $Step metres.
function Get-Dense($P, [double]$Step = 1.0) {
    $n = $P.Count; $res = New-Object System.Collections.Generic.List[double[]]
    for ($i = 0; $i -lt $n; $i++) {
        $p0 = $P[($i - 1 + $n) % $n]; $p1 = $P[$i]; $p2 = $P[($i + 1) % $n]; $p3 = $P[($i + 2) % $n]
        $len = [math]::Sqrt([math]::Pow($p2[0] - $p1[0], 2) + [math]::Pow($p2[1] - $p1[1], 2))
        $k = [math]::Max(1, [int]($len / $Step))
        for ($j = 0; $j -lt $k; $j++) {
            $t = $j / $k; $t2 = $t * $t; $t3 = $t2 * $t
            $v = foreach ($c in 0, 1) {
                0.5 * ((2 * $p1[$c]) + (-$p0[$c] + $p2[$c]) * $t + (2 * $p0[$c] - 5 * $p1[$c] + 4 * $p2[$c] - $p3[$c]) * $t2 + (-$p0[$c] + 3 * $p1[$c] - 3 * $p2[$c] + $p3[$c]) * $t3)
            }
            $res.Add([double[]]$v)
        }
    }
    , $res
}

$splineFile = Get-OriginalFile "data/tracks/$Track/data/splines.ai" (Join-Path $WorkDir 'original')
$txt = Get-Content $splineFile -Raw
$right = Get-Dense (Get-SplinePoints $txt 'AIBorderLineRight')
$left = Get-Dense (Get-SplinePoints $txt 'AIBorderLineLeft')
$line = New-Object System.Collections.Generic.List[double[]]
foreach ($r in $right) {
    $best = [double]::MaxValue; $bl = $null
    foreach ($l in $left) { $d = ($l[0] - $r[0]) * ($l[0] - $r[0]) + ($l[1] - $r[1]) * ($l[1] - $r[1]); if ($d -lt $best) { $best = $d; $bl = $l } }
    $line.Add(@((($r[0] + $bl[0]) / 2), (($r[1] + $bl[1]) / 2)))
}
$N = $line.Count
Write-Host "centre line: $N points (~1 m apart)"

function Find-Nearest([double]$X, [double]$Z, [int]$Hint) {
    # search a window around the last index (the whole line when $Hint < 0)
    $range = if ($Hint -lt 0) { 0..($N - 1) } else { ($Hint - 30)..($Hint + 120) }
    $best = [double]::MaxValue; $bi = 0
    foreach ($i in $range) { $q = $line[(($i % $N) + $N) % $N]; $d = ($q[0] - $X) * ($q[0] - $X) + ($q[1] - $Z) * ($q[1] - $Z); if ($d -lt $best) { $best = $d; $bi = $i } }
    $wrapped = (($bi % $N) + $N) % $N   # separate: ',' binds tighter than '%'
    @($wrapped, [math]::Sqrt($best))
}

# --- drive loop ---------------------------------------------------------------
New-Item -ItemType Directory -Force $Out | Out-Null
$log = Join-Path $Out 'log.csv'
$camCols = (0..15 | ForEach-Object { "Cam$_" }) + (0..15 | ForEach-Object { "Proj$_" })
('Frame,Time,X,Y,Z,Heading,Index,Progress,File,' + ($camCols -join ',')) | Set-Content $log
$p = Get-GameProcess; $h = [Fo2Ctl]::OpenProcess(0x0438, $false, $p.Id)
Set-GameFocus

$keys = @{ Up = $false; Down = $false; Left = $false; Right = $false }
function Set-Key([string]$K, [bool]$On) { if ($keys[$K] -ne $On) { [Fo2Ctl]::KeyEvent($Sc[$K], -not $On); $keys[$K] = $On } }
function Release-All { foreach ($k in @($keys.Keys)) { Set-Key $k $false } }

$sw = [Diagnostics.Stopwatch]::StartNew()
$hist = New-Object System.Collections.Generic.Queue[double[]]
$heading = $null; $idx = -1; $progress = 0.0; $nextCap = 0.0; $frame = 0
$stuckSince = $null; $total = $Laps * $N
$mat = Find-CarMatrix $h $PosAddr
if (-not $mat) { throw 'car matrix not found (is a race running?)' }
Write-Host ("car matrix at 0x{0:X8}" -f $mat)
$prevHeading = $null; $prevT = 0.0; $rate = 0.0
try {
    while ($progress -lt $total -and $sw.Elapsed.TotalSeconds -lt $MaxSeconds) {
        $t = $sw.Elapsed.TotalSeconds
        $pos = [Fo2Ctl]::ReadFloats($h, $PosAddr, 3); $x = $pos[0]; $y = $pos[1]; $z = $pos[2]
        $hist.Enqueue(@($t, $x, $z)); while ($hist.Count -gt 2 -and $t - $hist.Peek()[0] -gt 0.35) { [void]$hist.Dequeue() }
        $o = $hist.Peek(); $dx = $x - $o[1]; $dz = $z - $o[2]; $dt = [math]::Max(1e-3, $t - $o[0])
        $speed = [math]::Sqrt($dx * $dx + $dz * $dz) / $dt

        # Heading from the car's forward row (no lag), plus yaw rate for damping.
        $fw = [Fo2Ctl]::ReadFloats($h, $mat + 32, 3)
        if ([math]::Abs($fw[0] * $fw[0] + $fw[1] * $fw[1] + $fw[2] * $fw[2] - 1) -gt 0.05) {
            $mat = Find-CarMatrix $h $PosAddr; if (-not $mat) { throw 'car matrix lost' }; continue
        }
        $heading = [math]::Atan2($fw[2], $fw[0])
        if ($null -ne $prevHeading -and $t -gt $prevT) {
            $dh = $heading - $prevHeading; while ($dh -gt [math]::PI) { $dh -= 2 * [math]::PI }; while ($dh -lt -[math]::PI) { $dh += 2 * [math]::PI }
            $rate = 0.6 * $rate + 0.4 * ($dh / ($t - $prevT) * 180 / [math]::PI)   # deg/s, lightly smoothed
        }
        $prevHeading = $heading; $prevT = $t

        $ni = Find-Nearest $x $z $idx
        if ($idx -ge 0) { $step = (($ni[0] - $idx + $N + $N / 2) % $N) - $N / 2; if ([math]::Abs($step) -lt 200) { $progress += $step } }
        $idx = [int]$ni[0]

        # look further ahead when faster: smoother line, less overshoot
        $la = [math]::Max($LookAhead, 1.3 * $speed)
        $tgt = $line[($idx + [int]$la) % $N]
        $want = [math]::Atan2($tgt[1] - $z, $tgt[0] - $x)
        if ($null -eq $heading) { $err = 0 } else { $err = $want - $heading; while ($err -gt [math]::PI) { $err -= 2 * [math]::PI }; while ($err -lt -[math]::PI) { $err += 2 * [math]::PI } }
        $deg = $err * 180 / [math]::PI

        # Atan2(z, x): positive error = target is counter-clockwise when viewed from +y.
        # Which key that is depends on the game's handedness; $SteerSign is flipped if it drives away.
        # Proportional steering by pulse width: the key is held for a share of each
        # 0.2 s period that grows with the error (full lock from ~28 deg).
        # Damping: subtract the turn already under way, so steering eases off
        # before the car reaches the line instead of overshooting it.
        $s = ($deg - $Damping * $rate) * $SteerSign
        $duty = [math]::Min(1, [math]::Max(0, ([math]::Abs($s) - 3) / 25))
        $on = (($t % 0.2) / 0.2) -lt $duty
        Set-Key Left ($on -and $s -gt 0); Set-Key Right ($on -and $s -lt 0)

        # Speed: hold a target speed, lower in curves.
        $vt = if ([math]::Abs($deg) -gt 20) { $CurveSpeed } else { $MaxSpeed }
        Set-Key Up ($speed -lt $vt - 1)
        Set-Key Down ($speed -gt $vt + 4)

        # stuck: reset to track (game key R) after 4 s below 1.5 m/s
        if ($speed -lt 1.5 -and $t -gt 6) { if (-not $stuckSince) { $stuckSince = $t } elseif ($t - $stuckSince -gt 4) {
            Release-All; [Fo2Ctl]::Tap(0x13, 100); Start-Sleep -Milliseconds 1500; $stuckSince = $null; $hist.Clear(); $prevHeading = $null; $idx = -1; continue } }
        else { $stuckSince = $null }

        if ($progress -ge $nextCap) {
            $file = '{0:D4}.bmp' -f $frame
            $cam = [Fo2Ctl]::ReadFloats($h, $CamAddr, 16); $proj = [Fo2Ctl]::ReadFloats($h, $CamAddr + 0x80, 16)
            $bmp = [Fo2Ctl]::Capture()
            $small = New-Object Drawing.Bitmap $bmp, $CaptureWidth, ([int]($bmp.Height * $CaptureWidth / $bmp.Width)); $bmp.Dispose()
            $small.Save((Join-Path $Out $file), [Drawing.Imaging.ImageFormat]::Bmp); $small.Dispose()
            $hd = if ($null -eq $heading) { '' } else { '{0:0.000}' -f $heading }
            $mats = (($cam + $proj) | ForEach-Object { $_.ToString('R') }) -join ','
            ('{0},{1:0.00},{2:0.00},{3:0.00},{4:0.00},{5},{6},{7:0},{8},{9}' -f $frame, $t, $x, $y, $z, $hd, $idx, $progress, $file, $mats) | Add-Content $log
            $frame++; $nextCap += $CaptureEvery
        }
        Start-Sleep -Milliseconds 25
    }
} finally { Release-All }
Write-Host ("done: progress {0:0} of {1:0} m, {2} frames, {3:0} s" -f $progress, $total, $frame, $sw.Elapsed.TotalSeconds)
