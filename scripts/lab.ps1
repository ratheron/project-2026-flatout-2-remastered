<#
.SYNOPSIS
  Helpers for the Linux PC with the graphics card ("the lab"; $Lab in config.ps1).
  Dot-source this file after config.ps1.
.DESCRIPTION
  Invoke-Lab runs a bash script there. The script is copied as a file with LF
  line endings: piping text from PowerShell 5.1 into ssh appends CRLF, which
  breaks the last line.
  Send-LabDir / Receive-LabDir move directories as a tar stream through cmd.exe,
  because PowerShell pipes between native commands are text, not bytes.
#>
# Windows' own tar: started from Git Bash, plain "tar" is GNU tar, which cannot open C:\ paths.
$WinTar = Join-Path $env:SystemRoot 'System32\tar.exe'

function Invoke-Lab([string]$Script, [switch]$Pixi) {
    $head = "set -e`nexport PATH=`$HOME/.pixi/bin:`$PATH`ncd ~/$LabRepo`n"
    $body = ($head + $Script).Replace("`r`n", "`n").Replace("`r", "")
    $tmp = [IO.Path]::GetTempFileName()
    [IO.File]::WriteAllText($tmp, $body + "`n", (New-Object Text.UTF8Encoding $false))
    $remote = "/tmp/fo2_$([guid]::NewGuid().ToString('N').Substring(0, 8)).sh"
    scp -q $tmp "${Lab}:$remote"
    Remove-Item $tmp
    ssh -o BatchMode=yes $Lab "bash $remote; rc=`$?; rm -f $remote; exit `$rc"
}

function Send-LabDir([string]$Local, [string]$Remote) {
    ssh -o BatchMode=yes $Lab "mkdir -p $Remote"
    cmd /c "$WinTar -cf - -C `"$Local`" . | ssh -o BatchMode=yes $Lab `"tar -xf - -C $Remote`""
    if ($LASTEXITCODE) { throw "Send-LabDir failed ($LASTEXITCODE)" }
}

# Fetches the files of a flat lab folder that are missing locally or differ in
# size or modification time (tar keeps the lab's mtime), so re-runs only move
# what changed.
function Receive-LabDir([string]$Remote, [string]$Local) {
    New-Item -ItemType Directory -Force $Local | Out-Null
    $listing = ssh -o BatchMode=yes $Lab "cd $Remote && find . -maxdepth 1 -type f ! -name '*.claim' ! -name '*.tmp.png' -printf '%f %s %T@\n'"
    if ($LASTEXITCODE) { throw "Receive-LabDir: cannot list $Remote" }
    $need = foreach ($l in $listing) {
        $name, $size, $mtime = $l -split ' '
        $p = Join-Path $Local $name
        $t = [DateTimeOffset]::FromUnixTimeSeconds([long][double]::Parse($mtime, [Globalization.CultureInfo]::InvariantCulture)).UtcDateTime
        if (-not (Test-Path $p)) { $name; continue }
        $f = Get-Item $p
        if ($f.Length -ne [long]$size -or [Math]::Abs(($f.LastWriteTimeUtc - $t).TotalSeconds) -gt 2) { $name }
    }
    if (-not $need) { return }
    Write-Host "fetching $(@($need).Count) of $(@($listing).Count) files from $Remote"
    $list = Join-Path $env:TEMP ("fo2recv_{0}.list" -f [guid]::NewGuid().ToString('N'))
    [IO.File]::WriteAllText($list, ($need -join "`n") + "`n")
    $rlist = "/tmp/$(Split-Path $list -Leaf)"
    scp -q $list "${Lab}:$rlist"
    Remove-Item $list
    cmd /c "ssh -o BatchMode=yes $Lab `"tar -cf - -C $Remote -T $rlist; rm -f $rlist`" | $WinTar -xf - -C `"$Local`""
    if ($LASTEXITCODE) { throw "Receive-LabDir failed ($LASTEXITCODE)" }
}

# Puts the code where its scripts expect it: fo2 (python/) into the lab's copy of this repo, every picture pipeline
# into its own folder below ~/fo2work. Existing pictures and models there stay.
function Sync-LabCode {
    $r = Split-Path $PSScriptRoot
    Send-LabDir "$r\python" "$LabRepo/python"; scp -q "$r\pyproject.toml" "$r\pixi.lock" "${Lab}:$LabRepo/"
    $to = [ordered]@{ 'world\ground' = 'gen'; 'world\sky' = 'world26'; 'world\leaves' = 'world26/fdet'; 'cars\skins' = 'cars26/scripts'
                      'menus\start' = 'menu26/scripts'; 'menus\films' = 'video'; 'menus\track-shots' = 'menupart' }
    foreach ($k in $to.Keys) { Send-LabDir "$r\$k" "fo2work/$($to[$k])" }
}
