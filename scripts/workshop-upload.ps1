<#
.SYNOPSIS
  Uploads a Workshop item built by workshop.ps1 through the Steam client that is running and logged in.
.DESCRIPTION
  Uses Steam's own Workshop functions (ISteamUGC) in the game's steam_api64.dll, so no password and no
  steamcmd are needed. Steam shows FlatOut 2 as running while this works.
  A new item (id 0 in docs\workshop.json) is created first and its number is written into that file.
  New items are private. Later uploads leave the visibility as it is, unless -Visibility is given.
.EXAMPLE
  .\scripts\workshop-upload.ps1 -Item fo2_freelook -Note 'First version'
.EXAMPLE
  .\scripts\workshop-upload.ps1 -Item fo2_freelook -OnlyVisibility -Visibility 0     # make it public
#>
param(
    [Parameter(Mandatory)][string]$Item,
    [string]$Note = '',
    # a finished <dir>.bfs to upload as it is, instead of packing the part again
    [string]$Archive = '',
    # 0 public, 1 friends only, 2 private, 3 unlisted
    [ValidateSet('', '0', '1', '2', '3')][string]$Visibility = '',
    # Change nothing but the visibility.
    [switch]$OnlyVisibility,
    # Only the name and the text of the page (and -Visibility and -Pictures, if given): the files on Steam stay untouched.
    [switch]$OnlyText,
    # Only create the (private, empty) item and write its number into docs\workshop.json, for a plugin that has to know it.
    [switch]$OnlyNumber,
    # more pictures for the page, in this order (jpg or png, under 1 MB each); they are added, so give them once
    [string[]]$Pictures = @()
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
if ([IntPtr]::Size -ne 8) { throw 'Needs the 64-bit PowerShell.' }
if ($OnlyVisibility -and -not $Visibility) { throw '-OnlyVisibility needs -Visibility.' }

$cfgFile = Join-Path $RepoDir 'docs\workshop.json'
$it = ([IO.File]::ReadAllText($cfgFile) | ConvertFrom-Json).items | Where-Object { $_.dir -eq $Item }
if (-not $it) { throw "No item '$Item' in $cfgFile" }
$new = $it.id -eq '0'
if ($new -and ($OnlyVisibility -or $OnlyText)) { throw 'Not uploaded yet.' }
if ($OnlyNumber -and -not $new) { throw "$Item already has the number $($it.id)." }
if ($new -and -not $Visibility) { $Visibility = '2' }
if (-not $OnlyVisibility -and -not $OnlyNumber -and -not $OnlyText) {
    & "$PSScriptRoot\workshop.ps1" -Item $Item -Note $Note -Archive $Archive | Out-Host
    $dir = Join-Path $WorkDir "workshop\$Item"
    $preview = Join-Path $AssetsDir "workshop\$Item\preview.jpg"
    if (-not (Test-Path $preview)) { $preview = Join-Path $dir 'preview.png' }
    if (-not (Test-Path $preview)) { throw 'The preview picture is missing.' }
    if ((Get-Item $preview).Length -ge 1MB) { throw 'The preview picture must be under 1 MB.' }
}
$text = [IO.File]::ReadAllText((Join-Path $RepoDir $it.text)).Replace("`r`n", "`n").Trim()

$more = [string[]]@($Pictures | Where-Object { $_ } | ForEach-Object { $f = Get-Item $_; if ($f.Length -ge 1MB) { throw "$($f.Name) must be under 1 MB." }; $f.FullName })

$dll = Join-Path $GameDir 'mods\steam_api64.dll'
Add-Type -TypeDefinition @"
using System; using System.Runtime.InteropServices; using System.Text; using System.Threading;
public static class Ugc {
  const string D = "steam_api64"; const CallingConvention C = CallingConvention.Cdecl;
  [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)] static extern IntPtr LoadLibrary(string f);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_Init();
  [DllImport(D, CallingConvention = C)] static extern void SteamAPI_Shutdown();
  [DllImport(D, CallingConvention = C)] static extern void SteamAPI_RunCallbacks();
  [DllImport(D, CallingConvention = C)] static extern IntPtr SteamAPI_SteamUGC_v014();
  [DllImport(D, CallingConvention = C)] static extern IntPtr SteamAPI_SteamUtils_v009();
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUtils_IsAPICallCompleted(IntPtr u, ulong call, out byte failed);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUtils_GetAPICallResult(IntPtr u, ulong call, byte[] r, int n, int id, out byte failed);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_CreateItem(IntPtr g, uint app, int type);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_StartItemUpdate(IntPtr g, uint app, ulong id);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemTitle(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemDescription(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemContent(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemPreview(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_AddItemPreviewFile(IntPtr g, ulong h, byte[] file, int type);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemVisibility(IntPtr g, ulong h, int v);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_SubmitItemUpdate(IntPtr g, ulong h, byte[] note);
  [DllImport(D, CallingConvention = C)] static extern int SteamAPI_ISteamUGC_GetItemUpdateProgress(IntPtr g, ulong h, out ulong done, out ulong all);
  const uint App = 2990; static IntPtr g, u;
  static byte[] S(string s) { return Encoding.UTF8.GetBytes(s + "\0"); }
  static void Need(bool ok, string what) { if (!ok) throw new Exception("Steam did not accept the " + what + "."); }
  public static bool Legal;                       // Steam wants the Workshop agreement accepted first
  public static void Open(string dll) {
    if (LoadLibrary(dll) == IntPtr.Zero) throw new Exception("Cannot load " + dll);
    if (!SteamAPI_Init()) throw new Exception("Steam is not running, not logged in, or this account does not own the game.");
    g = SteamAPI_SteamUGC_v014(); u = SteamAPI_SteamUtils_v009();
    if (g == IntPtr.Zero || u == IntPtr.Zero) throw new Exception("Steam's Workshop functions are not available.");
  }
  public static void Close() { SteamAPI_Shutdown(); }
  static byte[] Wait(ulong call, int size, int id, ulong h) {
    if (call == 0) throw new Exception("Steam refused the request.");
    byte failed; string last = "";
    for (int i = 0; i < (h != 0 ? 72000 : 6000); i++) {   // the big parts have more than 2 GB: two hours for an upload
      SteamAPI_RunCallbacks();
      if (SteamAPI_ISteamUtils_IsAPICallCompleted(u, call, out failed)) {
        var r = new byte[size];
        if (!SteamAPI_ISteamUtils_GetAPICallResult(u, call, r, size, id, out failed) || failed != 0) throw new Exception("The request to Steam failed.");
        int e = BitConverter.ToInt32(r, 0); if (e != 1) throw new Exception("Steam answered with error " + e + " (EResult).");
        return r;
      }
      if (h != 0) { ulong a, b; int s = SteamAPI_ISteamUGC_GetItemUpdateProgress(g, h, out a, out b); string t = "step " + s + " of 5" + (b > 0 ? ", " + a + " of " + b + " bytes" : ""); if (t != last) { Console.WriteLine("  " + t); last = t; } }
      Thread.Sleep(100);
    }
    throw new Exception("No answer from Steam for too long.");
  }
  public static ulong Create() {                  // CreateItemResult_t: result, id at 8, agreement at 16
    var r = Wait(SteamAPI_ISteamUGC_CreateItem(g, App, 0), 24, 3403, 0); Legal = r[16] != 0; return BitConverter.ToUInt64(r, 8);
  }
  public static void Update(ulong id, string title, string text, string dir, string preview, int vis, string note, string[] more) {
    ulong h = SteamAPI_ISteamUGC_StartItemUpdate(g, App, id);
    if (title != null) {
      Need(SteamAPI_ISteamUGC_SetItemTitle(g, h, S(title)), "title"); Need(SteamAPI_ISteamUGC_SetItemDescription(g, h, S(text)), "description");
    }
    if (dir != null) {
      Need(SteamAPI_ISteamUGC_SetItemContent(g, h, S(dir)), "folder"); Need(SteamAPI_ISteamUGC_SetItemPreview(g, h, S(preview)), "preview");
    }
    foreach (var m in more) Need(SteamAPI_ISteamUGC_AddItemPreviewFile(g, h, S(m), 0), "picture " + m);
    if (vis >= 0) Need(SteamAPI_ISteamUGC_SetItemVisibility(g, h, vis), "visibility");
    var r = Wait(SteamAPI_ISteamUGC_SubmitItemUpdate(g, h, S(note)), 16, 3404, h); Legal |= r[4] != 0;   // SubmitItemUpdateResult_t
  }
}
"@
$env:SteamAppId = '2990'; $env:SteamGameId = '2990'
[Ugc]::Open($dll)
try {
    if ($new) {
        $id = [Ugc]::Create()
        $t = [IO.File]::ReadAllText($cfgFile)
        $at = $t.IndexOf("`"dir`": `"$Item`""); $p = $t.IndexOf('"id": "0"', $at)
        if ($at -lt 0 -or $p -lt 0) { throw "Created item $id, but could not write the number into $cfgFile. Add it by hand." }
        [IO.File]::WriteAllText($cfgFile, $t.Substring(0, $p) + "`"id`": `"$id`"" + $t.Substring($p + 9))
        Write-Host "New item: $id"
    } else { $id = [uint64]$it.id }
    if ($OnlyNumber) { return }
    $vis = if ($Visibility) { [int]$Visibility } else { -1 }
    if ($OnlyVisibility) { [Ugc]::Update($id, [NullString]::Value, [NullString]::Value, [NullString]::Value, [NullString]::Value, $vis, '', @()) }
    elseif ($OnlyText) { [Ugc]::Update($id, $it.name, $text, [NullString]::Value, [NullString]::Value, $vis, '', $more) }
    else { [Ugc]::Update($id, $it.name, $text, $dir, $preview, $vis, $Note, $more) }
    Write-Host "Done: https://steamcommunity.com/sharedfiles/filedetails/?id=$id"
    if ([Ugc]::Legal) { Write-Host 'Steam wants you to accept the Workshop agreement first: open the page above, there is a link at the top.' -ForegroundColor Yellow }
} finally { [Ugc]::Close() }
