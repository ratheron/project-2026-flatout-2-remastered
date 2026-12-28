<#
.SYNOPSIS
  Makes or updates the Steam collection of docs\workshop-collection.json through the Steam client that is running and logged in.
.DESCRIPTION
  Uses Steam's own Workshop functions (ISteamUGC) in the game's steam_api64.dll, like workshop-upload.ps1: no password needed.
  A collection is an item of file type 2; its members are "dependencies" of it.
  The first run creates it, private, and writes its number into the json file. Later runs change name and text and add
  missing members; the visibility stays as it is, unless -Visibility is given. At the end it prints what Steam has.
.EXAMPLE
  .\scripts\workshop-collection.ps1 -Show                         # read only: your collections, and this one with its members
.EXAMPLE
  .\scripts\workshop-collection.ps1 -Preview D:\title.jpg         # create or update
.EXAMPLE
  .\scripts\workshop-collection.ps1 -OnlyVisibility -Visibility 0 # make it public
#>
param(
    [switch]$Show,
    # title picture (jpg or png, under 1 MB); left out: the picture on Steam stays
    [string]$Preview = '',
    # 0 public, 1 friends only, 2 private, 3 unlisted
    [ValidateSet('', '0', '1', '2', '3')][string]$Visibility = '',
    [switch]$OnlyVisibility,
    # only add missing members, without touching name, text and picture
    [switch]$OnlyMembers
)
$ErrorActionPreference = 'Stop'
if ([IntPtr]::Size -ne 8) { throw 'Needs the 64-bit PowerShell.' }
if ($OnlyVisibility -and -not $Visibility) { throw '-OnlyVisibility needs -Visibility.' }
. "$PSScriptRoot\config.ps1"
if (Get-Process FlatOut2 -ErrorAction SilentlyContinue | Where-Object { -not $_.Path -or $_.Path -like "$GameDir\*" }) { throw 'FlatOut 2 is running. Close it first.' }

$root = Split-Path $PSScriptRoot; $cfgFile = Join-Path $root 'docs\workshop-collection.json'
$c = [IO.File]::ReadAllText($cfgFile) | ConvertFrom-Json
$text = [IO.File]::ReadAllText((Join-Path $root $c.text)).Replace("`r`n", "`n").Trim()
if ([Text.Encoding]::UTF8.GetByteCount($text) -ge 8000) { throw 'The text must be under 8000 bytes.' }
if ($Preview) { $f = Get-Item $Preview; if ($f.Length -ge 1MB) { throw 'The title picture must be under 1 MB.' }; $Preview = $f.FullName }

Add-Type -TypeDefinition @"
using System; using System.Collections.Generic; using System.Runtime.InteropServices; using System.Text; using System.Threading;
public class UgcItem { public ulong Id; public int Result, Type, Visibility, FileSize; public string Title, Text; public uint Created, Updated; public ulong[] Children; }
public static class Collection {
  const string D = "steam_api64"; const CallingConvention C = CallingConvention.Cdecl; const uint App = 2990;
  [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)] static extern IntPtr LoadLibrary(string f);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_Init();
  [DllImport(D, CallingConvention = C)] static extern void SteamAPI_Shutdown();
  [DllImport(D, CallingConvention = C)] static extern void SteamAPI_RunCallbacks();
  [DllImport(D, CallingConvention = C)] static extern IntPtr SteamAPI_SteamUGC_v014();
  [DllImport(D, CallingConvention = C)] static extern IntPtr SteamAPI_SteamUtils_v009();
  [DllImport(D, CallingConvention = C)] static extern IntPtr SteamAPI_SteamUser_v020();
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUser_GetSteamID(IntPtr u);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUtils_IsAPICallCompleted(IntPtr u, ulong call, out byte failed);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUtils_GetAPICallResult(IntPtr u, ulong call, byte[] r, int n, int id, out byte failed);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_CreateItem(IntPtr g, uint app, int type);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_StartItemUpdate(IntPtr g, uint app, ulong id);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemTitle(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemDescription(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemPreview(IntPtr g, ulong h, byte[] s);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetItemVisibility(IntPtr g, ulong h, int v);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_SubmitItemUpdate(IntPtr g, ulong h, byte[] note);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_AddDependency(IntPtr g, ulong parent, ulong child);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_CreateQueryUserUGCRequest(IntPtr g, uint account, int list, int type, int order, uint creator, uint consumer, uint page);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_CreateQueryUGCDetailsRequest(IntPtr g, ulong[] ids, uint n);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetReturnChildren(IntPtr g, ulong h, [MarshalAs(UnmanagedType.I1)] bool b);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetReturnLongDescription(IntPtr g, ulong h, [MarshalAs(UnmanagedType.I1)] bool b);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_SetAllowCachedResponse(IntPtr g, ulong h, uint seconds);
  [DllImport(D, CallingConvention = C)] static extern ulong SteamAPI_ISteamUGC_SendQueryUGCRequest(IntPtr g, ulong h);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_GetQueryUGCResult(IntPtr g, ulong h, uint i, byte[] details);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_GetQueryUGCChildren(IntPtr g, ulong h, uint i, ulong[] ids, uint n);
  [DllImport(D, CallingConvention = C)] [return: MarshalAs(UnmanagedType.I1)] static extern bool SteamAPI_ISteamUGC_ReleaseQueryUGCRequest(IntPtr g, ulong h);
  static IntPtr g, u; public static bool Legal;      // Legal: Steam wants the Workshop agreement accepted first
  static byte[] S(string s) { return Encoding.UTF8.GetBytes(s + "\0"); }
  static string Str(byte[] b, int at, int max) { int n = 0; while (n < max && b[at + n] != 0) n++; return Encoding.UTF8.GetString(b, at, n); }
  static void Need(bool ok, string what) { if (!ok) throw new Exception("Steam did not accept the " + what + "."); }
  public static void Open(string dll) {
    if (LoadLibrary(dll) == IntPtr.Zero) throw new Exception("Cannot load " + dll);
    if (!SteamAPI_Init()) throw new Exception("Steam is not running, not logged in, or this account does not own the game.");
    g = SteamAPI_SteamUGC_v014(); u = SteamAPI_SteamUtils_v009(); if (g == IntPtr.Zero || u == IntPtr.Zero) throw new Exception("Steam's Workshop functions are not available.");
  }
  public static void Close() { SteamAPI_Shutdown(); }
  static byte[] Wait(ulong call, int size, int id, int at, string what) {      // at: where the EResult stands in the answer
    if (call == 0) throw new Exception(what + ": Steam refused the request.");
    byte failed; for (int i = 0; i < 1800; i++) {
      SteamAPI_RunCallbacks();
      if (SteamAPI_ISteamUtils_IsAPICallCompleted(u, call, out failed)) {
        var r = new byte[size]; if (!SteamAPI_ISteamUtils_GetAPICallResult(u, call, r, size, id, out failed) || failed != 0) throw new Exception(what + ": the request to Steam failed.");
        int e = BitConverter.ToInt32(r, at); if (e != 1) throw new Exception(what + ": Steam answered with error " + e + " (EResult)."); return r;
      }
      Thread.Sleep(100);
    }
    throw new Exception(what + ": no answer from Steam for too long.");
  }
  static List<UgcItem> Query(ulong h) {
    SteamAPI_ISteamUGC_SetReturnChildren(g, h, true); SteamAPI_ISteamUGC_SetReturnLongDescription(g, h, true); SteamAPI_ISteamUGC_SetAllowCachedResponse(g, h, 0); var list = new List<UgcItem>();
    try { var r = Wait(SteamAPI_ISteamUGC_SendQueryUGCRequest(g, h), 280, 3401, 8, "reading"); uint n = BitConverter.ToUInt32(r, 12);
      for (uint i = 0; i < n; i++) { var b = new byte[16384]; if (!SteamAPI_ISteamUGC_GetQueryUGCResult(g, h, i, b)) continue;      // SteamUGCDetails_t
        uint k = BitConverter.ToUInt32(b, 9768); var c = new ulong[k > 1000 ? 0 : k]; if (c.Length > 0) SteamAPI_ISteamUGC_GetQueryUGCChildren(g, h, i, c, k);
        list.Add(new UgcItem { Id = BitConverter.ToUInt64(b, 0), Result = BitConverter.ToInt32(b, 8), Type = BitConverter.ToInt32(b, 12), Title = Str(b, 24, 129), Text = Str(b, 153, 8000), Created = BitConverter.ToUInt32(b, 8168), Updated = BitConverter.ToUInt32(b, 8172), Visibility = BitConverter.ToInt32(b, 8180), FileSize = BitConverter.ToInt32(b, 9492), Children = c }); }
    } finally { SteamAPI_ISteamUGC_ReleaseQueryUGCRequest(g, h); } return list;
  }
  // what this account has published for the game; type 3 = collections, 0 = items
  public static UgcItem[] Mine(int type) { return Query(SteamAPI_ISteamUGC_CreateQueryUserUGCRequest(g, (uint)(SteamAPI_ISteamUser_GetSteamID(SteamAPI_SteamUser_v020()) & 0xffffffff), 0, type, 0, App, App, 1)).ToArray(); }
  public static UgcItem[] Read(ulong[] ids) { return Query(SteamAPI_ISteamUGC_CreateQueryUGCDetailsRequest(g, ids, (uint)ids.Length)).ToArray(); }
  public static ulong Create() { var r = Wait(SteamAPI_ISteamUGC_CreateItem(g, App, 2), 24, 3403, 0, "creating the collection"); Legal = r[16] != 0; return BitConverter.ToUInt64(r, 8); }      // CreateItemResult_t
  public static void Update(ulong id, string title, string text, string preview, int vis) {
    ulong h = SteamAPI_ISteamUGC_StartItemUpdate(g, App, id);
    if (title != null) { Need(SteamAPI_ISteamUGC_SetItemTitle(g, h, S(title)), "title"); Need(SteamAPI_ISteamUGC_SetItemDescription(g, h, S(text)), "description"); }
    if (!string.IsNullOrEmpty(preview)) Need(SteamAPI_ISteamUGC_SetItemPreview(g, h, S(preview)), "title picture");
    if (vis >= 0) Need(SteamAPI_ISteamUGC_SetItemVisibility(g, h, vis), "visibility");
    var r = Wait(SteamAPI_ISteamUGC_SubmitItemUpdate(g, h, S("")), 16, 3404, 0, "name, text and picture"); Legal |= r[4] != 0;      // SubmitItemUpdateResult_t
  }
  public static void Add(ulong parent, ulong child) { Wait(SteamAPI_ISteamUGC_AddDependency(g, parent, child), 24, 3412, 0, "adding " + child); }      // AddUGCDependencyResult_t
}
"@
$seen = 'public', 'friends only', 'private', 'unlisted'
function Show-Collection([uint64]$Id) {
    $x = [Collection]::Read(@($Id))[0]; "$($x.Id) '$($x.Title)': type $($x.Type), $($seen[$x.Visibility]), text of $($x.Text.Length) characters, $($x.Children.Count) members"
    if ($x.Children.Count) { $m = [Collection]::Read($x.Children); $n = 0; foreach ($k in $x.Children) { $n++; $q = $m | Where-Object { $_.Id -eq $k }; "  $n. $k $($q.Title) ($($seen[$q.Visibility]))" } }
}
$env:SteamAppId = '2990'; $env:SteamGameId = '2990'
[Collection]::Open((Join-Path $GameDir 'mods\steam_api64.dll'))
try {
    $id = [uint64]$c.id; $new = $id -eq 0
    if ($Show) {
        $mine = [Collection]::Mine(3); "Collections of this account: $($mine.Count)"; $mine | ForEach-Object { "  $($_.Id) '$($_.Title)', $($seen[$_.Visibility])" }
        if (-not $new) { Show-Collection $id }; return
    }
    if ($new) {
        if ($OnlyVisibility -or $OnlyMembers) { throw 'There is no collection yet.' }
        $same = [Collection]::Mine(3) | Where-Object { $_.Title -eq $c.name -or -not $_.Title }
        if ($same) { throw "This account already has the collection $($same[0].Id) '$($same[0].Title)'. Write its number into $cfgFile." }
        $id = [Collection]::Create(); Write-Host "New collection: $id"
        $t = [IO.File]::ReadAllText($cfgFile); [IO.File]::WriteAllText($cfgFile, $t.Replace('"id": "0"', "`"id`": `"$id`""))
        if (-not $Visibility) { $Visibility = '2' }
    }
    $vis = $(if ($Visibility) { [int]$Visibility } else { -1 })
    if ($OnlyVisibility) { [Collection]::Update($id, [NullString]::Value, [NullString]::Value, '', $vis) }
    else {
        if (-not $OnlyMembers) { [Collection]::Update($id, $c.name, $text, $Preview, $vis); Write-Host 'Name, text and picture are on Steam.' }
        $have = [Collection]::Read(@($id))[0].Children
        foreach ($i in $c.items) { if ($have -notcontains [uint64]$i.id) { [Collection]::Add($id, [uint64]$i.id); Write-Host "Added: $($i.name)" } }
    }
    Show-Collection $id
    "https://steamcommunity.com/sharedfiles/filedetails/?id=$id"
    if ([Collection]::Legal) { Write-Host 'Steam wants you to accept the Workshop agreement first: open the page above, there is a link at the top.' -ForegroundColor Yellow }
} finally { [Collection]::Close() }
