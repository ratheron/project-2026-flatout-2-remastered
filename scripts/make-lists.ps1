<#
.SYNOPSIS
  Writes upscale lists (CSV: Path, Scale, Model, Pad, Grain, Cutout) for remote-build.ps1 from the game's own file lists.
.DESCRIPTION
  Sets:
    cars    - all car skins (player 4x, opponents 2x) and shared car parts, driver bodies. The cars' final pictures come
              from cars\skins; from this first upscale they still take the shine mask (alpha).
    global  - sky, clouds, particles, water, minimaps, the displays in a race (HUD)
  Track textures: the coverage analysis chooses their scale (python -m fo2.allocate writes the list).
  Files that are in assets\ already are left out unless -Redo.
#>
param([ValidateSet('cars', 'global')][string[]]$Sets = @('cars', 'global'), [switch]$Redo)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$photo = 'ncnn:realesrgan-x4plus'; $flat = 'ncnn:realesrgan-x4plus-anime'      # the second one keeps flat colours and hard edges

# HUD atlases. Each has a .bed with a nominal size and the game places its pieces relative to that, so a larger picture
# needs no other change. Target: 4x the nominal size (the layout is made for 640x480).
$hud = @{ 2 = 'ai_damage_meter', 'hud', 'hud_nitro_text', 'hud_stunt', 'hud_stunt_elements_1', 'hud_stunt_elements_2', 'ingame_options'
          4 = 'hud_derby', 'hud_nitro_flame', 'hud_stunt_color', 'hud_stunt_darts', 'ingame_options_glow', 'mapicons', 'message_boxmaps', 'overlayarrow', 'overlaybalkleft', 'overlaybalkright', 'raceresult_balk',
              'scrollbar_horizontal_button', 'scrollbar_horizontal_left', 'scrollbar_horizontal_middle', 'scrollbar_horizontal_right', 'splitscreen_nitro' }

# scale of a texture, 0 = leave it: menus and garage read into fixed buffers, lookups and normal maps are no pictures, glows have no detail
function Get-Scale([string]$P) {
    $n = [IO.Path]::GetFileNameWithoutExtension($P)
    switch -regex ($P) {
        '^data/global/overlay/'                                      { return $(foreach ($s in 2, 4) { if ($hud[$s] -contains $n) { $s } }) + 0 }
        '^data/global/water/water_normal'                            { return 0 }
        '^data/global/(water|skybox|atmosphere|map|particles)/'      { return 2 }
        '^data/cars/car_\d+/skin[1-5](_damaged)?\.dds$'              { return 4 }
        '^data/cars/car_\d+/(skinai1|skin1ai)(_damaged)?\.dds$'      { return 2 }      # car_16 names it skin1ai
        '^data/cars/shared/(shadow|menu_car_shadow|flares)'          { return 0 }
        '^data/cars/shared/lights_glow'                              { return 2 }
        '^data/cars/shared/'                                         { return 4 }
        '^data/drivers/ragdoll/shadow'                               { return 0 }
        '^data/drivers/ragdoll/'                                     { return 4 }
    }
    0
}
$all = foreach ($b in 'data.bfs', 'zoom_platform.bfs') { & $BfsTool list -f v2a -q --raw (Join-Path $GameDir $b); if ($LASTEXITCODE) { throw "bfstool could not read $b" } }
$all = @($all | Where-Object { $_ -match '\.(dds|tga)$' } | Sort-Object -Unique)
$out = Join-Path $WorkDir 'lists'; New-Item -ItemType Directory -Force $out | Out-Null
foreach ($set in $Sets) {
    $rows = foreach ($p in $all) {
        if ($p -notmatch $(if ($set -eq 'cars') { '^data/(cars|drivers)/' } else { '^data/global/' })) { continue }
        $s = [int](Get-Scale $p)
        if (-not $s -or (-not $Redo -and (Test-Path (Join-Path $AssetsDir $p)))) { continue }
        [pscustomobject]@{
            Path = $p; Scale = $s
            Model = if ($p -match '^data/global/(map|overlay)/') { $flat } else { $photo }
            Pad = if ($p -match '^data/global/(water|particles)/') { 'wrap' } else { 'reflect' }
            Grain = [int]($p -match '^data/drivers/')                   # clothes lose their weave in the upscale: put the grain back
            Cutout = [int]($p -match '^data/drivers/ragdoll/female')    # hair is cut out with alpha: colour goes on below it
        }
    }
    $file = Join-Path $out "$set.csv"; $rows | Export-Csv $file -NoTypeInformation
    Write-Host "$set : $(@($rows).Count) textures ($((@($rows) | Group-Object Scale | ForEach-Object { "$($_.Name)x: $($_.Count)" }) -join ', ')) -> $file"
}
