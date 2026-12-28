#!/usr/bin/env bash
# Runs on the lab: synthetic poses + 4K coverage for every track layout under
# ~/fo2work/tracks/<area>/<track>/<layout>/ (see scripts/fetch-tracks.ps1).
# Output: ~/fo2work/cov/<track><layout>/coverage.csv (+ previews, poses.log).
# Layouts that already have a coverage.csv are skipped. Several copies can run
# at once (each claims a layout with an atomic mkdir); pass "reverse" to walk
# the layouts from the end, so two copies meet in the middle.
set -u
cd "$(dirname "$0")/.."
W=~/fo2work
mapfile -t dirs < <(ls -d "$W"/tracks/*/*/*/ | sort ${1:+-r})
for dir in "${dirs[@]}"; do
    dir=${dir%/}
    layout=$(basename "$dir"); track=$(basename "$(dirname "$dir")"); area=$(basename "$(dirname "$(dirname "$dir")")")
    out="$W/cov/$track$layout"
    [ -f "$out/coverage.csv" ] && continue
    [ -d "$out" ] && [ ! -d "$out.claim" ] && [ -f "$out/log.csv" ] && continue  # started by an older run
    mkdir -p "$W/cov"
    mkdir "$out.claim" 2>/dev/null || continue
    mkdir -p "$out"
    echo "=== $area/$track/$layout $(date +%T)"
    if pixi run python -m fo2.poses --splines "$dir/splines.ai" --geom "$dir/track_geom.w32" \
            --out "$out/log.csv" --step 10 > "$out/poses.log" 2>&1; then
        pixi run python -m fo2.coverage --geom "$dir/track_geom.w32" --log "$out/log.csv" \
            --textures "$W/textures/$area" --out "$out" --layout "$layout" --previews 6 2>&1 | grep -v Warn
    else
        echo "poses failed: $(tail -1 "$out/poses.log")"
    fi
    rmdir "$out.claim"
done
echo "=== done $(date +%T)"
