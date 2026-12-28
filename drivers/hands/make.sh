#!/bin/bash
# make.sh men|women <tree> : hands_male.npz / hands_female.npz from the game's own hands, rounder and with a new cut of the skin. The same for everybody of a gender.
# tree = a character laid out by driver-models.ps1 -Lay (work/drivers/build/ray for the men, .../sally for the women; both have to be laid out). The result goes to work/drivers/hands.
# Written down from the notes after the event: the single steps are the ones that made the shipped hands, the row as a whole was not run again.
set -e; C=$(cd "$(dirname "$0")"; pwd); T=$(cd "$2"; pwd); PY=${PYTHON:-python}; B=${BLENDER_EXE:-blender}; O=$T/../../hands; mkdir -p "$O"; cd "$T"
S="$(cd ../sally/tools; pwd)"; export PYTHONPATH="$(cygpath -wp "$T/tools:$S" 2>/dev/null || echo "$T/tools:$S")"
cp "$C/hands.py" tools/; $PY -B tools/hands.py                                             # tools/hands_<gender>.npz, needs cache/body_<gender>.npz (unwrap.py)
if [ "$1" = men ]; then g=male; M=male; $PY -B "$C/spike.py" tools/hands_male.npz h1.npz; else g=female; M=; $PY -B "$C/pinky.py" tools/hands_male.npz h1.npz; fi      # the women get the men's mesh, smaller
$PY -B "$C/charts.py" h1.npz seams.npz $M; "$B" -b -P "$C/unwrap.py" -- seams.npz flat.npz; $PY -B "$C/split.py" seams.npz flat.npz seams2.npz flat2.npz; $PY -B "$C/packit.py" h1.npz seams2.npz flat2.npz "$O/hands_$g.npz"
