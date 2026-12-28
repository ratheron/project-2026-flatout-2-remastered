# sourced by the scripts here. FO2_PLANTS = work folder (default work/plants of the repo), PYTHON = the python to use.
# In the work folder: src/data = unpacked data.bfs, src/world = unpacked archive of the World mod, both with their data/ folder.
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$CODE"); WORK=${FO2_PLANTS:-$REPO/work/plants}
export PYTHONPATH=$REPO/python OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2; mkdir -p "$WORK/tmp"; cd "$WORK" || exit 1
py() { nice -n 15 "${PYTHON:-python}" -B "$@"; }
