USER_SITE=$(python3 -m site --user-site)
export PYTHONPATH="$USER_SITE:$PYTHONPATH"
export PROJECTS_DIR="$(dirname "$PWD")"
export OMP_NUM_THREADS=1
export PYTHONPATH=$PYTHONPATH:`readlink -f muons_and_matter`:`readlink -f cpp/build`:`readlink -f cuda_muons`
