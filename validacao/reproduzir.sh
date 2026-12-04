#!/usr/bin/env bash
# Run on the experiment host. All output goes under the supplied work directory.
set -euo pipefail
work=$(realpath -m "${1:?usage: reproduzir.sh WORK_DIR GPS_SIGMF_DATA FRB_FIL}")
gps=$(realpath "${2:?GPS SigMF data file}")
frb=$(realpath "${3:?ATA FRB one-second SIGPROC cutout}")
here=$(cd "$(dirname "$0")" && pwd)
repo="${SETI_RF_SOURCE:-$here/../software}"
py="${SCIENCE_PYTHON:?set the absolute path to the seti-rf Python}"
turbo="${TURBO_PYTHON:?set the absolute path to the turboSETI Python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$work"
cd "$work"
export TMPDIR="$work" MPLCONFIGDIR="$work/mpl" NUMBA_CACHE_DIR="$work/numba"
echo "b94e457c8405d2082316e06a771607df3183351c6ca5f3dd28a7f4a8894cd117  $gps" | sha256sum --check
echo "c60e795ad0e2523915ca898bab034242d3524de88a612126638bd5ccd0200577  $frb" | sha256sum --check

run_turbo() {
    local src=$1 out=$2 drift=$3 f
    shift 3
    mkdir -p "$out"
    for f in "$src"/$1; do
        "$(dirname "$turbo")/turboSETI" -M "$drift" -m 0 -s 8 -n 1 -z n -p 1 -o "$out" "$f"
    done
}

mkdir -p inputs results/entradas holdout/inputs holdout/results/entradas
"$py" "$here/obter_feixes.py" inputs
"$py" "$here/obter_feixes.py" holdout/inputs --holdout
cp inputs/*.json results/entradas/
cp holdout/inputs/*.json holdout/results/entradas/
"$py" "$here/trilhas.py" inputs results
"$py" "$here/inputs_turbo.py" inputs turbo-inputs
run_turbo turbo-inputs results/turbo .13 '*.h5'
"$py" "$here/avaliar_turbo.py" turbo-inputs results

"$turbo" "$here/densidade.py" inputs turbo-inputs results sparse-inputs
"$py" "$here/avaliar_turbo.py" sparse-inputs results --sparse
"$py" "$here/trilhas.py" holdout/inputs holdout/results --seed 711023
"$py" "$here/inputs_turbo.py" holdout/inputs holdout/turbo-inputs --seed 711023
run_turbo holdout/turbo-inputs holdout/results/turbo .13 '*.h5'
"$py" "$here/avaliar_turbo.py" holdout/turbo-inputs holdout/results
"$py" "$here/inputs_turbo.py" holdout/inputs holdout/turbo-original --blank
run_turbo holdout/turbo-original holdout/results/turbo-original .13 '*.h5'
"$py" "$here/avaliar_turbo.py" holdout/turbo-original holdout/results --blank

"$py" "$here/casos_publicados.py" inputs results
run_turbo inputs results/turbo 2 'fig?-beam?.h5'
"$py" "$here/formas.py" "$gps" results
"$py" "$here/mistura.py" "$gps" results/mistura.csv
"$py" "$here/hfdl.py" > results/hfdl.json
"$py" "$repo/vendor/frb_retention.py" "$frb" --dm 219.81 --width-ms 5 --threshold-db 2 3 4 6 9 12 > results/frb.json
"$py" "$here/desempenho.py" "$frb" inputs > results/desempenho.json
"$turbo" "$here/resumir.py" results holdout/results
