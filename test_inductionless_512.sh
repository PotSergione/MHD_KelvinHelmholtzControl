#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 && $# != 2 ]] || [[ $# == 2 && $2 != --ppo-only ]]; then
    echo "Usage: $0 PPO_CHECKPOINT.zip [--ppo-only]" >&2
    exit 2
fi
model=$(realpath -e "$1")
cd "$(dirname "$0")"
example=examples/kelvin_helmholtz/inductionless
exe=build/kh-inductionless/BOUT_KH_inductionless
[[ -x "$exe" && -f "$model" ]] || { echo "Missing simulator or checkpoint" >&2; exit 1; }
python=${PYTHON:-python}
export PYTHONPATH="$PWD/src:$PWD/$example${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg

cmake --build build/kh-inductionless --target BOUT_KH_inductionless
mkdir -p runs
root=$(mktemp -d "runs/inductionless-512x256-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Results: $PWD/$root"
printf '%s\n' "$model" > "$root/policy-source.txt"
cp "$model" "$root/ppo_inductionless.zip"
cp "$example/BOUT.inp" "$root/BOUT.inp"
"$python" - "$root" <<'PY'
import csv
import sys
from pathlib import Path
from gymnasium.utils.seeding import np_random
from bout_control import update_bout_options
from environment import sample_paper_perturbation

root = Path(sys.argv[1])
update_bout_options(root / "BOUT.inp", {
    "solver": {"timestep": 0.00125}, "evaluation": {"record_lorentz": "true"}
})
with (root / "cases.tsv").open("w", newline="") as stream:
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("case_id", "seed", "epsilon", "shear_position", "phase"))
    for case in range(1, 31):
        seed = 20000 + case
        rng, _ = np_random(seed)
        writer.writerow((f"{case:02}", seed, *sample_paper_perturbation(rng)))
PY

controllers=(ppo)
if [[ ${2:-} != --ppo-only ]]; then controllers+=(pid); fi
failed=0
while read -r id seed epsilon shear phase; do
    [[ $id == case_id ]] && continue
    for controller in "${controllers[@]}"; do
        out="$root/case-$id/$controller"
        mkdir -p "$out"
        args=(--model "$root/ppo_inductionless.zip")
        if [[ $controller == pid ]]; then args=(--pid); fi
        echo "Case $id, $controller: epsilon=$epsilon, shear=$shear, phase=$phase"
        if ! {
            "$python" -u "$example/evaluate.py" "${args[@]}" --executable "$exe" \
                --input "$root/BOUT.inp" --grid 512 256 --seed "$seed" \
                --paper-initial-conditions --runs-root "$out" < /dev/null &&
            "$python" "$example/../plot_episode.py" "$out"/episode-*
        } > "$out/evaluate.log" 2>&1; then
            echo "$out" | tee -a "$root/failed-evaluations.txt" >&2
            failed=1
        fi
    done
    if [[ ${#controllers[@]} == 2 ]] && ! cmp -s "$root/case-$id/ppo"/episode-*/BOUT.inp \
                                               "$root/case-$id/pid"/episode-*/BOUT.inp; then
        echo "Case $id: missing or mismatched paired inputs" | tee -a "$root/failed-evaluations.txt" >&2
        failed=1
    fi
done < "$root/cases.tsv"
if [[ $failed == 0 && ${#controllers[@]} == 2 ]]; then
    "$python" "$example/plot_comparison.py" "$root"
    echo "Saved $root/figure-2.pdf, figure-2.png and figure-2.csv"
fi
exit "$failed"
