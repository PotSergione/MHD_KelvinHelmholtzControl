#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
python=${PYTHON:-python}
examples=examples/kelvin_helmholtz
regimes=(inductionless inductive)
seeds=(101 202 303)
positions=(0.4 0.5 0.6)

"$python" -c 'import stable_baselines3, tensorboard, matplotlib.pyplot, bout_control'
for regime in "${regimes[@]}"; do
    exe="build/kh-$regime/BOUT_KH_$regime"
    [[ -x "$exe" ]] || { echo "Missing executable: $exe" >&2; exit 1; }
done
mkdir -p runs
root=$(mktemp -d "runs/kh-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Campaign directory: $PWD/$root"
printf '%s\n' "${seeds[@]}" > "$root/training-seeds.txt"
printf 'case_id\tphase_seed\tshear_position\n' > "$root/cases.tsv"
for ((i=0; i<30; i++)); do
    printf '%02d\t%d\t%s\n' "$((i+1))" "$((10001+i))" "${positions[i/10]}"
done >> "$root/cases.tsv"

for regime in "${regimes[@]}"; do
    input="$root/$regime/BOUT.inp"
    train_args=()
    if [[ $regime == inductionless ]]; then train_args+=(--paper-initial-conditions); fi
    mkdir -p "$root/$regime"
    cp "$examples/$regime/BOUT.inp" "$input"
    "$python" - "$input" <<'PY'
import sys
from bout_control import update_bout_options
update_bout_options(sys.argv[1], {"output": {"enabled": "false"}, "restart_files": {"enabled": "false"}})
PY
    for seed in "${seeds[@]}"; do
        out="$root/$regime/seed-$seed"
        mkdir -p "$out"
        echo "Training $regime seed $seed (log: $out/train.log)"
        "$python" -u "$examples/$regime/train.py" "${train_args[@]}" --seed "$seed" --input "$input" \
            --executable "build/kh-$regime/BOUT_KH_$regime" --output "$out/model" \
            --runs-root "$out/training" > "$out/train.log" 2>&1
    done
done

failed=0
for regime in "${regimes[@]}"; do
    grid=(192 96)
    if [[ $regime == inductive ]]; then grid=(512 256); fi
    for seed in "${seeds[@]}"; do
        out="$root/$regime/seed-$seed"
        while read -r id phase_seed position; do
            [[ $id == case_id ]] && continue
            case_dir="$out/test/case-$id"
            mkdir -p "$case_dir"
            echo "Testing $regime seed $seed, case $id (log: $case_dir/evaluate.log)"
            if "$python" -u "$examples/$regime/evaluate.py" --model "$out/model/ppo_$regime.zip" \
                --executable "build/kh-$regime/BOUT_KH_$regime" --grid "${grid[@]}" \
                --shear-position "$position" --seed "$phase_seed" --runs-root "$case_dir" \
                > "$case_dir/evaluate.log" 2>&1 < /dev/null &&
                "$python" "$examples/plot_episode.py" "$case_dir"/episode-* >> "$case_dir/evaluate.log" 2>&1; then
                continue
            fi
            echo "$case_dir" | tee -a "$root/failed-evaluations.txt" >&2
            failed=1
        done < "$root/cases.tsv"
    done
done
(( failed == 0 )) || { echo "See $root/failed-evaluations.txt" >&2; exit 1; }
echo "Completed all six training runs and 180 evaluations in $root"
