#!/usr/bin/env bash
# Train one config/seed on the single visible GPU, then test its best checkpoint (lowest val_loss) on the ROI test sets.
#   scripts_rev/train_test.sh EXP_NAME CONFIG SEED [TEST_DATASETS...]   (default test sets: 19_int 19_ext)
# Outputs: runs/logs/EXP_NAME/seedSEED/ (checkpoints, TensorBoard) and runs/results/EXP_NAME/seedSEED/<dataset>/
set -euo pipefail
EXP="$1"; CFG="$2"; SEED="$3"; shift 3
DATASETS=("${@:-19_int 19_ext}")
[ $# -eq 0 ] && DATASETS=(19_int 19_ext)
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}  # Python of the atopy env (override: PY=/path/to/python)
CKDIR="runs/logs/$EXP/seed$SEED/checkpoints"

if ! ls "$CKDIR"/epoch=*.ckpt >/dev/null 2>&1; then
    $PY main.py --phase train --cfg "$CFG" --devices 1 --exp-name "$EXP" --seed "$SEED" --log-dir runs/logs
fi
BEST="$(ls -t "$CKDIR"/epoch=*.ckpt | head -1)"
LAST="$CKDIR/last.ckpt"
echo "[train_test] best (val_loss) checkpoint: $BEST ; last: $LAST"
# Test both: the submitted paper's numbers were produced from last.ckpt (scripts/test.sh overwrote best with last), while
# its Methods describe best-val selection; the revision reports last. Results: <ds>/ = best, <ds>_last/ = last.
for DS in "${DATASETS[@]}"; do
    for TAG in best last; do
        CK="$BEST"; SUB="$DS"
        if [ "$TAG" = last ]; then CK="$LAST"; SUB="${DS}_last"; fi
        if [ -f "runs/results/$EXP/seed$SEED/$SUB/results.pkl" ]; then
            echo "[train_test] skip $SUB (results exist)"; continue
        fi
        $PY main.py --phase test --cfg "$CFG" --checkpoint "$CK" --devices 0 --test-dataset "$DS" \
            --out-dir runs/results --exp-name "$EXP/seed$SEED/$SUB"
    done
done
