#!/usr/bin/env bash
# Whole-body fine-tune from an ROI checkpoint (weights only, fresh optimiser = the paper's protocol), then test the
# final-epoch and best-val checkpoints on the WB evaluation sets (scripts_rev/wb_test.sh). Single visible GPU.
#   scripts_rev/wb_train_test.sh EXP CFG SEED INIT_CKPT
# Training -> runs/logs/EXP/seedSEED/ (checkpoints/{epoch=*.ckpt (best val_loss), last.ckpt}, config.yaml at the end).
# Results  -> runs/results/EXP/seedSEED/<name>/ (best) and <name>_last/ (final epoch = reported),
#             <name> in 20_int, 20_ext, 20_ext_whole_holdout, 20_ext_whole_selected.
# Then: python analysis_wb/wb_eval.py   (-> runs/analysis/wb/REPORT_WB.md)
set -euo pipefail
EXP="$1"; CFG="$2"; SEED="$3"; INIT="$4"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}  # Python of the atopy env (override: PY=/path/to/python)
RUN="runs/logs/$EXP/seed$SEED"
CKDIR="$RUN/checkpoints"
[ -f "$INIT" ] || { echo "[wb_train_test] missing init checkpoint $INIT"; exit 1; }

if [ ! -f "$RUN/config.yaml" ]; then  # main.py copies the config into the run dir only after a completed fit
    $PY main.py --phase train --cfg "$CFG" --devices 1 --exp-name "$EXP" --seed "$SEED" --log-dir runs/logs \
        --checkpoint "$INIT"
    echo "init_checkpoint: $INIT" >> "$RUN/args_init.yaml"
fi
BEST="$(ls -t "$CKDIR"/epoch=*.ckpt | head -1)"
LAST="$CKDIR/last.ckpt"
echo "[wb_train_test] best (val_loss): $BEST ; last: $LAST"
rc=0
scripts_rev/wb_test.sh "$EXP/seed$SEED" _last "$CFG" "$LAST" || rc=1
scripts_rev/wb_test.sh "$EXP/seed$SEED" "" "$CFG" "$BEST" || rc=1
exit $rc
