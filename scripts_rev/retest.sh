#!/usr/bin/env bash
# Re-test existing checkpoints with the revised EASI severity rules (rule b = reported, rule c = sensitivity).
#   scripts_rev/retest.sh OUT_NAME RUN_DIR [RUN_DIR ...]
# Each RUN_DIR holds checkpoints/{last.ckpt,epoch=*.ckpt} and config.yaml (paper runs) or is a runs/logs/<exp>/seed<k> dir.
# Variants per run and test set (results -> runs/results/retest/OUT_NAME/<run>/<ds>_<variant>/):
#   last_b  : final-epoch weights, severity_mode=lesion_mean            (main reported numbers)
#   last_c  : final-epoch weights, lesion_mean + 0.5 rounding + clinical area bins (sensitivity)
#   best_b  : best-val weights,    severity_mode=lesion_mean            (checkpoint sensitivity, Supplement)
set -uo pipefail
OUT="$1"; shift
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}  # Python of the atopy env (override: PY=/path/to/python)
B="--set test.save_vis=false --set test.severity_mode=lesion_mean"
C="--set test.save_vis=false --set test.severity_mode=lesion_mean --set test.severity_round=0.5 --set test.area_mode=discrete"
rc=0
for RUN in "$@"; do
    CFG="$RUN/config.yaml"
    NAME="$(basename "$(dirname "$RUN")")_$(basename "$RUN")"
    LAST="$RUN/checkpoints/last.ckpt"
    BEST="$(ls -t "$RUN"/checkpoints/epoch=*.ckpt | head -1)"
    for DS in 19_int 19_ext; do
        for V in last_b last_c best_b; do
            case $V in
                last_b) CK="$LAST"; OPT="$B";;
                last_c) CK="$LAST"; OPT="$C";;
                best_b) CK="$BEST"; OPT="$B";;
            esac
            DEST="runs/results/retest/$OUT/$NAME/${DS}_$V"
            [ -f "$DEST/results.pkl" ] && { echo "[retest] skip $DEST"; continue; }
            # shellcheck disable=SC2086
            $PY main.py --phase test --cfg "$CFG" --checkpoint "$CK" --devices 0 --test-dataset "$DS" \
                --out-dir "runs/results/retest/$OUT" --exp-name "$NAME/${DS}_$V" $OPT || rc=1
        done
    done
done
exit $rc
