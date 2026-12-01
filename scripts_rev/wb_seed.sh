#!/usr/bin/env bash
# Whole-body pipeline of the proposed model for one seed, single visible GPU:
#   grade maps of the ROI model (seed 0) for the SNUBH whole-body training photos (once; scripts_rev/make_teacher_maps.py)
#   -> fine-tune from the ROI model of the same seed and test on the whole-body sets (scripts_rev/wb_train_test.sh).
# The pediatric tests (scripts_rev/pediatric_test.sh, 4 shards) are queued separately once the fine-tune is done.
#   scripts_rev/wb_seed.sh SEED
# Run folders keep the names under which the models were trained (configs/README.md).
set -euo pipefail
SEED="$1"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
ROI_EXP=screen_hpunet_fixed_pre_color_b1e-1
ROI_CFG=configs/roi_hpunet.yaml
WB_EXP=wb_hpunet_fixed_b1e-1_w1a_masks_teacher
WB_CFG=configs/wb_hpunet.yaml
TEACHER=runs/teacher_maps/hpunet_fixed_b1e-1_seed0_last
if [ ! -f "$TEACHER/DONE" ]; then
    $PY scripts_rev/make_teacher_maps.py --cfg "$ROI_CFG" --checkpoint "runs/logs/$ROI_EXP/seed0/checkpoints/last.ckpt" \
        --split train --out "$TEACHER"
    touch "$TEACHER/DONE"
fi
scripts_rev/wb_train_test.sh "$WB_EXP" "$WB_CFG" "$SEED" "runs/logs/$ROI_EXP/seed$SEED/checkpoints/last.ckpt"
