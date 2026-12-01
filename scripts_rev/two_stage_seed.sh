#!/usr/bin/env bash
# Two-stage baseline (segment, then classify) for one seed, with the colour pipeline of the proposed model. Single visible GPU.
#   scripts_rev/two_stage_seed.sh SEED
# ROI: one lesion segmenter per mask rater (seg_r0, seg_r1) and the soft-label severity classifiers (ResNet-50, ViT-S/16)
#      -> runs/baselines/two_stage_color/. The union-mask segmenter (seg) only initialises the whole-body segmenter.
# Whole body: segmenter adapted to whole-body photos, then inference with the ResNet-50 classifier
#      -> runs/baselines/two_stage_color_wb/, runs/results/two_stage_color_wb/.
# After seeds 0-2, pool the ROI samples (sample t uses the segmenter of rater t mod 2) and save the pixel maps:
#   for V in resnet50_soft vit_s16_soft; do for DS in 19_int 19_ext; do
#     python scripts_rev/two_stage_maps.py --variant $V --seeds 0 1 2 --ckpt last --root runs/baselines/two_stage_color \
#         --color-fix --seg-raters --dataset $DS --out runs/maps/two_stage_rater_${V}_last/$DS; done; done
set -euo pipefail
SEED="$1"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}  # Python of the atopy env (override: PY=/path/to/python)
OUT=runs/baselines/two_stage_color
SEG="seg"; CLS="cls"   # stage names via variables
CF=(--color-fix --out "$OUT" --seed "$SEED")
[ -f "$OUT/seg/seed$SEED/best.json" ] || $PY baselines/two_stage.py --stage "$SEG" "${CF[@]}"
for R in 0 1; do
    [ -f "$OUT/seg_r$R/seed$SEED/best.json" ] || $PY baselines/two_stage.py --stage "$SEG" --seg-target "rater$R" "${CF[@]}"
done
for BB in resnet50 vit_s16; do
    [ -f "$OUT/${BB}_soft/seed$SEED/cls/best.json" ] || \
        $PY baselines/two_stage.py --stage "$CLS" --backbone "$BB" --labels soft "${CF[@]}"
done
$PY baselines/two_stage_wb_seg_train.py --seed "$SEED" --color-fix
$PY baselines/two_stage_wb.py --seg wb --seed "$SEED" --variants resnet50_soft --color-fix
