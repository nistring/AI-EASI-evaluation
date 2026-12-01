#!/usr/bin/env bash
# Test ONE whole-body HPU-Net checkpoint on the pediatric external set '21 Ext. (SNUBH-child) (test only;
# 944 photos / 105 patients, lesion + skin masks, single-rater sign grades). Single visible GPU.
#   scripts_rev/pediatric_test.sh OUT CFG CKPT SHARD [extra main.py args, e.g. --set test.severity_mode=lesion_mean]
#     SHARD = all | part0 | part1 | part2 | part3   (patient-grouped quarters, ~236 photos / ~4 h each at x1.5)
# Results -> runs/results/pediatric/OUT/21_ext_child[_partK]_last/ (results.pkl, easi.csv, maps/*.npz, config.yaml).
# Same options as scripts_rev/wb_test.sh for the large SNUBH whole photos: test.max_num_patches 32, memory-light chunked
# WB inference (test.wb_mc_chunk 8; same estimator), lesion maps saved (test.save_maps true) for the pixel metrics,
# no overlay JPGs. Colour constancy / severity rule come from CFG (+ overrides). Existing results are skipped.
# Shard lists configs/splits/21_ext_child_part{0..3}.txt (gitignored: they contain hospital numbers) are created on
# first use from configs/splits/21_ext_child_test.txt (all 944 photos), greedy-balanced by photo count per patient.
# Then: python analysis_wb/pediatric_eval.py   (-> runs/analysis/pediatric/REPORT.md)
set -uo pipefail
OUT="$1"; CFG="$2"; CKPT="$3"; SHARD="$4"; shift 4
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}  # Python of the atopy env (override: PY=/path/to/python)
[ -f "$CKPT" ] || { echo "[pediatric_test] missing checkpoint $CKPT"; exit 1; }
# Lightning rewrites last.ckpt every epoch: refuse a run that is still training (main.py copies config.yaml into the
# run dir only after a completed fit).
RUN_DIR="$(dirname "$(dirname "$CKPT")")"
if [[ "$CKPT" == runs/logs/* ]] && [ ! -f "$RUN_DIR/config.yaml" ]; then
    echo "[pediatric_test] $RUN_DIR has no config.yaml: training not finished, refusing $CKPT"; exit 1
fi
if [ ! -f configs/splits/21_ext_child_part0.txt ]; then
    $PY - <<'EOF'
import collections
stems = [x.strip() for x in open("configs/splits/21_ext_child_test.txt") if x.strip()]
by_pat = collections.OrderedDict()
for s in sorted(stems):
    by_pat.setdefault(s.split("_")[1], []).append(s)
shards = [[] for _ in range(4)]
for pat in sorted(by_pat, key=lambda p: (-len(by_pat[p]), p)):
    min(shards, key=len).extend(by_pat[pat])
for k, sh in enumerate(shards):
    open(f"configs/splits/21_ext_child_part{k}.txt", "w").write("\n".join(sorted(sh)) + "\n")
    print(f"[pediatric_test] shard part{k}: {len(sh)} photos")
EOF
fi
NAME=21_ext_child; SPLIT_OPT=()
if [ "$SHARD" != all ]; then NAME="21_ext_child_${SHARD}"; SPLIT_OPT=(--test-split "$SHARD"); fi
DEST="runs/results/pediatric/$OUT/${NAME}_last"
[ -f "$DEST/results.pkl" ] && { echo "[pediatric_test] skip $DEST"; exit 0; }
echo "[pediatric_test] $NAME <- $CKPT"
$PY main.py --phase test --cfg "$CFG" --checkpoint "$CKPT" --devices 0 --test-dataset 21_ext_child "${SPLIT_OPT[@]}" \
    --out-dir "runs/results/pediatric/$OUT" --exp-name "${NAME}_last" \
    --set test.max_num_patches=32 --set test.save_vis=false --set test.save_maps=true --set test.wb_mc_chunk=8 "$@"
