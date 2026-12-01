#!/usr/bin/env bash
# Test ONE whole-body checkpoint on the WB evaluation sets (single visible GPU).
#   scripts_rev/wb_test.sh OUT SUFFIX CFG CKPT [extra main.py args, e.g. --set test.severity_mode=lesion_mean]
# Results -> runs/results/OUT/<name>SUFFIX/ (results.pkl, easi.csv, config.yaml, args.yaml), <name> in
#   20_int                 10 SNU WB test patients (100 photos; expert GT in paper_results/Results_expert+AI.xlsx)
#   20_ext                 4 SNUBH WB test patients (40 expert-scored photos)            -> overlay JPGs saved
#   20_ext_whole_holdout   4 held-out SNUBH patient groups (82 full photos, pixel lesion masks) -> maps/*.npz
#   20_ext_whole_selected  the 36 of the 40 20_ext photos that have pixel lesion masks (full photos) -> maps/*.npz
# test.max_num_patches 32 for memory; test.save_vis false except 20_ext; the 20_ext_whole sets use the memory-light
# chunked WB inference (test.wb_mc_chunk 8; same estimator, needed for photos up to ~12 Mpx) and save lesion maps
# (test.save_maps true) for analysis_wb/wb_eval.py. Existing results are skipped.
set -uo pipefail
OUT="$1"; SUFFIX="$2"; CFG="$3"; CKPT="$4"; shift 4
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}  # Python of the atopy env (override: PY=/path/to/python)
[ -f "$CKPT" ] || { echo "[wb_test] missing checkpoint $CKPT"; exit 1; }
rc=0
for SPEC in 20_int 20_ext 20_ext_whole:holdout 20_ext_whole:selected; do
    DS="${SPEC%%:*}"; SPLIT=""; NAME="$DS"
    if [ "$SPEC" != "$DS" ]; then SPLIT="${SPEC#*:}"; NAME="${DS}_${SPLIT}"; fi
    DEST="runs/results/$OUT/${NAME}${SUFFIX}"
    [ -f "$DEST/results.pkl" ] && { echo "[wb_test] skip $DEST"; continue; }
    OPT=(--set test.max_num_patches=32)
    case $NAME in
        20_ext) ;;
        20_ext_whole_*) OPT+=(--set test.save_vis=false --set test.save_maps=true --set test.wb_mc_chunk=8 --test-split "$SPLIT");;
        *) OPT+=(--set test.save_vis=false);;
    esac
    echo "[wb_test] $NAME <- $CKPT"
    $PY main.py --phase test --cfg "$CFG" --checkpoint "$CKPT" --devices 0 --test-dataset "$DS" \
        --out-dir "runs/results/$OUT" --exp-name "${NAME}${SUFFIX}" "${OPT[@]}" "$@" || rc=1
done
exit $rc
