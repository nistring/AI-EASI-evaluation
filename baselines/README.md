# Baselines

Comparison methods for the proposed model. All of them read the same test sets through `loader.get_dataset` and write
`results.pkl` in `main.py`'s layout (`gt_area` (B,2), `gt_severity` (B,5,4), `gt_easi` (B,10,4), `area` (B,T),
`severity`/`easi` (B,T,4), `ged` (B,)), so the analysis scripts read them unchanged. Run everything from the repo root;
outputs go under the local `runs/` link (gitignored). The reported numbers use the final-epoch weights (`last.pt`) and
severity rule (b).

| Baseline | Code | Output |
|---|---|---|
| Two-stage (segment, then classify), ROI | `two_stage.py`, `scripts_rev/two_stage_seed.sh`, `scripts_rev/two_stage_maps.py` | `runs/baselines/two_stage_color/`, `runs/maps/two_stage_rater_<variant>_last/` |
| Two-stage on whole-body photos | `two_stage_wb_seg_train.py`, `two_stage_wb.py` | `runs/baselines/two_stage_color_wb/`, `runs/results/two_stage_color_wb/` |
| Vision-language models (local) | `vlm_easi.py`, `vlm_prompts.py` | `runs/vlm/` |
| Segmentation foundation models (zero-shot) | `foundation_seg.py` | `runs/results/foundation_seg/` |

## Two-stage baseline, ROI (`two_stage.py`)

A literature-style "segment, then classify" pipeline, trained on the same data, split, pretraining (ImageNet) and colour
pipeline (`--color-fix`: Shades-of-Gray colour constancy, brightness/contrast jitter) as the proposed model.

| | Stage 1: lesion area | Stage 2: sign severity |
|---|---|---|
| Model | torchvision `deeplabv3_resnet50` (ImageNet backbone), 1 logit per pixel | ResNet-50 (ImageNet) or timm `vit_small_patch16_224.augreg_in21k_ft_in1k` at 256 × 256, 4 signs × 4 grades |
| Label | one segmenter per mask rater (`--seg-target rater0` / `rater1`) | `soft`: per-sign empirical distribution of the 5 raters' grades (soft-label cross-entropy) |
| Loss | BCE + soft Dice | mean over signs and images |

Inference (`scripts_rev/two_stage_maps.py --seg-raters`): sample t uses the segmenter of rater t mod 2 (lesion = sigmoid
> 0.5, area score = `utils.area2score(fraction)`) and one draw of each sign's grade from the classifier's distribution
(signs independent); EASI_sign = area score × severity; T = 32 samples per seed, 3 seeds pooled. The pixel GED paints
each sample's grades onto its predicted mask and compares with the 10 GT maps, as `main.py`.

Training: micro-batch 16 × `--accumulate 4` (effective 64), AdamW lr 1e-4, weight decay 0.01, StepLR γ 0.98, bf16,
clip 0.5, 200 epochs; `best.pt` (lowest tuning loss) and `last.pt` are saved.

```bash
scripts_rev/two_stage_seed.sh 0        # per-rater segmenters, soft-label classifiers, whole-body pipeline (seed 0)
python scripts_rev/two_stage_maps.py --variant resnet50_soft --seeds 0 1 2 --ckpt last --root runs/baselines/two_stage_color \
    --color-fix --seg-raters --dataset 19_int --out runs/maps/two_stage_rater_resnet50_soft_last/19_int
```

Outputs: `runs/baselines/two_stage_color/{seg,seg_r0,seg_r1}/seed<N>/`, `<backbone>_soft/seed<N>/cls/`, and
`runs/maps/two_stage_rater_<variant>_last/<ds>/` (`results_pooled.pkl`, `ged.csv`, `maps/*.npz`), which
`analysis/final_tables.py` reads. Other options of `two_stage.py` (not used for the reported numbers): `--seg-target
union` (default; one segmenter on the union of the two masks, used only to initialise the whole-body segmenter),
`--labels hard`, `--no-pretrained`, `--stage eval` (per-seed evaluation with `best.pt`), `--area-mode discrete`,
smoke-test limits `--max-train-batches` / `--max-val-batches` / `--max-test-images`.

## Two-stage baseline on whole-body photos (`two_stage_wb.py`, `two_stage_wb_seg_train.py`)

The two-stage models applied through the whole-body inference path of the proposed model: skin/body mask, crop to its
bounding box, rescale by 256/384, 256 × 256 tiles with stride 96, 8 orientations, cosine-window blending, the same
colour constancy (`--color-fix`). Stage-1 lesion probability > 0.5 inside the body mask gives the area score; the
severity distribution per sign is the lesion-weighted mean of the tile softmaxes; T = 32 i.i.d. grades per sign;
severity is 0 when the area score is 0. Tiles without body-mask pixels are skipped (exact).

Stage 1 is the ROI segmenter (union mask) fine-tuned on the data mix of the proposed whole-body model
(`two_stage_wb_seg_train.py`: ROI images, non-AD crops with empty masks, SNUBH-adult photos of the 9 training patient
groups with their `lesion_area` masks; ROI loss weight 10 reproduces the 1:1 mix), AdamW lr 1e-5, 124-step warmup,
γ 0.98, 100 epochs, bf16, clip 0.5, non-finite steps skipped. The classifier is the ROI-trained soft-label ResNet-50 of
the same seed.

```bash
python baselines/two_stage_wb_seg_train.py --seed 0 --color-fix                      # whole-body segmenter
python baselines/two_stage_wb.py --seg wb --seed 0 --variants resnet50_soft --color-fix
python analysis_wb/two_stage_wb_eval.py                                              # -> runs/analysis/two_stage_wb/
```

Outputs (`runs/results/two_stage_color_wb/`): `wbseg/seed<S>/<name>_last/maps/*.npz` (stage-1 maps, read by
`analysis_wb/wb_eval.py`), `wbseg_<variant>/seed<S>/<name>_last/tiles/*.npz` (per-tile distributions) and
`wbseg_<variant>_lw/seed<S>/<name>_last/{results.pkl,easi.csv,predictions.csv}`, with `<name>` = `20_int`, `20_ext`,
`20_ext_whole_holdout`, `20_ext_whole_selected`, `21_ext_child[_<split>]`.

## Vision-language models (`vlm_easi.py`, `vlm_prompts.py`)

Open-weight VLMs run locally (patient photos never go to an external API) on the ROI test sets, with the same inputs,
ground truth and scoring as the proposed model.

| `--model` | Notes |
|---|---|
| `Qwen/Qwen2.5-VL-7B-Instruct` | transformers 4.51.3, native resolution ≤ 1280·28·28 px; exact per-segment vision attention patch (the stock path builds a dense mask and runs out of memory in few-shot mode) |
| `Qwen/Qwen3-VL-8B-Instruct` | transformers ≥ 4.57 |
| `google/medgemma-4b-it` | transformers ≥ 4.57, gated (accept the licence; HF token), 896 × 896 input, no system role (the system text is prepended to the first user turn by the chat template) |

Environment: a venv with `--system-site-packages` on top of the atopy env's torch (constrain `torch==2.6.0+cu118`) and
the transformers version above; a second venv for transformers 4.57. Weights come from the HF cache (`HF_HUB_OFFLINE=1`).

Protocol: original jpg at native resolution (capped by `--max_pixels`); system prompt with the EASI rubric (integer
grades 0–3, per-sign definitions) and the % of affected visible skin, strict JSON output. Zero-shot or few-shot
(`--mode few`: 4 training-split examples, labels = per-sign median of the 5 raters and union-mask area %, one per
quartile of total severity, seed 0). Decoding: 1 greedy + K = 10 samples (T 0.7, top_p 0.9, repetition penalty 1.0),
per-image seeds. Area score = `area2score(area_percent / 100)`, EASI_sign = area score × severity per sample. Parsing:
`strict` / `recovered` / `invalid` (invalid → NaN). Variants: `--reasoning` (describe, then score) and
`--prompt official` (official wording of the guidance).

```bash
export HF_HUB_OFFLINE=1 VLM_PY=/path/to/vlm-venv/bin/python
CUDA_VISIBLE_DEVICES=0 $VLM_PY baselines/vlm_easi.py --model Qwen/Qwen2.5-VL-7B-Instruct --mode zero --dataset 19_int --k 10 --out runs/vlm
# pilot: --limit 20; rescore an existing raw.jsonl on CPU: --score_only; code-path test: --device cpu
```

The script requires an explicit `CUDA_VISIBLE_DEVICES` and resumes from `raw.jsonl`. Output
`runs/vlm/<model>_<mode>_<dataset>[_limitN][_tag]/`: `raw.jsonl`, `results.pkl` (T = K, invalid = NaN, `ged` = NaN),
`greedy.pkl` (T = 1), `easi.csv`, `file_names.json`, `examples.json`, `prompt_example.txt`, `summary.json` (MAE,
accuracy, correlations, SD-vs-rater-SD Spearman, compliance, timing, run metadata).

## Segmentation foundation models, zero-shot (`foundation_seg.py`)

SAM 3 (`facebook/sam3`) and BiomedParse v1 (`microsoft/BiomedParse`) with their published weights, text-prompted,
predict a binary lesion mask only; they are compared on lesion segmentation and area score, not EASI. The protocol was
fixed before any test prediction (`runs/analysis/foundation_seg/PREREGISTRATION.md`).

- Each model runs in its own environment, with downloaded code kept outside the repo: SAM 3 in a venv with the package
  installed from a pinned clone; BiomedParse v1 in a conda env (Python 3.9) with the clone passed as `--code-dir`
  (default `$BIOMEDPARSE_CODE`, else `runs/external/biomedparse/code`). Checkpoints load with `torch.load(weights_only=True)`;
  run with `python -I`. Licences: SAM 3 under the SAM License (Meta; research use, attribution); BiomedParse code
  Apache-2.0, weights CC BY-NC-SA 4.0 (non-commercial).
- SAM 3: official `Sam3Processor` pipeline; lesion probability = max over kept instances, lesion ≥ 0.5.
  BiomedParse: official `interactive_infer_image`, primary prompt = the Dermoscopy target `lesion`; the K-S existence
  p-value is stored for an existence-gated secondary analysis. Prompts: `PROMPTS` (index 0 = primary).
- Datasets: `19_int`, `19_ext` (probabilities resized to the 256 × 256 frame) and `wb_holdout` (the held-out SNUBH
  photos in the whole-body frame; `full` = whole framed photo, `tiled` = native-size tiles at 50 % overlap; primary
  SAM 3 `full`, BiomedParse `tiled`). Whole-body outputs are named by anonymised IDs
  (`runs/analysis/qualitative/private_id_map.csv`, local only); the script refuses to run without them.

```bash
export HF_HUB_OFFLINE=1
$SAM3_PY -I baselines/foundation_seg.py --model sam3 --dataset 19_int                 # also 19_ext, wb_holdout
$BIOMEDPARSE_PY -I baselines/foundation_seg.py --model biomedparse --dataset 19_int
python analysis/foundation_seg_eval.py                                                # CPU -> runs/analysis/foundation_seg/
# smoke test: --device cpu --limit 2 --primary-only --out runs/results/foundation_seg/_smoke
```

Output `runs/results/foundation_seg/<model>/<dataset>/{maps/<id>.npz, meta.json}` (resumable). To add a model: an
adapter with `predict(rgb, prompts) -> {prompt: {"prob": HxW, ...}}`, entries in `PROMPTS`, `TILE`, `PRIMARY_MODE` and
`HF` of `foundation_seg.py`, and in `FOUNDATION` of `analysis/foundation_seg_eval.py`.
