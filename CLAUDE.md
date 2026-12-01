# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Research code for the manuscript *"Probabilistic Ordinal Segmentation for Assessing Eczema Area and Severity Index"*. Manuscript drafts and related working notes live only locally in `menuscript/`. It is gitignored and must never be committed or pushed: the GitHub repo is public. Never put hospital numbers, patient IDs or rater names into tracked files or commit messages.

A Hierarchical Probabilistic U-Net (HPU-Net) predicts four pixel-wise severity maps (erythema, edema/papulation(induration), excoriation, lichenification; grades 0–3) through pixel-wise ordinal logistic regression. EASI is never a training target: it is derived at inference time from T = `test.mc_n` Monte-Carlo samples.

## Environment

- Conda env `atopy` (Python 3.12.0, torch 2.6.0+cu118, lightning 2.2.3, timm, pingouin): `conda activate atopy`.
- Internet access is available. Pretrained weights are cached in `~/.cache/torch/hub/checkpoints` (ResNet-18/34/50, EfficientNet-b0–b4, MiT-b0–b2); HF models in the default HF cache.
- There is no test suite, linter, or build step.
- Hardware: 4× RTX A6000 (48 GB), shared with other users — check `nvidia-smi` before launching; usually only 1–2 GPUs are free.

## Commands

Run everything from the repo root: dataset paths in `loader.py` are relative (e.g. `data/'19/...`, note the apostrophe in the directory names).

```bash
# Train (paper style: writes lightning_logs/version_N/; config.yaml is copied there after fit)
python main.py --phase train --devices 4 --cfg config.yaml
# Revision style: 1 GPU, runs/logs/<exp>/seed<k>/
python main.py --phase train --devices 1 --cfg configs/roi_hpunet.yaml --exp-name screen_hpunet_fixed_pre_color_b1e-1 --seed 0 --log-dir runs/logs

# Test a checkpoint on a named dataset (see Datasets)
python main.py --phase test --checkpoint lightning_logs/0.0/version_0/checkpoints/epoch=195-step=4704.ckpt \
    --devices 0 --test-dataset 19_int --cfg lightning_logs/0.0/version_0/config.yaml
python main.py --phase test ... --test-dataset 20_ext_whole --test-split holdout --out-dir runs/results/X --exp-name Y \
    --set test.severity_mode=lesion_mean --set test.save_vis=false

# Predict on unlabeled images in data/roi_predict or data/wb_predict/{image,mask} -> results/images/
python main.py --phase predict --checkpoint <ckpt> --devices 0 --test-dataset wb_predict

# Statistics/figures from results.pkl (edit `root_dir` at the bottom first — CLI args are ignored)
python stat/analyze.py
```

`main.py` flags added in the revision (all optional; without them the behaviour is the original):
`--seed` (`pl.seed_everything`), `--log-dir` / `--exp-name` (train: `<log-dir>/<exp-name>/seed<seed>/`), `--out-dir` (test/predict outputs → `<out-dir>/<exp-name or dataset>/`, plus `config.yaml`/`args.yaml`), `--test-split` (`configs/splits/<dataset>_<split>.txt`), `--set KEY=VALUE` (repeatable config override, YAML-parsed; the overridden config is what gets saved), `--fast-dev-run N`.

Gotchas:
- `--devices` means a GPU **count** for `train` but a GPU **index** for `test`/`predict` (`pl.Trainer(devices=[args.devices])`).
- `main.py` sets `CUDA_VISIBLE_DEVICES` to `0,1,2,3` only if it is unset (`setdefault`), so a shell/dispatcher can pin GPUs.
- Pass the run's own `config.yaml` with `--cfg` when testing: the model/ablation settings come from the config, not from the checkpoint.
- `predict` branches on `cfg.train.wholebody`, so the config must match the checkpoint type (ROI vs whole-body).
- `test.mc_n` must be divisible by 8 for whole-body inference (8 test-time orientations).
- Without `--out-dir`, test outputs go to `<version_dir>/results/<test-dataset>/` (`results.pkl`, `easi.csv`, prediction-vs-GT overlay JPGs). The path is derived from the global `args.checkpoint` inside `LitModel`.
- `--seed` seeds weight initialisation, data order and augmentation only: `LitModel.on_test_start` resets torch/numpy to seed 0, so test-time sampling does not depend on it. The paper's runs were unseeded.
- Reporting rule of the revision: final-epoch weights (`last.ckpt`), severity rule (b). `train_test.sh` also tests the best-val checkpoint (`<ds>/` = best, `<ds>_last/` = last).

## Revision workflow (`scripts_rev/`, `configs/`, `baselines/`, `analysis/`, `analysis_wb/`)

The repo holds only what produces the revised paper. Screening runs, the original-implementation models, the Probabilistic U-Net and consensus U-Net baselines and the dropped analyses (label noise, quality gate, severity aggregation, Bland–Altman, learning curves) were removed.

- Configs (`configs/README.md`, every optional key): `roi_hpunet.yaml` (proposed ROI model: corrected HPU-Net, β 0.1, ImageNet ResNet-50 encoders, Shades-of-Gray colour constancy, 100 epochs), `roi_hpunet_softmax.yaml` and `roi_ordinal_unet.yaml` (ablations), `wb_hpunet.yaml` (proposed whole-body model, 30 epochs). Seeds 0–2. **Run folders keep their training-time names**: `screen_hpunet_fixed_pre_color_b1e-1`, `hpunet_fixed_b1e-1_softmax`, `ordunet_fixed_b1e-1`, `wb_hpunet_fixed_b1e-1_w1a_masks_teacher`; the analysis scripts refer to these names.
- `scripts_rev/dispatch.py runs/queue/main.queue`: GPU job queue (`mem=<GB> | <command>` per line, at most one job per free GPU, sets `CUDA_VISIBLE_DEVICES`; status/logs in `runs/queue/`). Jobs: `train_test.sh EXP CFG SEED` (ROI train + test 19_int/19_ext), `wb_seed.sh SEED` (grade maps of the ROI model via `make_teacher_maps.py`, then `wb_train_test.sh` = whole-body fine-tune + `wb_test.sh`), `retest.sh OUT RUN_DIR...` (re-test with rules b/c; used for the submitted models), `pediatric_test.sh`, `save_maps.py` / `two_stage_maps.py` (pixel maps, pooled GED), `two_stage_seed.sh SEED` (two-stage baseline). The shell scripts use `PY=${PY:-python}`.
- 1-GPU protocol: ROI micro-batch 8 × `accumulate_grad_batches` 8 (= paper 16 × 4 GPUs); whole-body `[6, 6]` × 4.
- `configs/splits/` is gitignored (hospital numbers) and regenerated by `python scripts_rev/make_splits.py`.
- Baselines (`baselines/README.md`): two-stage pipeline with one segmenter per mask rater, local VLMs, zero-shot SAM 3 / BiomedParse.
- CPU analyses (`analysis/README.md` maps every table and figure to its script). The bootstrap resamples of `analysis/final_tables.py` are drawn once per test set and shared by all models, so adding or removing a model does not change the other rows. Whole-body reference = mean of the three dermatologists.
- The manuscript, supplement, response letter and their build scripts are local only (`menuscript/revision_ieee_access/`, see its README); the builders read `runs/analysis/`.

## Local-only directories (gitignored)

`lightning_logs/`, `results/`, `figure/`, `stat/`, `scripts/` exist only in the main checkout, not in fresh clones or worktrees. `data/` is huge and mostly untracked. Never delete them. Worktrees use symlinks: `paper_runs` → the main checkout's `lightning_logs/`, `paper_results` → its `results/`, `runs` → the revision-run directory outside the repo (`logs/`, `results/`, `maps/`, `analysis/`, `queue/`, `baselines/`, `vlm/`, `envs/`, `external/`; `_not_in_paper/` holds the outputs of experiments that are not reported), and `data/'19`, `data/'20 …`, `data/'21 …` → the main checkout's data.

- `scripts/*.sh`: the loops actually used for the paper (multi-seed training, testing every checkpoint, predicting).
- `stat/analyze.py`: per-version regression plots + PCC/MAE/Spearman/GED → `<version>/figure/<dataset>/` and `<root_dir_name>_statistics.csv`. `stat/temp.py` aggregates mean/std over seeds; `stat/temp2.py` builds `results/Results_AI.xlsx` from `easi.csv`; `stat/temp3.py` aggregates whole-body photos into regions and computes ICCs against the three dermatologists in `results/Results_expert+AI.xlsx` (one sheet per rater, Korean sheet/column names).
- `lightning_logs/` folder name = experiment id: `0.0` ordinal HPU-Net (the main model) · `0.0_no_ordinal_reg` HPU-Net with softmax · `0.0_deterministic` ordinal U-Net · `0.0_both` plain U-Net · `0.2`–`1.0` class-imbalance-weight sweep (not in the paper) · `0.0_whole` whole-body fine-tune (single run). Each ROI experiment has 5 unseeded runs (`version_*`). Stat scripts reference `lightning_logs/0.0_wb_new` (5 whole-body runs), which is not in this checkout.

## Architecture

**Config (`config.yaml`)** has one active `train` block; the ROI and whole-body settings differ (the alternative is kept as a comment). `train.wholebody: True` switches the data module to a `CombinedLoader` of ROI images plus non-AD whole-body patches (plus, with `train.wb_lesion_source`, SNUBH-adult lesion photos), and `batch_size` becomes a list `[roi, wb]`. Variants are selected with `model.ablation_study.deterministic_model` (prior uses latent means, no KL term → "U-Net"), `model.ablation_study.without_ordinal_regression` (4×4-channel softmax head instead of cumulative-logit ordinal output) and `model.ablation_study.encoder: resnet50_imagenet` (pretrained encoder, below). `model.imbalance` mixes in the class weights (0.0 in the paper, so the weights are unused).

**Multi-rater labels (`loader.ROIDataset` + `LitModel.forward_step`).** Each ROI image has 2 binary lesion masks (2 labeller subfolders) and 5 dermatologists' sign grades (`meta_result.pkl` `annotations[:, :4]` → shape (5, 4)). `forward_step` broadcasts mask × grade into 10 label maps and repeats the image 10×, so the effective batch is 10× the loader batch. Non-AD whole-body images (`WholeBodyTrainDataset`, `CustomCrop`) contribute 10 random crops each with all-zero labels; `WholeBodyLesionTrainDataset` crops carry one lesion mask × grade combination each.

**Model (`model/model.py`).** `HierarchicalProbUNet` = prior and posterior `_HierarchicalCore` (9-level residual U-Net encoder, base width 24, 4 latent scales with 1 channel each) + `_StitchingDecoder` (`f_comb`), with 4 output channels (one per sign) passed through `log_cumulative` (model_utils) using learnable `cutpoints`. The cutpoints are stored divided by `alpha` = 100 and multiplied back in use, which gives them an effective 100× learning rate. Loss = Dice over (sign × grade) + `beta`·KL. β is constant in the code (there is no per-epoch annealing). `hpunet_fixes: True` (revision) switches to the corrected implementation: reparameterised posterior samples, KL(q‖p) summed over latent channels and space, z concatenated with the full decoder features. `encoder: resnet50_imagenet` (`model/pretrained_encoder.py`) replaces both encoders by an ImageNet ResNet-50 with 1×1 projections onto the same 9 feature maps; its BatchNorm is frozen. The paper model has **no BatchNorm or Dropout** and the pretrained one only frozen BatchNorm, so `sync_batchnorm` is a no-op and gradient accumulation on fewer GPUs reproduces multi-GPU DDP exactly (e.g. micro-batch 8 × `accumulate_grad_batches` 8 on 1 GPU = 16 per GPU × 4 GPUs). `sample()` returns per-pixel class probabilities of shape (B, mc_n, C, H, W, 4).

**EASI computation (`utils.cal_EASI`, `utils.area2score`).** A pixel is lesional when the sum of its predicted grades over the 4 signs is ≥ `test.lesion_threshold` (default 2, i.e. the paper's > 1). The area score is the continuous piecewise-linear `area2score` (not the clinical integer bins; `test.area_mode: discrete` gives the bins). Severity rules (`test.severity_mode`):
- `paper` (default, published): sign severity = mean grade over all pixels ÷ sample-averaged lesion fraction (can exceed 3); per-sample EASI uses the area score of the **sample-mean** area.
- rule (b), `lesion_mean` (**reported in the revision**): per sample, severity = mean grade over that sample's own lesional pixels (0–3), EASI_t = area score(area_t) × severity_t.
- rule (c) (sensitivity): rule (b) + `test.severity_round: 0.5` + `test.area_mode: discrete`.
ROI ground-truth area also goes through `area2score` (applied to the mask fractions).

**Whole-body inference (`LitModel.inference_wholebody`, `loader.WholeBodyTestDataset`).** Mask the background → crop to the mask's bounding box → rescale by 256/384 → pad → 256×256 patches with **stride** `test.step` = 96 → 8 orientations (4 rotations × flip) × `mc_n/8` latent samples → weight the probabilities with a 2D cosine window and normalise by the summed window → unpad/mask → argmax. Samples are drawn independently per patch. `test.wb_mc_chunk` does the same in chunks of MC samples (less memory, different RNG order). Per-photo EASI (`easi.csv`) is aggregated into regions/total offline (`stat/temp3.py`, `analysis_wb/wb_eval.py`: HN = (3·front + rear)/4, then region weights).

**`results.pkl` layout** (ROI): `gt_area` (B, 2), `gt_severity` (B, 5, 4), `gt_easi` (B, 10, 4), `area` (B, T), `severity`/`easi` (B, T, 4), `ged` (B,). Added in the revision: `ged_lesion` (B,; NaN for whole-body), `area_frac` (B, T), `gt_area_frac`, `file_names`, `lesion_threshold`, `area_mode`. Most re-analyses can be run from these files without a GPU.

**Datasets (`loader.get_dataset`)**: `roi_train` (SNUH `train.txt`, 80/20 train/tune split with `random_state=42`), `wb_train` (`'20 Int.` NL images), `wb_lesion_train` (SNUBH-adult `whole/` photos of `20_ext_whole_train` with `labels/lesion_area` masks), `19_int` (`test.txt`), `19_ext` (SNUBH), `20_int` / `20_ext` (whole-body AD; GT from `meta_result.pkl`, no pixel labels), `20_ext_whole` (`'20 Ext. (SNUBH-adult)/whole`, pixel lesion/skin masks, single-rater grades; splits `test` / `holdout` / `selected` / `train`), `21_ext_child` (`'21 Ext. (SNUBH-child)`, 944 pediatric photos, single-rater grades plus lesion/skin masks; split `test` or `part0`–`part3`), `roi_predict`, `wb_predict`.
