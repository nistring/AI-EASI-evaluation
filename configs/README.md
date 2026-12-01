# Configs

`config.yaml` in the repo root is the configuration of the submitted paper. The four configs here are the models of the
revision. The run folders under `runs/` keep the experiment names under which the models were trained:

| Config | Model | Run folder (`runs/logs`, `runs/results`, `runs/maps`) |
|---|---|---|
| `roi_hpunet.yaml` | **Proposed ROI model**: ordinal HPU-Net, corrected implementation (`hpunet_fixes`), ImageNet ResNet-50 encoders, Shades-of-Gray colour constancy, β 0.1, 100 epochs | `screen_hpunet_fixed_pre_color_b1e-1` |
| `roi_hpunet_softmax.yaml` | Ablation: softmax head instead of the ordinal head | `hpunet_fixed_b1e-1_softmax` |
| `roi_ordinal_unet.yaml` | Ablation: deterministic ordinal U-Net (seeds reported as an ensemble) | `ordunet_fixed_b1e-1` |
| `wb_hpunet.yaml` | **Proposed whole-body model**: fine-tune of the ROI model on ROI images, non-AD whole-body crops and SNUBH-adult whole-body photos with lesion masks, 30 epochs | `wb_hpunet_fixed_b1e-1_w1a_masks_teacher` |

Every model is trained with seeds 0–2 and reported with the final-epoch weights (`last.ckpt`) and severity rule (b).

All revision runs use 1 GPU with gradient accumulation, so that the effective batch equals the paper's 4-GPU runs:
ROI models micro-batch 8 × `accumulate_grad_batches: 8` (paper: 16 per GPU × 4 GPUs = 64 ROI images); the whole-body
fine-tune `batch_size: [6, 6]` × `accumulate_grad_batches: 4` (paper: [6, 6] per GPU × 4 GPUs). This is exact: the loss
is a batch mean, gradients are clipped once on the accumulated gradient, and the model has no Dropout and no trainable
BatchNorm (the pretrained ResNet-50 encoder keeps its BatchNorm frozen). `main.py` warns when
`ROI batch_size × --devices × accumulate_grad_batches != train.reference_effective_batch` (default 64; 24 for whole body).

```bash
scripts_rev/train_test.sh screen_hpunet_fixed_pre_color_b1e-1 configs/roi_hpunet.yaml 0   # ROI: train, test 19_int / 19_ext
scripts_rev/wb_seed.sh 0                                                                   # whole body: fine-tune + tests
```

Always test with the run's own config (`--cfg <run>/config.yaml`).

## Splits (`configs/splits/`, gitignored)

The lists contain hospital numbers, so the directory is gitignored and stays local. Regenerate it with
`python scripts_rev/make_splits.py` (deterministic; patient group = run of consecutive hospital numbers):

| File | Content |
|---|---|
| `20_ext_whole_test.txt` | 4 patient groups / 125 photos: the patients of the whole-body test photos in `selected/` |
| `20_ext_whole_holdout.txt` | 4 further patient groups / 82 photos (random, seed 0): held-out lesion-segmentation test set |
| `20_ext_whole_train.txt` | the remaining 9 patient groups / 146 photos: whole-body lesion training source |
| `20_ext_whole_selected.txt` | the 36 `selected/` test photos that also have pixel masks in `whole/` |
| `21_ext_child_test.txt` | all 944 pediatric photos (test only) |

`scripts_rev/pediatric_test.sh` adds `21_ext_child_part{0..3}.txt` (patient-grouped quarters) on first use.

## Optional keys (absent = paper behaviour)

| Key | Default | Effect |
|---|---|---|
| `train.accumulate_grad_batches` | 1 | Lightning gradient accumulation |
| `train.reference_effective_batch` | 64 (24 if `wholebody`) | Only for the effective-batch warning |
| `train.val_prior_samples` | 0 | > 0: also validate with this many prior samples (as at test time) and log `val_prior_mae` / `val_prior_sd` |
| `train.monitor` | `val_loss` | Metric of the best-validation checkpoint (`last.ckpt` is always saved and is the one reported) |
| `train.color_jitter` | `default` | `brightness_contrast`: training ColorJitter keeps only brightness/contrast 0.2 (no saturation/hue) |
| `color_constancy` (top level) | None | `shades_of_gray`: Shades of Gray (p = 6) on non-background pixels, applied at load time in every dataset path (train, tune, test, predict) |
| `train.warmup_steps`, `train.warmup_start_factor` | 0, 0.01 | > 0: per-step linear warmup from `start_factor`·lr to lr, combined with `gamma ** epoch` (0 = original per-epoch StepLR) |
| `train.skip_nonfinite_grad` | False | Zero all gradients of an optimizer step that has a NaN/inf gradient (logged as `skipped_nonfinite_steps`) |
| `train.wb_lesion_source` | None | Whole-body fine-tune: `masks_teacher` adds `loader.WholeBodyLesionTrainDataset` (SNUBH-adult `20_ext_whole_train` photos, 10 random crops each) as a third train loader (`masks_rater3`: the photo-level grades of the single rater instead of the ROI model's grade maps) |
| `train.wb_lesion_fraction` | 0.5 | Share of the per-GPU whole-body micro-batch `batch_size[1]` taken by the lesion source |
| `train.wb_lesion_num_workers` | `num_workers` | DataLoader workers of the lesion source |
| `train.wb_teacher_maps`, `train.wb_teacher_rule` | None, `lesion_conditional` | `masks_teacher`: directory of `<stem>.npz` grade maps of the ROI model (`scripts_rev/make_teacher_maps.py`); rule of `loader.teacher_grade_map` (lesion mask = where, the ROI model's lesion-conditional grade = how severe) |
| `train.label_agg` | None | `consensus`: union of the 2 masks × per-sign median of the 5 grades (roi_train train/tune only; test sets keep all labels) |
| `model.ablation_study` | `{}` | `deterministic_model`, `without_ordinal_regression` (False when absent); `encoder` (None = the paper's encoder; `resnet50_imagenet` = ImageNet-1k ResNet-50 prior/posterior encoders with frozen BatchNorm and 1×1 projections onto the original 9 levels, `model/pretrained_encoder.py`); `hpunet_fixes` (corrected implementation: reparameterised posterior samples, KL(q‖p) summed over latent channels and space, z concatenated with the full decoder features); `nan_safe_dice` (a (sample, sign) Dice term that would be 0/0 counts as Dice 0; identical otherwise) |
| `test.severity_mode` | `paper` | `lesion_mean` = **rule (b)** (reported): per sample, severity = mean grade over that sample's own lesional pixels (bounded 0–3), EASI = area score × severity per sample. `paper` = the submitted rule (mean grade over all pixels ÷ sample-averaged lesion fraction) |
| `test.severity_round` | None | With `lesion_mean`: round severities to this step (0.5 for rule (c)) |
| `test.area_mode` | `continuous` | `discrete`: clinical EASI area bins (0: <1 %, 1: 1–<10 %, …, 6: ≥ 90 %) for predictions and GT. Rule (c) = `lesion_mean` + `severity_round: 0.5` + `discrete` |
| `test.lesion_threshold` | 2 | Pixel is lesional if the sum of its 4 sign grades ≥ this (paper: sum > 1) |
| `test.save_vis` | True | False: skip the per-image prediction-vs-GT overlay JPGs |
| `test.save_maps` | False | Per image `maps/<stem>.npz`: `lesion_prob`, `grade_mean`, `gt_lesion` (float16), per-sample `area`, `severity`, `easi`, `area_frac` |
| `test.ged_lesion` | True | Lesion-only GED (binary maps) stored as `ged_lesion` in `results.pkl` (ROI only) |
| `test.wb_mc_chunk` | None | Whole-body inference in chunks of this many MC samples (multiple of 8): same estimator, less memory, different RNG order. Used for the large `20_ext_whole` / `21_ext_child` photos |
| `test.patch_size_multiplier` | 1.5 | Whole-body test scale (photo pixels per model pixel; patch side = 256 × this) |

Override a key without editing a config: `python main.py ... --set test.severity_mode=lesion_mean --set test.save_vis=false`
(repeatable; the value is parsed as YAML). With `--set`, the overridden config is what gets written as `config.yaml`
next to the outputs.
