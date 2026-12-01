# Analysis scripts

CPU-only analyses of the saved test outputs: they produce every number, table and figure of the revised paper. Run them
from the repo root with the atopy env; outputs go under `runs/analysis/` (gitignored). Inputs come through the local links
`paper_runs` (the submitted paper's `lightning_logs/`), `paper_results` (its `results/`), `runs` (revision runs) and `data/`.

Run folders keep the names under which the models were trained (`configs/README.md`): proposed ROI model
`screen_hpunet_fixed_pre_color_b1e-1`, softmax ablation `hpunet_fixed_b1e-1_softmax`, deterministic ablation
`ordunet_fixed_b1e-1`, proposed whole-body model `wb_hpunet_fixed_b1e-1_w1a_masks_teacher`, two-stage pipeline
`two_stage_color` / `two_stage_color_wb`, submitted models `retest/paper/0.0_version_*` and `wb_paper_ref/0.0_whole_v0`.

## What feeds what

| Paper item | Script | Output (`runs/analysis/`) |
|---|---|---|
| Tables 2, 3 (ROI accuracy and variability); Suppl. Table S2a (VLMs), S4 (variability by component) | `analysis/final_tables.py` | `final/rows_final.csv`, `final/supp_per_component_rho.csv` |
| Paired differences, proposed − two-stage (text; Tables 5, 6) | `analysis/paired_differences.py` | `paired/paired_differences.csv` |
| Suppl. Table S1 (lesion threshold, clinical bins) | `analysis/thr_sens_table.py` | `thr_sens/` |
| Suppl. Table S5 (ordinal structure of the grade maps) | `analysis/pixel_analysis.py` | `pixel/D9_structure_summary.csv` |
| Table 4 (whole-body agreement), Fig. 4 | `analysis_wb/wb_eval.py`, `analysis_wb/two_stage_wb_eval.py`, `analysis_wb/expert_sd.py`, `analysis/wb_icc_matrix.py` | `wb/`, `two_stage_wb/`, `revision_figs/Fig4_WB_icc_matrix.*` |
| Under-scoring of the whole-body model (Discussion) | `analysis_wb/wb_underscoring.py` | `wb/underscoring.txt` |
| Table 5 (lesion segmentation, held-out photographs) | `analysis_wb/two_stage_wb_eval.py` → `analysis/paper_tables.py` | `paper_tables/wb_pixel.csv` |
| Table 6 (pediatric set) | `analysis_wb/pediatric_eval.py` → `analysis/paper_tables.py` | `paper_tables/pediatric.csv` |
| Suppl. Table S2b (VLM prompt variants) | `analysis/paper_tables.py` (from `runs/vlm/*/summary.json`) | `paper_tables/vlm_prompts.csv` |
| Suppl. Table S3 (segmentation foundation models) | `analysis/foundation_seg_eval.py` → `analysis/paper_tables.py` | `paper_tables/foundation_{roi,wb}.csv` |
| Figs. 2, 3, S1 (ROI examples, entropy, failure cases) | `analysis/qualitative_figures.py` | `revision_figs/` |
| Fig. 5 (whole-body examples) | `analysis/wb_qualitative.py` | `revision_figs/Fig5_WB_examples.*` |
| Fig. S2 and the anatomical-site review | `analysis_wb/site_review/` | `site_review/`, `revision_figs/FigS2_wb_error_by_site.*` |

## Order

GPU outputs first (`CLAUDE.md`, `baselines/README.md`): `scripts_rev/train_test.sh` (ROI results), `scripts_rev/save_maps.py`
and `two_stage_maps.py` (pixel maps, pooled GED), `scripts_rev/retest.sh` (submitted models with rule (b) / (c)),
`scripts_rev/wb_seed.sh` and `pediatric_test.sh` (whole body), the baselines, and the lesion-threshold re-tests
(`main.py --phase test --set test.lesion_threshold={1,3}` into `runs/results/thr_sens/`). Then:

```bash
# ROI
python analysis/final_tables.py                 # -> runs/analysis/final/        (2 min)
python analysis/thr_sens_table.py               # -> runs/analysis/thr_sens/
python analysis/pixel_analysis.py --out runs/analysis/pixel --workers 6 --maps ...   # full command: docstring
python analysis/qualitative_figures.py          # -> runs/analysis/revision_figs/ (Figs. 2, 3, S1)
# whole body
python analysis_wb/wb_eval.py                   # -> runs/analysis/wb/
python analysis_wb/two_stage_wb_eval.py         # -> runs/analysis/two_stage_wb/
python analysis_wb/expert_sd.py                 # dermatologists' SD per region -> runs/analysis/wb/expert_sd.csv
python analysis_wb/wb_underscoring.py           # -> runs/analysis/wb/underscoring.txt
python analysis_wb/pediatric_eval.py            # -> runs/analysis/pediatric/
python analysis/foundation_seg_eval.py          # -> runs/analysis/foundation_seg/
python analysis/wb_icc_matrix.py                # Fig. 4
python analysis/wb_qualitative.py [--exclude WBxx ...]   # Fig. 5 (IDs of hand-excluded photos: local build scripts)
python analysis_wb/site_review/site_review.py   # silhouettes and per-photo statistics -> runs/analysis/site_review/
python analysis_wb/site_review/site_figure.py runs/analysis/revision_figs   # Fig. S2
# after the above
python analysis/paired_differences.py           # -> runs/analysis/paired/
python analysis/paper_tables.py                 # -> runs/analysis/paper_tables/
```

## Scripts

- **`common.py`**: shared constants, `load_roi`, metrics (`summarise`, `energy_distance`, `spearman_last`) and plot helpers.
  **`load_roi` needs `paper_runs`**: it takes the ground truth and the image order of the ROI test sets from the submitted
  paper's test outputs `paper_runs/{0.0,0.0_no_ordinal_reg,0.0_deterministic,0.0_both}/version_*/results/{19_int,19_ext}/`
  and asserts that every run has the same ground truth and order.
- **`final_tables.py`**: one row per model and test set: MAE of the mean image-level score per sign term and in total
  (against the mean of the 10 annotations), Spearman ρ of the predictive SD vs the SD of the 10 annotated scores, coverage
  of the annotated scores by the 2.5–97.5 % predictive interval, energy distance, pixel GED (from `runs/maps/<name>/<ds>/ged.csv`).
  Probabilistic models pooled over seeds, deterministic ones as deep ensembles, plus single-run mean ± SD; 95 % CIs from
  2,000 image-bootstrap resamples that are drawn once per test set and shared by all models. Every loaded `results.pkl`
  must be NaN-free.
- **`paired_differences.py`**: paired bootstrap of proposed − two-stage: ROI MAE (ResNet-50 and ViT-S/16 pipelines with
  one segmenter per rater), pediatric Spearman ρ and Dice (patient-cluster bootstrap), whole-body held-out Dice.
- **`thr_sens_table.py`**: lesion thresholds 1 / 2 / 3 (GPU re-tests in `runs/results/thr_sens/`) and severity rule (c)
  (derived on the CPU from the stored rule-(b) samples and checked against the GPU rule-(c) re-test of the submitted
  model), with `final_tables.py`'s metrics and bootstrap resamples (threshold 2 reproduces its main row).
- **`pixel_analysis.py`**: from the per-pixel maps (`--maps "label=dir/{ds}"`): non-ordinal transitions, components and
  roughness of single sampled maps (D9, Suppl. Table S5); also uncertainty vs distance to the lesion boundary (D8) and
  pixel calibration against the empirical rater distribution (D11).
- **`qualitative_figures.py`**: Figs. 2, 3 and S1 from the saved maps with a fixed image-selection rule (docstring).
- **`analysis_wb/wb_eval.py`**: model-derived EASI vs the three whole-body dermatologists (`paper_results/Results_expert+AI.xlsx`;
  raters anonymised E1–E3 by sheet position). Photo, region and patient level (every patient must have all of its photos):
  ICC(2,1), MAE, correlations for each dermatologist and for mean references; pixel Dice / precision / recall /
  false-positive fraction on the `20_ext_whole` held-out and selected photos.
- **`analysis_wb/two_stage_wb_eval.py`**: runs `wb_eval` on the proposed model, the whole-body two-stage pipeline and the
  submitted model and writes one comparison (`wb_agreement.csv`, `wb_pixel_summary.csv`, `wb_pixel_photo.csv`).
- **`analysis_wb/pediatric_eval.py`**: `21_ext_child` (single-rater grades, lesion/skin masks): image- and patient-level
  correlation with patient-cluster bootstrap CIs, MAE, pixel metrics.
- **`analysis_wb/wb_underscoring.py`**, **`expert_sd.py`**: area-score vs severity decomposition of the whole-body bias and
  rank agreement between dermatologists and model; SD of the three dermatologists per region.
- **`foundation_seg_eval.py`**: SAM 3 / BiomedParse vs the proposed model and the two-stage segmenters (ROI Dice against
  the union of the two rater masks and area score; whole-body pixel metrics on the held-out photos), following the protocol
  fixed beforehand in `runs/analysis/foundation_seg/PREREGISTRATION.md`.
- **`wb_icc_matrix.py`**, **`wb_qualitative.py`**: Fig. 4 (pairwise ICC matrices) and Fig. 5 (held-out whole-body examples;
  photos are anonymised as WB01…, the ID map `private_id_map.csv` stays in the output folder).
- **`analysis_wb/site_review/`**: review of whole-body segmentation errors by anatomical site from silhouettes only (no
  photograph is read): `site_review.py` (per-photo statistics, silhouette sheets) and `site_figure.py` (Fig. S2). The hand
  annotations of the visible sites per anonymised photo are patient-level data and stay in `runs/analysis/site_review/`.
- **`paper_tables.py`**: re-formats the outputs above (no recomputation) into the CSVs that the document builders read:
  `wb_pixel`, `pediatric`, `vlm_prompts`, `foundation_roi`, `foundation_wb`, `lesion_threshold`.

## Conventions

- Mean ± SD over runs uses ddof = 1; SDs over samples or raters use ddof = 0.
- `gt_easi` combo index = `a*5+s` (mask rater a, grade rater s), as in `main.py`.
- The energy distance is the unbiased U-statistic form: within-sample terms exclude the diagonal.
- Outputs that contain hospital numbers or patient IDs (`private_id_map.csv`, per-photo files) stay under `runs/`
  (gitignored) and must never be committed.
