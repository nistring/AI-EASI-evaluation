# Probabilistic Ordinal Segmentation for Assessing Eczema Area and Severity Index

<img src="docs/model_overview.png" width="800" alt="Model overview">

[Preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5205389)

The Eczema Area and Severity Index (EASI) is the standard score for the severity of atopic dermatitis, but dermatologists
often disagree on it. This repository contains a probabilistic deep learning model that predicts pixel-wise severity maps
of the four EASI signs (erythema, edema/papulation, excoriation, lichenification; grades 0–3) by ordinal regression in a
Hierarchical Probabilistic U-Net. The EASI and its uncertainty are derived from sampled maps, for lesion-centered images
and for whole-body photographs.

### Getting started

```
git clone https://github.com/nistring/AI-EASI-evaluation.git
pip install -r requirements.txt
```

Trained weights ([release v2.0](https://github.com/nistring/AI-EASI-evaluation/releases/tag/v2.0), three seeds per model):
[ROI model](https://github.com/nistring/AI-EASI-evaluation/releases/download/v2.0/roi_hpunet_seed0.ckpt),
[whole-body model](https://github.com/nistring/AI-EASI-evaluation/releases/download/v2.0/wb_hpunet_seed0.ckpt).

To predict on your own images, put them in `data/roi_predict/` (lesion-centered images) or `data/wb_predict/image/`
(whole-body photographs; optional masks of the same file name in `data/wb_predict/mask/`, otherwise black pixels are
treated as background) and run

```
python main.py --phase predict --cfg configs/roi_hpunet.yaml --checkpoint roi_hpunet_seed0.ckpt --devices 0 --test-dataset roi_predict --out-dir results
python main.py --phase predict --cfg configs/wb_hpunet.yaml --checkpoint wb_hpunet_seed0.ckpt --devices 0 --test-dataset wb_predict --out-dir results
```

The config must match the checkpoint. The weights of the first submitted version
([ROI](https://drive.google.com/file/d/1Nir6_lJnZyHMf2BJ1yPgAdKCL3enXIzx/view?usp=drive_link),
[whole body](https://drive.google.com/file/d/1NixHaf3K1GaJji9L6sqLsq9gQHFKY2BH/view?usp=drive_link)) use `config.yaml`
with `train.wholebody` set to `false` or `true`.

### Repository

| Path | Content |
|---|---|
| `main.py`, `model/`, `loader.py`, `utils.py`, `transforms.py` | Model, data loading, training, testing and EASI computation |
| `configs/` | Configs of the models: ROI model, two ablations, whole-body model ([README](configs/README.md)) |
| `scripts_rev/` | Training and test jobs for one GPU, pixel maps, job queue |
| `baselines/` | Two-stage pipeline, vision-language models, segmentation foundation models ([README](baselines/README.md)) |
| `analysis/`, `analysis_wb/` | Analyses behind the tables and figures of the paper ([README](analysis/README.md)) |

```bash
scripts_rev/train_test.sh screen_hpunet_fixed_pre_color_b1e-1 configs/roi_hpunet.yaml 0   # ROI model, seed 0: train and test
scripts_rev/wb_seed.sh 0                                                                   # whole-body fine-tune and tests
```

The clinical data are not public.

### Acknowledgments

This work is based on a [PyTorch implementation](https://github.com/Zerkoar/hierarchical_probabilistic_unet_pytorch) of the
[Hierarchical Probabilistic U-Net](https://arxiv.org/abs/1905.13077v1).
