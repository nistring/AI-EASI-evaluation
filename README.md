# Probabilistic Ordinal Segmentation for Assessing Eczema Area and Severity Index

<img width="1890" height="1915" alt="image" src="https://github.com/user-attachments/assets/48dc7434-cebb-4cd4-a85d-8873934500a8" />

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

Pre-trained weights of the submitted version:
[ROI model](https://drive.google.com/file/d/1Nir6_lJnZyHMf2BJ1yPgAdKCL3enXIzx/view?usp=drive_link),
[whole-body model](https://drive.google.com/file/d/1NixHaf3K1GaJji9L6sqLsq9gQHFKY2BH/view?usp=drive_link).

To predict on your own images, put them in `data/roi_predict/` (lesion-centered images) or `data/wb_predict/image/`
(whole-body photographs; optional masks of the same file name in `data/wb_predict/mask/`, otherwise black pixels are
treated as background) and run

```
python main.py --phase predict --checkpoint path_to_weights --devices 0 --test-dataset roi_predict   # or wb_predict
```

`config.yaml` is the configuration of the submitted version; set `train.wholebody` to `true` for the whole-body model
and to `false` for the ROI model.

### Repository

| Path | Content |
|---|---|
| `main.py`, `model/`, `loader.py`, `utils.py`, `transforms.py` | Model, data loading, training, testing and EASI computation |
| `configs/` | Configs of the revised models: ROI model, two ablations, whole-body model ([README](configs/README.md)) |
| `scripts_rev/` | Training and test jobs for one GPU, pixel maps, job queue |
| `baselines/` | Two-stage pipeline, vision-language models, segmentation foundation models ([README](baselines/README.md)) |
| `analysis/`, `analysis_wb/` | Analyses behind the tables and figures of the revised paper ([README](analysis/README.md)) |

```bash
scripts_rev/train_test.sh screen_hpunet_fixed_pre_color_b1e-1 configs/roi_hpunet.yaml 0   # ROI model, seed 0: train and test
scripts_rev/wb_seed.sh 0                                                                   # whole-body fine-tune and tests
```

The clinical data are not public.

### Acknowledgments

This work is based on a [PyTorch implementation](https://github.com/Zerkoar/hierarchical_probabilistic_unet_pytorch) of the
[Hierarchical Probabilistic U-Net](https://arxiv.org/abs/1905.13077v1).
