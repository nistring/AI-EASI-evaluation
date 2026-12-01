import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.utilities.combined_loader import CombinedLoader

from argparse import ArgumentParser
import os
import cv2
import numpy as np
from datetime import datetime
import shutil
import pickle
import scipy.signal
import pandas as pd
import yaml

from loader import get_dataset, PATCH_SIZE_MULTIPLIER
from model.model import HierarchicalProbUNet
from utils import *


class AtopyDataModule(pl.LightningDataModule):
    def __init__(self, cfg, test_dataset, test_split=None):
        super().__init__()
        self.cfg = cfg
        self.test_dataset = test_dataset
        self.test_split = test_split

    def setup(self, stage):
        # Colour options (absent = paper): training ColorJitter variant; colour constancy for every dataset path.
        color = dict(color_jitter=self.cfg.train.get("color_jitter", "default"), color_constancy=self.cfg.get("color_constancy", None))
        # label_agg (None | "consensus") only affects the roi_train train/tune splits; test sets keep all labels.
        self.roi_train, self.roi_val = get_dataset(
            "roi_train", wholebody=self.cfg.train.wholebody, label_agg=self.cfg.train.get("label_agg", None), **color
        )
        if self.cfg.train.wholebody:
            self.wb_train, self.wb_val = get_dataset("wb_train", **color)
        else:
            self.wb_train, self.wb_val = None, None
        # Revision W1 (absent = paper): an extra WB lesion source (SNUBH-adult train patients, lesion masks x grades)
        # that takes train.wb_lesion_fraction of the per-GPU WB micro-batch; validation is unchanged (ROI + non-AD).
        self.wb_lesion_train = None
        lesion_source = self.cfg.train.get("wb_lesion_source", None)
        if self.cfg.train.wholebody and lesion_source:
            self.wb_lesion_train = get_dataset(
                "wb_lesion_train",
                **color,
                lesion_source=lesion_source,
                teacher_dir=self.cfg.train.get("wb_teacher_maps", None),
                teacher_rule=self.cfg.train.get("wb_teacher_rule", "lesion_conditional"),
                lesion_threshold=self.cfg.test.get("lesion_threshold", 2),
            )

        self.test = get_dataset(
            self.test_dataset,
            **color,
            step_size=self.cfg.test.step,
            split=self.test_split,
            patch_size_multiplier=self.cfg.test.get("patch_size_multiplier", PATCH_SIZE_MULTIPLIER),
        )

    def wb_batch_split(self):
        """(non-AD, lesion-source) per-GPU WB micro-batch sizes; the WB total batch_size[1] is unchanged."""
        n_wb = self.cfg.train.batch_size[1]
        n_les = int(round(n_wb * self.cfg.train.get("wb_lesion_fraction", 0.5)))
        assert 0 < n_les < n_wb, f"wb_lesion_fraction gives {n_les} of {n_wb} WB images per micro-batch"
        return n_wb - n_les, n_les

    def train_dataloader(self):
        if self.cfg.train.wholebody and self.wb_lesion_train is not None:
            n_nonad, n_les = self.wb_batch_split()
            loader = lambda ds, bs, nw: DataLoader(ds, batch_size=bs, num_workers=nw, pin_memory=True, shuffle=True)
            nw = self.cfg.num_workers
            nw_les = self.cfg.train.get("wb_lesion_num_workers", nw)  # the large SNUBH photos are CPU-heavy
            return CombinedLoader(
                [loader(self.roi_train, self.cfg.train.batch_size[0], nw), loader(self.wb_train, n_nonad, nw),
                 loader(self.wb_lesion_train, n_les, nw_les)],
                "max_size_cycle",
            )
        if self.cfg.train.wholebody:
            return CombinedLoader(
                [
                    DataLoader(
                        self.roi_train,
                        batch_size=self.cfg.train.batch_size[0],
                        num_workers=self.cfg.num_workers,
                        pin_memory=True,
                        shuffle=True,
                    ),
                    DataLoader(
                        self.wb_train,
                        batch_size=self.cfg.train.batch_size[1],
                        num_workers=self.cfg.num_workers,
                        pin_memory=True,
                        shuffle=True,
                    ),
                ],
                "max_size_cycle",
            )
        else:
            return DataLoader(
                self.roi_train,
                batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.num_workers,
                pin_memory=True,
                shuffle=True,
            )

    def val_dataloader(self):
        if self.cfg.train.wholebody:
            return CombinedLoader(
                [
                    DataLoader(
                        self.roi_val,
                        batch_size=self.cfg.train.batch_size[0],
                        num_workers=self.cfg.num_workers,
                        pin_memory=True,
                    ),
                    DataLoader(
                        self.wb_val,
                        batch_size=self.cfg.train.batch_size[1],
                        num_workers=self.cfg.num_workers,
                        pin_memory=True,
                    ),
                ],
                "max_size_cycle",
            )
        else:
            return DataLoader(
                self.roi_val,
                batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.num_workers,
                pin_memory=True,
            )

    def test_dataloader(self):
        return DataLoader(
            self.test,
            batch_size=self.cfg.test.batch_size,
            num_workers=self.cfg.num_workers,
            pin_memory=False,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.test,
            batch_size=self.cfg.test.batch_size,
            num_workers=self.cfg.num_workers,
            pin_memory=False,
        )


class LitModel(pl.LightningModule):
    def __init__(self, model, cfg, exp_name=None):
        super().__init__()

        self.model = model
        self.cfg = cfg
        self.mc_n = cfg.test.mc_n
        self.exp_name = exp_name
        self.cfg.exp_date = datetime.today().strftime("%Y-%m-%d %H:%M:%S")
        self.step = self.cfg.test.step
        self.results_dir = None  # None: <checkpoint version dir>/results/<exp_name> (original behaviour)

        # EASI options (absent = paper behaviour)
        self.lesion_threshold = self.cfg.test.get("lesion_threshold", 2)
        self.area_mode = self.cfg.test.get("area_mode", "continuous")
        self.easi_kw = dict(
            lesion_threshold=self.lesion_threshold,
            area_mode=self.area_mode,
            severity_mode=self.cfg.test.get("severity_mode", "paper"),  # "lesion_mean" = bounded EASI severity (rule b)
            severity_round=self.cfg.test.get("severity_round", None),
        )

        # 2D cosine window function for smooth joining
        wind = scipy.signal.windows.get_window("cosine", 256)
        wind = wind / np.average(wind)
        wind = np.expand_dims(wind, 1)
        wind = wind * wind.T
        self.window = torch.from_numpy(wind).unsqueeze(-1)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.train.lr,
        )
        warmup_steps = int(self.cfg.train.get("warmup_steps", 0))
        if warmup_steps <= 0:  # original schedule (paper): StepLR, stepped once per epoch
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=self.cfg.train.gamma)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

        # Linear warmup from start_factor*lr to lr over `warmup_steps` optimizer steps, combined with the same
        # per-epoch exponential decay (gamma ** epoch). A fresh AdamW (e.g. when fine-tuning from a checkpoint) moves
        # every parameter by ~lr per step regardless of gradient scale; warming up avoids early catastrophic updates.
        start = float(self.cfg.train.get("warmup_start_factor", 0.01))
        gamma = float(self.cfg.train.gamma)
        steps_per_epoch = max(1, int(self.trainer.estimated_stepping_batches) // int(self.trainer.max_epochs))

        def lr_factor(step):
            warm = start + (1.0 - start) * min(1.0, step / warmup_steps)
            return warm * gamma ** (step // steps_per_epoch)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}

    def on_train_start(self):
        """
        This method is called at the beginning of the training process.
        It logs the hyperparameters used for training.
        """
        self.logger.log_hyperparams(dict(self.cfg.train))

    def on_before_optimizer_step(self, optimizer):
        """train.skip_nonfinite_grad (absent/False = original): if any gradient is NaN/inf (checked before clipping),
        zero all gradients so this optimizer step cannot write NaN into the weights (under bf16 there is no GradScaler
        to skip such steps; clip_grad_norm_ turns one inf into NaN everywhere). Counted in `skipped_nonfinite_steps`."""
        if not self.cfg.train.get("skip_nonfinite_grad", False):
            return
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        if grads and not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
            for g in grads:
                g.zero_()
            self.n_skipped_steps = getattr(self, "n_skipped_steps", 0) + 1
            print(f"WARNING: non-finite gradient at global step {self.global_step} (epoch {self.current_epoch}); "
                  f"step skipped ({self.n_skipped_steps} so far)", flush=True)
        self.log("skipped_nonfinite_steps", float(getattr(self, "n_skipped_steps", 0)), on_step=True, on_epoch=False)

    def training_step(self, batch, batch_idx):
        return self.forward_step("train", batch)
    def validation_step(self, batch, batch_idx):
        self.forward_step("val", batch)
        n_prior = self.cfg.train.get("val_prior_samples", 0)  # 0 (default) = original behaviour
        if n_prior:
            self.log_val_prior_metrics(batch[0] if isinstance(batch, list) else batch, n_prior)

    @torch.no_grad()
    def log_val_prior_metrics(self, batch, n_samples):
        """Validation metrics from PRIOR samples (as at test time), unlike val_loss / val_rec_loss, which reconstruct
        from posterior latents that see the label. Composite AI-EASI (mean over samples) vs the mean over all
        annotation combinations, and the mean predictive SD of the composite."""
        preds = self.model.sample(batch["img"], n_samples).argmax(-1)  # BNCHW
        _, _, easi = cal_EASI(preds.flatten(3, 4), **self.easi_kw)
        comp = torch.as_tensor(np.asarray(easi), dtype=torch.float32).sum(-1)  # B x n_samples
        # Mask and severity raters are fully crossed, so the mean over combos = mean area x mean summed grade.
        gt = batch["area"].float().mean(1) * batch["grade"].float().sum(-1).mean(1)  # B
        mae = (comp.mean(1).to(gt.device) - gt).abs().mean()
        kw = dict(sync_dist=True, on_epoch=True, on_step=False, batch_size=gt.shape[0])
        self.log("val_prior_mae", mae, **kw)
        self.log("val_prior_sd", comp.std(1).mean().to(gt.device), **kw)

    def get_results_dir(self):
        if self.results_dir is not None:
            return self.results_dir
        checkpoint_dir = os.path.dirname(os.path.dirname(args.checkpoint))
        return f"{checkpoint_dir}/results/{self.exp_name}"

    def on_test_start(self):
        # Results to be saved
        if self.logger is not None:
            self.logger.log_hyperparams(dict(self.cfg.test))
        self.area_frac = []
        self.gt_area_frac = []
        self.ged_lesion = []
        self.gt_area = []
        self.gt_severity = []
        self.gt_easi = []
        self.area = []
        self.severity = []
        self.easi = []
        self.file_names = []
        self.ged = []

        # Set random seed
        torch.manual_seed(0)
        np.random.seed(0)

    def test_step(self, batch, batch_idx):
        # Load batch
        seg = batch["seg"]  # BLHW
        gt_area = batch["area"]  # BL
        grade = batch["grade"]  # BL'C
        ori_img = batch["ori_img"].cpu().numpy()
        file_name = batch["file_name"]
        self.file_names.extend(file_name)
        num_classes = self.cfg.model.num_cuts + 1

        B, _, H, W = seg.shape
        C = grade.shape[-1]
        results_dir = self.get_results_dir()
        save_maps = self.cfg.test.get("save_maps", False)
        gt_area_frac = batch["area_frac"].float() if "area_frac" in batch else torch.full((B, 1), float("nan"))
        if self.area_mode != "continuous" and not torch.isnan(gt_area_frac).any():
            gt_area = area2score(gt_area_frac, self.area_mode)  # GT area binned like the prediction

        # Ground Truth
        gt_easi = (gt_area[:, :, None, None] * grade[:, None, :, :]).reshape(B, -1, C).cpu().numpy()  # BNC
        gt_area = gt_area.squeeze(-1).cpu().numpy()  # BL
        gt_severity = grade.cpu().numpy()  # BL'C

        gt = (seg.reshape((B, -1, 1, 1, H, W)) * grade.reshape((B, 1, -1, C, 1, 1))).reshape((B, -1, C, H, W))  # BNCHW

        # Prediction
        if "img" in batch.keys():  # Only ROI images
            area, severity, easi, preds = self.inference_patch(batch)
            self.ged.append(generalized_energy_distance(gt, preds))
            if self.cfg.test.get("ged_lesion", True):  # lesion-only GED: binary sampled lesion maps vs the GT masks
                lesion = (preds.sum(2, keepdim=True) >= self.lesion_threshold).float()  # BN1HW
                self.ged_lesion.append(generalized_energy_distance(lesion, seg[:, :, None].float(), norm=1))
            else:
                self.ged_lesion.append(np.full(B, np.nan))
            maps = self.mean_maps(preds) if save_maps else None
            preds = F.one_hot(preds, num_classes=num_classes).float().mean(1).cpu().numpy()  # BCHW4
        elif "patches" in batch.keys():
            area, severity, easi, preds = self.inference_wholebody(batch, num_classes)
            maps = self.mean_maps(preds.unsqueeze(0)) if save_maps else None
            preds = self.class_freq(preds, num_classes).unsqueeze(0).cpu().numpy()  # 1CHW4 (= one_hot(preds).float().mean(0))
            self.ged.append(np.zeros(B))
            self.ged_lesion.append(np.full(B, np.nan))
        else:
            raise ValueError
        if gt.is_floating_point():  # whole-body grades are floats (half points); one-hot needs integer maps
            gt = torch.nan_to_num(gt).round().long()
        gt = F.one_hot(gt, num_classes=num_classes).float().mean(1).cpu().numpy()  # BCHW4

        # Extra outputs
        self.area_frac.append(self.last_area_frac)
        self.gt_area_frac.append(gt_area_frac.cpu().numpy())
        if save_maps:
            os.makedirs(f"{results_dir}/maps", exist_ok=True)
            for i in range(B):
                np.savez_compressed(
                    f"{results_dir}/maps/{file_name[i].split('.')[0]}.npz",
                    lesion_prob=maps["lesion_prob"][i],  # HW, fraction of MC samples in which the pixel is lesional
                    grade_mean=maps["grade_mean"][i],  # CHW, MC-mean grade per sign
                    gt_lesion=seg[i].float().mean(0).half().cpu().numpy(),  # HW, mean over mask raters
                    area=area[i],
                    severity=severity[i],
                    easi=easi[i],
                    area_frac=self.last_area_frac[i],
                )

        # Gather results
        self.gt_area.append(gt_area)
        self.gt_severity.append(gt_severity)
        self.gt_easi.append(gt_easi)
        self.area.append(area)
        self.severity.append(np.nan_to_num(severity))
        self.easi.append(easi)

        # Add mean of gt and preds by class
        gt = np.concatenate([gt, gt.mean(1, keepdims=True)], axis=1)
        preds = np.concatenate([preds, preds.mean(1, keepdims=True)], axis=1)

        # Visualization (test.save_vis: False skips the per-image overlay JPGs; default True = original behaviour)
        font_size = max(H // 256, 1)
        for i in range(B if self.cfg.test.get("save_vis", True) else 0):
            resized_ori = cv2.resize(ori_img[i], (W, H))

            # Pred summary
            pred_img = self.vis_pred(resized_ori, preds[i])
            text = self.write_summary(area[i], severity[i], easi[i])
            for j, t in enumerate(text):
                cv2.putText(
                    pred_img,
                    t,
                    (10, 25 * (j + 1) * font_size),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_size / 2,
                    (255, 90, 0),
                    font_size,
                    cv2.LINE_AA,
                )

            # GT summary
            gt_img = self.vis_gt(resized_ori, gt[i])
            text = self.write_summary(gt_area[i], gt_severity[i], gt_easi[i])
            for j, t in enumerate(text):
                cv2.putText(
                    gt_img, t, (10, 25 * (j + 1) * font_size), cv2.FONT_HERSHEY_SIMPLEX, font_size / 2, (255, 90, 0), font_size, cv2.LINE_AA
                )

            # Concatenate prediction and GT and save it.
            os.makedirs(results_dir, exist_ok=True)
            cv2.imwrite(f"{results_dir}/{file_name[i]}", np.concatenate((pred_img, gt_img), axis=0))

    def on_test_end(self):
        # Write results
        self.easi = np.concatenate(self.easi)  # BNC
        results_dir = self.get_results_dir()
        os.makedirs(results_dir, exist_ok=True)
        with open(f"{results_dir}/results.pkl", "wb") as f:
            pickle.dump(
                {
                    "gt_area": np.concatenate(self.gt_area),  # BN
                    "gt_severity": np.concatenate(self.gt_severity),  # BNC
                    "gt_easi": np.concatenate(self.gt_easi),  # BNC
                    "area": np.concatenate(self.area),  # BN
                    "severity": np.concatenate(self.severity),  # BNC
                    "easi": self.easi,
                    "ged": np.concatenate(self.ged),  # B
                    # Added in the revision (old keys unchanged)
                    "ged_lesion": np.concatenate(self.ged_lesion),  # B (NaN for whole-body)
                    "area_frac": np.concatenate(self.area_frac),  # BN, predicted lesion fraction per MC sample
                    "gt_area_frac": np.concatenate(self.gt_area_frac),  # BL, GT lesion fraction (NaN if unknown)
                    "file_names": list(self.file_names),
                    "lesion_threshold": self.lesion_threshold,
                    "area_mode": self.area_mode,
                },
                f,
            )

        pd.DataFrame(
            self.easi.mean(1), columns=["Erythema", "Edema/Papulation", "Excoriation", "Lichenification"], index=self.file_names
        ).to_csv(f"{results_dir}/easi.csv")

    def predict_step(self, batch, batch_idx):
        # Load batch
        ori_img = batch["ori_img"].cpu().numpy()
        file_name = batch["file_name"][0]
        num_classes = self.cfg.model.num_cuts + 1

        # Prediction
        if not self.cfg.train.wholebody:
            area, severity, easi, preds = self.inference_patch(batch)
            preds = F.one_hot(preds, num_classes=num_classes).float().mean(1).cpu().numpy()  # BCHW4
        else:
            area, severity, easi, preds = self.inference_wholebody(batch, num_classes)
            preds = self.class_freq(preds, num_classes).unsqueeze(0).cpu().numpy()  # 1CHW4 (= one_hot(preds).float().mean(0))

        # visualization
        N, C, H, W = preds.shape[:-1]

        font_size = max(H // 256, 1)
        resized_ori = cv2.resize(ori_img[0], (W, H))

        # Pred summary
        pred_img = self.vis_pred(resized_ori, preds[0])
        text = self.write_summary(area[0], severity[0], easi[0])
        for j, t in enumerate(text):
            cv2.putText(
                pred_img,
                t,
                (10, 25 * (j + 1) * font_size),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_size / 2,
                (255, 90, 0),
                font_size,
                cv2.LINE_AA,
            )

        out_dir = "results/images" if self.results_dir is None else f"{self.results_dir}/images"
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(f"{out_dir}/{file_name.split('.')[0]}.jpg", pred_img)

    def mean_maps(self, preds):
        """MC-mean maps (float16) from sampled grades preds (B, N, C, H, W)."""
        return {
            "lesion_prob": (preds.sum(2) >= self.lesion_threshold).float().mean(1).half().cpu().numpy(),  # BHW
            "grade_mean": preds.float().mean(1).half().cpu().numpy(),  # BCHW
        }

    @staticmethod
    def class_freq(preds, num_classes):
        """Memory-light equivalent of F.one_hot(preds, num_classes).float().mean(0) for preds (N, C, H, W)."""
        return torch.stack([(preds == k).float().mean(0) for k in range(num_classes)], dim=-1)

    def forward_step(self, phase, batch):
        if isinstance(batch, list):  # Use whole-body images and ROI images jointly.
            batch, *wb_batches = batch  # [ROI, non-AD WB] (paper) or [ROI, non-AD WB, WB lesion source] (revision W1)
            wb_img = torch.cat([torch.flatten(b["img"], 0, 1) for b in wb_batches])  # (BN)3HW
            wb_seg = torch.cat([torch.flatten(b["seg"], 0, 1) for b in wb_batches])  # (BN)CHW

            img = batch["img"]  # B3HW
            seg = batch["seg"][:, None, :, None, :, :]  # B1L1HW
            grade = batch["grade"][:, :, None, :, None, None]  # BL'1C11

            seg = torch.flatten(seg * grade, 1, 2)  # BNCHW
            img = torch.flatten(img.unsqueeze(1).expand(-1, seg.shape[1], -1, -1, -1), 0, 1)  # (BN)3HW
            seg = torch.flatten(seg, 0, 1)  # (BN)CHW

            # Segmentation and grade labels of an image are intended to be fed into the model at the same time,
            # to learn diverse possibilities that the image possesses.
            img = torch.cat([img, wb_img])
            seg = torch.cat([seg, wb_seg])
        else:
            img = batch["img"]  # B3HW
            seg = batch["seg"][:, None, :, None, :, :]  # B1L1HW
            grade = batch["grade"][:, :, None, :, None, None]  # BL'1C11

            seg = torch.flatten(seg * grade, 1, 2)  # BNCHW
            img = torch.flatten(img.unsqueeze(1).expand(-1, seg.shape[1], -1, -1, -1), 0, 1)  # (BN)3HW
            seg = torch.flatten(seg, 0, 1)  # (BN)CHW

        loss_dict = self.model.sum_loss(seg, img)
        self.log_dict(
            {f"{phase}_" + k: v for k, v in loss_dict["summaries"].items()},
            sync_dist=True,
            on_epoch=True,
            on_step=False,
            batch_size=seg.shape[0],
        )
        return loss_dict["supervised_loss"]

    def inference_patch(self, batch):
        """
        Perform inference on a batch of patches.

        Args:
            batch (dict): A dictionary containing the input data for the model. 
                          It should have the key "img" for the input images.
                          - "img" (torch.Tensor): Tensor of shape (B, 3, H, W) representing the input images.

        Returns:
            tuple: A tuple containing the following elements:
                - area (torch.Tensor): Tensor of shape (B, L) representing the area scores.
                - severity (torch.Tensor): Tensor of shape (B, L, C) representing the severity scores.
                - easi (torch.Tensor): Tensor of shape (B, L, C) representing the EASI scores.
                - preds (torch.Tensor): Tensor of shape (B, N, C, H, W) representing the predictions.
        """
        preds = self.model.sample(batch["img"], self.mc_n).argmax(-1)  # BNCHW
        area, severity, easi, self.last_area_frac = cal_EASI(
            preds.flatten(3, 4), return_frac=True, **self.easi_kw
        )
        return area, severity, easi, preds

    def inference_wholebody(self, batch, num_classes):
        """
        Perform inference on a batch of whole-body images.

        Args:
            batch (dict): A dictionary containing the input data for the model. 
                          It should have the keys "patches", "mask", and "pad_width".
                          - "patches" (torch.Tensor): Shape (Ny, Nx, 3, H, W) where Ny and Nx are the number of patches in y and x directions.
                          - "mask" (torch.Tensor): Shape (1, H, W) where H and W are the height and width of the whole-body image.
                          - "pad_width" (torch.Tensor): Shape (2, 2) containing the padding widths for height and width dimensions.
            num_classes (int): The number of classes for segmentation.

        Returns:
            tuple: A tuple containing the area, severity, EASI scores, and predictions.
                   - area (torch.Tensor): Shape (1, N) where N is the number of patches.
                   - severity (torch.Tensor): Shape (1, N, C) where C is the number of classes.
                   - easi (torch.Tensor): Shape (1, N, C) where C is the number of classes.
                   - preds (torch.Tensor): Shape (N, C, H, W) where N is the number of patches, C is the number of classes, and H, W are the height and width of the whole-body image.
        """
        mc_chunk = self.cfg.test.get("wb_mc_chunk", None)  # None (default) = original single pass over all mc_n samples
        if mc_chunk:
            return self.inference_wholebody_chunked(batch, num_classes, mc_chunk)

        # Load Batch
        patches = batch["patches"][0]  # NyNx3HW
        mask = batch["mask"][0]  # 1HW
        pad = batch["pad_width"][0]

        # Inference with patch batch
        nx = patches.shape[1]
        preds = torch.zeros(
            (
                self.mc_n,
                self.cfg.model.num_classes,
                (patches.shape[0] - 1) * self.step + 256,
                (patches.shape[1] - 1) * self.step + 256,
                num_classes,
            ),
            dtype=torch.float,
        ).to(
            patches.device
        )  # NCHW

        window = self.window.to(patches.device)
        # Window normaliser: identical for every sample, sign and class, so a single HW1 map gives the same values
        # as the former full-size NCHW4 tensor at a fraction of the memory (needed for the large SNUBH photos).
        norm = torch.zeros(preds.shape[2:4] + (1,), dtype=preds.dtype, device=patches.device)  # HW1
        patches = patches.reshape((-1,) + patches.shape[2:])  # N3HW

        N = patches.shape[0]
        bs = self.cfg.test.max_num_patches

        # Do an inference step with 8 different orientiations to reduce possible variablity
        assert self.mc_n % 8 == 0
        mc_n = self.mc_n // 8
        
        cnt = 0
        for rot in range(4):
            for flip in [True, False]:
                img = torch.rot90(patches, rot, dims=(2, 3))
                if flip:
                    img = torch.flip(img, dims=(3,))
                for i in range(0, N, bs):
                    end = min(i + bs, N)
                    pred = self.model.sample(img[i:end], mc_n) # BNCHW4

                    if flip:
                        pred = torch.flip(pred, dims=(4,))
                    pred = torch.rot90(pred, -rot, dims=(3, 4)) * window

                    for j in range(end - i):
                        y = (i + j) // nx * self.step
                        x = (i + j) % nx * self.step
                        preds[cnt * mc_n : (cnt + 1) * mc_n, :, y : y + 256, x : x + 256] += pred[j]
                        if cnt == 0:
                            norm[y : y + 256, x : x + 256] += window

                cnt += 1

        preds /= norm  # NCHW4

        # Unpad
        # argmax before masking = original (masked-out pixels -> 0), without a full-size masked copy of preds
        preds = preds[:, :, pad[0, 0] : -pad[0, 1], pad[1, 0] : -pad[1, 1]].argmax(-1) * mask  # NCHW

        # Prediction; area and severity scores
        area, severity, easi, self.last_area_frac = cal_EASI(
            preds.reshape(preds.shape[:2] + (-1,))[:, :, mask.flatten().bool()].unsqueeze(0),
            return_frac=True,
            **self.easi_kw,
        )
        return area, severity, easi, preds

    def inference_wholebody_chunked(self, batch, num_classes, mc_chunk):
        """Memory-light inference_wholebody (test.wb_mc_chunk, revision; needed for the large SNUBH whole/ photos).

        The mc_n samples are drawn in chunks of mc_chunk (each chunk = 8 orientations x mc_chunk/8 samples, as the
        default path), window-blended, normalised, unpadded and argmax'ed per chunk, and kept as uint8. The float
        (N, C, H, W, 4) probability tensor therefore exists for one chunk only (mc_chunk/mc_n of the memory). Same
        estimator as the default path (samples are drawn independently per patch), but a different RNG order, so the
        numbers are not bit-identical to it. Returns preds as uint8 (N, C, H, W).
        """
        patches = batch["patches"][0]  # NyNx3HW
        mask = batch["mask"][0]  # 1HW
        pad = batch["pad_width"][0]
        assert self.mc_n % mc_chunk == 0 and mc_chunk % 8 == 0, (self.mc_n, mc_chunk)
        k = mc_chunk // 8  # samples per orientation and chunk

        ny, nx = patches.shape[:2]
        H, W = (ny - 1) * self.step + 256, (nx - 1) * self.step + 256
        window = self.window.to(patches.device)
        norm = torch.zeros((H, W, 1), dtype=torch.float, device=patches.device)  # HW1
        patches = patches.reshape((-1,) + patches.shape[2:])  # N3HW
        N = patches.shape[0]
        bs = self.cfg.test.max_num_patches
        for p in range(N):
            y, x = p // nx * self.step, p % nx * self.step
            norm[y : y + 256, x : x + 256] += window

        out = None
        for c in range(self.mc_n // mc_chunk):
            preds = torch.zeros((mc_chunk, self.cfg.model.num_classes, H, W, num_classes), dtype=torch.float, device=patches.device)
            cnt = 0
            for rot in range(4):
                for flip in [True, False]:
                    img = torch.rot90(patches, rot, dims=(2, 3))
                    if flip:
                        img = torch.flip(img, dims=(3,))
                    for i in range(0, N, bs):
                        end = min(i + bs, N)
                        pred = self.model.sample(img[i:end], k)  # BkCHW4
                        if flip:
                            pred = torch.flip(pred, dims=(4,))
                        pred = torch.rot90(pred, -rot, dims=(3, 4)) * window
                        for j in range(end - i):
                            y = (i + j) // nx * self.step
                            x = (i + j) % nx * self.step
                            preds[cnt * k : (cnt + 1) * k, :, y : y + 256, x : x + 256] += pred[j]
                    cnt += 1
            preds /= norm
            chunk = preds[:, :, pad[0, 0] : -pad[0, 1], pad[1, 0] : -pad[1, 1]].argmax(-1).to(torch.uint8) * mask  # kCHW
            del preds
            if out is None:
                out = torch.empty((self.mc_n,) + tuple(chunk.shape[1:]), dtype=torch.uint8, device=chunk.device)
            out[c * mc_chunk : (c + 1) * mc_chunk] = chunk
            del chunk

        area, severity, easi, self.last_area_frac = cal_EASI(
            out.reshape(out.shape[:2] + (-1,))[:, :, mask.flatten().bool()].unsqueeze(0),
            return_frac=True,
            **self.easi_kw,
        )
        return area, severity, easi, out

    def vis_gt(self, img, gt):
        return np.concatenate(
            (
                np.ones_like(img) * 255,
                np.swapaxes(np.swapaxes(heatmap(img, gt), 1, 2).reshape(-1, img.shape[0], 3), 0, 1),
            ),
            axis=1,
        )

    def vis_pred(self, img, pred):
        return np.concatenate(
            (img, np.swapaxes(np.swapaxes(heatmap(img, pred), 1, 2).reshape(-1, img.shape[0], 3), 0, 1)),
            axis=1,
        )

    def write_summary(self, area, severity, easi):
        """
        Generate a summary of the area, severity, and EASI scores.

        Args:
            area (numpy.ndarray): Array of area scores.
            severity (numpy.ndarray): Array of severity scores.
            easi (numpy.ndarray): Array of EASI scores.

        Returns:
            list: A list of strings summarizing the area, severity, and EASI scores.
        """
        area_mean, area_std = area.mean(), area.std()
        severity_mean, severity_std = severity.mean(0), severity.std(0)
        easi = easi.sum(1)
        easi_mean, easi_std = easi.mean(), easi.std()
        severity_lower_bound = np.clip(severity_mean - severity_std, 0, 3)
        severity_upper_bound = np.clip(severity_mean + severity_std, 0, 3)
        return [
            f"Area score : {max(area_mean-area_std, 0):.2f} - {min(area_mean+area_std, 6):.2f}",
            f"Erythema : {severity_lower_bound[0]:.2f} - {severity_upper_bound[0]:.2f}",
            f"Induration : {severity_lower_bound[1]:.2f} - {severity_upper_bound[1]:.2f}",
            f"Excoriation : {severity_lower_bound[2]:.2f} - {severity_upper_bound[2]:.2f}",
            f"Lichenification : {severity_lower_bound[3]:.2f} - {severity_upper_bound[3]:.2f}",
            f"EASI : {max(easi_mean-easi_std, 0):.2f} - {min(easi_mean+easi_std, 72):.2f}",
        ]


if __name__ == "__main__":
    # env
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")  # the shell may pin free GPUs
    torch.set_float32_matmul_precision("high")
    # torch.backends.cudnn.enabled = False   # The input data is not of contiguous type

    # arguments
    parser = ArgumentParser()
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--phase", type=str, choices=["train", "test", "predict"])
    parser.add_argument("--checkpoint", type=str, help="Path to checkpoint")
    parser.add_argument("--cfg", type=str, default="config.yaml")
    parser.add_argument("--test-dataset", type=str, default="19_int")
    parser.add_argument("--test-split", type=str, default=None, help="configs/splits/<test-dataset>_<split>.txt")
    parser.add_argument("--exp-name", type=str, default=None, help="train: <log-dir>/<exp-name>/; test: <out-dir>/<exp-name>/")
    parser.add_argument("--log-dir", type=str, default="lightning_logs")
    parser.add_argument("--out-dir", type=str, default=None, help="test/predict outputs -> <out-dir>/<exp-name or test-dataset>/")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fast-dev-run", type=int, default=0)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set test.severity_mode=lesion_mean (repeatable)")
    args = parser.parse_args()
    cfg = load_config(args.cfg)
    for item in args.set:
        key, _, value = item.partition("=")
        parts = key.split(".")
        target = cfg
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = yaml.safe_load(value)
        print(f"[config override] {key} = {target[parts[-1]]!r}")

    def to_plain(x):
        if isinstance(x, dict):
            return {k: to_plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [to_plain(v) for v in x]
        return x

    # The config as used (after --set, before any runtime change), written next to the outputs.
    cfg_used = to_plain(cfg) if args.set else None

    def save_config(dst):
        """Without --set: copy the --cfg file (comments kept). With --set: write the overridden config."""
        if cfg_used is None:
            shutil.copy(args.cfg, dst)
            return
        with open(dst, "w") as f:
            f.write(f"# {args.cfg} with overrides: {' '.join(args.set)}\n")
            yaml.safe_dump(cfg_used, f, sort_keys=False)
    if args.seed is not None:
        pl.seed_everything(args.seed, workers=True)

    # dataset
    atopy = AtopyDataModule(cfg, args.test_dataset, args.test_split)

    # model
    model_kwargs = dict(
        latent_dims=cfg.model.latent_dims,
        in_channels=cfg.model.in_channels,
        num_classes=cfg.model.num_classes,
        loss_kwargs=dict(cfg.train.loss_kwargs),
        num_cuts=cfg.model.num_cuts,
        weights=cfg.model.weights,
        imbalance=cfg.model.imbalance,
        ablation_study=cfg.model.get("ablation_study", {}),  # Pass the ablation study options (absent = full model)
    )
    model = HierarchicalProbUNet(**model_kwargs)

    if args.checkpoint:
        litmodel = LitModel.load_from_checkpoint(
            args.checkpoint, model=model, cfg=cfg, map_location=lambda storage, loc: storage.cuda()
        )
    else:
        litmodel = LitModel(model, cfg=cfg)
    fast_dev_run = args.fast_dev_run if args.fast_dev_run > 0 else False

    # train
    if args.phase == "train":
        # Gradient accumulation keeps the effective batch of the paper's 4-GPU DDP runs (no batch-dependent layers).
        accumulate = cfg.train.get("accumulate_grad_batches", 1)
        roi_batch = cfg.train.batch_size[0] if cfg.train.wholebody else cfg.train.batch_size  # ROI part
        # Paper: ROI 16 per GPU x 4 GPUs = 64; whole-body fine-tune [6, 6] per GPU x 4 GPUs -> 24 ROI images
        reference_effective_batch = cfg.train.get("reference_effective_batch", 24 if cfg.train.wholebody else 64)
        if roi_batch * args.devices * accumulate != reference_effective_batch:
            print(
                f"WARNING: effective ROI batch = batch_size ({roi_batch}) x devices ({args.devices}) x "
                f"accumulate_grad_batches ({accumulate}) = {roi_batch * args.devices * accumulate} != "
                f"reference_effective_batch ({reference_effective_batch}); differs from the paper's setting."
            )
        if args.exp_name is None and args.log_dir == "lightning_logs" and args.seed is None:
            logger = True  # Lightning default: ./lightning_logs/version_N
        else:
            logger = TensorBoardLogger(
                save_dir=args.log_dir,
                name=args.exp_name or "",
                version=f"seed{args.seed}" if args.seed is not None else None,
            )
        checkpoint_callback = ModelCheckpoint(monitor=cfg.train.get("monitor", "val_loss"), mode="min", save_last=True)
        lr_monitor = LearningRateMonitor(logging_interval="step")
        trainer = pl.Trainer(
            max_epochs=cfg.train.max_epochs,
            devices=args.devices,
            callbacks=[checkpoint_callback, lr_monitor],
            check_val_every_n_epoch=1,
            log_every_n_steps=1,
            gradient_clip_val=0.5,
            precision="bf16-mixed",
            sync_batchnorm=True,
            strategy="ddp_find_unused_parameters_true",
            accumulate_grad_batches=accumulate,
            logger=logger,
            fast_dev_run=fast_dev_run,
        )
        trainer.fit(litmodel, datamodule=atopy)
        if not fast_dev_run and trainer.is_global_zero:
            save_config(f"{trainer.logger.log_dir}/config.yaml")
            with open(f"{trainer.logger.log_dir}/args.yaml", "w") as f:
                yaml.safe_dump(vars(args), f)
    # test
    else:
        assert args.checkpoint is not None
        test_name = args.test_dataset + (f"_{args.test_split}" if args.test_split else "")
        if args.out_dir is not None:
            litmodel.results_dir = f"{args.out_dir}/{args.exp_name or test_name}"
        trainer = pl.Trainer(devices=[args.devices], logger=False if args.out_dir else None, fast_dev_run=fast_dev_run)
        if args.phase == "test":
            litmodel.exp_name = test_name
            if args.test_dataset in ["20_int", "20_ext", "wb_predict", "20_ext_whole", "21_ext_child"]:
                cfg.test.batch_size = 1
            trainer.test(litmodel, datamodule=atopy)
        else:
            trainer.predict(litmodel, datamodule=atopy)
        if args.out_dir is not None:
            os.makedirs(litmodel.results_dir, exist_ok=True)
            save_config(f"{litmodel.results_dir}/config.yaml")
            with open(f"{litmodel.results_dir}/args.yaml", "w") as f:
                yaml.safe_dump(vars(args), f)
