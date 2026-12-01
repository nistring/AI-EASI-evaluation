import hashlib
import os
import cv2
import pickle
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
from patchify import patchify
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import tv_tensors
from torchvision.io import read_image, ImageReadMode
from torchvision.transforms import v2

from transforms import *
from utils import area2score

PATCH_SIZE_MULTIPLIER = 1.5
BASE_PATCH_SIZE = 256
SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "splits")
SIGN_COLUMNS = ["erythema", "papulation", "excoriation", "lichenification"]

class WholeBodyPredictDataset(Dataset):
    def __init__(self, img_dir_path, mask_path, transforms=test_transforms, step_size=96, patch_size_multiplier=PATCH_SIZE_MULTIPLIER,
                 color_constancy=None):
        """Whole-body image dataset for prediction step

        Args:
            img_dir_path (str): Directory path where images are stored.
            mask_path (str): Directory path where masks are stored.
            transforms (callable, optional): A function/transform to apply to the images. Defaults to test_transforms.
            step_size (int, optional): Defaults to 96.
        """
        self.transforms = transforms
        self.img_dir_path = img_dir_path
        self.mask_path = mask_path
        self.img_path = os.listdir(img_dir_path)

        # Whole body
        self.patch_size = BASE_PATCH_SIZE * patch_size_multiplier  # 645 * 1.5
        self.step = step_size
        self.color_constancy = color_constancy

    def __getitem__(self, i):
        # Load
        ori_img = cv2.imread(str(Path(self.img_dir_path) / self.img_path[i]))
        mask = cv2.imread(str(Path(self.mask_path) / self.img_path[i]), 0)

        # Masking
        ori_img = ori_img * (mask > 0)[:, :, np.newaxis]
        ori_img = color_constancy(ori_img, self.color_constancy)  # no-op by default
        x_flat = mask.any(0).nonzero()[0]
        x_min, x_max = x_flat[0], x_flat[-1]
        y_flat = mask.any(1).nonzero()[0]
        y_min, y_max = y_flat[0], y_flat[-1]

        # Crop
        ori_img = ori_img[y_min : y_max + 1, x_min : x_max + 1]
        mask = mask[y_min : y_max + 1, x_min : x_max + 1]

        # Resize
        dsize = (int(ori_img.shape[1] / self.patch_size * 256), int(ori_img.shape[0] / self.patch_size * 256))
        ori_img = cv2.resize(ori_img, dsize)
        mask = cv2.threshold(cv2.resize(mask, dsize), 127, 255, cv2.THRESH_BINARY)[1][np.newaxis, :, :] > 0  # 1HW

        # Pad
        pad_width = (
            (self.step, 2 * self.step - (ori_img.shape[0] - 256) % self.step if ori_img.shape[0] > 256 else 256 - ori_img.shape[0]),
            (self.step, 2 * self.step - (ori_img.shape[1] - 256) % self.step if ori_img.shape[1] > 256 else 256 - ori_img.shape[1]),
            (0, 0),
        )
        img = cv2.cvtColor(np.pad(ori_img, pad_width), cv2.COLOR_BGR2RGB)

        # Normalize and patchify
        patches = norm_transforms(
            self.transforms(torch.Tensor(patchify(np.transpose(img, (2, 0, 1)), (3, 256, 256), step=self.step)[0])) / 255
        )  # NyNxC3HW

        return {
            "patches": patches,
            "mask": mask,
            "pad_width": np.array(pad_width),
            "ori_img": ori_img,
            "file_name": self.img_path[i].split(".")[0] + ".jpg",
        }

    def __len__(self):
        return len(self.img_path)


class ROIPredict(Dataset):
    def __init__(self, img_dir_path, transforms=test_transforms, color_constancy=None):
        """Whole-body image dataset for prediction step

        Args:
            img_dir_path (str): Directory path where images are stored.
            transforms (optional): Defaults to test_transforms.
        """
        self.img_path = os.listdir(img_dir_path)
        self.img_dir_path = img_dir_path
        self.transforms = transforms
        self.color_constancy = color_constancy

    def __getitem__(self, i):
        img = color_constancy(read_image(str(Path(self.img_dir_path) / self.img_path[i])), self.color_constancy)  # 3HW
        img = self.transforms(img)
        ori_img = torch.permute(torch.flip(img, dims=(0,)), dims=(1, 2, 0))  # 3(RGB)HW -> HW3(BGR)
        img = norm_transforms(img)

        return {"img": img, "ori_img": ori_img, "file_name": self.img_path[i].split(".")[0] + ".jpg"}

    def __len__(self):
        return len(self.img_path)

class WholeBodyTestDataset(Dataset):
    def __init__(self, img_path, seg_path, class_path, transforms, idx, mask_path, step_size,
                 img_ext=".png", mask_threshold=0, patch_size_multiplier=PATCH_SIZE_MULTIPLIER, color_constancy=None):
        """Dataset for inference step in whole-body model

        Args:
            img_path (str): Directory path where images are stored.
            seg_path (str): Directory path where segment labelse are stored.
            class_path (str): Path where the severity class information is stored.
            transforms (callable): A function/transform to apply to the images.
            idx (List): List of individual image file paths.
            mask_path (str): Directory path where masks are stored.
            step_size (int):
            img_ext (str, optional): Image file extension. Defaults to ".png".
            mask_threshold (int, optional): Skin/body mask pixels > this value count as foreground. Defaults to 0.
            patch_size_multiplier (float, optional): Photo pixels per model pixel (patch side = 256 * this). Defaults to 1.5.

        class_path may be a pickle ({"index", "annotations"}) or an xlsx (first column = photo id, columns SIGN_COLUMNS;
        single rater). Photos without grades get NaN grades. Grades are kept as floats (half points exist); values > 3
        are clipped to 3.
        """
        self.transforms = transforms
        self.img_ext = img_ext
        self.mask_threshold = mask_threshold
        self.color_constancy = color_constancy
        self.img_path = img_path
        self.seg_path = seg_path
        self.idx = idx
        self.mask_path = mask_path

        # Whole body
        self.patch_size = BASE_PATCH_SIZE * patch_size_multiplier  # 256 * 1.5
        self.step = step_size

        stems = [os.path.basename(x).split(".")[0] for x in self.idx]
        if class_path is not None and class_path.endswith(".pkl"):
            with open(class_path, "rb") as f:
                data = pickle.load(f)
                index = list(data["index"])
            self.anno = data["annotations"][[index.index(x) for x in stems], :4]
            self.area = data["annotations"][[index.index(x) for x in stems], 4] if self.seg_path is None else None
        else:
            assert self.seg_path is not None, "Without a pickle annotation file the area GT must come from seg_path"
            import pandas as pd

            df = pd.read_excel(class_path)
            table = {str(r[0]): r[1:] for r in df[[df.columns[0]] + SIGN_COLUMNS].itertuples(index=False)}
            self.anno = np.array([table.get(x, [np.nan] * 4) for x in stems], dtype=np.float64)[:, :, None]  # Nc1 (1 rater)
            if len(stems) and np.isnan(self.anno).any():
                print(f"WARNING: {np.isnan(self.anno).any((1, 2)).sum()} / {len(stems)} photos have no severity GT (NaN).")
            self.area = None
        self.anno = np.asarray(self.anno, dtype=np.float64)
        if (self.anno > 3).any():
            print(f"WARNING: {(self.anno > 3).sum()} severity grade(s) > 3 in {class_path}; clipped to 3.")
            self.anno = np.minimum(self.anno, 3)

    def __getitem__(self, i):
        # Load
        file = self.idx[i]
        ori_img = cv2.imread(str(Path(self.img_path) / (file.split(".")[0] + self.img_ext)))
        grade = torch.FloatTensor(self.anno[i]).T  # lC (float: half points)
        mask = cv2.imread(str(Path(self.mask_path) / (file.split(".")[0] + ".png")), 0)
        mask = mask * (mask > self.mask_threshold)

        # Masking
        ori_img = ori_img * (mask > 0)[:, :, np.newaxis]
        ori_img = color_constancy(ori_img, self.color_constancy)  # no-op by default
        x_flat = mask.any(0).nonzero()[0]
        x_min, x_max = x_flat[0], x_flat[-1]
        y_flat = mask.any(1).nonzero()[0]
        y_min, y_max = y_flat[0], y_flat[-1]

        # Crop
        ori_img = ori_img[y_min : y_max + 1, x_min : x_max + 1]
        mask = mask[y_min : y_max + 1, x_min : x_max + 1]

        # Resize
        dsize = (int(ori_img.shape[1] / self.patch_size * 256), int(ori_img.shape[0] / self.patch_size * 256))
        ori_img = cv2.resize(ori_img, dsize)
        mask = cv2.threshold(cv2.resize(mask, dsize), 127, 255, cv2.THRESH_BINARY)[1][np.newaxis, :, :] > 0  # 1HW

        # Area score
        if self.seg_path is None:
            area = self.area[i]
            area_frac = np.full((1,), np.nan, dtype=np.float32)
            seg = np.zeros(dsize[::-1], dtype=bool)[np.newaxis, :, :]
        else:
            seg = cv2.imread(str(Path(self.seg_path) / (file.split(".")[0] + ".png")), 0)
            seg = seg[y_min : y_max + 1, x_min : x_max + 1]
            seg = cv2.threshold(cv2.resize(seg, dsize), 127, 255, cv2.THRESH_BINARY)[1][np.newaxis, :, :] > 0  # 1HW
            seg = seg & mask  # lesion inside the skin mask only (no-op for in-mask lesion labels)
            area_frac = seg.astype(np.float32).mean((1, 2)) / mask.astype(np.float32).mean((1, 2))
            area = area2score(area_frac)

        # Pad
        pad_width = (
            (self.step, 2 * self.step - (ori_img.shape[0] - 256) % self.step if ori_img.shape[0] > 256 else 256 - ori_img.shape[0]),
            (self.step, 2 * self.step - (ori_img.shape[1] - 256) % self.step if ori_img.shape[1] > 256 else 256 - ori_img.shape[1]),
            (0, 0),
        )
        img = cv2.cvtColor(np.pad(ori_img, pad_width), cv2.COLOR_BGR2RGB)

        # Normalize and patchify
        patches = norm_transforms(
            self.transforms(torch.Tensor(patchify(np.transpose(img, (2, 0, 1)), (3, 256, 256), step=self.step)[0])) / 255
        )  # NyNxC3HW
        return {
            "patches": patches,
            "mask": mask,
            "pad_width": np.array(pad_width),
            "seg": seg,
            "area": area,
            "area_frac": area_frac,
            "grade": grade,
            "ori_img": ori_img,
            "file_name": file.split(".")[0] + ".jpg",
        }

    def __len__(self):
        return len(self.idx)


class WholeBodyTrainDataset(Dataset):
    def __init__(self, img_path, transforms, idx, color_constancy=None):
        """Dataset for training whole-body model.

        Args:
            img_path (str): Directory path where images are stored.
            transforms (callable): A function/transform that takes in an image and returns a transformed version.
            idx (List): List of individual image file paths.
        """
        self.transforms = transforms
        self.img_path = img_path
        self.idx = idx
        self.color_constancy = color_constancy

    def __getitem__(self, i):
        img = color_constancy(read_image(str(Path(self.img_path) / self.idx[i])), self.color_constancy)
        img = norm_transforms(self.transforms(img))  # N3HW
        seg = torch.zeros((img.shape[0], 4, img.shape[2], img.shape[3]), dtype=torch.int64)
        return {"img": img, "seg": seg}

    def __len__(self):
        return len(self.idx)


def teacher_grade_map(npz, rule="lesion_conditional", lesion_threshold=2):
    """Integer sign-grade maps (C x H x W, uint8) from a teacher npz (scripts_rev/make_teacher_maps.py), in the
    teacher's frame (skin bounding box of the photo, resized by 256 / patch side).

    rule "lesion_conditional" (the only rule): the GT mask decides WHERE lesions are, the teacher only HOW severe:
        per pixel, the teacher's mean grade over the MC samples in which the pixel is lesional (grade_cond); where the
        pixel is never lesional, the teacher's photo-level lesion-mean severity (photo_lesion_mean, pooled over samples);
        if the teacher finds no lesion in the photo at all, its mean grade over the GT-mask pixels (gt_mask_mean).
        After rounding, pixels with Sigma grades < lesion_threshold are raised (largest-remainder, +1 per step, grades
        capped at 3) until Sigma >= lesion_threshold, so every GT-mask pixel stays lesional under the EASI pixel rule.
    The caller multiplies the result by the GT lesion mask (0 outside).
    """
    if rule != "lesion_conditional":
        raise ValueError(f"Unknown teacher rule: {rule}")
    g = npz["grade_cond"].astype(np.float32)  # CHW, NaN where never lesional
    fill = npz["photo_lesion_mean"].astype(np.float32)
    if not np.isfinite(fill).all():
        fill = npz["gt_mask_mean"].astype(np.float32)
    fill = np.nan_to_num(fill)
    g = np.where(np.isfinite(g), g, fill[:, None, None])
    r = np.clip(np.rint(g), 0, 3)
    for _ in range(lesion_threshold):
        deficit = r.sum(0) < lesion_threshold  # HW
        if not deficit.any():
            break
        resid = np.where(r < 3, g - r, -np.inf)  # CHW, prefer the sign that was rounded down the most
        k = resid.argmax(0)  # HW
        bump = (np.arange(r.shape[0])[:, None, None] == k[None]) & deficit[None]
        r = r + bump
    return r.astype(np.uint8)


class WholeBodyLesionTrainDataset(Dataset):
    def __init__(self, root, idx, transforms, source, teacher_dir=None, teacher_rule="lesion_conditional",
                 class_path=None, lesion_threshold=2, color_constancy=None):
        """SNUBH whole-body photos with pixel lesion masks as an extra whole-body training source (revision).

        Like WholeBodyTrainDataset (n random crops per photo, raw photo pixels), but each crop carries ONE label
        combination: lesion_area mask x sign grade, 0 outside the mask (same convention as the ROI labels).
        The photo is masked with its skin mask (threshold 127, as at test time), colour-corrected, and cropped to the
        skin bounding box (no rescaling, so the pixel scale equals the non-AD crops and the test pipeline).

        Args:
            root (str): data/'20 Ext. (SNUBH-adult)  (whole/<stem>.jpg, labels/{lesion_area,skin_area}/<stem>.png)
            idx (List[str]): photo stems (e.g. configs/splits/20_ext_whole_train.txt).
            source (str): "masks_teacher" (per-pixel grades from teacher npz maps, keeps the ROI 5-rater severity scale) or
                "masks_rater3" (photo-level grades of 피부질환_metadata.xlsx = WB test rater 3; measures the scale effect).
            teacher_dir (str): directory of <stem>.npz teacher maps (masks_teacher).
            teacher_rule (str): see teacher_grade_map.
            class_path (str): grade xlsx (masks_rater3); photos without grades are dropped.
        Returns per item {"img": N3HW (normalised), "seg": NCHW int64}.
        """
        assert source in ("masks_teacher", "masks_rater3"), source
        self.root = root
        self.transforms = transforms
        self.source = source
        self.teacher_dir = teacher_dir
        self.teacher_rule = teacher_rule
        self.lesion_threshold = lesion_threshold
        self.color_constancy = color_constancy
        self.grades = None
        if source == "masks_rater3":
            import pandas as pd

            df = pd.read_excel(class_path)
            table = {str(r[0]): np.asarray(r[1:], dtype=np.float64) for r in df[[df.columns[0]] + SIGN_COLUMNS].itertuples(index=False)}
            keep = [x for x in idx if x in table and np.isfinite(table[x]).all()]
            if len(keep) < len(idx):
                print(f"WARNING: {len(idx) - len(keep)} / {len(idx)} lesion-source photos have no grades; dropped.")
            idx = keep
            self.grades = {x: np.clip(np.rint(table[x]), 0, 3).astype(np.uint8) for x in idx}
        else:
            assert teacher_dir is not None and os.path.isdir(teacher_dir), f"teacher maps not found: {teacher_dir}"
            missing = [x for x in idx if not os.path.isfile(os.path.join(teacher_dir, f"{x}.npz"))]
            assert not missing, f"{len(missing)} teacher maps missing in {teacher_dir}, e.g. {missing[:3]}"
        self.idx = list(idx)

    @staticmethod
    def _shades_of_gray_lut(img, p=6):
        """transforms.color_constancy(img, "shades_of_gray") for a uint8 HWC image, computed from per-channel
        histograms of the foreground pixels and a 256-entry lookup table (same formula; ~10x faster on the 20+ Mpx
        SNUBH photos). Equal to color_constancy up to floating-point summation order (checked: identical output)."""
        fg = img.any(2)
        if not fg.any():
            return img
        v = np.arange(256, dtype=np.float64)
        illum = np.array([(np.bincount(img[..., c][fg], minlength=256) * v**p).sum() / fg.sum() for c in range(3)]) ** (1.0 / p)
        illum = np.clip(illum / np.linalg.norm(illum), 1e-6, None)
        lut = np.clip(np.round(v[:, None] / (illum * 3**0.5)[None]), 0, 255).astype(np.uint8)  # 256 x C
        return np.stack([lut[img[..., c], c] for c in range(3)], axis=2)

    def _cache_path(self, stem):
        """Disk cache of load_labelled's output (deterministic per photo; saves the JPEG/PNG decode, colour constancy and
        teacher-map resampling of the large SNUBH photos on every epoch). The key covers every input of the output."""
        parts = [os.path.realpath(self.root), stem, str(self.color_constancy), self.source, str(self.lesion_threshold)]
        if self.source == "masks_rater3":
            parts.append(np.asarray(self.grades[stem]).tobytes().hex())
        else:
            f = os.path.join(self.teacher_dir, f"{stem}.npz")
            parts += [os.path.realpath(f), str(os.path.getmtime(f)), str(self.teacher_rule)]
        key = hashlib.md5("|".join(parts).encode()).hexdigest()
        return os.path.join(os.environ.get("WB_LESION_CACHE", "runs/cache/wb_lesion"), f"{stem}_{key}.npz")

    def load_labelled(self, i):
        """Cached `_load_labelled` (identical arrays; set WB_LESION_CACHE=off to bypass)."""
        if os.environ.get("WB_LESION_CACHE") == "off":
            return self._load_labelled(i)
        path = self._cache_path(self.idx[i])
        if os.path.isfile(path):
            z = np.load(path)
            return torch.from_numpy(z["img"]), torch.from_numpy(z["grade"])
        img, grade = self._load_labelled(i)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, img=img.numpy(), grade=grade.numpy())
        os.replace(tmp, path)  # atomic: concurrent workers write the same content
        return img, grade

    def _load_labelled(self, i):
        """Masked, colour-corrected RGB photo cropped to the skin bbox (3HW uint8) and its label maps (CHW uint8)."""
        stem = self.idx[i]
        img = cv2.imread(os.path.join(self.root, "whole", f"{stem}.jpg"))
        skin = cv2.imread(os.path.join(self.root, "labels", "skin_area", f"{stem}.png"), 0) > 127
        lesion = (cv2.imread(os.path.join(self.root, "labels", "lesion_area", f"{stem}.png"), 0) > 127) & skin
        ys, xs = skin.any(1).nonzero()[0], skin.any(0).nonzero()[0]
        y0, y1, x0, x1 = ys[0], ys[-1], xs[0], xs[-1]
        # crop first: everything outside the skin bbox is masked to 0 and ignored by colour constancy anyway
        img = img[y0 : y1 + 1, x0 : x1 + 1] * skin[y0 : y1 + 1, x0 : x1 + 1, None]
        if self.color_constancy == "shades_of_gray":
            img = self._shades_of_gray_lut(img)
        else:
            img = color_constancy(img, self.color_constancy)  # no-op by default; after masking, as in WholeBodyTestDataset
        lesion = lesion[y0 : y1 + 1, x0 : x1 + 1]
        if self.source == "masks_rater3":
            grade = self.grades[stem][:, None, None] * lesion[None]  # CHW
        else:
            npz = np.load(os.path.join(self.teacher_dir, f"{stem}.npz"))
            assert tuple(npz["bbox"]) == (y0, y1, x0, x1), f"teacher map geometry mismatch for {stem}"
            g = teacher_grade_map(npz, self.teacher_rule, self.lesion_threshold)  # C h w (teacher frame)
            g = cv2.resize(np.ascontiguousarray(g.transpose(1, 2, 0)), (x1 - x0 + 1, y1 - y0 + 1), interpolation=cv2.INTER_NEAREST)
            grade = g.transpose(2, 0, 1) * lesion[None]  # CHW
        img = torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)))
        return img, torch.from_numpy(np.ascontiguousarray(grade.astype(np.uint8)))

    def __getitem__(self, i):
        img, grade = self.load_labelled(i)
        # The 4 sign grades (0-3) are packed into one uint8 channel (2 bits per sign) for the geometric transforms:
        # masks are resampled nearest-neighbour, so every output pixel copies one source pixel and the packed value
        # unpacks to exactly the per-channel result, at a quarter of the cost.
        shifts = torch.arange(grade.shape[0], dtype=torch.uint8)[:, None, None] * 2
        packed = (grade << shifts).sum(0, keepdim=True, dtype=torch.uint8)  # 1HW
        img, seg = self.transforms(tv_tensors.Image(img), tv_tensors.Mask(packed))
        seg = (seg.as_subclass(torch.Tensor) >> shifts[None]) & 3  # N1hw -> NChw
        img = norm_transforms(img.as_subclass(torch.Tensor))  # N3HW
        return {"img": img, "seg": seg.long()}  # NCHW

    def __len__(self):
        return len(self.idx)


class ROIDataset(Dataset):
    def __init__(self, img_path, seg_path, class_path, transforms, idx, label_agg=None, color_constancy=None):
        """Dataset for training ROI model and whole-body model.

        Args:
            img_path (str): Directory path where images are stored.
            seg_path (str): Directory path where segment labelse are stored.
            class_path (str): Path where the severity class information is stored.
            transforms :
            idx (List): List of individual image file paths.
            label_agg (str, optional): None (default) keeps all 2 masks x 5 grades;
                "consensus" uses the union of the masks and the per-sign median grade (1 x 1 labels).
        """
        assert label_agg in (None, "consensus"), label_agg
        self.transforms = transforms
        self.img_path = img_path
        self.seg_path = seg_path
        self.idx = idx
        self.label_agg = label_agg
        self.color_constancy = color_constancy

        with open(class_path, "rb") as f:
            data = pickle.load(f)
            index = list(data["index"])
        self.anno = data["annotations"][[index.index(os.path.basename(x).split(".")[0]) for x in self.idx], :4]

        self.labellers = ["동현", "재성"]

    def __getitem__(self, i):
        file = self.idx[i]
        img = color_constancy(read_image(str(Path(self.img_path) / (file.split(".")[0] + ".jpg"))), self.color_constancy)  # 3HW
        grade = torch.LongTensor(self.anno[i]).T  # L'C
        seg = torch.stack(
            [read_image(str(Path(self.seg_path) / l / (file.split(".")[0] + ".png")), ImageReadMode.GRAY) for l in self.labellers]
        )  # L1HW

        seg = tv_tensors.Mask(seg)
        img, seg = self.transforms(img, seg)
        ori_img = torch.permute(torch.flip(img, dims=(0,)), dims=(1, 2, 0))  # 3(RGB)HW -> HW3(BGR)
        img = norm_transforms(img)
        seg = seg.bool().squeeze(1)  # LHW
        if self.label_agg == "consensus":
            seg = seg.any(0, keepdim=True)  # 1HW
            grade = grade.median(0, keepdim=True).values  # 1C

        area_frac = seg.float().mean((1, 2))
        return {
            "img": img,
            "seg": seg,
            "area": area2score(area_frac),
            "area_frac": area_frac,
            "grade": grade,
            "ori_img": ori_img,
            "file_name": file.split(".")[0] + ".jpg",
        }

    def __len__(self):
        return len(self.idx)


def read_split(dataset_name, split):
    """Photo ids (file stems) of configs/splits/<dataset_name>_<split>.txt (see scripts_rev/make_splits.py)."""
    with open(os.path.join(SPLIT_DIR, f"{dataset_name}_{split}.txt"), "r") as f:
        return set(x.strip() for x in f if x.strip())


def get_dataset(dataset_name, split_ratio=0.2, step_size=128, wholebody=False, split=None, label_agg=None,
                patch_size_multiplier=PATCH_SIZE_MULTIPLIER, color_jitter="default", color_constancy=None,
                lesion_source=None, teacher_dir=None, teacher_rule="lesion_conditional", lesion_threshold=2):
    """Return a specific dataset requested.

    Args:
        dataset_name (str): The name of the dataset.
        split_ratio (float, optional): Split ratio of the training to tuning(val) dataset. Defaults to 0.2.
        step_size (int, optional): Defaults to 128.
        wholebody (bool, optional): Use a different image transformation to ROI images when training whole-body model. Defaults to False.
        split (str, optional): Patient-level split of 20_ext_whole / 21_ext_child (configs/splits). Defaults to None (all photos).
        label_agg (str, optional): Label aggregation for the roi_train train/tune splits only (None or "consensus").
        patch_size_multiplier (float, optional): Whole-body test scale (photo pixels per model pixel). Defaults to 1.5.
        color_jitter (str, optional): Training ColorJitter, "default" (paper) or "brightness_contrast" (no saturation/hue).
        color_constancy (str, optional): None (paper) or "shades_of_gray", applied to every image before normalisation.
        lesion_source, teacher_dir, teacher_rule, lesion_threshold: only for "wb_lesion_train" (revision W1; see
            WholeBodyLesionTrainDataset). Its split defaults to "train" (configs/splits/20_ext_whole_train.txt).

    Raises:
        ValueError: Raise error if the requested dataset is not listed.

    Returns:
        Dataset
    """

    if split is not None and dataset_name not in ("20_ext_whole", "21_ext_child", "wb_lesion_train"):
        raise ValueError(f"split is only defined for 20_ext_whole / 21_ext_child, not {dataset_name}")

    # Train datasets
    if dataset_name == "roi_train":
        with open("data/'19/classes/train.txt", "r") as f:
            train_idx, val_idx = train_test_split(f.read().split("\n"), test_size=split_ratio, random_state=42)

        return ROIDataset(
            "data/'19/images/Int. (SNU)",
            "data/'19/labels/Int. (SNU)",
            "data/'19/classes/meta_result.pkl",
            with_color_jitter(roi_train_transforms if wholebody else train_transforms, color_jitter),
            train_idx,
            label_agg=label_agg,
            color_constancy=color_constancy,
        ), ROIDataset(
            "data/'19/images/Int. (SNU)",
            "data/'19/labels/Int. (SNU)",
            "data/'19/classes/meta_result.pkl",
            roi_test_transforms if wholebody else test_transforms,
            val_idx,
            label_agg=label_agg,
            color_constancy=color_constancy,
        )
    elif dataset_name == "wb_train":
        train_idx, val_idx = train_test_split(os.listdir("data/'20 Int. (SNU-adult)/images/NL"), test_size=split_ratio, random_state=42)
        return WholeBodyTrainDataset(
            "data/'20 Int. (SNU-adult)/images/NL",
            with_color_jitter(wholebody_train_transforms, color_jitter),
            train_idx,
            color_constancy=color_constancy,
        ), WholeBodyTrainDataset(
            "data/'20 Int. (SNU-adult)/images/NL",
            wholebody_test_transforms,
            val_idx,
            color_constancy=color_constancy,
        )

    elif dataset_name == "wb_lesion_train":
        # SNUBH-adult WB photos of the train patients only (holdout/test patients never seen); no tune split (val stays ROI + non-AD).
        root = "data/'20 Ext. (SNUBH-adult)"
        return WholeBodyLesionTrainDataset(
            root,
            sorted(read_split("20_ext_whole", split or "train")),
            with_color_jitter(wholebody_lesion_train_transforms, color_jitter),
            lesion_source,
            teacher_dir=teacher_dir,
            teacher_rule=teacher_rule,
            class_path=f"{root}/classes/피부질환_metadata.xlsx",
            lesion_threshold=lesion_threshold,
            color_constancy=color_constancy,
        )

    # Test datasets
    elif dataset_name == "19_int":
        with open("data/'19/classes/test.txt", "r") as f:
            test_idx = f.read().split("\n")
        return ROIDataset(
            "data/'19/images/Int. (SNU)",
            "data/'19/labels/Int. (SNU)",
            "data/'19/classes/meta_result.pkl",
            test_transforms,
            test_idx,
            color_constancy=color_constancy,
        )
    elif dataset_name == "19_ext":
        return ROIDataset(
            "data/'19/images/Ext. (SNUBH)",
            "data/'19/labels/Ext. (SNUBH)",
            "data/'19/classes/meta_result.pkl",
            test_transforms,
            os.listdir("data/'19/labels/Ext. (SNUBH)/동현"),
            color_constancy=color_constancy,
        )
    elif dataset_name == "20_int":
        return WholeBodyTestDataset(
            "data/'20 Int. (SNU-adult)/images/AD",
            None,
            "data/'20 Int. (SNU-adult)/classes/meta_result.pkl",
            test_transforms,
            os.listdir("data/'20 Int. (SNU-adult)/images/AD"),
            "data/'20 Int. (SNU-adult)/masks/AD",
            step_size,
            patch_size_multiplier=patch_size_multiplier,
            color_constancy=color_constancy,
        )
    elif dataset_name == "20_ext":
        return WholeBodyTestDataset(
            "data/'20 Ext. (SNUBH-adult)/selected",
            None,  # "data/'20 Ext. (SNUBH-adult)/labels/lesion_area",
            "data/'20 Ext. (SNUBH-adult)/classes/meta_result.pkl",
            test_transforms,
            os.listdir("data/'20 Ext. (SNUBH-adult)/selected"),
            "data/'20 Ext. (SNUBH-adult)/masks",
            step_size,
            patch_size_multiplier=patch_size_multiplier,
            color_constancy=color_constancy,
        )
    elif dataset_name in ("20_ext_whole", "21_ext_child"):
        # SNUBH whole-body photos with pixel lesion masks and single-rater (WB test rater 3) sign grades.
        if dataset_name == "20_ext_whole":
            root, img_dir, class_path = "data/'20 Ext. (SNUBH-adult)", "whole", "classes/피부질환_metadata.xlsx"
        else:
            root, img_dir, class_path = "data/'21 Ext. (SNUBH-child)", "images", "classes/meta_result.pkl"
        idx = sorted(os.listdir(f"{root}/{img_dir}"))
        if split is not None:
            keep = read_split(dataset_name, split)
            idx = [x for x in idx if x.split(".")[0] in keep]
        return WholeBodyTestDataset(
            f"{root}/{img_dir}",
            f"{root}/labels/lesion_area",
            f"{root}/{class_path}",
            test_transforms,
            idx,
            f"{root}/labels/skin_area",
            step_size,
            img_ext=".jpg",
            mask_threshold=127,
            patch_size_multiplier=patch_size_multiplier,
            color_constancy=color_constancy,
        )

    # Prediction datasets
    elif dataset_name == "roi_predict":
        return ROIPredict("data/roi_predict", color_constancy=color_constancy)
    elif dataset_name == "wb_predict":
        return WholeBodyPredictDataset(
            "data/wb_predict/image", "data/wb_predict/mask", patch_size_multiplier=patch_size_multiplier, color_constancy=color_constancy
        )
    else:
        raise ValueError()


if __name__ == "__main__":

    with open("data/'19/classes/train.txt", "r") as f:
        dataset = ROIDataset(
            "data/'19/images/Int. (SNU)",
            "data/'19/labels/Int. (SNU)",
            "data/'19/classes/meta_result.pkl",
            train_transforms,
            idx=f.read().split("\n"),
        )

    weights = np.array([np.unique(dataset.anno[:, i], return_counts=True)[1] for i in range(4)])  # Cc(num_cuts+1)
    weights[:, 0] = weights[:, 0]  #  + weights.sum(1)  # whole body (divided by the number of seg labels)
    weights = 1.0 / weights
    weights = weights / weights.sum(1, keepdims=True) * 4  # Normalize
    weights = 0.5 * (1.0 + weights)
    print("Weights for class-imbalance")
    print(weights)

    # mean_h, mean_w = 0, 0
    # for i in tqdm(range(len(dataset))):
    #     img = cv2.imread(os.path.join(dataset.img_path, dataset.idx[i]))
    #     h, w = img.shape[:2]
    #     mean_h += h
    #     mean_w += w
    # mean_h /= len(dataset)
    # mean_w /= len(dataset)
    # print(f"mean size : ({mean_h}, {mean_w})")

    """
    Adopted from https://kozodoi.me/blog/20210308/compute-image-stats
    """
    ####### COMPUTE MEAN / STD
    image_size = 256
    test_transforms = v2.Compose(
        [
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32),
            Scale(),
            v2.Normalize(mean=(0, 0, 0), std=(1, 1, 1)),
        ]
    )
    with open("data/'19/classes/train.txt", "r") as f:
        dataset = ROIDataset(
            "data/'19/images/Int. (SNU)",
            "data/'19/labels/Int. (SNU)",
            "data/'19/classes/meta_result.pkl",
            test_transforms,
            idx=f.read().split("\n"),
        )
    image_loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=47, pin_memory=True)
    # placeholders
    psum = torch.tensor([0.0, 0.0, 0.0])
    psum_sq = torch.tensor([0.0, 0.0, 0.0])

    # loop through images
    for data in tqdm(image_loader):
        inputs = data["img"]
        mask = data["seg"]
        grade = data["grade"]
        psum += inputs.sum(axis=[0, 2, 3])
        psum_sq += (inputs**2).sum(axis=[0, 2, 3])

    ####### FINAL CALCULATIONS

    # pixel count
    count = len(dataset) * image_size * image_size

    # mean and std
    total_mean = psum / count
    total_var = (psum_sq / count) - (total_mean**2)
    total_std = torch.sqrt(total_var)

    # output
    print("mean: " + str(total_mean))
    print("std:  " + str(total_std))
