import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

class CustomCrop(torch.nn.Module):
    def __init__(self, size, th=0.01, n=10):
        """A custom transformation module that selectively crops nonzero area.

        Args:
            size (Tuple[int, int]): Size of the patch.
            th (float, optional): The threshold value of minimum proportion of nonzero area. Defaults to 0.125.
            n (int, optional): Number of patches to be extracted from a single image. Defaults to 10, which is the same copy number of a roi image.
        """
        super().__init__()
        self.size = size
        self.th = th
        self.n = n

    def forward(self, img):
        random_size = min(min(img.shape[1:]), torch.randint(self.size[0], self.size[1]+1, (1,)).item())
        x_high = img.shape[2] - random_size
        y_high = img.shape[1] - random_size
        images = []
        for i in range(self.n): 
            while True:
                x = torch.randint(0, x_high, (1,)).item()
                y = torch.randint(0, y_high, (1,)).item()
                crop = img[:, y : y + random_size, x : x + random_size]
                if (crop > 0).sum().item() / crop.numel() > self.th:
                    break
            images.append(crop)

        return torch.stack(images)

# ROI/whole-body test
test_transforms = v2.Compose(
    [
        v2.Resize((256, 256), antialias=True),
    ]
)

# ROI tuning(val) for training whole-body model
roi_test_transforms = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomAffine(degrees=180, translate=(0.5, 0.5)),
        v2.Resize((256, 256), antialias=True),
    ]
)

# ROI train
train_transforms = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomPerspective(),
        v2.RandomRotation(180),
        v2.RandomResizedCrop((256, 256), scale=(0.25, 1.0), antialias=True, ratio=(1.0, 1.0)),
        v2.RandomApply([v2.RandomResize(128, 256, antialias=True), v2.Resize((256, 256), antialias=True)]),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    ]
)

# ROI/whole-body train
roi_train_transforms = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomPerspective(),
        v2.RandomRotation(180),
        v2.RandomApply([v2.RandomAffine(degrees=0, translate=(0.5, 0.5))]),
        v2.RandomResizedCrop((256, 256), scale=(0.25, 1.0), antialias=True, ratio=(1.0, 1.0)),
        v2.RandomApply([v2.RandomResize(128, 256, antialias=True), v2.Resize((256, 256), antialias=True)]),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    ]
)

# whole-body train
wholebody_train_transforms = v2.Compose(
    [
        v2.Pad(128),
        v2.RandomHorizontalFlip(),
        v2.RandomPerspective(),
        v2.RandomRotation(180),
        CustomCrop((256, 512)),
        v2.Resize((256, 256), antialias=True),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    ]
)

# whole-body tuning
wholebody_test_transforms = v2.Compose(
    [
        v2.Pad(128),
        CustomCrop((384, 384)),
        v2.Resize((256, 256), antialias=True)
    ]
)

norm_transforms = v2.Compose(
    [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.7040, 0.5334, 0.4461), std=(0.1202, 0.1145, 0.1158)),
    ]
)

# Revision options (config-gated; the defaults return the objects above unchanged)
def with_color_jitter(transforms, mode="default"):
    """mode "default": `transforms` unchanged; "brightness_contrast": its ColorJitter keeps only brightness/contrast 0.2."""
    if mode == "default":
        return transforms
    if mode != "brightness_contrast":
        raise ValueError(f"Unknown color_jitter mode: {mode}")
    return v2.Compose(
        [v2.ColorJitter(brightness=0.2, contrast=0.2) if isinstance(t, v2.ColorJitter) else t for t in transforms.transforms]
    )


def color_constancy(img, method=None, p=6):
    """Per-image colour constancy on a uint8 image (torch C x H x W, or numpy H x W x C as read by cv2).

    method None: unchanged. "shades_of_gray": Shades of Gray (Finlayson & Trezzi, 2004), Minkowski norm p, illuminant
    estimated on non-background pixels only (any channel > 0); output rounded and clipped to the uint8 range.
    Channel order (RGB/BGR) does not matter: the correction is a per-channel gain.
    """
    if method is None:
        return img
    if method != "shades_of_gray":
        raise ValueError(f"Unknown color_constancy method: {method}")
    is_torch = isinstance(img, torch.Tensor)
    x = img.double() if is_torch else torch.from_numpy(img).permute(2, 0, 1).double()  # CHW
    fg = (x > 0).any(0)
    if not fg.any():
        return img
    illum = (x[:, fg] ** p).mean(1) ** (1.0 / p)  # C
    illum = (illum / illum.norm()).clamp(min=1e-6)
    out = (x / (illum * 3**0.5)[:, None, None]).round().clamp(0, 255).to(torch.uint8)
    return out if is_torch else out.permute(1, 2, 0).numpy()


# Whole-body LESION source (revision W1; config-gated, unused by default)
class PairedCustomCrop(torch.nn.Module):
    def __init__(self, size, th=0.01, n=10):
        """CustomCrop for an (image, label maps) pair: the same n random square windows are cut from both.

        The window side is drawn once per call from [size[0], size[1]] (as in CustomCrop); a window is accepted when
        more than `th` of its image values are non-zero (background is zeroed). Returns (tv_tensors.Image N3hw,
        tv_tensors.Mask NChw), so the following v2 transforms resize labels with nearest-neighbour interpolation and
        ColorJitter leaves them untouched.
        """
        super().__init__()
        self.size = size
        self.th = th
        self.n = n

    def forward(self, img, seg):
        random_size = min(min(img.shape[1:]), torch.randint(self.size[0], self.size[1] + 1, (1,)).item())
        x_high = img.shape[2] - random_size
        y_high = img.shape[1] - random_size
        images, segs = [], []
        for _ in range(self.n):
            while True:
                x = torch.randint(0, x_high + 1, (1,)).item()
                y = torch.randint(0, y_high + 1, (1,)).item()
                crop = img[:, y : y + random_size, x : x + random_size]
                if (crop > 0).sum().item() / crop.numel() > self.th:
                    break
            images.append(torch.as_tensor(crop))
            segs.append(torch.as_tensor(seg[:, y : y + random_size, x : x + random_size]))
        return tv_tensors.Image(torch.stack(images)), tv_tensors.Mask(torch.stack(segs))


# whole-body lesion-source train: wholebody_train_transforms applied jointly to (image, sign-grade maps)
wholebody_lesion_train_transforms = v2.Compose(
    [
        v2.Pad(128),
        v2.RandomHorizontalFlip(),
        v2.RandomPerspective(),
        v2.RandomRotation(180),
        PairedCustomCrop((256, 512)),
        v2.Resize((256, 256), antialias=True),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    ]
)
