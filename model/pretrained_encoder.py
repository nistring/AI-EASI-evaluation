"""ImageNet-pretrained ResNet-50 encoder for the HPU-Net (revision experiment; off by default).

Selected with `model.ablation_study.encoder: resnet50_imagenet` and used by both the prior and the posterior
`_HierarchicalCore`. It returns the same contract as the original 9-level residual encoder, so the truncated decoder
and `_StitchingDecoder` are unchanged: 9 feature maps at strides 1, 2, ..., 256 (256, 128, ..., 1 px for a 256 x 256
input) with `channels_per_block` channels (24, 48, 96, 192, 192, 192, 192, 192, 192).

Level mapping (256 x 256 input):
    level 0 @256: one Res_block on the raw input (in_channels -> 24)                       [new, random init]
    level 1 @128: ResNet stem conv1 -> bn1 -> relu (64)        -> 1x1 conv -> 48          [pretrained + new proj]
    level 2 @64 : maxpool -> layer1 (256)                      -> 1x1 conv -> 96
    level 3 @32 : layer2 (512)                                 -> 1x1 conv -> 192
    level 4 @16 : layer3 (1024)                                -> 1x1 conv -> 192
    level 5 @8  : layer4 (2048)                                -> 1x1 conv -> 192
    levels 6-8 @4, 2, 1: Resize_down + blocks_per_level x Res_block(192), exactly as in the original encoder
The 1x1 projections are linear (the decoder's Res_blocks are pre-activated) and use the repo's orthogonal init.
avgpool/fc of the ResNet are dropped.

Input handling. The dataset normalises RGB with DS_MEAN/DS_STD (transforms.norm_transforms); the ResNet branch maps
the image channels back to [0, 1] and re-normalises them with ImageNet statistics (as baselines/two_stage.py does).
For the posterior the input is concat([seg (4 grade channels, values 0-3), img (3)]) (HierarchicalProbUNet.forward),
so conv1 gets 7 input channels: the pretrained RGB filters are kept for the image channels and the filters of the
extra (seg) channels are initialised to zero, so at initialisation the ResNet branch sees only the image; the seg
filters are trainable. Only the image channels are re-normalised. The level-0 Res_block sees the raw input (incl. seg).

BatchNorm. The ResNet's BatchNorm layers are frozen (ImageNet running statistics and affine parameters fixed, i.e.
torchvision FrozenBatchNorm2d semantics, as in detection fine-tuning). This keeps the HPU-Net free of batch-dependent
layers, so gradient accumulation on 1 GPU still reproduces the paper's 4-GPU DDP batch exactly, avoids batch
statistics over the 10 identical image copies per training image, and avoids a train/eval discrepancy. All conv
weights (and the projections) are trained with the model's optimizer/LR.
"""
from typing import List

import torch
import torch.nn as nn
from torchvision.ops.misc import FrozenBatchNorm2d

from .model_utils import Res_block, Resize_down, init_weights_orthogonal_normal

# transforms.norm_transforms (dataset statistics) and ImageNet statistics
DS_MEAN = (0.7040, 0.5334, 0.4461)
DS_STD = (0.1202, 0.1145, 0.1158)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODER_TYPES = ("resnet50_imagenet",)


class _FrozenBN(FrozenBatchNorm2d):
    """FrozenBatchNorm2d that keeps the input dtype (bf16 under autocast) instead of promoting to fp32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * (self.running_var + self.eps).rsqrt()
        bias = self.bias - self.running_mean * scale
        return x * scale.reshape(1, -1, 1, 1).to(x.dtype) + bias.reshape(1, -1, 1, 1).to(x.dtype)


class ResNet50Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels_per_block,
        num_image_channels: int = 3,
        activation_fn=nn.ReLU(),
        convs_per_block: int = 3,
        blocks_per_level: int = 3,
        pretrained: bool = True,
    ):
        """
        Args:
            in_channels: total input channels (3 for the prior; 4 seg + 3 image = 7 for the posterior).
            channels_per_block: output channels of the 9 levels (must have 9 entries).
            num_image_channels: the image is the LAST `num_image_channels` input channels (concat([seg, img])).
            pretrained: load torchvision ResNet50_Weights.IMAGENET1K_V1 (offline cache). False only for tests.
        """
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        assert len(channels_per_block) == 9, "ResNet50Encoder maps onto exactly 9 encoder levels"
        assert num_image_channels == 3 and in_channels >= 3
        self.in_channels = in_channels
        self.n_extra = in_channels - num_image_channels  # leading non-image (seg) channels

        a = torch.tensor(DS_STD).view(1, 3, 1, 1) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        b = (torch.tensor(DS_MEAN) - torch.tensor(IMAGENET_MEAN)).view(1, 3, 1, 1) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        # y = (x * ds_std + ds_mean - in_mean) / in_std = x * a + b  (fixed affine map, not trained / not in state_dict)
        self.register_buffer("renorm_a", a, persistent=False)
        self.register_buffer("renorm_b", b, persistent=False)

        # level 0 @ full resolution on the raw input
        self.level0 = Res_block(in_channels, channels_per_block[0], activation_fn=activation_fn, convs_per_block=convs_per_block)

        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None, norm_layer=_FrozenBN)
        if self.n_extra > 0:  # 7-channel conv1: [zero filters for seg channels, pretrained RGB filters]
            w = net.conv1.weight.data
            conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                conv1.weight.zero_()
                conv1.weight[:, self.n_extra:] = w
            net.conv1 = conv1
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # @H/2, 64
        self.maxpool = net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        del net  # avgpool / fc unused

        self.proj = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=0)
             for c_in, c_out in zip((64, 256, 512, 1024, 2048), channels_per_block[1:6])]
        )
        self.proj.apply(init_weights_orthogonal_normal)

        # levels 6-8: as in the original encoder (Resize_down then blocks_per_level Res_blocks)
        deep = []
        c = channels_per_block[5]
        for level in range(6, 9):
            blocks = [Resize_down()]
            for _ in range(blocks_per_level):
                blocks.append(Res_block(c, channels_per_block[level], activation_fn=activation_fn, convs_per_block=convs_per_block))
                c = channels_per_block[level]
            deep.append(nn.Sequential(*blocks))
        self.deep = nn.ModuleList(deep)

    def forward(self, inputs: torch.Tensor) -> List[torch.Tensor]:
        outputs = [self.level0(inputs)]
        img = inputs[:, self.n_extra:] * self.renorm_a + self.renorm_b
        x = torch.cat([inputs[:, : self.n_extra], img], dim=1) if self.n_extra > 0 else img
        x = self.stem(x)
        outputs.append(self.proj[0](x))
        x = self.layer1(self.maxpool(x))
        outputs.append(self.proj[1](x))
        for i, layer in enumerate((self.layer2, self.layer3, self.layer4), start=2):
            x = layer(x)
            outputs.append(self.proj[i](x))
        x = outputs[-1]
        for block in self.deep:
            x = block(x)
            outputs.append(x)
        return outputs
