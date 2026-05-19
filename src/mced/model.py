"""TEED — Tiny and Efficient Edge Detector, ported 1:1 from TEED-varia.

Architecture is **unchanged** from TEED (`TEED-varia/ted.py`); only the
input stem channel count is set to 1 (multi-Canny gray map) instead of
3 (RGB). The output is still TEED's list of multi-scale predictions:
three side outputs from blocks 1/2/3 and one fused output (`DoubleFusion`).
Each output is a single-channel logit map, same H x W as the input.

In MCED we drop TEED's tracing/tolerance loss and use the pixel
overshoot+undershoot loss from `mced.loss`; see README §4. The
optimisation can use only the final fused output or sum the loss over
all four (deep supervision) — both are supported by simply iterating
over the returned list.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Smish activation -------------------------------------------------------
# x * tanh(ln(1 + sigmoid(x)))
# (Wang et al., "Smish: A Novel Activation Function for Deep Learning
#  Methods", Electronics 11.4, 2022.)

@torch.jit.script
def _smish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.tanh(torch.log(1.0 + torch.sigmoid(x)))


class Smish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _smish(x)


# --- weight init -----------------------------------------------------------

def weight_init(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_normal_(m.weight, gain=1.0)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# --- building blocks (verbatim from TEED) ----------------------------------

class DoubleConvBlock(nn.Module):
    def __init__(self, in_features, mid_features, out_features=None,
                 stride=1, use_act=True):
        super().__init__()
        self.use_act = use_act
        if out_features is None:
            out_features = mid_features
        self.conv1 = nn.Conv2d(in_features, mid_features, 3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(mid_features, out_features, 3, padding=1)
        self.smish = Smish()

    def forward(self, x):
        x = self.smish(self.conv1(x))
        x = self.conv2(x)
        if self.use_act:
            x = self.smish(x)
        return x


class SingleConvBlock(nn.Module):
    def __init__(self, in_features, out_features, stride, use_ac=False):
        super().__init__()
        self.use_ac = use_ac
        self.conv = nn.Conv2d(in_features, out_features, 1, stride=stride, bias=True)
        if use_ac:
            self.smish = Smish()

    def forward(self, x):
        x = self.conv(x)
        return self.smish(x) if self.use_ac else x


class _DenseLayer(nn.Sequential):
    def __init__(self, input_features, out_features):
        super().__init__()
        self.add_module('conv1', nn.Conv2d(input_features, out_features,
                                           kernel_size=3, stride=1, padding=2, bias=True))
        self.add_module('smish1', Smish())
        self.add_module('conv2', nn.Conv2d(out_features, out_features,
                                           kernel_size=3, stride=1, bias=True))

    def forward(self, x):
        x1, x2 = x
        new_features = super().forward(_smish(x1))
        return 0.5 * (new_features + x2), x2


class _DenseBlock(nn.Sequential):
    def __init__(self, num_layers, input_features, out_features):
        super().__init__()
        for i in range(num_layers):
            layer = _DenseLayer(input_features, out_features)
            self.add_module(f'denselayer{i + 1}', layer)
            input_features = out_features


class UpConvBlock(nn.Module):
    def __init__(self, in_features, up_scale):
        super().__init__()
        self.constant_features = 16
        all_pads = [0, 0, 1, 3, 7]
        layers = []
        for i in range(up_scale):
            kernel_size = 2 ** up_scale
            pad = all_pads[up_scale]
            out_features = 1 if i == up_scale - 1 else self.constant_features
            layers.append(nn.Conv2d(in_features, out_features, 1))
            layers.append(Smish())
            layers.append(nn.ConvTranspose2d(out_features, out_features,
                                             kernel_size, stride=2, padding=pad))
            in_features = out_features
        self.features = nn.Sequential(*layers)

    def forward(self, x):
        return self.features(x)


class DoubleFusion(nn.Module):
    """TEED fusion before the final edge map prediction.

    The mid-channel count is ``in_ch * 8`` (was hard-coded as 24, which
    only worked for in_ch=3). Now also works for in_ch=4 — needed by
    architectures with a 4th encoder block. For in_ch=3 it is byte-for-
    byte identical to the original TEED weights, so existing
    checkpoints keep loading."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid_ch = in_ch * 8
        self.DWconv1 = nn.Conv2d(in_ch, mid_ch, kernel_size=3,
                                 stride=1, padding=1, groups=in_ch)
        self.PSconv1 = nn.PixelShuffle(1)
        self.DWconv2 = nn.Conv2d(mid_ch, mid_ch, kernel_size=3,
                                 stride=1, padding=1, groups=mid_ch)
        self.AF = Smish()

    def forward(self, x):
        attn = self.PSconv1(self.DWconv1(self.AF(x)))
        attn2 = self.PSconv1(self.DWconv2(self.AF(attn)))
        return _smish(((attn2 + attn).sum(1)).unsqueeze(1))


# --- the model ------------------------------------------------------------

class TEED(nn.Module):
    """Tiny and Efficient Edge Detector — MCED variant (1-channel input)."""

    IN_CHANNELS = 1  # multi-Canny gray map, edges=1 / bg=0

    def __init__(self):
        super().__init__()
        self.block_1 = DoubleConvBlock(self.IN_CHANNELS, 16, 16, stride=2)
        self.block_2 = DoubleConvBlock(16, 32, use_act=False)
        self.dblock_3 = _DenseBlock(1, 32, 48)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.side_1 = SingleConvBlock(16, 32, 2)
        self.pre_dense_3 = SingleConvBlock(32, 48, 1)

        self.up_block_1 = UpConvBlock(16, 1)
        self.up_block_2 = UpConvBlock(32, 1)
        self.up_block_3 = UpConvBlock(48, 2)

        self.block_cat = DoubleFusion(3, 3)

        self.apply(weight_init)

    @staticmethod
    def _slice(t, hw):
        h, w = hw
        if t.shape[-1] != w or t.shape[-2] != h:
            return F.interpolate(t, size=(h, w), mode='bicubic', align_corners=False)
        return t

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Returns four single-channel logit maps (same H, W as input):
        [side_1, side_2, side_3, fused]. The fused map is the final
        prediction; the side maps are for optional deep supervision."""
        assert x.ndim == 4, x.shape
        h, w = x.shape[-2], x.shape[-1]

        block_1 = self.block_1(x)
        block_1_side = self.side_1(block_1)

        block_2 = self.block_2(block_1)
        block_2_down = self.maxpool(block_2)
        block_2_add = block_2_down + block_1_side

        block_3_pre_dense = self.pre_dense_3(block_2_down)
        block_3, _ = self.dblock_3([block_2_add, block_3_pre_dense])

        out_1 = self._slice(self.up_block_1(block_1), (h, w))
        out_2 = self._slice(self.up_block_2(block_2), (h, w))
        out_3 = self._slice(self.up_block_3(block_3), (h, w))

        results = [out_1, out_2, out_3]
        fused = self.block_cat(torch.cat(results, dim=1))
        results.append(self._slice(fused, (h, w)))
        return results


class TEEDup(nn.Module):
    """Wider/deeper TEED for MCED (1-channel input).

    Combines Lever 1 (widen) and Lever 2 (deeper dense block) from
    TEED-varia/EXTENDING.md:
      * channel widths 24 / 48 / 72 (was 16 / 32 / 48)
      * dense block with 2 layers (was 1)
    Architecture, forward pass and output list are otherwise unchanged.
    ~180k params (~3× TEED). Use when TEED saturates on better data
    (loss plateau even with --rollback-on-plateau / better targets).
    """

    IN_CHANNELS = 1

    def __init__(self):
        super().__init__()
        self.block_1 = DoubleConvBlock(self.IN_CHANNELS, 24, 24, stride=2)
        self.block_2 = DoubleConvBlock(24, 48, use_act=False)
        self.dblock_3 = _DenseBlock(2, 48, 72)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.side_1 = SingleConvBlock(24, 48, 2)
        self.pre_dense_3 = SingleConvBlock(48, 72, 1)

        self.up_block_1 = UpConvBlock(24, 1)
        self.up_block_2 = UpConvBlock(48, 1)
        self.up_block_3 = UpConvBlock(72, 2)

        self.block_cat = DoubleFusion(3, 3)

        self.apply(weight_init)

    # _slice and forward inherited from TEED via class-level reference;
    # both are state-independent and only rely on attributes we set above.
    _slice = TEED.__dict__["_slice"]
    forward = TEED.forward


class TEEDdeep(nn.Module):
    """TEED with an added 4th encoder stage (Lever 3 from
    TEED-varia/EXTENDING.md).

    Adds one more downsample → dense block, doubling the receptive
    field (was ~32 px, becomes ~64 px on input). The TEED-width
    channels are kept; only depth grows. Forward returns FIVE outputs
    (4 side + 1 fused) instead of TEED's 4 (3 side + 1 fused).

    Useful when the model needs more global context — e.g. to decide
    "this is one continuous edge of an object" instead of evaluating
    each pixel locally.
    """

    IN_CHANNELS = 1

    def __init__(self):
        super().__init__()
        # Existing 3-block backbone, identical to TEED
        self.block_1 = DoubleConvBlock(self.IN_CHANNELS, 16, 16, stride=2)
        self.block_2 = DoubleConvBlock(16, 32, use_act=False)
        self.dblock_3 = _DenseBlock(1, 32, 48)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.side_1 = SingleConvBlock(16, 32, 2)
        self.pre_dense_3 = SingleConvBlock(32, 48, 1)
        self.up_block_1 = UpConvBlock(16, 1)
        self.up_block_2 = UpConvBlock(32, 1)
        self.up_block_3 = UpConvBlock(48, 2)

        # New 4th encoder stage at stride 8
        self.block_3 = DoubleConvBlock(48, 64, use_act=False)
        self.dblock_4 = _DenseBlock(2, 64, 96)
        self.side_2 = SingleConvBlock(32, 64, 2)
        self.pre_dense_4 = SingleConvBlock(64, 96, 1)
        self.up_block_4 = UpConvBlock(96, 3)              # up_scale=3 for stride 8

        # Fusion now takes 4 side outputs (was 3 in TEED/TEEDup)
        self.block_cat = DoubleFusion(4, 4)

        self.apply(weight_init)

    _slice = TEED.__dict__["_slice"]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        assert x.ndim == 4, x.shape
        h, w = x.shape[-2], x.shape[-1]

        block_1 = self.block_1(x)
        block_1_side = self.side_1(block_1)

        block_2 = self.block_2(block_1)
        block_2_down = self.maxpool(block_2)              # stride 4
        block_2_add = block_2_down + block_1_side

        block_3_pre_dense = self.pre_dense_3(block_2_down)
        dblock_3_out, _ = self.dblock_3(
            [block_2_add, block_3_pre_dense])             # stride 4, 48 ch

        # --- 4th stage ---
        block_3 = self.block_3(dblock_3_out)              # stride 4, 64 ch
        block_3_down = self.maxpool(block_3)              # stride 8, 64 ch
        block_2_side2 = self.side_2(block_2_down)         # stride 8, 64 ch (1x1 conv stride 2)
        block_3_add = block_3_down + block_2_side2

        block_4_pre_dense = self.pre_dense_4(block_3_down)
        block_4, _ = self.dblock_4(
            [block_3_add, block_4_pre_dense])             # stride 8, 96 ch

        out_1 = self._slice(self.up_block_1(block_1), (h, w))
        out_2 = self._slice(self.up_block_2(block_2), (h, w))
        out_3 = self._slice(self.up_block_3(dblock_3_out), (h, w))
        out_4 = self._slice(self.up_block_4(block_4), (h, w))

        results = [out_1, out_2, out_3, out_4]
        fused = self.block_cat(torch.cat(results, dim=1))
        results.append(self._slice(fused, (h, w)))
        return results


# Public dispatch: name → class. mced-train / mced-infer use this.
MODELS: dict[str, type[nn.Module]] = {
    "teed":     TEED,
    "teedup":   TEEDup,
    "teeddeep": TEEDdeep,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Backwards-compat alias: earlier versions exported the class as `TED`.
# Existing checkpoints saved under the TED state-dict are still loadable.
TED = TEED


if __name__ == "__main__":
    for name, cls in MODELS.items():
        m = cls()
        print(f"{name}: params={count_parameters(m):,}")
    x = torch.rand(2, 1, 352, 352)
    outs = m(x)
    for i, o in enumerate(outs):
        print(f"  out[{i}]: {tuple(o.shape)}")
