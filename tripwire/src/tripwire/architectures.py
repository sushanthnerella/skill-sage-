"""Surrogate architectures: FNO, U-Net, and BLNO.

All three expose the same interface -- ``(batch, n, n)`` vorticity in, the
next state out -- so the benchmark can swap them without touching the
rollout, trigger or evaluation code. That matters for the comparison: any
difference in results has to come from the architecture, not from a different
harness around it.

The three
---------
**FNO** (`fno.py`). Global spectral convolution with the kernel truncated to
the lowest modes. Resolution-flexible, cheap, and the reference architecture
of this literature. Its weakness is structural: it cannot represent structure
finer than ``modes``, which is exactly what the R2 viscosity shift produces.

**U-Net** (`UNet2d` below). Multiscale local convolutions with skip
connections. Repeatedly found to beat FNO on 2D long rollouts -- PDE-Refiner
reports 9.66 vs 6.45 correlation time on Kolmogorov flow, and The Well's
ConvNext U-Net beats FNO on most of its sixteen datasets. Its weakness is also
structural: a stack of 3x3 convolutions has a bounded receptive field, while
2D vorticity dynamics are *globally* coupled, because recovering velocity from
vorticity means solving a Poisson equation across the whole domain.

**BLNO** (`BLNO2d` below). Band-Limited Neural Operator: a U-Net backbone for
multiscale detail, an FNO block at the bottleneck for exact global coupling,
and a band-limiting projection after every nonlinearity.

Why BLNO is shaped that way
---------------------------
Two of its three ingredients come from measurements already in this project,
and the third from a property of the data that no architecture here exploits.

1. *Multiscale local processing* is what the literature says wins on 2D
   rollouts, so the backbone is a U-Net rather than a stack of spectral
   layers.

2. *Global coupling* is a physical requirement, not a preference. The
   streamfunction solve ``laplacian(psi) = -w`` is non-local: a vortex
   anywhere changes the velocity everywhere. A purely convolutional network
   has to approximate that with depth. One spectral block at the coarsest
   level supplies it directly and cheaply, since at the bottleneck the grid is
   small.

3. *Band limiting* enforces an exact invariant of the training data. Our
   ground-truth solver applies the 2/3 dealiasing rule after every nonlinear
   evaluation, so the true solution has **exactly zero** energy above that
   cutoff -- measured at 3.6e-16 of total energy across the training set. Any
   spectral content a surrogate places above the cutoff is therefore not
   approximation error but provable artifact. A pointwise nonlinearity applied
   in physical space manufactures exactly that content, and it folds back onto
   resolved modes: the classical aliasing mechanism, and a documented cause of
   neural-operator divergence. A pseudo-spectral solver answers this by
   dealiasing after each nonlinear product. BLNO does the same thing to its
   own activations.

Point 3 is the part with a sharp, falsifiable consequence for the benchmark:
if the spectral-tail failure mode becomes architecturally impossible, then the
`spectral_tail` trigger should stop working on BLNO while `residual_ema`
continues to. That is a prediction about *detector* behaviour derived from an
*architecture* change, and it is testable with machinery this project already
has.

Honesty about novelty
---------------------
Band-limiting in neural operators is not new. The Convolutional Neural
Operator band-limits around its activations via anti-aliased resampling, and
McCabe et al. address aliasing in spectral operators by other means. U-Net
backbones with spectral blocks also exist (PDEArena's U-FNet family). BLNO's
specific combination -- and in particular using a *known exact* spectral
invariant of the data as a hard architectural constraint rather than a
regulariser or a generic smoothing device -- is the part worth testing, along
with the architecture/detector interaction above. See `docs/07-architectures.md`
for the novelty check and what survived it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fno import FNO2d, FNOConfig, SpectralConv2d, count_parameters

__all__ = [
    "UNetConfig",
    "UNet2d",
    "BLNOConfig",
    "BLNO2d",
    "band_limit",
    "build_model",
    "ARCHITECTURES",
]



def _groups(channels: int, preferred: int = 4) -> int:
    """Largest divisor of ``channels`` that is at most ``preferred``.

    GroupNorm requires the channel count to be divisible by the group count.
    Deriving the groups from the channels keeps every width valid, rather than
    silently restricting widths to multiples of four and making the
    parameter-matching sweep awkward.
    """
    for g in range(min(preferred, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


# --------------------------------------------------------------------------
# Band limiting
# --------------------------------------------------------------------------


def band_limit(x: torch.Tensor, keep_fraction: float = 2.0 / 3.0) -> torch.Tensor:
    """Zero every Fourier mode above ``keep_fraction`` of Nyquist.

    Operates on ``(batch, channels, h, w)`` and applies the cutoff
    independently per axis, matching the box-shaped 2/3 rule the ground-truth
    solver uses (`solver.dealias_mask`). Using the same mask shape as the data
    generator is deliberate: the point is to enforce *the* invariant the data
    satisfies, not a similar-looking one.

    Implemented with ``rfft2``/``irfft2``, so the output is exactly real and
    the operation is its own projection -- applying it twice changes nothing.
    """
    *_, height, width = x.shape
    x_ft = torch.fft.rfft2(x, norm="ortho")

    cut_h = int(keep_fraction * (height // 2))
    cut_w = int(keep_fraction * (width // 2))

    mask_h = torch.zeros(height, device=x.device, dtype=torch.bool)
    mask_h[: cut_h + 1] = True
    if cut_h > 0:
        mask_h[-cut_h:] = True  # negative frequencies live at the end
    mask_w = torch.zeros(x_ft.shape[-1], device=x.device, dtype=torch.bool)
    mask_w[: cut_w + 1] = True

    x_ft = x_ft * (mask_h[:, None] & mask_w[None, :])
    return torch.fft.irfft2(x_ft, s=(height, width), norm="ortho")


# --------------------------------------------------------------------------
# U-Net
# --------------------------------------------------------------------------


@dataclass
class UNetConfig:
    width: int = 18
    """Channel count at the finest level; doubles at each downsampling.

    18 is chosen to parameter-match FNO (942k vs 926k, within 2%). The
    comparison is meaningless otherwise: a bigger model winning tells you
    nothing about the architecture.
    """

    n_levels: int = 3
    """Number of downsampling steps."""

    predict_increment: bool = True

    def __post_init__(self) -> None:
        if self.n_levels < 1:
            raise ValueError("n_levels must be >= 1")


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm and GELU.

    Convolutions are ``padding_mode='circular'`` throughout. The domain is a
    periodic torus, so zero padding would inject a spurious boundary that the
    PDE does not have -- and the surrogate would spend capacity learning to
    undo an artefact of its own architecture.
    """

    def __init__(self, in_ch: int, out_ch: int, groups: int = 4):
        super().__init__()
        g = _groups(out_ch, groups)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="circular")
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="circular")
        self.norm2 = nn.GroupNorm(g, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(self.norm2(self.conv2(x)))


class UNet2d(nn.Module):
    """Multiscale convolutional surrogate.

    Input  : ``(batch, n, n)`` vorticity at time t
    Output : ``(batch, n, n)`` vorticity at time t + dt
    """

    def __init__(self, config: UNetConfig | None = None):
        super().__init__()
        self.config = config or UNetConfig()
        c = self.config
        widths = [c.width * (2**i) for i in range(c.n_levels + 1)]

        self.stem = nn.Conv2d(3, widths[0], 3, padding=1, padding_mode="circular")
        self.down = nn.ModuleList(
            [ConvBlock(widths[i], widths[i + 1]) for i in range(c.n_levels)]
        )
        self.bottleneck = ConvBlock(widths[-1], widths[-1])
        self.up_convs = nn.ModuleList(
            [
                nn.Conv2d(widths[i + 1], widths[i], 1)
                for i in reversed(range(c.n_levels))
            ]
        )
        self.up_blocks = nn.ModuleList(
            [
                ConvBlock(widths[i] * 2, widths[i])
                for i in reversed(range(c.n_levels))
            ]
        )
        self.head = nn.Conv2d(widths[0], 1, 1)
        self._grid_cache: dict[tuple, torch.Tensor] = {}

    def _grid(self, batch: int, n: int, device, dtype) -> torch.Tensor:
        key = (n, str(device), str(dtype))
        if key not in self._grid_cache:
            coords = torch.linspace(0, 1, n + 1, device=device, dtype=dtype)[:-1]
            gx = coords.view(1, n, 1).expand(1, n, n)
            gy = coords.view(1, 1, n).expand(1, n, n)
            self._grid_cache[key] = torch.cat([gx, gy], dim=0)
        return self._grid_cache[key].unsqueeze(0).expand(batch, 2, n, n)

    def _trunk(self, w: torch.Tensor) -> torch.Tensor:
        batch, n, _ = w.shape
        grid = self._grid(batch, n, w.device, w.dtype)
        x = torch.cat([w.unsqueeze(1), grid], dim=1)
        x = self.stem(x)

        skips = []
        for block in self.down:
            skips.append(x)
            x = block(F.avg_pool2d(x, 2))

        x = self.bottleneck(x)

        for conv, block, skip in zip(self.up_convs, self.up_blocks, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = conv(x)
            x = block(torch.cat([x, skip], dim=1))
        return x

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        out = self.head(self._trunk(w)).squeeze(1)
        return w + out if self.config.predict_increment else out


# --------------------------------------------------------------------------
# BLNO
# --------------------------------------------------------------------------


@dataclass
class BLNOConfig:
    width: int = 14
    """Parameter-matched to FNO and U-Net: 889k against 926k and 942k."""

    n_levels: int = 2
    """Fewer levels than the plain U-Net: the spectral bottleneck supplies the
    global coupling that would otherwise require more downsampling."""

    modes: int = 8
    """Fourier modes kept by the bottleneck spectral block.

    At two downsamplings a 64x64 input reaches a 16x16 bottleneck, which
    supports at most 8 modes; asking for more would silently waste parameters.
    """

    keep_fraction: float = 2.0 / 3.0
    """Band-limiting cutoff, as a fraction of Nyquist. Matches the solver."""

    band_limit_activations: bool = True
    """Project after every nonlinearity, not only at the output.

    Set False for the ablation that isolates how much of BLNO's behaviour comes
    from the projection as opposed to the U-Net + spectral-bottleneck backbone.
    """

    predict_increment: bool = True


class BandLimitedConvBlock(nn.Module):
    """Convolution block that projects back onto the band after each GELU.

    This mirrors what a pseudo-spectral solver does with its nonlinear term:
    evaluate in physical space, then immediately remove the out-of-band
    content the product created, before it can alias onto resolved modes.
    """

    def __init__(self, in_ch: int, out_ch: int, keep_fraction: float,
                 enabled: bool = True, groups: int = 4):
        super().__init__()
        g = _groups(out_ch, groups)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="circular")
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="circular")
        self.norm2 = nn.GroupNorm(g, out_ch)
        self.keep_fraction = keep_fraction
        self.enabled = enabled

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        # Below ~8 points a 2/3 cutoff leaves almost nothing; skip rather than
        # annihilate the coarsest representation.
        if not self.enabled or x.shape[-1] < 8:
            return x
        return band_limit(x, self.keep_fraction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._project(F.gelu(self.norm1(self.conv1(x))))
        return self._project(F.gelu(self.norm2(self.conv2(x))))


class SpectralBottleneck(nn.Module):
    """Global mixing at the coarsest level.

    One FNO-style spectral convolution plus a pointwise path. Placed at the
    bottleneck because that is where it is cheapest -- the grid is smallest --
    and where global coupling is most natural to express.

    The physical motivation is specific: recovering velocity from vorticity
    requires solving a Poisson equation over the whole domain, so the true
    update operator is non-local. A convolutional stack can only approximate
    that through depth; a spectral block represents it directly.
    """

    def __init__(self, channels: int, modes: int):
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes, modes)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        self.norm = nn.GroupNorm(_groups(channels), channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.spectral(x) + self.pointwise(x)))


class BLNO2d(nn.Module):
    """Band-Limited Neural Operator.

    U-Net backbone, spectral bottleneck, band-limiting after every
    nonlinearity and at the output.

    Input  : ``(batch, n, n)`` vorticity at time t
    Output : ``(batch, n, n)`` vorticity at time t + dt, band-limited
    """

    def __init__(self, config: BLNOConfig | None = None):
        super().__init__()
        self.config = config or BLNOConfig()
        c = self.config
        widths = [c.width * (2**i) for i in range(c.n_levels + 1)]
        kf, bl = c.keep_fraction, c.band_limit_activations

        self.stem = nn.Conv2d(3, widths[0], 3, padding=1, padding_mode="circular")
        self.down = nn.ModuleList(
            [BandLimitedConvBlock(widths[i], widths[i + 1], kf, bl)
             for i in range(c.n_levels)]
        )
        # Spectral modes cannot exceed what the coarsest grid can represent;
        # the caller's `modes` is an upper bound, not a promise.
        self.bottleneck = SpectralBottleneck(widths[-1], c.modes)
        self.up_convs = nn.ModuleList(
            [nn.Conv2d(widths[i + 1], widths[i], 1)
             for i in reversed(range(c.n_levels))]
        )
        self.up_blocks = nn.ModuleList(
            [BandLimitedConvBlock(widths[i] * 2, widths[i], kf, bl)
             for i in reversed(range(c.n_levels))]
        )
        self.head = nn.Conv2d(widths[0], 1, 1)
        self._grid_cache: dict[tuple, torch.Tensor] = {}

    def _grid(self, batch: int, n: int, device, dtype) -> torch.Tensor:
        key = (n, str(device), str(dtype))
        if key not in self._grid_cache:
            coords = torch.linspace(0, 1, n + 1, device=device, dtype=dtype)[:-1]
            gx = coords.view(1, n, 1).expand(1, n, n)
            gy = coords.view(1, 1, n).expand(1, n, n)
            self._grid_cache[key] = torch.cat([gx, gy], dim=0)
        return self._grid_cache[key].unsqueeze(0).expand(batch, 2, n, n)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        batch, n, _ = w.shape
        grid = self._grid(batch, n, w.device, w.dtype)
        x = torch.cat([w.unsqueeze(1), grid], dim=1)
        x = self.stem(x)

        skips = []
        for block in self.down:
            skips.append(x)
            x = block(F.avg_pool2d(x, 2))

        x = self.bottleneck(x)

        for conv, block, skip in zip(self.up_convs, self.up_blocks, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = conv(x)
            x = block(torch.cat([x, skip], dim=1))

        out = self.head(x).squeeze(1)
        if self.config.predict_increment:
            out = w + out
        # Final projection: the output must satisfy the same invariant as the
        # data. Applied unconditionally -- it is the architecture's defining
        # constraint, not an option.
        return band_limit(out.unsqueeze(1), self.config.keep_fraction).squeeze(1)


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------

ARCHITECTURES = ("fno", "unet", "blno")


def build_model(arch: str, **overrides) -> nn.Module:
    """Construct a surrogate by name, with optional config overrides."""
    arch = arch.lower()
    if arch == "fno":
        cfg = FNOConfig(**{k: v for k, v in overrides.items()
                           if k in FNOConfig.__dataclass_fields__})
        return FNO2d(cfg)
    if arch == "unet":
        cfg = UNetConfig(**{k: v for k, v in overrides.items()
                            if k in UNetConfig.__dataclass_fields__})
        return UNet2d(cfg)
    if arch == "blno":
        cfg = BLNOConfig(**{k: v for k, v in overrides.items()
                            if k in BLNOConfig.__dataclass_fields__})
        return BLNO2d(cfg)
    raise ValueError(f"unknown architecture {arch!r}; expected one of {ARCHITECTURES}")


def model_config_dict(model: nn.Module) -> dict:
    """Serialise a model's config for checkpointing."""
    return dict(model.config.__dict__)


def describe(model: nn.Module) -> str:
    return f"{type(model).__name__}  {count_parameters(model):,} parameters"
