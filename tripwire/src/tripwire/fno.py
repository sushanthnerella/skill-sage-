"""Compact 2D Fourier Neural Operator.

The surrogate used throughout TRIPWIRE. It is deliberately *representative*
rather than state of the art: the benchmark compares failure-onset detectors
that all score the same rollouts, so what matters is that the surrogate fail in
a realistic way, not that it be as accurate as possible. A perfect surrogate
would be useless here -- there would be nothing to detect.

Architecture follows Li et al., ICLR 2021 (arXiv:2010.08895):

    lift -> [spectral conv + pointwise conv + activation] x L -> project

The spectral convolution multiplies the lowest ``modes`` Fourier coefficients
by learned complex weights and discards the rest. Truncating high frequencies
is what makes the layer a *global* operator with a bounded parameter count, and
it is also the architecture's most consequential inductive bias: the model
cannot represent structure finer than ``modes``. That limitation is directly
relevant to this project, since the R2 regime (lower viscosity) produces
exactly the fine structure the model is unable to express.

Markov formulation
------------------
The original FNO Navier-Stokes experiments stack ten past timesteps as input
channels. We instead map a single state to the next state, as in the Markov
Neural Operator, because:

1. the vorticity equation is first order in time, so one state is sufficient
   information in principle;
2. autoregressive rollout from a single state is the deployment mode this
   project studies, and a ten-frame history would let the model lean on frames
   that are themselves increasingly corrupted during rollout, confounding the
   failure analysis.

By default the network predicts the *increment* w(t+dt) - w(t) rather than the
state. Over one recorded step the increment is small relative to the state, so
this keeps the output distribution well scaled and prevents the network from
scoring well merely by copying its input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["FNOConfig", "FNO2d", "Normalizer", "count_parameters"]


@dataclass
class FNOConfig:
    modes: int = 12
    """Number of retained Fourier modes per spatial dimension."""

    width: int = 20
    """Channel width of the lifted representation."""

    n_layers: int = 4
    """Number of Fourier layers."""

    predict_increment: bool = True
    """If True the network output is added to the input state."""

    def __post_init__(self) -> None:
        if self.modes < 1:
            raise ValueError("modes must be >= 1")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")


class SpectralConv2d(nn.Module):
    """Fourier layer: truncated spectral multiplication.

    Transform to Fourier space, keep the lowest ``modes1 x modes2`` coefficients
    in each corner of the half-spectrum, multiply them by learned complex
    weights, zero everything else, transform back.

    Both low-frequency corners are kept because ``rfft2`` leaves the first axis
    full-spectrum: positive wavenumbers live at the start of the axis and
    negative ones at the end, so retaining only the leading block would discard
    half the low-frequency content.
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        # He-style scaling for complex weights.
        scale = 1.0 / (in_channels * out_channels)
        self.weights_low = nn.Parameter(
            scale
            * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights_high = nn.Parameter(
            scale
            * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    @staticmethod
    def _multiply(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # (batch, in_c, m1, m2) x (in_c, out_c, m1, m2) -> (batch, out_c, m1, m2)
        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")

        out_ft = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        # Clamp to the modes this grid can actually represent. A layer
        # configured for more modes than the input supports is not an error --
        # it happens whenever the same layer is applied at a coarser
        # resolution, as at a U-Net bottleneck -- so the extra weights are
        # simply unused rather than the call failing.
        m1 = min(self.modes1, height // 2)
        m2 = min(self.modes2, width // 2 + 1)
        if m1 < 1 or m2 < 1:
            return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")

        out_ft[:, :, :m1, :m2] = self._multiply(
            x_ft[:, :, :m1, :m2], self.weights_low[:, :, :m1, :m2]
        )
        out_ft[:, :, -m1:, :m2] = self._multiply(
            x_ft[:, :, -m1:, :m2], self.weights_high[:, :, :m1, :m2]
        )

        return torch.fft.irfft2(out_ft, s=(height, width), norm="ortho")


class FNO2d(nn.Module):
    """Single-step 2D Fourier Neural Operator surrogate.

    Input  : ``(batch, n, n)`` vorticity at time t
    Output : ``(batch, n, n)`` vorticity at time t + dt
    """

    def __init__(self, config: FNOConfig | None = None):
        super().__init__()
        self.config = config or FNOConfig()
        c = self.config

        # 1 vorticity channel + 2 coordinate channels.
        self.lift = nn.Linear(3, c.width)
        self.spectral = nn.ModuleList(
            [
                SpectralConv2d(c.width, c.width, c.modes, c.modes)
                for _ in range(c.n_layers)
            ]
        )
        self.pointwise = nn.ModuleList(
            [nn.Conv2d(c.width, c.width, kernel_size=1) for _ in range(c.n_layers)]
        )
        self.project1 = nn.Linear(c.width, 128)
        self.project2 = nn.Linear(128, 1)

        self._grid_cache: dict[tuple, torch.Tensor] = {}

    def _grid(self, batch: int, n: int, device, dtype) -> torch.Tensor:
        """Normalised coordinate channels, cached per (n, device, dtype).

        Supplying coordinates breaks the translation equivariance that the
        spectral layers would otherwise impose. The forcing term in our PDE is
        a fixed function of position, so the dynamics genuinely are not
        translation invariant and the model needs to know where it is.
        """
        key = (n, str(device), str(dtype))
        if key not in self._grid_cache:
            coords = torch.linspace(0, 1, n + 1, device=device, dtype=dtype)[:-1]
            gx = coords.view(n, 1).expand(n, n)
            gy = coords.view(1, n).expand(n, n)
            self._grid_cache[key] = torch.stack([gx, gy], dim=-1)
        return self._grid_cache[key].unsqueeze(0).expand(batch, n, n, 2)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        batch, n, _ = w.shape
        grid = self._grid(batch, n, w.device, w.dtype)

        x = torch.cat([w.unsqueeze(-1), grid], dim=-1)  # (b, n, n, 3)
        x = self.lift(x).permute(0, 3, 1, 2)  # (b, width, n, n)

        for i, (spec, point) in enumerate(zip(self.spectral, self.pointwise)):
            x = spec(x) + point(x)
            if i < len(self.spectral) - 1:
                x = F.gelu(x)

        x = x.permute(0, 2, 3, 1)  # (b, n, n, width)
        x = F.gelu(self.project1(x))
        out = self.project2(x).squeeze(-1)  # (b, n, n)

        return w + out if self.config.predict_increment else out


class Normalizer:
    """Zero-mean unit-variance normaliser fitted on training data.

    Fitted on the pooled scalar distribution rather than per pixel: the flow is
    statistically homogeneous apart from the forcing, so per-pixel statistics
    would mostly fit noise from a finite sample of trajectories.
    """

    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = float(mean)
        self.std = float(std)

    @classmethod
    def fit(cls, data: np.ndarray) -> "Normalizer":
        std = float(data.std())
        if std < 1e-12:
            raise ValueError("data has (near) zero variance; cannot normalise")
        return cls(mean=float(data.mean()), std=std)

    def encode(self, x):
        return (x - self.mean) / self.std

    def decode(self, x):
        return x * self.std + self.mean

    def state_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state_dict(cls, state: dict) -> "Normalizer":
        return cls(mean=state["mean"], std=state["std"])

    def __repr__(self) -> str:
        return f"Normalizer(mean={self.mean:.6f}, std={self.std:.6f})"


def count_parameters(model: nn.Module) -> int:
    """Total trainable parameters, counting a complex parameter as two reals."""
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total += p.numel() * (2 if p.is_complex() else 1)
    return total
