"""Trigger signals: the candidate failure-onset detectors.

Every trigger reduces to the same interface -- given the rollout so far, emit
one scalar score per step, in streaming order, never seeing the future and
never seeing the ground-truth solution. That constraint is what makes the
comparison fair and what makes the scores deployable: at inference time a real
hybrid solver has the predicted state and nothing else.

Each trigger here is drawn from a published family. The project's contribution
is not any individual trigger but the fact that they are scored on *identical*
rollouts and calibrated to *identical* false-alarm rates, which no existing
work does.

    residual_ema            EMA of the normalized PDE residual        (ANCHOR)
    resolution_consistency  disagreement between predictions made at
                            two spatial resolutions                   (consistency family)
    spectral_tail           energy fraction in the high-wavenumber tail
                                                                      (spectral diagnostics)
    enstrophy_drift         departure of enstrophy from training stats
                                                                      (conservation diagnostics)
    ensemble_spread         disagreement across independently trained
                            surrogates                                (standard UQ)
    mahalanobis             distance to the training-state distribution
                                                                      (standard OOD detection)
    state_norm              growth of ||w||                           (trivial baseline)

``state_norm`` is included deliberately as a straw man. If a quantity this
crude matches the sophisticated triggers, that is the most useful single
result the benchmark can produce, and the literature currently has no way to
know whether it does.

Sign convention
---------------
Higher score always means "more likely to be failing". Triggers whose raw
quantity can drift in either direction (enstrophy, state norm) are reported as
absolute standardised deviations, so a collapse to zero is as alarming as a
blow-up.

Cost
----
Each trigger records its own wall-clock per call. Accuracy without cost is the
exact accounting error the hybrid-solver literature already makes, so the
benchmark charges every detector its own price.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np
import torch

from .solver import dealias_mask, wavenumber_grid

__all__ = [
    "Trigger",
    "StateNormTrigger",
    "EnstrophyDriftTrigger",
    "SpectralTailTrigger",
    "ResidualEMATrigger",
    "ResolutionConsistencyTrigger",
    "EnsembleSpreadTrigger",
    "MahalanobisTrigger",
    "TrainingStatistics",
    "build_triggers",
]


# --------------------------------------------------------------------------
# Training-set statistics shared by several triggers
# --------------------------------------------------------------------------


class TrainingStatistics:
    """Summary statistics of the training states.

    Several triggers answer "does the current state look like the states the
    surrogate was trained on?" and need a reference distribution to compare
    against. Fitting that reference once, on training data only, keeps the
    triggers honest: nothing here may be computed from test trajectories.
    """

    def __init__(self, states: np.ndarray, n_bands: int = 6):
        """``states`` has shape ``(n_samples, n, n)``."""
        self.n_bands = n_bands
        self.grid = states.shape[-1]

        self.enstrophy_mean = float(np.mean(0.5 * np.mean(states**2, axis=(1, 2))))
        self.enstrophy_std = float(np.std(0.5 * np.mean(states**2, axis=(1, 2))))

        norms = np.linalg.norm(states.reshape(states.shape[0], -1), axis=1)
        self.norm_mean = float(norms.mean())
        self.norm_std = float(norms.std())

        tails = np.array([spectral_tail_fraction(s) for s in states])
        self.tail_mean = float(tails.mean())
        self.tail_std = float(tails.std())

        features = np.stack([band_features(s, n_bands) for s in states])
        self.feature_mean = features.mean(axis=0)
        cov = np.cov(features, rowvar=False)
        # Ridge for numerical safety: band energies are strongly correlated.
        cov += np.eye(cov.shape[0]) * 1e-8 * np.trace(cov) / cov.shape[0]
        self.feature_precision = np.linalg.inv(cov)

    def to_dict(self) -> dict:
        return {
            "enstrophy_mean": self.enstrophy_mean,
            "enstrophy_std": self.enstrophy_std,
            "norm_mean": self.norm_mean,
            "norm_std": self.norm_std,
            "tail_mean": self.tail_mean,
            "tail_std": self.tail_std,
            "n_bands": self.n_bands,
            "grid": self.grid,
        }


def band_features(w: np.ndarray, n_bands: int = 6) -> np.ndarray:
    """Log-energy in ``n_bands`` radial wavenumber bands.

    A compact, physically meaningful descriptor of a turbulent state. Two
    failure modes that look similar in a pointwise norm separate cleanly here:
    over-smoothing drains the high bands, while grid-scale noise accumulation
    inflates them.
    """
    n = w.shape[-1]
    _, _, lap = wavenumber_grid(n)
    w_hat = np.fft.fft2(w)
    power = np.abs(w_hat) ** 2 / (n**4)

    k_mag = np.sqrt(lap) / (2.0 * np.pi)
    edges = np.linspace(0, n // 2, n_bands + 1)
    out = np.empty(n_bands)
    for i in range(n_bands):
        mask = (k_mag >= edges[i]) & (k_mag < edges[i + 1])
        out[i] = np.log10(power[mask].sum() + 1e-30)
    return out


def spectral_tail_fraction(w: np.ndarray) -> float:
    """Fraction of spectral energy above the 2/3 dealiasing cutoff.

    For a well-resolved field this is tiny. A surrogate accumulating grid-scale
    noise inflates it long before the pointwise error becomes obvious, which is
    why spectral diagnostics are a standard early indicator.
    """
    n = w.shape[-1]
    w_hat = np.fft.fft2(w)
    power = np.abs(w_hat) ** 2
    total = power.sum()
    if total <= 0:
        return 0.0
    keep = dealias_mask(n)
    return float(power[~keep].sum() / total)


# --------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------


class Trigger(ABC):
    """Base class. Subclasses implement :meth:`_score`."""

    name: str = "unnamed"
    #: Rough relative cost, for the reader's orientation only. The benchmark
    #: reports *measured* wall-clock, never this.
    nominal_cost: str = "cheap"

    def __init__(self) -> None:
        self.total_seconds = 0.0
        self.n_calls = 0
        self.reset()

    def reset(self) -> None:
        """Clear per-trajectory state. Called before each rollout."""
        self._history: list[float] = []

    def __call__(self, state: np.ndarray, step: int, context: dict) -> float:
        """Score one step. Returns a scalar; higher means more suspicious."""
        start = time.perf_counter()
        value = self._score(state, step, context)
        self.total_seconds += time.perf_counter() - start
        self.n_calls += 1
        if not np.isfinite(value):
            # A non-finite score means the rollout has already destroyed
            # itself. Saturate rather than propagate NaN, so downstream
            # detection metrics stay well defined.
            value = 1e12
        self._history.append(float(value))
        return float(value)

    @abstractmethod
    def _score(self, state: np.ndarray, step: int, context: dict) -> float:
        ...

    @property
    def seconds_per_call(self) -> float:
        return self.total_seconds / max(1, self.n_calls)


# --------------------------------------------------------------------------
# Triggers
# --------------------------------------------------------------------------


class StateNormTrigger(Trigger):
    """Trivial baseline: standardised departure of ||w|| from training."""

    name = "state_norm"
    nominal_cost = "free"

    def __init__(self, stats: TrainingStatistics):
        self.stats = stats
        super().__init__()

    def _score(self, state, step, context) -> float:
        norm = float(np.linalg.norm(state))
        return abs(norm - self.stats.norm_mean) / max(self.stats.norm_std, 1e-12)


class EnstrophyDriftTrigger(Trigger):
    """Standardised departure of enstrophy from the training distribution.

    Enstrophy (mean of w^2) is the natural conserved-ish quantity of 2D
    vorticity dynamics: in the forced-dissipative steady state it fluctuates
    about a stable mean. A surrogate that is over-smoothing bleeds enstrophy;
    one that is accumulating noise gains it. Both are failures, so the
    deviation is taken in absolute value.
    """

    name = "enstrophy_drift"
    nominal_cost = "free"

    def __init__(self, stats: TrainingStatistics):
        self.stats = stats
        super().__init__()

    def _score(self, state, step, context) -> float:
        enstrophy = 0.5 * float(np.mean(state**2))
        return abs(enstrophy - self.stats.enstrophy_mean) / max(
            self.stats.enstrophy_std, 1e-12
        )


class SpectralTailTrigger(Trigger):
    """Standardised growth of energy above the dealiasing cutoff."""

    name = "spectral_tail"
    nominal_cost = "cheap"

    def __init__(self, stats: TrainingStatistics):
        self.stats = stats
        super().__init__()

    def _score(self, state, step, context) -> float:
        tail = spectral_tail_fraction(state)
        return abs(tail - self.stats.tail_mean) / max(self.stats.tail_std, 1e-12)


class ResidualEMATrigger(Trigger):
    """EMA of the normalized PDE residual -- the ANCHOR-family trigger.

    Substitutes the surrogate's successive predictions into the governing
    equation and measures how badly they fail to satisfy it:

        R = dw/dt + u.grad(w) - nu*laplacian(w) - f

    normalised by the scale of the individual terms, then smoothed with an
    exponential moving average to suppress step-to-step noise.

    Honest caveat, recorded because it matters for interpreting the results:
    the time derivative is a first-order difference over the *recorded*
    timestep, which is 100 internal solver steps. Its truncation error is not
    negligible even for the exact solution, so this trigger has a non-zero
    floor. What it detects is *growth* above that floor, not absolute
    violation. The floor is measured on ground-truth trajectories and reported.
    """

    name = "residual_ema"
    nominal_cost = "moderate"

    def __init__(self, viscosity: float, forcing: np.ndarray, dt: float, alpha: float = 0.3):
        self.viscosity = viscosity
        self.forcing = forcing
        self.dt = dt
        self.alpha = alpha
        n = forcing.shape[-1]
        self.k_x, self.k_y, self.lap = wavenumber_grid(n)
        self.mask = dealias_mask(n)
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self._ema: float | None = None
        self._prev: np.ndarray | None = None

    def _raw_residual(self, w_prev: np.ndarray, w_now: np.ndarray) -> float:
        # Evaluate spatial terms at the midpoint for second-order accuracy.
        w_mid = 0.5 * (w_prev + w_now)
        w_hat = np.fft.fft2(w_mid)

        psi_hat = w_hat / self.lap
        psi_hat[0, 0] = 0.0
        u = np.real(np.fft.ifft2(1j * self.k_y * psi_hat))
        v = np.real(np.fft.ifft2(-1j * self.k_x * psi_hat))

        w_x = np.real(np.fft.ifft2(1j * self.k_x * w_hat))
        w_y = np.real(np.fft.ifft2(1j * self.k_y * w_hat))

        advection = u * w_x + v * w_y
        viscous = self.viscosity * np.real(np.fft.ifft2(-self.lap * w_hat))
        dwdt = (w_now - w_prev) / self.dt

        residual = dwdt + advection - viscous - self.forcing

        scale = (
            np.linalg.norm(advection)
            + np.linalg.norm(viscous)
            + np.linalg.norm(self.forcing)
            + 1e-12
        )
        return float(np.linalg.norm(residual) / scale)

    def _score(self, state, step, context) -> float:
        if self._prev is None:
            self._prev = state.copy()
            self._ema = 0.0
            return 0.0
        raw = self._raw_residual(self._prev, state)
        self._prev = state.copy()
        self._ema = raw if self._ema is None else (
            self.alpha * raw + (1 - self.alpha) * self._ema
        )
        return self._ema


class ResolutionConsistencyTrigger(Trigger):
    """Disagreement between predictions made at two spatial resolutions.

    A neural operator claims to approximate a mapping between function spaces,
    so stepping the state at full resolution and stepping a coarsened copy of
    it should agree once brought back to a common grid. When the state develops
    structure the operator cannot represent consistently, the two disagree.

    This is an adaptation of the horizon-consistency idea (predict once over
    2*dt versus twice over dt) to a surrogate that exposes only a single fixed
    timestep: the consistency is taken across *resolution* rather than across
    *horizon*. Documented as an adaptation, not a new proposal.

    Coarsening is done spectrally (truncate, inverse transform) rather than by
    subsampling, so no aliasing is introduced by the diagnostic itself.
    """

    name = "resolution_consistency"
    nominal_cost = "expensive"

    def __init__(self, model, normalizer, coarse_factor: int = 2):
        self.model = model
        self.normalizer = normalizer
        self.coarse_factor = coarse_factor
        super().__init__()

    @staticmethod
    def _spectral_resize(w: np.ndarray, m: int) -> np.ndarray:
        """Resize an ``n x n`` periodic field to ``m x m`` spectrally."""
        n = w.shape[-1]
        if n == m:
            return w.copy()
        w_hat = np.fft.fft2(w) / (n * n)
        out_hat = np.zeros((m, m), dtype=complex)
        k = min(n, m) // 2
        out_hat[:k, :k] = w_hat[:k, :k]
        out_hat[:k, -k:] = w_hat[:k, -k:]
        out_hat[-k:, :k] = w_hat[-k:, :k]
        out_hat[-k:, -k:] = w_hat[-k:, -k:]
        return np.real(np.fft.ifft2(out_hat)) * (m * m)

    def _predict(self, w: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(self.normalizer.encode(w)).float().unsqueeze(0)
        with torch.no_grad():
            y = self.model(x).squeeze(0).numpy()
        return self.normalizer.decode(y)

    def _score(self, state, step, context) -> float:
        n = state.shape[-1]
        m = n // self.coarse_factor

        fine_next = context.get("next_prediction")
        if fine_next is None:
            fine_next = self._predict(state)

        coarse_next = self._predict(self._spectral_resize(state, m))
        coarse_up = self._spectral_resize(coarse_next, n)

        # Compare only the modes the coarse grid can represent; the fine
        # prediction's extra modes are not something the coarse run could ever
        # have matched, and including them would measure resolution rather
        # than inconsistency.
        fine_band = self._spectral_resize(self._spectral_resize(fine_next, m), n)

        denom = np.linalg.norm(fine_band) + 1e-12
        return float(np.linalg.norm(fine_band - coarse_up) / denom)


class EnsembleSpreadTrigger(Trigger):
    """Standard deviation across independently trained surrogates.

    The textbook epistemic-uncertainty estimate, and the most expensive trigger
    here: it costs one extra forward pass per ensemble member per step, and
    requires training the members in the first place. Whether that price buys
    proportionally better warning is one of the benchmark's questions.
    """

    name = "ensemble_spread"
    nominal_cost = "expensive"

    def __init__(self, models: list, normalizer):
        self.models = models
        self.normalizer = normalizer
        super().__init__()

    def _score(self, state, step, context) -> float:
        x = torch.from_numpy(self.normalizer.encode(state)).float().unsqueeze(0)
        preds = []
        with torch.no_grad():
            for model in self.models:
                preds.append(self.normalizer.decode(model(x).squeeze(0).numpy()))
        stacked = np.stack(preds)
        spread = stacked.std(axis=0).mean()
        scale = np.abs(stacked.mean(axis=0)).mean() + 1e-12
        return float(spread / scale)


class MahalanobisTrigger(Trigger):
    """Mahalanobis distance from the training-state distribution.

    Operates on the log band-energy descriptor rather than raw pixels: a
    64x64 state has 4096 dimensions and only a few thousand training samples,
    so a full-rank covariance would be badly conditioned and would mostly
    memorise the training set.
    """

    name = "mahalanobis"
    nominal_cost = "cheap"

    def __init__(self, stats: TrainingStatistics):
        self.stats = stats
        super().__init__()

    def _score(self, state, step, context) -> float:
        feat = band_features(state, self.stats.n_bands)
        delta = feat - self.stats.feature_mean
        return float(np.sqrt(max(delta @ self.stats.feature_precision @ delta, 0.0)))


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------


def build_triggers(
    stats: TrainingStatistics,
    model,
    normalizer,
    ensemble_models: list | None = None,
    viscosity: float = 1e-3,
    forcing: np.ndarray | None = None,
    dt: float = 0.1,
) -> list[Trigger]:
    """Instantiate the full trigger suite.

    ``ensemble_spread`` is included only if ensemble members were trained,
    so the benchmark degrades gracefully rather than failing when they are not
    available.
    """
    triggers: list[Trigger] = [
        StateNormTrigger(stats),
        EnstrophyDriftTrigger(stats),
        SpectralTailTrigger(stats),
        MahalanobisTrigger(stats),
        ResolutionConsistencyTrigger(model, normalizer),
    ]
    if forcing is not None:
        triggers.append(ResidualEMATrigger(viscosity, forcing, dt))
    if ensemble_models:
        triggers.append(EnsembleSpreadTrigger(ensemble_models, normalizer))
    return triggers
