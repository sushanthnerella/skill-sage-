"""
Pseudo-spectral solver for the 2D incompressible Navier-Stokes equations
in vorticity form, on a periodic unit square.

This is the *ground-truth generator* for the TRIPWIRE project. Every training
and evaluation trajectory in this repository is produced here, which is why
the project has no external data dependency.

Governing equation
------------------
We solve the vorticity transport equation

    dw/dt + u . grad(w) = nu * laplacian(w) + f(x, y)                    (1)

on the periodic domain [0, 1]^2, where

    w(x, y, t)   scalar vorticity field (the curl of velocity, w = curl u)
    u(x, y, t)   divergence-free velocity field
    nu           kinematic viscosity (small nu => turbulent, hard to model)
    f(x, y)      a fixed, time-independent forcing that keeps the flow alive

Incompressibility (div u = 0) is enforced exactly by writing the velocity in
terms of a streamfunction psi:

    laplacian(psi) = -w,        u = ( dpsi/dy , -dpsi/dx )               (2)

Any u built this way is divergence-free by construction, so we never have to
solve a pressure Poisson equation. This is the standard reason the vorticity
formulation is preferred for 2D periodic turbulence.

Numerical method
----------------
Spatial discretisation is Fourier pseudo-spectral: linear operators
(derivatives, Laplacian, the inverse Laplacian in (2)) are applied as
multiplications in Fourier space, while the nonlinear product u . grad(w) is
formed in physical space and transformed back. Products in physical space
alias on a finite grid, so the nonlinear term is dealiased with the standard
2/3 rule.

Time stepping is Crank-Nicolson on the stiff viscous term (unconditionally
stable, so nu does not restrict dt) and explicit Euler on the nonlinear and
forcing terms:

    w_hat^{n+1} = [ w_hat^n (1 - 0.5 dt nu |k|^2) - dt N_hat^n + dt f_hat ]
                  / [ 1 + 0.5 dt nu |k|^2 ]                             (3)

This is deliberately the same scheme and the same default parameters used to
generate the Navier-Stokes dataset in the Fourier Neural Operator paper
(Li et al., ICLR 2021, arXiv:2010.08895), so our trajectories are directly
comparable to the published neural-operator literature.

Stability
---------
The explicit treatment of advection imposes a CFL condition. `max_cfl` on the
returned diagnostics reports max(|u|) dt / dx; keep it below ~0.5. The solver
uses a small internal step `delta_t` and only *records* every
`record_every` steps, so the recorded trajectory can be coarse in time while
the underlying integration stays stable. This separation matters for us: the
neural surrogate learns the coarse recorded step, which is many times larger
than the stable explicit step, and that gap is precisely where its speed
advantage comes from.

References
----------
Li et al., "Fourier Neural Operator for Parametric Partial Differential
Equations", ICLR 2021. arXiv:2010.08895
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "SolverConfig",
    "SolverResult",
    "gaussian_random_field",
    "default_forcing",
    "wavenumber_grid",
    "vorticity_to_velocity",
    "navier_stokes_2d",
    "energy_spectrum",
]


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class SolverConfig:
    """Parameters controlling a Navier-Stokes integration.

    The defaults reproduce the standard "nu = 1e-3" regime from the FNO
    paper, at the reduced 64x64 resolution this project uses so that every
    experiment runs on CPU.
    """

    n: int = 64
    """Grid resolution (n x n). Must be even."""

    viscosity: float = 1e-3
    """Kinematic viscosity nu. Smaller => finer structures => harder."""

    t_final: float = 20.0
    """Total simulated time."""

    delta_t: float = 1e-3
    """Internal integration step. Must satisfy the advective CFL condition."""

    record_every: int = 100
    """Record a snapshot every this many internal steps.

    The *recorded* timestep is ``delta_t * record_every``. The surrogate
    learns to advance by this recorded step in one shot, which is the source
    of its speedup over the classical solver.
    """

    forcing_amplitude: float = 0.1
    """Amplitude of the stationary forcing term."""

    seed: int | None = None
    """Seed for the random initial condition."""

    grf_alpha: float = 2.5
    """Smoothness exponent of the Gaussian random field initial condition."""

    grf_tau: float = 7.0
    """Inverse length scale of the Gaussian random field."""

    def __post_init__(self) -> None:
        if self.n % 2 != 0:
            raise ValueError(f"n must be even, got {self.n}")
        if self.delta_t <= 0:
            raise ValueError(f"delta_t must be positive, got {self.delta_t}")
        if self.record_every < 1:
            raise ValueError("record_every must be >= 1")

    @property
    def recorded_dt(self) -> float:
        """The timestep between consecutive recorded snapshots."""
        return self.delta_t * self.record_every

    @property
    def n_steps(self) -> int:
        """Total number of internal integration steps."""
        return int(round(self.t_final / self.delta_t))

    @property
    def n_records(self) -> int:
        """Number of snapshots that will be recorded (excluding t=0)."""
        return self.n_steps // self.record_every


@dataclass
class SolverResult:
    """Output of an integration."""

    vorticity: np.ndarray
    """Recorded vorticity, shape ``(n_records + 1, n, n)``, including t=0."""

    times: np.ndarray
    """Simulation time of each recorded snapshot, shape ``(n_records + 1,)``."""

    config: SolverConfig
    """The configuration used."""

    diagnostics: dict = field(default_factory=dict)
    """Runtime diagnostics: wall time, max CFL, energy drift, blowup flag."""

    @property
    def dt(self) -> float:
        return self.config.recorded_dt

    def __repr__(self) -> str:
        return (
            f"SolverResult(frames={self.vorticity.shape[0]}, "
            f"grid={self.config.n}x{self.config.n}, "
            f"nu={self.config.viscosity:g}, dt={self.dt:g}, "
            f"wall={self.diagnostics.get('wall_time', float('nan')):.2f}s)"
        )


# --------------------------------------------------------------------------
# Spectral helpers
# --------------------------------------------------------------------------


def wavenumber_grid(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(k_x, k_y, laplacian)`` for an ``n x n`` periodic grid.

    Wavenumbers follow numpy's FFT ordering: ``[0, 1, ..., n/2-1, -n/2, ..., -1]``,
    scaled by ``2 * pi`` because the domain is the unit square [0, 1]^2 rather
    than [0, 2*pi]^2.

    Nyquist handling
    ----------------
    ``k_x`` and ``k_y`` are used for *odd-order* derivatives, and the Nyquist
    mode (index ``n/2``) is zeroed in both. For a real-valued field the Nyquist
    coefficient is real, so multiplying it by ``i k`` produces a purely
    imaginary contribution that has no real counterpart to pair with: the
    derivative of that mode is not representable on the grid. Keeping it means
    ``np.real()`` silently discards part of the answer, which shows up as an
    O(1e-3) inconsistency between differentiation and its inverse. Zeroing it is
    the standard remedy and costs nothing physically, because the 2/3 dealiasing
    rule removes those modes from the nonlinear term every step anyway.

    The returned ``laplacian`` is the *true* ``|k|^2``, Nyquist included, since
    it is used for the Poisson solve and the viscous operator where the mode is
    well defined (and where damping it is desirable). Its (0, 0) entry is set to
    1 so it can be divided by safely; that mode (the spatial mean) is handled
    explicitly by the caller.
    """
    freqs = np.fft.fftfreq(n, d=1.0 / n) * 2.0 * np.pi  # physical wavenumbers
    k_x = freqs[:, None] * np.ones((1, n))
    k_y = np.ones((n, 1)) * freqs[None, :]

    # True Laplacian, built before the Nyquist modes are removed.
    laplacian = k_x**2 + k_y**2
    laplacian[0, 0] = 1.0  # avoid division by zero; mean mode handled separately

    # Remove Nyquist from the first-derivative operators only.
    nyquist = n // 2
    k_x = k_x.copy()
    k_y = k_y.copy()
    k_x[nyquist, :] = 0.0
    k_y[:, nyquist] = 0.0

    return k_x, k_y, laplacian


def dealias_mask(n: int) -> np.ndarray:
    """Boolean mask implementing the 2/3 dealiasing rule.

    Forming the nonlinear product ``u * grad(w)`` on an ``n``-point grid
    generates wavenumbers up to twice the grid's Nyquist frequency. Those
    cannot be represented and fold back onto resolved modes as *aliasing
    error*, which in 2D turbulence accumulates at the smallest scales and is a
    classic cause of spurious blowup. Zeroing the top third of the spectrum
    after each nonlinear evaluation removes the contamination exactly.
    """
    # NOTE: fftfreq(n, d=1/n) already returns the integer mode indices
    # [0, 1, ..., n/2-1, -n/2, ..., -1]. Scaling by n again would inflate them
    # by a factor of n and silently reject every mode.
    freqs = np.fft.fftfreq(n, d=1.0 / n)
    cutoff = (2.0 / 3.0) * (n // 2)
    keep_x = np.abs(freqs)[:, None] <= cutoff
    keep_y = np.abs(freqs)[None, :] <= cutoff
    return keep_x & keep_y


def gaussian_random_field(
    n: int,
    alpha: float = 2.5,
    tau: float = 7.0,
    rng: np.random.Generator | None = None,
    dealias: bool = True,
) -> np.ndarray:
    """Draw a periodic Gaussian random field used as the initial vorticity.

    The field is sampled from the Gaussian measure

        N( 0 , tau^(alpha-1) * (-laplacian + tau^2 I)^(-alpha) )

    which produces smooth, zero-mean, periodic fields whose energy decays as a
    power law in wavenumber. ``alpha`` controls smoothness (larger => smoother)
    and ``tau`` sets the dominant length scale (larger => finer structures).

    These are the same defaults (alpha = 2.5, tau = 7) used for the FNO
    Navier-Stokes benchmark, so our initial conditions match the literature.

    With ``dealias=True`` (the default) the sample is restricted to the 2/3
    resolved band. The solver dealiases its nonlinear term every step regardless,
    so an initial condition carrying energy outside that band would have it
    stripped on the first step anyway; starting in-band makes the initial
    condition consistent with what is actually evolved, and keeps spectral
    identities such as the vorticity/velocity round-trip exact.

    Returns
    -------
    np.ndarray
        Real field of shape ``(n, n)``.
    """
    rng = np.random.default_rng() if rng is None else rng

    # Integer mode indices (see note in dealias_mask about the fftfreq scaling).
    freqs = np.fft.fftfreq(n, d=1.0 / n)
    k_x = freqs[:, None] * np.ones((1, n))
    k_y = np.ones((n, 1)) * freqs[None, :]

    sigma = tau ** (alpha - 1.0)
    # Square root of the eigenvalues of the covariance operator.
    sqrt_eig = (
        (n**2)
        * np.sqrt(2.0)
        * sigma
        * ((4.0 * np.pi**2 * (k_x**2 + k_y**2) + tau**2) ** (-alpha / 2.0))
    )
    sqrt_eig[0, 0] = 0.0  # zero mean

    noise = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    coefficients = sqrt_eig * noise
    if dealias:
        coefficients = coefficients * dealias_mask(n)
    return np.real(np.fft.ifft2(coefficients))


def default_forcing(n: int, amplitude: float = 0.1) -> np.ndarray:
    """The standard stationary forcing ``0.1 (sin(2pi(x+y)) + cos(2pi(x+y)))``.

    Without forcing, 2D viscous flow decays monotonically to rest and long
    rollouts become trivially easy -- a surrogate can "succeed" by predicting
    decay. Sustained forcing keeps the flow statistically stationary, so a
    long rollout stays genuinely difficult and divergence is unambiguous.
    """
    coords = np.arange(n) / n
    x = coords[:, None] * np.ones((1, n))
    y = np.ones((n, 1)) * coords[None, :]
    return amplitude * (np.sin(2 * np.pi * (x + y)) + np.cos(2 * np.pi * (x + y)))


# --------------------------------------------------------------------------
# Field reconstruction
# --------------------------------------------------------------------------


def vorticity_to_velocity(
    w: np.ndarray, k_x: np.ndarray, k_y: np.ndarray, laplacian: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Recover the velocity field ``(u, v)`` from vorticity via equation (2)."""
    w_hat = np.fft.fft2(w)
    psi_hat = w_hat / laplacian
    psi_hat[0, 0] = 0.0
    u = np.real(np.fft.ifft2(1j * k_y * psi_hat))
    v = np.real(np.fft.ifft2(-1j * k_x * psi_hat))
    return u, v


def energy_spectrum(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged kinetic energy spectrum E(k) of a vorticity field.

    Used as a diagnostic: a surrogate that is quietly failing usually shows it
    first in the tail of the spectrum -- either by smearing small scales away
    (energy deficit at high k) or by accumulating grid-scale noise (a spurious
    pile-up at high k) long before the pointwise error looks alarming.

    Returns
    -------
    (k_bins, E_k)
        Integer wavenumber bins and the energy in each.
    """
    n = w.shape[-1]
    k_x, k_y, laplacian = wavenumber_grid(n)
    w_hat = np.fft.fft2(w)
    psi_hat = w_hat / laplacian
    psi_hat[0, 0] = 0.0
    # Kinetic energy density in spectral space: 0.5 |k|^2 |psi_hat|^2
    energy = 0.5 * laplacian * np.abs(psi_hat) ** 2 / (n**4)

    k_mag = np.sqrt(laplacian) / (2.0 * np.pi)
    k_int = np.round(k_mag).astype(int)
    k_max = n // 2
    bins = np.arange(1, k_max)
    spectrum = np.array([energy[k_int == k].sum() for k in bins])
    return bins, spectrum


# --------------------------------------------------------------------------
# Time integration
# --------------------------------------------------------------------------


def navier_stokes_2d(
    w0: np.ndarray,
    config: SolverConfig,
    forcing: np.ndarray | None = None,
    progress: bool = False,
) -> SolverResult:
    """Integrate equation (1) forward in time from initial vorticity ``w0``.

    Parameters
    ----------
    w0
        Initial vorticity, shape ``(n, n)``.
    config
        Solver parameters.
    forcing
        Stationary forcing field of shape ``(n, n)``. Defaults to
        :func:`default_forcing`.
    progress
        Print a progress line every 10% of the integration.

    Returns
    -------
    SolverResult
        Recorded trajectory plus diagnostics. If the integration becomes
        non-finite (NaN/Inf), it stops early, flags ``diagnostics['blowup']``
        and returns the frames computed so far. We never raise on blowup:
        a diverged classical run is itself informative, and the hybrid
        experiments need to be able to observe divergence rather than crash.
    """
    n = config.n
    if w0.shape != (n, n):
        raise ValueError(f"w0 has shape {w0.shape}, expected {(n, n)}")

    f = default_forcing(n, config.forcing_amplitude) if forcing is None else forcing
    if f.shape != (n, n):
        raise ValueError(f"forcing has shape {f.shape}, expected {(n, n)}")

    k_x, k_y, laplacian = wavenumber_grid(n)
    mask = dealias_mask(n)
    dt = config.delta_t
    nu = config.viscosity
    dx = 1.0 / n

    w_hat = np.fft.fft2(w0)
    f_hat = np.fft.fft2(f)

    # Precompute the Crank-Nicolson multipliers for the viscous term.
    visc_explicit = 1.0 - 0.5 * dt * nu * laplacian
    visc_implicit = 1.0 + 0.5 * dt * nu * laplacian

    n_records = config.n_records
    out = np.empty((n_records + 1, n, n), dtype=np.float64)
    times = np.empty(n_records + 1, dtype=np.float64)
    out[0] = w0
    times[0] = 0.0

    max_cfl = 0.0
    blowup = False
    blowup_step = -1
    record_idx = 1
    start = time.perf_counter()
    report_every = max(1, config.n_steps // 10)

    for step in range(1, config.n_steps + 1):
        # --- recover velocity from vorticity (equation 2) ---
        psi_hat = w_hat / laplacian
        psi_hat[0, 0] = 0.0
        u = np.real(np.fft.ifft2(1j * k_y * psi_hat))
        v = np.real(np.fft.ifft2(-1j * k_x * psi_hat))

        # --- vorticity gradients ---
        w_x = np.real(np.fft.ifft2(1j * k_x * w_hat))
        w_y = np.real(np.fft.ifft2(1j * k_y * w_hat))

        # --- nonlinear advection term, dealiased ---
        nonlinear_hat = np.fft.fft2(u * w_x + v * w_y) * mask

        # --- Crank-Nicolson / explicit Euler update (equation 3) ---
        w_hat = (
            w_hat * visc_explicit - dt * nonlinear_hat + dt * f_hat
        ) / visc_implicit

        # --- diagnostics ---
        speed = float(np.max(np.sqrt(u**2 + v**2)))
        max_cfl = max(max_cfl, speed * dt / dx)

        if not np.all(np.isfinite(w_hat)):
            blowup = True
            blowup_step = step
            break

        if step % config.record_every == 0:
            if record_idx <= n_records:
                out[record_idx] = np.real(np.fft.ifft2(w_hat))
                times[record_idx] = step * dt
                record_idx += 1

        if progress and step % report_every == 0:
            pct = 100.0 * step / config.n_steps
            print(f"  [solver] {pct:5.1f}%  t={step * dt:7.3f}  cfl={max_cfl:.3f}")

    wall = time.perf_counter() - start

    # Trim if we stopped early.
    out = out[:record_idx]
    times = times[:record_idx]

    diagnostics = {
        "wall_time": wall,
        "max_cfl": max_cfl,
        "blowup": blowup,
        "blowup_step": blowup_step,
        "steps_completed": step,
        "seconds_per_recorded_step": wall / max(1, record_idx - 1),
        "enstrophy_initial": float(0.5 * np.mean(out[0] ** 2)),
        "enstrophy_final": float(0.5 * np.mean(out[-1] ** 2)),
    }

    return SolverResult(
        vorticity=out, times=times, config=config, diagnostics=diagnostics
    )
