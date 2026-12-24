"""Physics validation for the pseudo-spectral Navier-Stokes solver.

These are not unit tests in the software sense so much as *physics* tests:
each one checks a property the true equation guarantees, so that a bug in the
spectral bookkeeping shows up as a violated conservation law rather than as a
plausible-looking but wrong dataset. Getting these right matters more than
usual here, because the solver output is the ground truth that every later
claim in the project rests on.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tripwire.solver import (  # noqa: E402
    SolverConfig,
    dealias_mask,
    default_forcing,
    energy_spectrum,
    gaussian_random_field,
    navier_stokes_2d,
    vorticity_to_velocity,
    wavenumber_grid,
)

PASS = "PASS"
FAIL = "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    _results.append((PASS if condition else FAIL, name, detail))
    print(f"[{PASS if condition else FAIL}] {name}" + (f"  -- {detail}" if detail else ""))


# --------------------------------------------------------------------------


def test_derivative_exactness() -> None:
    """Spectral differentiation must be exact (to machine precision) for a
    field that is band-limited on the grid. This validates the wavenumber
    grid, including the 2*pi factor for the unit-square domain."""
    n = 64
    k_x, k_y, _ = wavenumber_grid(n)
    coords = np.arange(n) / n
    x = coords[:, None] * np.ones((1, n))
    y = np.ones((n, 1)) * coords[None, :]

    field = np.sin(2 * np.pi * 3 * x) * np.cos(2 * np.pi * 2 * y)
    exact_dx = 2 * np.pi * 3 * np.cos(2 * np.pi * 3 * x) * np.cos(2 * np.pi * 2 * y)

    numeric_dx = np.real(np.fft.ifft2(1j * k_x * np.fft.fft2(field)))
    err = np.max(np.abs(numeric_dx - exact_dx))
    check("spectral d/dx is exact for band-limited field", err < 1e-10, f"max err {err:.2e}")


def test_velocity_is_divergence_free() -> None:
    """Velocity recovered from the streamfunction must satisfy div(u) = 0
    exactly. This is the property that lets us skip the pressure solve; if it
    fails, the whole vorticity formulation is invalid."""
    n = 64
    rng = np.random.default_rng(0)
    w = gaussian_random_field(n, rng=rng)
    k_x, k_y, lap = wavenumber_grid(n)
    u, v = vorticity_to_velocity(w, k_x, k_y, lap)

    div = np.real(
        np.fft.ifft2(1j * k_x * np.fft.fft2(u) + 1j * k_y * np.fft.fft2(v))
    )
    scale = np.max(np.abs(u)) + np.max(np.abs(v))
    err = np.max(np.abs(div)) / scale
    check("recovered velocity is divergence-free", err < 1e-12, f"rel div {err:.2e}")


def test_curl_roundtrip() -> None:
    """curl(u) must return the vorticity we started from."""
    n = 64
    rng = np.random.default_rng(1)
    w = gaussian_random_field(n, rng=rng)
    w = w - w.mean()  # the mean mode is not recoverable from velocity
    k_x, k_y, lap = wavenumber_grid(n)
    u, v = vorticity_to_velocity(w, k_x, k_y, lap)

    curl = np.real(
        np.fft.ifft2(1j * k_x * np.fft.fft2(v) - 1j * k_y * np.fft.fft2(u))
    )
    err = np.max(np.abs(curl - w)) / np.max(np.abs(w))
    check("curl(u) round-trips to vorticity", err < 1e-10, f"rel err {err:.2e}")


def test_unforced_inviscid_conserves_enstrophy() -> None:
    """With nu = 0 and no forcing, the 2D vorticity equation conserves
    enstrophy (the mean of w^2). This is the single strongest check on the
    nonlinear advection term: an error in the dealiasing or in the sign of
    u.grad(w) shows up immediately as enstrophy drift."""
    n = 64
    rng = np.random.default_rng(2)
    w0 = gaussian_random_field(n, rng=rng)

    cfg = SolverConfig(
        n=n, viscosity=0.0, t_final=0.5, delta_t=5e-4, record_every=100
    )
    res = navier_stokes_2d(w0, cfg, forcing=np.zeros((n, n)))

    initial = 0.5 * np.mean(res.vorticity[0] ** 2)
    final = 0.5 * np.mean(res.vorticity[-1] ** 2)
    drift = abs(final - initial) / initial
    # Explicit Euler on advection leaks a little; a few percent over 1000
    # steps is expected, orders of magnitude is a bug.
    check(
        "inviscid unforced run approximately conserves enstrophy",
        drift < 0.05 and not res.diagnostics["blowup"],
        f"relative drift {drift:.3%}, cfl {res.diagnostics['max_cfl']:.3f}",
    )


def test_viscosity_dissipates() -> None:
    """With viscosity on and no forcing, enstrophy must decrease monotonically.
    The equation has no mechanism to create vorticity without forcing."""
    n = 64
    rng = np.random.default_rng(3)
    w0 = gaussian_random_field(n, rng=rng)

    cfg = SolverConfig(
        n=n, viscosity=1e-2, t_final=2.0, delta_t=1e-3, record_every=100
    )
    res = navier_stokes_2d(w0, cfg, forcing=np.zeros((n, n)))

    enstrophy = 0.5 * np.mean(res.vorticity**2, axis=(1, 2))
    monotone = bool(np.all(np.diff(enstrophy) <= 1e-12))
    decayed = enstrophy[-1] < enstrophy[0]
    check(
        "viscous unforced run dissipates monotonically",
        monotone and decayed,
        f"enstrophy {enstrophy[0]:.4f} -> {enstrophy[-1]:.4f}",
    )


def test_dealias_mask_shape() -> None:
    """The 2/3 rule should retain roughly (2/3)^2 ~ 44% of modes."""
    n = 64
    mask = dealias_mask(n)
    frac = mask.mean()
    check(
        "dealias mask keeps ~44% of modes",
        0.40 < frac < 0.48,
        f"kept {frac:.1%}",
    )


def test_grf_statistics() -> None:
    """The Gaussian random field must be zero-mean and have a decaying
    spectrum (smooth, not white noise)."""
    n = 64
    rng = np.random.default_rng(4)
    fields = np.stack([gaussian_random_field(n, rng=rng) for _ in range(8)])

    mean_ok = abs(fields.mean()) < 1e-8
    bins, spec = energy_spectrum(fields[0])
    # Energy at low k should dominate energy at high k by orders of magnitude.
    ratio = spec[:4].sum() / max(spec[-8:].sum(), 1e-30)
    check(
        "GRF is zero-mean with decaying spectrum",
        mean_ok and ratio > 1e3,
        f"mean {fields.mean():.2e}, low/high energy ratio {ratio:.2e}",
    )


def test_forced_run_reaches_statistical_steady_state() -> None:
    """The production configuration must run stably for its full duration and
    settle into a forced-dissipative balance rather than decaying or blowing
    up. This is the configuration every dataset trajectory will use."""
    n = 64
    rng = np.random.default_rng(5)
    w0 = gaussian_random_field(n, rng=rng)

    cfg = SolverConfig(
        n=n, viscosity=1e-3, t_final=10.0, delta_t=1e-3, record_every=100
    )
    res = navier_stokes_2d(w0, cfg)

    enstrophy = 0.5 * np.mean(res.vorticity**2, axis=(1, 2))
    second_half = enstrophy[len(enstrophy) // 2 :]
    rel_spread = float(np.std(second_half) / np.mean(second_half))

    check(
        "forced run is stable for full duration",
        not res.diagnostics["blowup"] and np.all(np.isfinite(res.vorticity)),
        f"cfl {res.diagnostics['max_cfl']:.3f}, frames {res.vorticity.shape[0]}",
    )
    check(
        "forced run reaches a statistical steady state",
        rel_spread < 0.5 and np.mean(second_half) > 1e-4,
        f"late-time enstrophy {np.mean(second_half):.4f} +/- {rel_spread:.1%}",
    )
    print(
        f"       timing: {res.diagnostics['wall_time']:.2f}s wall, "
        f"{res.diagnostics['seconds_per_recorded_step'] * 1000:.1f}ms "
        f"per recorded step"
    )


def main() -> int:
    print("=" * 72)
    print("TRIPWIRE solver validation")
    print("=" * 72)
    test_derivative_exactness()
    test_velocity_is_divergence_free()
    test_curl_roundtrip()
    test_dealias_mask_shape()
    test_grf_statistics()
    test_unforced_inviscid_conserves_enstrophy()
    test_viscosity_dissipates()
    test_forced_run_reaches_statistical_steady_state()

    print("=" * 72)
    failures = [r for r in _results if r[0] == FAIL]
    print(f"{len(_results) - len(failures)}/{len(_results)} checks passed")
    for _, name, detail in failures:
        print(f"  FAILED: {name} -- {detail}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
