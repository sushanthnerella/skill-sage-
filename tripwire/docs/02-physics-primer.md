# Physics primer

Written as learning material, for someone who can program but has not worked
with fluid dynamics or spectral numerical methods. The aim is that you can
defend every modelling choice in this project in a review, rather than only
run the code.

Read this alongside `src/tripwire/solver.py`, which implements everything
described here.

---

## 1. What the equation says

We solve the **2D incompressible Navier-Stokes equations in vorticity form**:

```
∂w/∂t  +  u · ∇w  =  ν ∇²w  +  f
```

Four terms, each with a physical meaning:

| Term | Name | What it does |
|---|---|---|
| `∂w/∂t` | time derivative | how the field changes moment to moment |
| `u · ∇w` | **advection** | the flow carries vorticity along with it |
| `ν ∇²w` | **diffusion** | viscosity smooths sharp features out |
| `f` | **forcing** | energy injected from outside, keeping the flow alive |

### What is vorticity?

Velocity `u` tells you which way the fluid moves. **Vorticity** `w = ∇ × u`
tells you how fast it is *spinning* at each point. In 2D, spin can only be
clockwise or anticlockwise, so vorticity is a single number per point — a
scalar field, exactly like an image. That is why 2D turbulence is such a
convenient machine-learning testbed: the state is a 64×64 array of floats.

Positive `w` is anticlockwise rotation, negative is clockwise. A turbulent 2D
flow looks like a field of blobs of alternating sign, merging and stretching.

### Why vorticity instead of velocity?

Because of **incompressibility**. Water does not squash: the amount flowing
into any region must equal the amount flowing out, written `∇ · u = 0`.

If you work directly with velocity, that constraint is painful — you must
solve an extra equation for pressure at every timestep purely to enforce it.
The vorticity form sidesteps this entirely. Introduce a **streamfunction** `ψ`
defined by

```
∇²ψ = -w            u = ( ∂ψ/∂y , -∂ψ/∂x )
```

Any velocity built this way is *automatically* divergence-free — it is a
mathematical identity, not something we impose. Check it: the divergence is
`∂/∂x(∂ψ/∂y) + ∂/∂y(-∂ψ/∂x) = ∂²ψ/∂x∂y - ∂²ψ/∂y∂x = 0`. Mixed partial
derivatives commute, so it vanishes exactly.

So the recipe each step is: from `w`, solve for `ψ`, differentiate to get `u`,
then use `u` to advect `w`. No pressure, no constraint enforcement.
`vorticity_to_velocity()` in the solver is these three lines.

**The test that proves it works:** `test_velocity_is_divergence_free` measures
the divergence of the recovered velocity and finds it is ~1e-14 — machine
precision, not an approximation.

---

## 2. Why solve it in Fourier space

### The periodic trick

Our domain is the unit square with **periodic boundaries**: flow off the right
edge reappears on the left. Physically this is a torus. It is not realistic —
real flows have walls — but it removes boundary conditions as a complication,
and it is the setting essentially all neural-operator benchmarks use.

Periodicity means any field can be written exactly as a sum of sines and
cosines (a Fourier series). On an N×N grid, the FFT converts between the grid
values and the N² Fourier coefficients in O(N² log N).

### Why this is worth doing

Derivatives become multiplication. If `w(x) = Σ ŵ_k e^{i k x}` then

```
∂w/∂x   ->   i k · ŵ_k
∇²w     ->   -|k|² · ŵ_k
```

Three consequences:

1. **Derivatives are exact**, not approximated by finite differences. A
   finite-difference stencil has truncation error; spectral differentiation
   has none for a field the grid can represent. `test_derivative_exactness`
   confirms this at 1e-13.
2. **Solving `∇²ψ = -w` becomes a division**: `ψ̂_k = ŵ_k / |k|²`. What would
   be a large linear system is one array operation.
3. We get the energy spectrum for free, which matters because it is the most
   sensitive diagnostic of whether a surrogate is failing (§5).

The `|k|² = 0` entry (the spatial average) must be handled separately — you
cannot divide by zero. Physically, the mean vorticity is the total circulation,
which is conserved and set to zero by our initial conditions.

### The one catch: aliasing

Spectral methods handle linear terms perfectly. The advection term `u · ∇w` is
**nonlinear** — a product of two fields — and products are not cheap in Fourier
space. So we transform to the grid, multiply pointwise, and transform back.
This is the "pseudo-spectral" method.

But multiplying two fields creates frequencies higher than either input. A grid
of N points cannot represent frequencies above N/2 (the Nyquist limit). Those
excess frequencies do not vanish — they **fold back** and masquerade as low
frequencies. That is **aliasing**, and in turbulence it accumulates at small
scales and eventually blows the simulation up.

The standard fix is the **2/3 rule**: after computing the nonlinear product,
zero the top third of the spectrum. Provably removes the contamination.
`dealias_mask()` implements it; `test_dealias_mask_shape` confirms ~44% of
modes survive, matching the expected `(2/3)² ≈ 0.44`.

This matters for the project beyond the solver: aliasing is one of the leading
published explanations for why neural operators diverge in long rollouts, since
FNO is structurally a pseudo-spectral method and does **not** dealias.

---

## 3. How we step forward in time

The two physical processes have opposite numerical personalities.

**Diffusion is stiff.** The `-ν|k|²` factor means the highest wavenumbers decay
fastest. An explicit scheme would need `dt < 1/(ν k²_max)` — brutally small at
high resolution. So diffusion is treated **implicitly** with **Crank-Nicolson**,
which is unconditionally stable: viscosity places no restriction on `dt`.

**Advection is not stiff but is nonlinear.** Treating it implicitly would mean
solving a nonlinear system every step. So it is treated **explicitly**.

Combining them gives the update actually implemented:

```
ŵ_new = [ ŵ (1 - ½ dt ν|k|²)  -  dt·N̂  +  dt·f̂ ]  /  [ 1 + ½ dt ν|k|² ]
```

This is exactly the scheme and parameterisation from the FNO paper (Li et al.,
ICLR 2021), chosen deliberately so our trajectories are comparable to the
published neural-operator literature.

### The CFL condition

The explicit advection does impose a limit: information must not travel more
than one grid cell per step.

```
CFL = max|u| · dt / dx  <  ~1
```

The solver reports `max_cfl`. Our runs sit at **0.016–0.029** — very safe,
roughly 30× margin. If you ever see it approach 1, reduce `delta_t`.

### Internal vs recorded timestep

The solver integrates at `delta_t = 1e-3` but **records** only every 100 steps,
so the recorded step is `0.1`. This separation is deliberate and is the source
of the surrogate's speed advantage: the neural network learns to jump the
recorded step in a single forward pass, replacing 100 solver steps.

Measured: **35.9 ms** per recorded solver step vs **5.8 ms** per surrogate step
— a 6.2× speedup. That ratio is what the whole hybrid-solver field is chasing.

---

## 4. Setting up a run

### Initial conditions: Gaussian random fields

We cannot start from an arbitrary array — it would contain structure finer than
the grid resolves and immediately alias. Instead we sample from

```
w₀ ~ N( 0 , τ^(α-1) (-∇² + τ² I)^(-α) )          α = 2.5,  τ = 7
```

In practice: generate white noise in Fourier space, multiply each mode by
`(4π²|k|² + τ²)^(-α/2)`, transform back. The multiplier suppresses high
wavenumbers, so the result is smooth and well-resolved. `α` controls smoothness,
`τ` the dominant length scale. These exact values come from the FNO paper.

### Forcing and the warm-up

Without forcing, viscosity drains all energy and the flow decays to rest. A
surrogate could then "succeed" by predicting decay — a trivially easy task. We
use the standard stationary forcing

```
f(x,y) = 0.1 ( sin(2π(x+y)) + cos(2π(x+y)) )
```

so the flow reaches a **statistically steady state**: energy injected by `f`
balances energy removed by `ν`. Enstrophy fluctuates about a stable mean
instead of trending.

A GRF is *not* a physically realised flow — it has the right spectrum but none
of the coherent vortex structure that forcing and dissipation produce together.
So every trajectory is integrated for **5 time units before recording begins**,
discarding the transient. Training on the transient would teach the surrogate
relaxation rather than turbulence.

### The three regimes

| Regime | Change | Measured enstrophy | Why |
|---|---|---|---|
| R1 | baseline, ν = 1e-3 | 0.34 | matches training; the null set |
| R2 | ν = 3e-4 | 0.68 | lower viscosity → finer structure the surrogate cannot represent |
| R3 | forcing amplitude 0.18, phase π/3 | 0.95 | same scales, different driving → systematic bias, a different failure mode |

Lower viscosity means less smoothing, so energy survives down to smaller
scales. Since FNO truncates to the lowest 12 Fourier modes **by construction**,
R2 attacks the architecture's central inductive bias directly.

---

## 5. Reading the diagnostics

### Enstrophy

`Z = ½ ⟨w²⟩`, the mean squared vorticity. In 2D it is the natural bookkeeping
quantity: with no viscosity and no forcing it is **exactly conserved**. That
makes it the sharpest possible test of the nonlinear term — a sign error or a
dealiasing bug shows up immediately as enstrophy drift.
`test_unforced_inviscid_conserves_enstrophy` measures 0.002% drift over 1000
steps, which is explicit-Euler leakage, not a bug.

As a failure diagnostic: a surrogate that over-smooths **loses** enstrophy; one
accumulating grid-scale noise **gains** it. Both are failures, which is why the
trigger uses the absolute deviation.

### The energy spectrum

Plot energy against wavenumber `k`. 2D turbulence has a characteristic `k^(-5/3)`
range. This is the most sensitive failure diagnostic available, because the two
dominant surrogate failure modes have **opposite spectral signatures**:

- **Over-smoothing**: the high-`k` tail collapses. The field looks plausible
  but has lost its fine structure.
- **Noise accumulation**: energy piles up at high `k`. Visible as grid-scale
  speckle long before the pointwise error looks alarming.

Both are detectable in the spectrum well before they are obvious in an L2 norm
— which is precisely why `spectral_tail` is in the trigger suite.

### Two ways to say "failed"

**Relative L2 error**: `||w_pred - w_true|| / ||w_true||`. Intuitive, but in a
chaotic flow it saturates near ~1.4 once two fields are unrelated, and stops
being informative.

**Correlation time**: steps until the Pearson correlation between predicted and
true vorticity drops below 0.8. This is the field convention for 2D vorticity.

They disagree, and that disagreement is a finding rather than a nuisance. In our
R2 rollouts, L2 onset is step **73** while correlation onset is step **140** —
nearly a factor of two. Which definition you pick changes what "early warning"
even means, so the benchmark reports both.

### A caveat about chaos

2D turbulence is chaotic: two nearby states diverge exponentially even when
*both* are computed exactly. So a surrogate that decorrelates from the
reference is not necessarily unphysical — it may be on a different but equally
valid trajectory of the same attractor.

What the detectors are asked to anticipate is departure from **this** reference
trajectory, which is what a hybrid solver cares about, since its purpose is to
stay on the trajectory it started on. Departure from the attractor altogether
(blow-up, collapse to zero) is unambiguous failure, and the enstrophy and
spectral triggers are the ones designed to catch that case.

---

## 6. Where to read further

- **Li et al., "Fourier Neural Operator for Parametric PDEs"**, ICLR 2021,
  arXiv:2010.08895 — source of the solver setup, GRF parameters and forcing.
- **Brandstetter et al., "Message Passing Neural PDE Solvers"**, ICLR 2022,
  arXiv:2202.03376 — the clearest statement of rollout failure as a
  distribution-shift problem.
- **McCabe et al., "Towards Stability of Autoregressive Neural Operators"**,
  TMLR 2023, arXiv:2306.10619 — aliasing as a cause of divergence; the
  numerical-analysis view of why these models blow up.
- **Lippe et al., "PDE-Refiner"**, NeurIPS 2023, arXiv:2308.05732 — the
  spectral-bias account, and the correlation-time evaluation protocol.
- **Boyd, *Chebyshev and Fourier Spectral Methods*** (free online) — the
  standard reference for everything in §2 and §3.
