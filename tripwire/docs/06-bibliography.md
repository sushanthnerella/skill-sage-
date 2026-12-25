# Bibliography

Works the project's design and claims rest on, with an explicit note on which
were verified and how. The distinction matters: the project pivoted on the
strength of a literature search, so the reliability of each citation is part of
the evidence rather than a formality.

**Verification levels used below:**

- **[full]** — paper text read directly (abstract plus relevant sections).
- **[abstract]** — title, authors, venue and headline claims confirmed from the
  arXiv abstract page or official venue listing.
- **[search]** — surfaced in search results and consistent across several
  sources, but no primary page was opened. **Treat as a lead, not a fact.**

Anything marked **[search]** should be checked against the PDF before being
cited in a submission. Numbers attributed to other authors are their own
reported figures.

---

## The two papers that killed the original design

These were re-verified individually by direct search, because the first
literature report flagged that it could not fetch full texts and several of its
arXiv identifiers looked malformed.

- **[abstract]** Roy, Nayak, Goswami. *ANCHOR: Error-Controlled Adaptive
  Numerical Correction for Neural Operator Time Marching.* arXiv:2512.19643
  (Dec 2025). v1 titled *The Best of Both Worlds: Hybridizing Neural Operators
  and Solvers for Stable Long-Horizon Inference.*
  https://arxiv.org/abs/2512.19643
  Neural operator time-marches; an EMA of the normalized PDE residual, data-free
  and requiring no ground truth, triggers classical solver correction when it
  crosses a threshold. Authors report the estimator correlates strongly with
  true relative L2. Evaluated on 1D/2D Burgers, 2D Allen-Cahn, 3D heat —
  **not** on 2D incompressible Navier-Stokes, which is this project's setting.

- **[abstract]** Srikishan, O'Malley, Mehana, Lubbers, Muralidhar.
  *Model-Agnostic Knowledge Guided Correction for Improved Neural Surrogate
  Rollout* (HyPER). **ICLR 2025.** arXiv:2503.10048.
  https://iclr.cc/virtual/2025/poster/31063 · code: `github.com/scailab/HyPER`
  A reinforcement-learning policy decides per step whether to keep stepping with
  the surrogate or call the physics simulator. Cost-aware, model-agnostic,
  reports 47–78% in-distribution rollout error reduction while calling the
  simulator on roughly 30% of steps.

## The solver and data generation this project reimplements

- **[full]** Li, Kovachki, Azizzadenesheli, Liu, Bhattacharya, Stuart,
  Anandkumar. *Fourier Neural Operator for Parametric Partial Differential
  Equations.* ICLR 2021. arXiv:2010.08895. https://arxiv.org/abs/2010.08895
  Source of the pseudo-spectral Crank-Nicolson scheme, the 2/3 dealiasing, the
  Gaussian random field initial conditions (α = 2.5, τ = 7) and the stationary
  forcing `0.1(sin(2π(x+y)) + cos(2π(x+y)))` used in `solver.py`. FNO-2D at
  modes 12, width 32, 4 layers is 414,517 parameters — the only configuration in
  the mainstream literature small enough for a CPU budget.

- **[full]** Reference implementation read directly:
  `github.com/neuraloperator/physics_informed` — `solver/random_fields.py`
  (GRF sampler), `solver/legacy_solver.py` (`navier_stokes_2d`, Crank-Nicolson).

## Why rollouts fail

- **[full]** Brandstetter, Worrall, Welling. *Message Passing Neural PDE
  Solvers.* ICLR 2022. arXiv:2202.03376. https://arxiv.org/abs/2202.03376
  The canonical statement of rollout failure as distribution shift —
  "overfitting to the one-step training distribution." Source of the pushforward
  trick.

- **[full]** McCabe, Harrington, Subramanian, Brown. *Towards Stability of
  Autoregressive Neural Operators.* TMLR 2023. arXiv:2306.10619.
  https://arxiv.org/abs/2306.10619
  Aliasing as a cause of divergence: spectral operators are structurally
  pseudo-spectral methods and inherit their failure mode. Relevant here because
  FNO does **not** dealias while our ground-truth solver does — which is why the
  `spectral_tail` trigger has a near-zero training baseline (3.6e-16).

- **[full]** Lippe, Veeling, Perdikaris, Turner, Brandstetter. *PDE-Refiner:
  Achieving Accurate Long Rollouts with Neural PDE Solvers.* NeurIPS 2023.
  arXiv:2308.05732. https://arxiv.org/abs/2308.05732
  The spectral-bias account, and the source of the correlation-time evaluation
  protocol this project adopts (time until vorticity correlation drops below
  0.8). Independently finds the pushforward trick gives **zero** gain on KS,
  contradicting PDEBench — the clearest evidence that mitigations in this field
  are not portable.

- **[abstract]** Li, Liu-Schiaffini, Kovachki, Liu, Azizzadenesheli,
  Bhattacharya, Stuart, Anandkumar. *Learning Dissipative Dynamics in Chaotic
  Systems* (Markov Neural Operator). NeurIPS 2022. arXiv:2106.06898.
  https://arxiv.org/abs/2106.06898
  Source of the Markov (single-step) formulation used in `fno.py`, and of the
  argument that in a chaotic system trajectory fidelity is the wrong target —
  which this project's chaos caveat echoes.

## The surrounding hybrid-solver literature

Occupying the design space the project abandoned. These establish that the
mechanism is crowded; none was the decisive kill.

- **[abstract]** Um, Brand, Fei, Holl, Thuerey. *Solver-in-the-Loop.* NeurIPS
  2020. arXiv:2007.00016. https://arxiv.org/abs/2007.00016
  The foundational hybrid — but solver and network run **every step,
  unconditionally**. Notably this one does *not* kill the original proposal; the
  conditional trigger was its distinguishing feature.
- **[abstract]** Kochkov, Smith, Alieva, Wang, Brenner, Hoyer. *Machine
  learning-accelerated computational fluid dynamics.* PNAS 118(21), 2021.
  arXiv:2102.01010. https://arxiv.org/abs/2102.01010
- **[abstract]** Zhang, Kahana, Turkel, Ranade, Pathak, Karniadakis. *HINTS.*
  arXiv:2208.13273. https://arxiv.org/abs/2208.13273
  Interleaves DeepONet with classical relaxation at a **fixed** ratio.
- **[search]** Wei, Franz, List, Thuerey. *INC: An Indirect Neural Corrector for
  Auto-Regressive Hybrid PDE Solvers.* NeurIPS 2025. arXiv:2511.12764.
- **[search]** *A Greedy PDE Router for Blending Neural Operators and Classical
  Methods.* arXiv:2509.24814. Routes per iteration among several solvers and
  operators; the original proposal is a two-arm instance of this general case.
- **[search]** Baral, Jeon et al. *XRePIT.* *Computers & Fluids* 314 (2026).
  arXiv:2510.21804. Residual-threshold handoff back to a CFD solver, engineered
  into OpenFOAM.

## Trigger signals compared in this benchmark

Each trigger in `triggers.py` comes from one of these families.

| Trigger | Source family | Reference |
|---|---|---|
| `residual_ema` | normalized PDE residual EMA | ANCHOR, arXiv:2512.19643 **[abstract]** |
| `ensemble_spread` | ensemble disagreement | standard UQ |
| `mahalanobis` | distance to training distribution | standard OOD detection |
| `spectral_tail` | spectral diagnostics | McCabe et al. 2023 **[full]** |
| `enstrophy_drift` | conservation diagnostics | XRePIT **[search]** |
| `resolution_consistency` | consistency family | adapted; see note below |
| `state_norm` | — | deliberate trivial baseline |

`resolution_consistency` is an **adaptation**, not a published trigger. The
horizon-consistency idea (predict once over 2Δt versus twice over Δt) requires a
surrogate exposing more than one timestep; ours does not, so consistency is
taken across *resolution* instead. Documented as an adaptation in `triggers.py`
and not claimed as novel.

## Evaluation methodology imported from other fields

This is the project's actual contribution: these standards are routine
elsewhere and absent from neural-operator research.

- **[search]** Plasma disruption prediction — false alarms per negative shot at
  fixed sensitivity, with median lead time in seconds. Source of the
  **false-alarms-per-trajectory** convention used in `metrics.py` rather than
  per-step counting, and of the warning that a classifier strong on static
  windows can collapse under rolling evaluation.
- **[search]** Robot-policy failure detection — balanced accuracy plus detection
  time, with explicit penalties for late detection, all estimators scoring
  identical rollouts so differences come from the scores alone. Source of the
  principle that every trigger must see the same states.
- **[search]** Change-point detection — calibrating every detector to a common
  average-run-length on a held-out null window, so differences reflect the
  detectors rather than arbitrary thresholds. Source of the split-null
  calibration protocol.

These informed the design rather than being cited for specific numbers, which
is why **[search]** is an acceptable level here and would not be for the kill
papers.

## Benchmarks not used, and why

See `03-dataset-access-log.md` for reachability and full reasoning.

- **[abstract]** Takamoto et al. *PDEBench.* NeurIPS 2022 D&B. arXiv:2210.07182.
  Its 2D incompressible NS uses Dirichlet boundaries, not the periodic vorticity
  form this literature is built on.
- **[abstract]** Gupta, Brandstetter. *PDEArena.* arXiv:2209.15616. Velocity
  form with buoyancy and closed domain — a different problem.
- **[abstract]** Ohana, McCabe et al. *The Well.* NeurIPS 2024 D&B.
  arXiv:2412.00568. 15 TB; orders of magnitude beyond this build.
- **[abstract]** Koehler, Niedermayr, Westermann, Thuerey. *APEBench.* NeurIPS
  2024 D&B. arXiv:2411.00180. `github.com/tum-pbs/apebench`.
  **The most relevant upstream work.** Like this project it generates data
  procedurally rather than shipping files, and its solver is differentiable. The
  natural vehicle for extending TRIPWIRE beyond one PDE.

## Statistical method

- Percentile bootstrap over trajectories and the null calibration set; the
  reversal is tested as an interaction. Implemented in `bootstrap.py` with the
  reasoning in its module docstring and validated in `tests/test_bootstrap.py`,
  including a check that the test does not fire on data containing no reversal.
  No BCa correction — for a bounded statistic the percentile interval respects
  [0, 1] automatically, and at this sample size the refinement is not worth the
  additional ways to get it wrong.
