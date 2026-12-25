# Architectures, and an honest novelty check on the new one

Three surrogates now share one interface: **FNO**, **U-Net**, and **BLNO**, a
band-limited operator designed for this project. This document records what
each is, why BLNO is shaped the way it is, and — following the discipline that
saved this project once already — what an adversarial literature check said
about it **before** it was trained.

Short version: **the architecture is crowded, the architecture-detector
interaction is open.** BLNO is still worth building, but as an *instrument* for
the open claim rather than as the headline contribution. Selling it as a novel
architecture would get the project rejected on the same grounds that killed its
first design.

---

## 1. The three architectures

All are parameter-matched within 6%, because a bigger model winning tells you
nothing about the architecture.

| | Parameters | ms/step | Core idea |
|---|---|---|---|
| **FNO** | 926,177 | 8.0 | Global spectral convolution, kernel truncated to the lowest 12 modes |
| **U-Net** | 941,761 | 8.0 | Multiscale local convolutions with skip connections |
| **BLNO** | 888,665 | 9.8 | U-Net backbone + spectral bottleneck + band-limited activations |

**FNO** is the reference architecture of this literature. Its weakness is
structural: it cannot represent structure finer than `modes`, which is exactly
what the R2 viscosity shift produces.

**U-Net** is included because the literature repeatedly finds it beats FNO on
2D long rollouts — PDE-Refiner reports correlation time 9.66 against 6.45 on
Kolmogorov flow, and The Well's ConvNext U-Net beats FNO on most of its sixteen
datasets. Its weakness is also structural: a stack of 3×3 convolutions has a
bounded receptive field, while 2D vorticity dynamics are *globally* coupled —
recovering velocity from vorticity means solving a Poisson equation across the
whole domain.

Convolutions use `padding_mode='circular'` throughout. The domain is a periodic
torus, so zero padding would inject a boundary the PDE does not have, and the
network would spend capacity undoing an artefact of its own architecture.

**BLNO** combines a U-Net backbone (multiscale detail), one FNO-style spectral
block at the bottleneck (global coupling, cheap because the grid is smallest
there), and a projection onto the dealiased band after every nonlinearity and
at the output.

---

## 2. Why band-limiting, specifically

The ground-truth solver applies the 2/3 dealiasing rule after every nonlinear
evaluation. The true solution therefore has **exactly zero** energy above that
cutoff — measured at **3.6e-16** of total energy across the training set.

So any spectral content a surrogate places above the cutoff is not
approximation error. It is **provable artifact**: content that cannot exist in
the solution being approximated.

Measured at initialisation, before any training:

| Architecture | Fraction of output energy above the solver's cutoff |
|---|---|
| FNO | **0.54** |
| U-Net | **0.50** |
| BLNO | **5.0e-15** |

A pointwise nonlinearity in physical space manufactures out-of-band content,
and that content folds back onto resolved modes — the classical aliasing
mechanism, and a documented cause of neural-operator divergence. A
pseudo-spectral solver answers this by dealiasing after each nonlinear product.
BLNO does the same to its own activations.

`band_limit` is verified to match the solver's own `dealias_mask` to machine
precision (5.4e-15 residual out-of-band energy) and to be idempotent, as a
projection must be.

---

## 3. The novelty check — run before training, not after

### Verdict on the architecture: **CROWDED**, one step from dead

**The most dangerous paper: McCabe, Harrington, Subramanian, Brown, "Towards
Stability of Autoregressive Neural Operators", TMLR 2023, arXiv:2306.10619.**

It is worse than anticipated. Their motivation is the same — autoregressive
FNO-family models "show signs of aliasing and numerical instability … much as
in pseudospectral numerical methods" — and they diagnose the same
high-frequency-growth failure mode. Their architectural placement is the same:
they restructure the FNO block so that "nonlinearities are always followed by
learnable filters capable of directly filtering newly generated high
frequencies." After every nonlinearity, not just at the output.

And they **explicitly consider and reject** a fixed spectral cutoff, arguing it
"may be either computationally wasteful and overly diminish frequency-domain
resolution or may be insufficient." Their contribution is to replace it with a
*learned, input-dependent* filter.

So BLNO's mechanism, placement and motivation are published, and the specific
choice that distinguishes it was pre-emptively argued against.

**Also occupying the space:**

- **CNO** (Raonic et al., NeurIPS 2023, arXiv:2302.01178) — band-limits around
  *every* activation via ×2 upsample → nonlinearity → sinc downsample, with the
  output band-limited by construction. Same mechanism, same StyleGAN3 lineage.
  Differences: its bandlimit is a hyperparameter chosen for regularity, **not
  tied to the data-generating solver**; and it does not study autoregressive
  rollout at all.
- **ReNO** (Bartolucci et al., NeurIPS 2023, arXiv:2305.19913) — the theory
  paper. Formalises "operator aliasing," proves pointwise activations on
  band-limited inputs break the band, and argues FNO is not alias-free. A
  reviewer will cite this to say the motivation is textbook.
- **Alias-Free Mamba Neural Operator** (NeurIPS 2024) and **CoNO**
  (arXiv:2310.02094) — two further instantiations of alias-free operator design.
- **Dresdner et al.** (arXiv:2207.00556) — learning the filtering heuristic from
  data was *unsuccessful*; they fall back to a fixed exponential filter. This
  one cuts in BLNO's favour against McCabe.
- **Sakarvadia et al.** (ICLR 2026, arXiv:2510.06646) — band-limiting buys less
  generalisation than claimed. Ammunition against BLNO.

### What actually remains

Not "we invented dealiasing in neural operators." The residual delta is narrow
but real:

1. **The cutoff is not a hyperparameter.** It is read off the ground-truth
   solver, and the data satisfies it to 3.6e-16. Above-cutoff content is
   therefore *provably artifact rather than approximation error* — a
   distinction nobody in this literature draws. CNO picks its band from
   regularity arguments; McCabe learns the filter. Both treat the band as a
   modelling choice.
2. **Hard projection rather than oversample-and-resample.** Against a
   2/3-dealiased ground truth, exact projection is the correct operator and ×2
   oversampling is an approximation of it.
3. **McCabe's rejection of fixed truncation is testable here.** Their argument
   was made in a setting where the cutoff was arbitrary. It is falsifiable in a
   setting where it is not.

### Verdict on the architecture-detector interaction: **OPEN**

The second claim checked was: *does the choice of surrogate architecture change
which failure-detection signal works best?*

Nothing crosses architecture × detector as the experimental variable. The
closest work either varies architecture and reports failure modes without any
detector (Shikhman, arXiv:2601.11428, 750 models across 5 PDE families — finds
failure modes are jointly architecture- and PDE-dependent), or varies detector
with architecture fixed, or varies both but in coupled ODEs rather than PDE
rollout (CODES, arXiv:2410.20886, which does report that ensemble uncertainty is
reliable for some architectures and "least correlated with errors" for others).

One paper supplies the mechanism without drawing the conclusion:
arXiv:2604.20061 reports that on Gray-Scott, a CNN **over-damps** the
high-frequency spectrum while LiteFNO **over-excites** it. That is an
architecture-dependent *sign flip* in exactly the signal a spectral-tail
detector reads.

**This is the stronger claim by a wide margin, and this project is already
built to test it.**

---

## 4. What this changes about the plan

BLNO is still built and still evaluated — the user asked for it, and it may
well win. But the framing changes:

- **Not** "we propose a novel architecture."
- **Instead** — the principle, with the architecture as its instrument:
  *exact invariants of the data-generating scheme are free supervision and
  should be hard-coded rather than learned.*
- And the **primary** result is the interaction: detector efficacy is a
  property of the (architecture, detector) **pair**, not of the detector.

The interaction claim needs, and now has: three architectures with genuinely
different spectral inductive biases, seven detector families, a common failure
definition, and an interaction statistic with a bootstrap interval rather than
a table of rankings. What it needs and does not yet have is a demonstrated
**rank reversal across architectures** — which is precisely what the next
experiment looks for.

### Obligations taken on

The check named three objections that have to be answered rather than argued
around:

1. **"This is CNO plus McCabe."** Answering properly requires running McCabe's
   learnable mode-wise filter and a CNO-style oversampled activation as
   head-to-head baselines. **Not done in this prototype** — recorded as the top
   open item. Without them, any architecture claim is desk-rejectable.
2. **"You are deleting information the hidden representation needs."** There is
   no theorem that a latent feature map must be band-limited just because the
   output field is. Hard-zeroing a large share of the spectrum in every hidden
   layer is a real capacity cut. This is why `BLNOConfig.band_limit_activations`
   exists: the ablation separating output-only projection from every-layer
   projection is runnable, and if output-only recovers most of the gain then the
   contribution collapses to a one-line output mask. That ablation is honest to
   run and is reported in the results.
3. **"The benefit is an artifact of a solver-specific dataset."** The ground
   truth is zero above 2/3 *because the solver put it there*, so projecting onto
   that band comes close to encoding the evaluation into the architecture. A
   mismatch sweep — varying the assumed cutoff away from the true one — is the
   honest test. **Not done in this prototype**; recorded as an open item.

Both missing experiments are cheap relative to what has already been run. They
are listed in the results document rather than quietly omitted, because the
whole point of running the check before building was to know what the paper
owes a reviewer.

---

## 5. Bibliography additions

Verification levels as in `06-bibliography.md`.

- **[full]** McCabe, Harrington, Subramanian, Brown. *Towards Stability of
  Autoregressive Neural Operators.* TMLR 2023. arXiv:2306.10619.
  https://arxiv.org/abs/2306.10619
- **[full]** Raonic, Molinaro, De Ryck, Rohner, Bartolucci, Alaifari, Mishra.
  *Convolutional Neural Operators for robust and accurate learning of PDEs.*
  NeurIPS 2023. arXiv:2302.01178. https://arxiv.org/abs/2302.01178
- **[abstract]** Bartolucci, de Bézenac, Raonić, Molinaro, Mishra, Alaifari.
  *Representation Equivalent Neural Operators (ReNO).* NeurIPS 2023.
  arXiv:2305.19913. https://arxiv.org/abs/2305.19913
- **[abstract]** Zheng, Li, Xu, Zhu, Lin, Zhang. *Alias-Free Mamba Neural
  Operator.* NeurIPS 2024. https://neurips.cc/virtual/2024/poster/94139
- **[abstract]** Dresdner, Kochkov, Norgaard, Zepeda-Núñez, Smith, Brenner,
  Hoyer. *Learning to correct spectral methods for simulating turbulent flows.*
  arXiv:2207.00556. https://arxiv.org/abs/2207.00556
- **[abstract]** Sakarvadia et al. *The False Promise of Zero-Shot
  Super-Resolution in Machine-Learned Operators.* ICLR 2026. arXiv:2510.06646.
- **[search]** Shikhman. *Diagnosing Failure Modes of Neural Operators Across
  Diverse PDE Families.* arXiv:2601.11428.
- **[search]** *Predictivity and Utility of Neural Surrogates of Multiscale
  PDEs.* arXiv:2604.20061. Source of the over-damping / over-excitation
  mechanism underpinning the interaction claim.
- **[search]** *CODES: Benchmarking Coupled ODE Surrogates.* arXiv:2410.20886.
  The closest precedent for architecture-dependent detector quality, in ODEs.
- **[search]** CoNO. *Complex Neural Operator for Continuous Dynamical Systems.*
  arXiv:2310.02094.
