# C. Mathematical Design

Status: draft for review. The formulas are design choices that the experiments must test.

## 1. Notation

| Symbol | Meaning |
|---|---|
| $`H`$ | Discrete scene layout, such as "the box is left of the desk" |
| $`x`$ | Continuous quantities: object positions, camera poses, dimensions |
| $`z`$ | All observations, stacked into one vector |
| $`k`$ | A process step or a single observation that can fail |
| $`s_k\in\{0,1\}`$ | Whether $`k`$ is faulty |
| $`S`$ | The set of faulty steps, $`\{k: s_k=1\}`$ |
| $`b_k`$ | Size and direction of fault $`k`$ |
| $`Q`$ | The question being asked, a function of $`H`$, $`x`$ or $`S`$ |

## 2. FECG: the evidence graph

A directed acyclic **provenance graph** is linked to the scene variables.

| Node type | Examples | Required fields |
|---|---|---|
| Source file | Photo, scan, written record | SHA-256 hash, acquisition method, time if known |
| Process step | Camera session, calibration, registration, annotator, detector run | Type, parameters, software version, fault prior |
| Observation | Distance, position, visibility | Value, unit, coordinate frame, covariance, **origin** |
| Scene variable | Object, surface, camera, room | Type, prior |
| Constraint | Non-overlap, containment, support, visibility | Residual function |
| Hypothesis | A layout | Prior |

**Origin** is one of `measured`, `human_annotated`, `model_generated` or `estimated`, and code cannot silently change it.

Edges: `derived_from`, `produced_by`, `observes`, `constrains`, `supports` and `conflicts_with`. The first three are inputs. The last two are *outputs* of inference and are stored separately.

**Rule that creates the fault hypotheses.** If a directed path runs from step $`k`$ to observation $`i`$, then a fault in $`k`$ can move $`z_i`$. The matrix $`B_k`$ describes how: its rows are zero for observations that do not descend from $`k`$.

| Fault | Effect on descendants |
|---|---|
| Scan registration | One rigid 3D motion applied to every position from that scan |
| Camera scale | All distances multiplied by one factor |
| Coordinate frame | One offset or rotation for every value in that frame |
| Annotator or transcription | Offset in that person's entries, or in one entry |
| Single observation | Offset in that observation only |

## 3. FCR-I: joint inference

### Observation model

```math
z = h(x,H) + \sum_k G_k u_k + \sum_{k\in S} B_k b_k + \varepsilon
```

```math
u_k\sim\mathcal N(0,Q_k),\qquad b_k\sim\mathcal N(0,T_k),\qquad \varepsilon\sim\mathcal N(0,R)
```

- $`G_k u_k`$ is **normal shared variation**. It is always present and stops duplicated sources from inflating confidence.
- $`B_k b_k`$ is a **fault**: rare and large.

This separates "these photos share a small calibration error" from "this session is wrong".

### Posterior

```math
p(H,x,S\mid z)\propto p(H)\,p(x\mid H)\prod_k \rho_k^{s_k}(1-\rho_k)^{1-s_k}\;p(z\mid x,H,S)
```

After linearising $`h`$ around the best estimate $`\hat x_{H,S}`$ with Jacobian $`A`$, prior covariance $`P_0`$ and mean $`m_0`$, the evidence for one explanation has a closed form:

```math
p(z\mid H,S)\approx\mathcal N\!\left(z;\;h(\hat x)+A(m_0-\hat x),\;A P_0A^\top+V_S\right)
```

```math
V_S = R+\sum_k G_kQ_kG_k^\top+\sum_{k\in S}B_kT_kB_k^\top
```

This is exact for linear Gaussian problems and approximate otherwise. Tests compare it with sampling on small cases.

### Algorithm

1. Build $`B_k`$, $`G_k`$ and $`R`$ from the graph.
2. List explanations $`(H,S)`$ with at most $`K_{\max}`$ faults, and record the prior mass left out.
3. Optimise $`x`$ for each explanation from several starting points.
4. Compute its evidence and normalise.
5. Keep every explanation above a weight floor. Report the discarded weight.
6. Check whether the best explanation fits at all (Section 5).

Exhaustive listing suits small scenes. Larger graphs use the neural proposer in Section 6.

### Parameters

$`\rho_k`$ and $`T_k`$ are fitted on validation scenes only, by step type. Every experiment is repeated with fault rates multiplied and divided by 3 and by 10. The prior fault size $`T_k`$ also affects the evidence and is varied in the same way.

## 4. AICI: conflict detection and attribution

**Conflict score:** the posterior probability that something is wrong, $`1-p(S=\varnothing\mid z)`$.

**Attribution:** $`p(s_k=1\mid z)`$ for each step.

**Conflict set:** the smallest set of observations that is inconsistent under $`S=\varnothing`$ and becomes consistent if any one is removed.

**Equivalent explanations.** For the linearised problem, let $`M`$ be a full-rank matrix whose rows span the directions that no scene position can explain, so $`MA=0`$. Two fault sets cannot be separated by geometry when

```math
\operatorname{range}(M B_S)=\operatorname{range}(M B_{S'})
```

This is the nonseparability idea from geodesy, applied to provenance-generated faults. With a proper prior on $`x`$ and different noise, separability is a matter of degree, so the software uses the overlap measure in Section 5. If the evidence is truly identical for two explanations, then

```math
\frac{p(S\mid z)}{p(S'\mid z)}=\frac{p(S)}{p(S')}
```

and the data have contributed nothing to the choice. The system must then report the **group** ("session or tape") and not a single culprit.

**Output for each conflict:** observations involved, violated constraint, size, the culprit or group with probabilities, whether the ranking survives the fault-rate sensitivity test, and what evidence would separate the group.

## 5. ENID: is the evidence sufficient?

Sufficiency is judged for a question $`Q`$ at error level $`\alpha`$. Four checks are combined.

**1. Does anything fit?** For the best explanation, compute the predictive check

```math
d^2=(z-\hat z)^\top C^{-1}(z-\hat z),\qquad C=AP_0A^\top+V_S
```

If $`d^2`$ is too large for its reference distribution, report **model failure**, not ambiguity. The reference distribution is calibrated by simulation, because the best explanation was chosen using the same data.

**2. Did this evidence answer the question?** Let $`\pi=\max_q p(Q=q\mid z)`$. The question is answered if $`\pi\ge1-\alpha`$.

**3. Could this type of evidence separate the explanations?** For a pair, compare predictive distributions $`p_a`$ and $`p_b`$ using the Bhattacharyya coefficient

```math
\mathrm{BC}=\int\sqrt{p_a p_b}\,dz
```

It has a closed form for Gaussians and, at equal priors, bounds the best achievable error $`P_e`$:

```math
\tfrac12\left(1-\sqrt{1-\mathrm{BC}^2}\right)\le P_e\le\tfrac12\mathrm{BC}
```

This gives the threshold a meaning. The PRD's Jensen-Shannon divergence is also reported, estimated by sampling because it has no closed form for these cases.

**4. Does the answer survive different assumed fault rates?** Use the range in Section 3.

| Fits? | Answered? | Separable? | Robust? | Report |
|---|---|---|---|---|
| No | Any | Any | Any | **Model failure.** Something outside the model is happening. |
| Yes | Yes | Any | Yes | **Answered**, with probability |
| Yes | Yes | Any | No | **Assumption-dependent.** Show how the answer changes. |
| Yes | No | No | Any | **Not identifiable.** More evidence of the same kind will not help. |
| Yes | No | Yes | Any | **Inconclusive.** The same kind of evidence could settle it. |

The PRD formula covers only check 3. An answer can be reached even while the cause of a conflict is unknown, provided every surviving explanation gives the same $`Q`$.

## 6. Neural fault attribution

**Why use it.** The number of fault sets grows combinatorially, and the exact model assumes Gaussian faults. A learned model can search faster and may cope better with other fault shapes.

**Input.** The evidence graph as a heterogeneous graph. Node features are type, whitened residuals from a no-fault fit, uncertainty, degree and origin. Scene coordinates are expressed relative to the room so that results do not depend on the global frame.

**Network.** Typed message passing between observations, steps and scene variables, with permutation-invariant pooling. Outputs are a logit per step and a small set of joint fault proposals.

**Training.** Simulated scenes with known faults, using a proper scoring rule on fault indicators. Scenes, layouts and graph sizes are split before training.

**Two modes, always reported separately:**

| Mode | How it works | Property |
|---|---|---|
| **Guided** (main) | Network proposes sets; Section 3 scores each one | Any proposed explanation is scored by the explicit model. Missed explanations are still possible. |
| **Direct** (comparison) | Network probabilities used as they are | Faster, but calibration must be shown |

**Safeguards.** Proposals are always joined with the no-fault set and all single faults. An exhaustive audit on small scenes measures how often the correct set is missed. A misspecification check flags inputs unlike the training data.

**When to drop it.** If guided mode is no faster or more accurate than a simple greedy search, report that and leave the network out of the main claims.

## 7. CAFE: what to measure next

For action $`a`$ with possible result $`z_a`$:

```math
U(a)=I(Q;z_a\mid z)-\eta\,C(a)
```

The action has its own provenance. A repeat photo from a suspect session inherits that session's fault column $`B_k`$, so its low value follows from the model without a special rule. The PRD's version, information about everything, is a baseline.

Every recommendation states which explanations it separates and which steps it avoids.

## 8. Worked example

This is a calculation with chosen numbers. It illustrates behaviour and proves nothing about real scenes.

**Inputs.** One unknown distance $`x\sim\mathcal N(2, 2^2)`$ metres.

- Photos: 2.00, 2.01, 1.99, 2.005 and 1.995 m. Independent noise 0.02 m, shared session variation 0.01 m.
- Tape: 1.80 m, noise 0.005 m.
- Fault rates: session 0.05, each photo 0.05, tape 0.02. Fault size: standard deviation 0.3 m.
- All combinations of faults are listed.

**Estimates**

| Method | Result |
|---|---|
| Weighted least squares | 1.848 ± 0.004 m |
| Huber (threshold 1.345) | 1.977 m |
| Mixture without a session step | Tape fault > 99.9%; $`p(x>1.9)>99.9\%`$ |
| Mixture with a session step | Session 72.3%, tape 28.9%; $`p(x>1.9)=28.3\%`$ |

**The split comes from the assumptions, not the data**

| Assumed session rate | Assumed tape rate | Session at fault | Tape at fault |
|---|---|---|---|
| 0.05 | 0.02 | 72.3% | 28.9% |
| 0.02 | 0.02 | 50.3% | 50.5% |
| 0.02 | 0.05 | 28.7% | 72.5% |

**Separability**

| Evidence | BC, session vs tape | Best achievable error at equal priors |
|---|---|---|
| Five photos and one tape | 0.997 | 46% to 50%, about a coin toss |
| Plus one independent tape | 0.067 | 0.1% to 3.3% |

So ENID should report "not identifiable: session or tape".

**Value of the next measurement**, for the question "is $`x>1.9`$ m?"

| Action | Expected information |
|---|---|
| Sixth photo, same session | 0.00 bits |
| Photo from a new session | 0.71 bits |
| Re-reading that carries over the same tape fault | 0.00 bits |
| Independent second tape | 0.83 bits |

## 9. Uncertainty types

| Type | Where it lives |
|---|---|
| Measurement | $`R`$ |
| Shared process variation | $`Q_k`$ |
| Source reliability | $`\rho_k`$, $`T_k`$ |
| Visual recognition | Calibrated class probabilities, entered as observations with origin `model_generated` |
| Geometric reconstruction | Posterior covariance of $`x`$ for each explanation |
| Ambiguity between layouts | $`p(H\mid z)`$ |
| Model inadequacy | Check 1 in Section 5 |

These are never merged into one confidence score.

## 10. Known weaknesses

- Linearisation can fail for large rotations. Use several starting points and sampling checks.
- The method needs provenance. Missing links look like independence, which brings false certainty back.
- Fault rates for real forensic work may be unknown.
- With a single source, a fault cannot be detected at all. The system must say so.
- $`K_{\max}`$ and weight floors discard explanations. The discarded amount is always reported.
