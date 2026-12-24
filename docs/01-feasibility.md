# A. Research Feasibility Report

Status: draft for review, 24 December 2026. Nothing has been implemented and there are no experimental results yet.

**How far to trust this.** The literature search used web search excerpts. Publisher and arXiv pages could not be opened from the working environment, so no full paper has been read. Every novelty statement is provisional until the "must read" papers in the [literature review](02-literature-review.md) have been read in full.

## 1. Verdict

The project is feasible if the paper is narrowed. The PRD lists ten contributions. Most are established techniques, and two of the four essential modules are close to existing theory in other fields.

The paper should make one central claim:

> **Errors belong to the shared steps that produced the evidence (a camera session, a scan registration, a calibration, an annotator), not only to individual observations. Inferring the scene and the faulty steps together reduces false certainty and identifies the source of a conflict more accurately.**

### Agreed scope

| Part | Role in the paper |
|---|---|
| 1. Provenance fault inference | Main contribution: algorithm |
| 2. Shared-error benchmark | Main contribution: data and protocol |
| 3. Neural fault-attribution model | Main contribution: learned component |
| 4. Vision-language model test | Supporting experiment |
| 5. Source-aware next measurement | Supporting demonstration |

## 2. What already exists

| PRD idea | Closest existing work | Consequence |
|---|---|---|
| FCR-I inlier/outlier mixture | Switchable constraints, max-mixtures, dynamic covariance scaling | Not new. These become baselines. |
| Correlated outliers | DC-GM (Lajoie et al., 2019) | Not new in general. Ours must differ by deriving correlation from recorded provenance. |
| Preserving several configurations | MH-iSAM2, multi-modal iSAM, DC-SAM | Not new. |
| Conflict detection and attribution (AICI) | Geodetic detection-identification-adaptation (DIA); model-based diagnosis (de Kleer and Williams, 1987) | Largely established for individual errors. |
| Recognising ambiguity and abstaining (ENID) | Zaminpardaz and Teunissen (2018): nonseparable hypotheses, "undecided" decisions, "unavailable" solutions, remeasurement. Teunissen (2024): an undecided region | **The most serious overlap.** ENID cannot be claimed as a new concept. |
| Jensen-Shannon divergence between hypotheses | Vanlier et al. (2014) | Not new. |
| Views that resolve ambiguity (CAFE) | Data-association-aware planning (Pathak et al., 2016 and 2018) | Not new in general. |
| Avoiding double-counting | Covariance intersection | Not new. Must be a baseline. |
| Competing forensic scenarios | Bayesian networks (Vlek et al.; Taylor et al.) | Established. The excerpts did not show metric 3D geometry. |
| Multimodal crime-scene reconstruction | VeriScene (2026), described as reporting unresolved contradictions instead of choosing one account | Rules out claiming to be first at contradiction-aware reconstruction. |
| Neural inference on graphs | Amortized Bayesian inference on graph data (TMLR, 2026) | The method family is not new. The problem and the way it is combined with exact scoring may be. |
| Conflict and abstention in vision-language models | VLM-DeflectionBench, TRAPSBench (2026) | Conflict benchmarks exist. None found on shared sources. |
| Staged disclosure to limit bias | LSU-E (Dror and Kukucka, 2021) | Not new. |

## 3. What may be genuinely different

No search returned work combining these:

1. **Fault hypotheses derived from a provenance graph.** One faulty upstream step moves every observation that depends on it, in a predictable geometric pattern.
2. **Joint inference** over scene layout, object positions and faulty steps.
3. **A forensic benchmark** with labelled shared-step errors.
4. **A neural proposer with exact scoring.** The network suggests likely faults and the probabilistic model scores them.
5. **Ambiguity reported per question.** The system may not know which instrument failed and still be able to answer the question asked.

A short search failing to find a paper does not prove that none exists.

### Why it could matter

This is an arithmetic illustration, not an experimental result. Five photos from one session put an object about 2.00 m from a wall. A tape measure says 1.80 m. All inputs are in [Section 8 of the mathematical design](03-mathematical-design.md#8-worked-example).

| Method | Conclusion |
|---|---|
| Weighted least squares | 1.848 m, ± 0.004 m. No source supports this value, and it is stated confidently. |
| Huber M-estimation | 1.977 m |
| Robust mixture, photos treated as independent | The tape is wrong, with near-total certainty |
| Same model with a shared session step | Session at fault 72%, tape at fault 29%: **unresolved** |

The last two percentages include a small chance that both failed, so they total slightly more than 100%. They also simply repeat the assumed fault rates (5% and 2%), because these measurements cannot separate the two explanations. Swap the assumed rates and the preferred explanation swaps too. The right output is therefore "unresolved", not "probably the session".

## 4. What needs a narrower definition

- **FCR-I.** Define the fault model and dependency structure exactly.
- **ENID.** The PRD formula compares $`p(Z\mid H_a)`$ with $`p(Z\mid H_b)`$. It measures whether a *type* of evidence could separate the hypotheses. It never uses the values collected, so it cannot say whether this evidence did. Both checks are needed.
- **AICI.** Begin with exact probabilistic attribution. The neural model must beat it on speed or scale, or on accuracy when the exact model's assumptions are wrong.
- **CAFE.** The PRD objective is standard expected information gain minus cost. Define it against a stated question and include the lineage of the proposed measurement.
- **"Physics-constrained".** Limit this to geometry: no collisions, inside the room, supported, consistent with visibility.
- **"Evidence sufficiency".** Always sufficient *for a stated question at a stated error rate*.

## 5. What can realistically be built

| Part | Feasible here? | Notes |
|---|---|---|
| Evidence graph, inference, ambiguity, recommendations | Yes | Small problems on CPU |
| Synthetic scenes with known truth | Yes | Two levels: fast geometric scenes in large numbers, and fewer rendered scenes |
| Neural fault-attribution model | Yes, at small scale | Graphs of tens to hundreds of nodes suit a CPU. Larger studies need a GPU. |
| COLMAP and point-cloud registration | Yes | CPU at benchmark scale |
| Web application | Yes | After the research core works |
| Vision-language model test | Needs model access | An API key and budget, or a GPU and downloadable weights |
| Pretrained vision models | Blocked for now | Hugging Face and the PyTorch download host are not allowed by the network policy |
| FFS evaluation | Blocked for now | Zenodo is not allowed by the network policy |
| Physical staged scenes | Needs people | The team must capture and independently measure them |
| Human bias study (BAEA) | Out of scope | Needs participants and ethics approval |

The development machine has 4 CPUs, 15 GB RAM and no GPU. Python 3.13 packages for NumPy, SciPy, GTSAM, Open3D, pycolmap, Blender (`bpy`), PyTorch and MLflow were found and downloaded. Only NumPy and SciPy have been run.

## 6. Dataset audit

| Dataset | What the search showed | Still to verify |
|---|---|---|
| **FFS** (Daudigny et al., 2026) | 100 staged scenes; laser scans, panoramas, photos, exhibit lists and summaries; five Zenodo packages starting at 10.5281/zenodo.17151982 | Licence (a third party lists CC BY-NC-SA 4.0), camera calibration, registration accuracy, and **whether object positions were independently measured** |
| **CrossRow** (Rinaldi et al., 2026). Not in the PRD | One simulated indoor scene; five camera types, professional and tablet lidar; DOI 10.15132/10000293 | Licence and any reference measurements |
| **ScanNet** | General indoor scans, not forensic | Access terms |

If FFS has no independent position measurements, it can support realism tests with *injected* errors, but not absolute accuracy claims. CrossRow is attractive because several devices recorded one scene, which gives real, separate lineages. It is a case study, not a generalisation test.

## 7. Main risks

| Risk | Response |
|---|---|
| The idea is already covered in geodesy or SLAM | Read the "must read" papers before finalising claims |
| A standard method given the same source groups does equally well | Include exactly that baseline. If it ties, narrow the claim. |
| Results depend on assumed fault rates | Fit on validation scenes, then test with deliberately wrong values |
| Synthetic errors match the model's assumptions, which flatters it | Inject errors from other distributions, including types the model does not know |
| The neural model learns simulator quirks | Test on unseen layouts, graph sizes, fault types and real captures |
| Provenance is missing or wrong in real records | Test with links removed and links falsified |

## 8. Recommendation

Treat FECG, FCR-I, AICI and ENID as **one inference method**, not four separate inventions. Suggested working title:

**FORGE-3D: Provenance-Structured Fault Inference for Forensic Scene Reconstruction under Shared Evidence Errors**
