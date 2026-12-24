# E. Milestone Plan

Milestones are ordered by what could prove the idea wrong soonest. Each has an exit test. No dates are given, because progress depends on dataset access, paper access and physical data collection.

Numerical targets are set after the pilot in M2, as the PRD requires.

## Overview

| Milestone | Delivers | Decision it supports |
|---|---|---|
| M0 | Key papers read, claims fixed | Is the idea still new? |
| M1 | Evidence graph and exact inference | Does the maths work? |
| M2 | Geometric benchmark, baselines, pilot | **Does the idea beat strong baselines?** |
| M3 | Conflict attribution and sufficiency | Is ambiguity recognised? |
| M4 | Proof-of-concept scene | Does the whole pipeline work? |
| M5 | Neural fault attribution | Does learning help? |
| M6 | Next measurement, vision-language test | Supporting evidence |
| M7 | FFS, CrossRow and physical scenes | Does it transfer? |
| M8 | Application | Is it usable? |
| M9 | Final experiments and paper | Publication |

M0 and M1 can run in parallel. No novelty claim is published until M0 is complete.

## M0. Literature gate

- Read the "must read" papers in full and update the matrix.
- Read the dataset licences and README files.
- **Exit:** each claim has a written comparison with its closest paper.
- **Stop or change if:** an existing method already derives fault hypotheses from provenance and infers them jointly with geometry. The benchmark would then become the main contribution.

## M1. Evidence graph and exact inference

- FECG schema, provenance paths, fault matrices and FCR-I for small scenes.
- **Exit:** the tests in [Section 10 of the architecture](04-architecture.md#10-tests) that apply to this code pass, including the worked example.

## M2. First measurable experiment

- Geometric scene generator, fault injector and baselines 1 to 3 and 5 to 8.
- Pilot of E1 and E2.
- **Exit:** results with confidence intervals and numerical targets for the final study.
- **Stop or change if:** baseline 7 (DIA with the same source groups) performs equally well across conditions. The claim then narrows to provenance modelling, question-level reporting and the benchmark.

## M3. Attribution and sufficiency

- Conflict sets, equivalent-explanation groups, the ENID decision table and baseline 4.
- E3, with fault-rate sensitivity.
- **Exit:** on held-out scenes, measured precision and recall for ambiguity and a risk-coverage curve.

## M4. Proof-of-concept acceptance scene

One rendered room, 5.0 × 4.0 × 2.7 m, with a desk, cabinet, chair, box and evidence markers. It is generated from a seed, so its truth is known. The team can later rebuild it physically.

| # | Observation | Lineage | Condition |
|---|---|---|---|
| 1 | Room length | Tape A | Valid |
| 2 | Room width | Laser distance meter | Valid |
| 3 | Desk to north wall | Tape A | Valid |
| 4 | Cabinet to east wall | Tape B | Valid |
| 5 | Chair position | Photo session 1 | Valid |
| 6 | Cabinet position | Photo session 1 | Valid |
| 7 | Marker 1 position | Photo session 2 | **Corrupted: wrong session scale** |
| 8 | Marker 2 position | Photo session 2 | **Corrupted by the same fault** |
| 9 | Marker 1 to west wall | Laser distance meter | Valid |
| 10 | Desk position | Scan 1 | Valid |
| 11 | Marker 2 position | Scan 1 | Valid |
| 12 | Chair to south wall | Written record, annotator 1 | **Corrupted: swapped digits** |
| 13 | Box position | None | **Missing: occluded by the desk** |
| 14 | "Box beside the desk" | Written record, annotator 2 | Ambiguous: left or right |

The scene also has multiple images and a point cloud. Observations are documented separately, but several share a lineage on purpose, because that is what is being tested.

**The two competing layouts** place the box left or right of the desk. Visibility checks must confirm that both agree with every available view.

| PRD requirement | Evidence that it is met |
|---|---|
| 1. Build the evidence graph | Saved graph file, validated against the schema |
| 2. Reconstruct the scene | Reconstruction with measured position errors |
| 3. Detect corrupted observations | Detection scores against known truth |
| 4. Identify likely error sources | "Session 2 scale" and "annotator 1, entry 12", or a justified group |
| 5. Preserve valid observations | None of the valid observations is flagged; otherwise reported as a failure |
| 6. Detect the ambiguous layout | "Not identifiable" for the box question |
| 7. Explain uncertainty | Generated report with observed and inferred content separated |
| 8. Recommend an observation | A view that separates left from right |
| 9. Compare with baselines | Table including weighted least squares and M-estimation |
| 10. Reproduce | One command, one configuration, matching results |

One scene shows that the pipeline works. It is not statistical evidence, so the same recipe is also run over many seeds.

## M5. Neural fault attribution

- Graph model, training data, guided and direct modes, E4.
- **Exit:** comparison with exhaustive and greedy search, including unseen graph sizes and held-out fault types.
- **Drop from the main claims if:** it offers no measurable gain over greedy search.

## M6. Supporting experiments

- E5: next-measurement selection.
- E6: matched prompts for vision-language models in which only source independence changes. Needs model access.

## M7. Transfer

- FFS and CrossRow with injected faults, subject to licence and content checks.
- Physical scenes: at least two people measure independently, using separate tools and separate capture sessions. The reference is kept hidden from whoever runs the method.
- **Exit:** results reported separately for each source, including failures.

## M8. Application

Evidence upload, 3D viewer, graph viewer, conflict panel, layout comparison, sufficiency view, next-measurement panel and report export. It reads real results from the core.

## M9. Ablations and paper

| Remove | Expected effect to test |
|---|---|
| Provenance fault steps | More false certainty |
| Normal shared variation $`G_k`$ | Overconfidence from duplicate sources |
| Robust fault terms | Larger position errors |
| Fault-rate sensitivity check | More unjustified attributions |
| Sufficiency checks | More wrong answers, higher coverage |
| Alternative explanations | More false certainty |
| Neural proposals | Slower search on large graphs |
| Lineage in next-measurement choice | More measurements needed |

**Paper deliverables:** manuscript, benchmark with documentation, code, configurations, ablation tables, failure analysis and a limitations section.

## What the team needs to provide

1. Access to the key papers and dataset hosts, listed in [Section 11 of the architecture](04-architecture.md#11-access-needed).
2. A decision on model access for the vision-language test.
3. Physical scene capture for M7.
4. A forensic practitioner to review fault types and assumed fault rates.
