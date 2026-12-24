# D. Implementation Architecture

Status: proposed. No code exists yet.

## 1. Principles

1. The research core is a plain Python package. It runs from scripts and never imports the web application.
2. Every number in the paper comes from a configuration file, a seed and a recorded code version.
3. The application displays stored results only. An unfinished module says "not implemented" and never shows sample output.
4. Original evidence files are read-only. Derived files record their inputs.

## 2. Data flow

```text
Evidence files ──> Ingestion ──> Extraction and reconstruction ──> Evidence graph (FECG)
                                                                        │
                   Neural proposer ──> fault proposals ──┐              │
                                                         ▼              ▼
                                               Joint inference (FCR-I)
                                                         │
                      ┌──────────────────────────────────┼───────────────────────┐
                      ▼                                  ▼                       ▼
            Conflict cause (AICI)         Evidence sufficiency (ENID)   Next measurement (CAFE)
                      └──────────────────────────────────┼───────────────────────┘
                                                         ▼
                                               Report and application
```

## 3. Repository structure

```text
forge3d/
  graph/          FECG schema, provenance paths, fault matrices
  geometry/       Transforms, visibility, collision, residuals
  inference/      Evidence computation, explanation search, optimisation
  attribution/    Conflict sets and equivalent-explanation groups
  sufficiency/    ENID checks and decision table
  acquisition/    Candidate actions and expected information
  neural/         Graph model, training, proposer
  perception/     Image, point-cloud and text adapters
  reconstruction/ COLMAP and registration wrappers
  data/           Loaders, splits, hashing
baselines/        One module per baseline, same interface as the core
benchmark/        Scene generator, fault injector, scoring
experiments/      Configurations and run scripts
tests/            Unit, property and integration tests
app/api/          FastAPI service
app/web/          React and Three.js interface
docs/             These documents
```

Folders are created only when their first working code is added.

## 4. Technology choices

| Need | Choice | Reason |
|---|---|---|
| Core maths | NumPy, SciPy | Problems are small, and results are easy to inspect |
| Factor-graph baseline | GTSAM | Established, so the baseline is credible |
| Reconstruction | pycolmap, Open3D | Standard tools |
| Rendering | Blender through `bpy` | Known geometry and camera poses |
| Neural model | PyTorch, small custom message passing | Few dependencies |
| Schemas | Pydantic, stored as JSON | Validated and readable |
| Experiment tracking | Config files and JSON results first; MLflow and DVC when data volume needs them | Avoids early overhead |
| Application | FastAPI, PostgreSQL, React, TypeScript, Three.js | As in the PRD; built last |

## 5. Perception models

Perception is replaceable and not claimed as novel. Each adapter returns observations with a covariance and origin `model_generated`.

1. **Stage 1:** simulated detections with controlled error rates, labelled as simulated. This isolates the inference question.
2. **Stage 2:** pretrained detection and segmentation models, once model downloads are allowed. Selected by validation results.
3. **Text:** a rule-based parser for structured measurements first, then a language model only where rules fail. Every extracted value keeps a link to its source text.

## 6. Benchmark design

**Two levels**

| Level | Content | Used for |
|---|---|---|
| Geometric | Rooms, objects and simulated measurements, no images | Large-scale statistics and neural training |
| Rendered | Images, point clouds and full reconstruction | End-to-end tests |

**Fault types**

| Fault | Scope | Known to the model? |
|---|---|---|
| Wrong registration of one scan | Shared | Yes |
| Wrong camera calibration or scale | Shared | Yes |
| Coordinate frame offset or axis swap | Shared | Yes |
| Annotator offset | Shared | Yes |
| Transcription error, such as swapped digits | Single | Yes |
| Wrong object label | Single | Yes |
| Duplicate images | Shared | Yes |
| Nonlinear lens distortion | Shared | **No**, held out |
| Object moved between sessions | Real change | **No**, held out |
| Missing or false provenance link | Record error | **No**, held out |

**Controlled factors:** number of independent lineages, observations per lineage, fault size relative to noise, number of simultaneous faults, and missing data.

Some scenes contain **no fault**, and some are **deliberately ambiguous**. Ambiguity labels come from the generator by checking which alternative layouts and faults produce the same noise-free observations. The method under test does not create its own labels.

**Splits** are by complete scene, starting at 60/20/20. Layout families and held-out fault types appear only in testing.

## 7. Experiments

| ID | Question | Main measures | PRD hypothesis |
|---|---|---|---|
| E1 | Does provenance reduce false certainty? | False certainty rate, calibration, position error | H1, H4 |
| E2 | Is the faulty step found? | Conflict F1, attribution accuracy, false conflict rate | H2 |
| E3 | Is ambiguity recognised? | Precision, recall, risk-coverage | H3 |
| E4 | Does the neural proposer help? | Correct-set recall, runtime, calibration | New |
| E5 | Do source-aware measurements resolve questions sooner? | Measurements and cost needed | H5 |
| E6 | Do vision-language models count one source as many? | Confidence change when only source labels change | New |
| E7 | Which parts matter? | Ablations | All |
| E8 | Does it transfer? | Rendered, FFS, CrossRow and physical scenes | Generalisation |

H6, on generated hypotheses, is out of scope for the first paper.

**False certainty rate** is the share of cases where the system gives a wrong answer with probability of at least $`1-\alpha`$. **Attribution** counts a reported group as correct only if it contains the true step, and group size is reported beside it so that vague answers are not rewarded.

## 8. Baselines

1. Weighted least squares
2. Huber and Tukey M-estimation
3. Factor graph with switchable constraints or dynamic covariance scaling
4. Correlated-outlier model in the style of DC-GM
5. Covariance intersection over sources
6. Geodetic DIA with single-observation faults
7. **Geodetic DIA given the same shared-step groups as our method**
8. FCR-I without provenance (ablation)
9. Greedy fault search, for the neural model
10. Random, geometric and standard information-gain selection, for next measurements

**Baseline 7 is the most important.** It separates the value of the inference method from the value of simply knowing the source groups. All methods are tuned on the same validation scenes with the same budget.

## 9. Statistics

- Scenes are the unit of analysis, never individual photos.
- Report paired differences with bootstrap confidence intervals over scenes, and correct for multiple comparisons.
- Decide the number of scenes from a pilot, then fix the analysis before the final test.
- The test set is run once per frozen method version. Failures are published with the results.

## 10. Tests

- Closed-form evidence agrees with sampling on small problems.
- Two copies of one photo do not increase confidence as if they were independent.
- Moving or rotating the whole scene does not change conclusions.
- The worked example in the mathematical design is reproduced.
- A scene without faults rarely triggers a conflict, at a measured rate.
- Model-generated observations cannot be relabelled as measured.

## 11. Access needed

| Item | Needed for |
|---|---|
| `zenodo.org` allowed | FFS dataset |
| CrossRow data host allowed | CrossRow dataset |
| `huggingface.co` allowed | Pretrained models |
| Model access and a budget | Vision-language model test |
| `arxiv.org`, `pmc.ncbi.nlm.nih.gov`, `link.springer.com` allowed, or PDFs supplied | Reading the key papers |
